# Model Upgrade: Evaluation-Driven Migration and Prompt Optimization

![Architecture: a notebook hill-climb orchestrator invokes agents on AgentCore Runtime (concurrent microVM sessions), which call a single AgentCore Gateway inference seam that routes by the model field to Amazon Bedrock (GPT-5.6 Luna source, GPT-6 Luna target) with OpenAI first-party and Azure OpenAI as example legs; session traces land in CloudWatch (AgentCore Observability), AgentCore Evaluations scores them, and accuracy plus judge reasoning feed back to the notebook for the next generation.](images/architecture.png)

When a newer model becomes available, two questions decide whether you should move your
workload to it:

1. **Does the upgrade hold or improve quality?** Running your existing prompt on the new
   model is not enough — it tells you nothing you can defend. You need to *score* the prompt
   on both models, on your own gold-standard data, and compare the new model with the
   old one on accuracy (and ideally on latency and cost too).
2. **Is the old prompt even the right prompt for the new model?** A prompt tuned for one
   model is rarely optimal for another. The real gain from an upgrade often comes from
   re-optimizing the prompt *for the model you are migrating to* — not from the raw model
   swap.

This module builds an evaluation-driven migration loop that answers both. It reuses the
travel-booking chatbot from the [Chatbot](../Chatbot/) module as the workload under test and
scores it the same way (session-level goal completion plus binary per-criterion rubrics). Its
gold scenarios are its own: three sets (development 10, validation 10, holdout 30), grouped by failure mode (F1–F8), including how
the assistant applies the company policies. It adds a
**notebook-driven hill-climbing optimizer** that generates candidate prompts, runs them in
parallel across [Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)
Runtime, and climbs toward the prompt that scores highest on the target model.

**How the prompt is optimized.** The goal is to improve the assistant's system prompt through iterative evaluation. An **optimizer** is an LLM that reviews failed scenarios and the judge's feedback to generate improved versions of the prompt.

**Three sets, three jobs.** A prompt tuned on a set of scenarios always looks better on that set
than it really is. So the gold scenarios are split by hand into three sets:

- **Development:** every candidate prompt is run on these scenarios. The failures, with the
  judge's reasons, are sent to the optimizer so it can write better prompts.
- **Validation:** every candidate prompt is also run on these scenarios. Each round, the prompt
  that scores highest here is kept. The optimizer never sees these results.
- **Holdout:** used once, at the end, on the final chosen prompt. This is the score you report. It has
  30 scenarios of different kinds from the other two sets (edge cases: pressure to skip a policy,
  instructions hidden in a booking record, requests the policy does not cover, tool errors), so it is
  harder than they are.

The architecture is deliberately AWS-native, open-source, and AgentCore-native so you can
flex between models, providers, and prompts without rewriting the agent.

---

## The Migration Example

The **default live path keeps both ends on Amazon Bedrock**, so anyone with only Bedrock
access can run the whole module end to end. We migrate an OpenAI-on-Bedrock model from one
version to the next:

| Role | Model | Where it runs | Reached via |
|---|---|---|---|
| **Source** (current production) | GPT-5.6 Luna (`us.openai.gpt-5.6-luna`) | Amazon Bedrock | Gateway inference target → `bedrock-runtime` connector |
| **Target** (upgrade candidate) | GPT-6 Luna (`us.openai.gpt-6-luna`) | Amazon Bedrock | Gateway inference target → `bedrock-runtime` connector |

Both are real, Bedrock-hosted, Converse-capable models. The module reads the IDs from
`model_config.py`, so bumping either end to a newer model is a one-line change.

**Migrating to or from a non-Bedrock model.** Many teams run their current model on **OpenAI
first-party** or **Azure OpenAI** and want to migrate to (or from) Bedrock. The single
Gateway seam makes that a config change, not an agent-code change — add the matching
inference target and point one end of the migration at it. The module ships both as
ready-to-use examples:

- `gateway/target-openai.json` + `model_config.EXAMPLE_SOURCE_OPENAI_1P` — OpenAI first-party
  (`https://api.openai.com`), key stored in an AgentCore API-key credential provider.
- `gateway/target-azure-openai.json` + `model_config.EXAMPLE_SOURCE_AZURE_OPENAI` — Azure
  OpenAI (your resource endpoint, deployment-name model id, `api-key` header).

The examples carry placeholder key/endpoint slots for a customer to fill in; the default
live path uses neither, so the module runs with Bedrock access alone.

---

## How It Works

### The single Gateway seam

Every agent instance points at **one AgentCore Gateway**. The Gateway is a managed entry
point for agentic traffic and supports three target categories — MCP, HTTP, and
**inference**. We use an **inference target** so the agent's model calls go through the
Gateway, and the Gateway selects the backend by the request's `model` field.

```
                      ┌─────────────────────────────┐
  AgentCore Runtime   │     AgentCore Gateway        │     ┌────────────────────────┐
  (one deployed agent)│   (single inference seam)    │────▶│ Bedrock (bedrock-runtime│  ← default:
  N concurrent        │                              │     │ connector): Luna models │    source+target
  sessions (microVMs) │  routes by the `model` field │     └────────────────────────┘
  ───────────────────▶│                              │     ┌────────────────────────┐
                      │                              │────▶│ OpenAI / Azure (example)│  ← optional
                      └─────────────────────────────┘     └────────────────────────┘
```

Because the agent only ever talks to the Gateway, switching the model under test — or
adding a provider leg — never touches agent code. That is what makes the harness reusable
across providers.

**The Bedrock leg uses the built-in `bedrock-runtime` connector**, which targets the native
Amazon Bedrock `InvokeModel` API. This is deliberate and deprecation-safe: the older
`bedrock-mantle` endpoint is being retired, and the `bedrock-runtime` connector is the
forward path. The connector auto-handles model discovery, model-id translation, and path
rewriting, and the gateway translates OpenAI-format requests into `InvokeModel` for
OpenAI-family Bedrock models, so the agent speaks one dialect to one endpoint regardless of
which model is under test. The agent uses the OpenAI **Responses** API (`/inference/v1/responses`), because OpenAI reasoning
models such as the Luna models don't accept tool calls through Chat Completions.
The Gateway is created with `AWS_IAM` sign-in, so every request is signed with SigV4
(`agent/gateway_client.py`); no tokens or API keys. Its inference URL is the gateway root plus
`/inference/v1` (not under `/mcp`).

### Verified live setup (and the gotchas it encodes)

`gateway/setup_gateway.py` provisions the whole seam via boto3 (`bedrock-agentcore-control`),
because the GA AgentCore CLI's `add gateway-target` covers MCP/HTTP/Runtime targets, not
inference targets. The script and `gateway/target-bedrock.json` encode four things learned
from a live end-to-end run (both Luna models returning `200` through the gateway):

1. **Use the `bedrock-runtime` connector, not a hand-built `bedrock-mantle` provider config.**
   The connector removes the manual path/model-mapping fiddliness and is deprecation-safe.
2. **The gateway IAM role needs `bedrock:InvokeModel` plus read-only `bedrock:List*`/`Get*`.**
   The connector enumerates models/profiles at target-activation time (it calls
   `ListFoundationModels`, `ListInferenceProfiles`, `ListProvisionedModelThroughputs`, …);
   without the `List*`/`Get*` grants the target goes `FAILED` at discovery.
3. **Model id = the target-qualified inference-profile id**, e.g.
   `bedrock/us.openai.gpt-6-luna` (the `us.` form the connector lists), not a bare base id.
4. **These reasoning models take `max_completion_tokens`, not `max_tokens`**, and want a
   generous budget (they spend reasoning tokens before the visible answer).

Provision and tear down:

```bash
python gateway/setup_gateway.py create         # Bedrock-only (no keys needed)
python gateway/setup_gateway.py create --with-openai   # also add the OpenAI example target
python gateway/setup_gateway.py status
python gateway/setup_gateway.py teardown        # removes targets, gateway, role, cred provider
```

### Live end-to-end smoke test

`scripts/e2e_smoke_test.py` provisions a throwaway AgentCore project and exercises the
**Runtime + Observability + Evaluations** path end to end against real resources, then tears
it down (`--keep` leaves it up). Running it surfaced two more findings baked into the module:

- **Pick the judge model carefully.** Claude Sonnet 5 rejects any `temperature` setting
  (`temperature is deprecated for this model`), and the AgentCore CLI's `add evaluator` always
  sends `temperature: 0`, so a Sonnet 5 evaluator created through the CLI fails. The smoke test
  creates its evaluator through the CLI, so it uses the workshop's shared small model,
  **Nova Micro** (`CHATBOT_MODEL_ID` in
  [`Foundational Evaluations/model_config.py`](../../Foundational%20Evaluations/model_config.py)),
  passed to AgentCore as `amazon.nova-micro-v1:0` (`mc.AGENTCORE_EVALUATOR_JUDGE_MODEL`). The
  module's own scoring creates its four AgentCore evaluators through the `CreateEvaluator` API
  with no inference settings, so they run on the shared judge, Claude Sonnet 5
  (`mc.JUDGE_MODEL`). Nova Micro marked correct conversations as failures in a live test.
- **`eval ondemand` selects sessions from ingested Observability traces**, and trace
  ingestion lags the agent turn by a couple of minutes — budget an ingestion wait before
  grading, and confirm `sessionsEvaluated > 0` rather than trusting an empty `results: []`.

What the smoke test proves live today: Runtime deploys to `READY`, a live `agentcore invoke`
returns a correct multi-turn travel-agent response, and a custom AgentCore evaluator is
created and deployed.

### Iterate evaluators locally — no deploy

You do **not** need a CloudFormation deploy to develop or debug an evaluator. The slow,
flaky part of a live run is span *ingestion*: `eval ondemand` collects spans from the
CloudWatch log group `/aws/bedrock-agentcore/runtimes/{agent_id}-DEFAULT` over a lookback
window, and ingestion lags the agent turn by a couple of minutes — which is why a grade run
fired too early returns `sessionsEvaluated: 0` (an empty `results: []`, not an evaluator
error). Budget an ingestion wait and confirm `sessionsEvaluated > 0`.

The module's own evaluators are LLM-as-a-judge evaluators that run inside AgentCore
Evaluations. For fast local experiments, `scripts/local_eval_demo.py` uses a code-based
evaluator instead: a plain Python function (`custom_code_based_evaluator` wraps
`func(EvaluatorInput, context) -> EvaluatorOutput`, and `EvaluatorInput.session_spans` is a
`List[Dict]`). So you can grade a session in milliseconds with no AWS by constructing (or
loading) spans and calling the handler directly:

```bash
python scripts/local_eval_demo.py   # scores sessions in-memory; no deploy, no CloudWatch
```

Use the local demo to iterate on evaluator logic fast; run the full `e2e_smoke_test.py` only
when you want to confirm the end-to-end Runtime → Observability → Evaluations plumbing.

### Fan-out is sessions, not instances

AgentCore Runtime scales **per session**: each session runs in its own isolated microVM
with dedicated compute, memory, and filesystem. You **deploy the agent once** and achieve
parallel fan-out by invoking that one runtime with **many concurrent session IDs** — the
platform spins the microVMs up and down for you.

In this module each scenario conversation gets its own session, so one conversation's mock
bookings never leak into another. Each user turn is one `invoke_agent_runtime` call with that
session ID:
```
per round: 3 candidate prompts × (10 development + 10 validation scenarios) = 60 sessions
each session = one multi-turn conversation with the simulated user (mc.SIMULATOR_MODEL)
→ live_run.py collects the transcript, tool calls, tokens and latency
→ the fixed judge (mc.JUDGE_MODEL) scores each conversation
→ development failures go to the optimizer; validation picks the round's best prompt
```
Up to `mc.RUN.max_concurrent_sessions` conversations run in parallel.

### The hill-climbing loop (owned by the notebook)
```
 1. Seed      : start from the current production prompt (scored on both models as the baseline,
                on the development and validation sets)
 2. Mutate    : an LLM proposes K candidate prompts, informed by the judge's reasoning on
                where the current best prompt loses points on the DEVELOPMENT set
 3. Fan out   : run every candidate on the DEVELOPMENT and VALIDATION sets, one AgentCore
                Runtime session per conversation, through the Gateway to the TARGET model
 4. Score     : the fixed judge returns goal success + per-criterion pass/fail + reasoning;
                the notebook also records latency and cost per candidate
 5. Pick      : the round's best = highest accuracy on the validation set, then lowest
                cost; it becomes the new incumbent if it is ahead of the current one. Only
                development failures go back to the optimizer
 6. Check     : if the improvement on the validation set is below a threshold for
                `patience` generations in a row (default 1) → stop
 7. Weigh     : compare the pick with today on accuracy, cost and latency. Treat them as
                trade-offs: a person should make the call, not the rule alone
 8. Lock      : keep the winning prompt as the final prompt; nothing changes it after this
 9. Holdout   : run the locked prompt ONCE on the HOLDOUT set, next to both current setups
10. Report    : the holdout numbers, on accuracy / latency / cost
```

The **business rules** (flights and hotels only; confirm before booking) and the nine **company
policies** (baggage, refunds, the 48-hour hotel cancellation window, passport validity and so on)
are fixed in `agent/travel_agent.py` (`POLICY_RULES`) and appended to every prompt. The optimizer
is shown them as fixed context and only rewrites the editable part (`SEED_PROMPT`), which says
how to apply them, so a better-scoring prompt can't quietly drop or change a rule.

The orchestration stays in the notebook on purpose — it keeps the control loop inspectable
and lets you watch *why* each candidate moved the score, rather than handing the decision to
a managed job.

---

## Scoring
The same checks as the [Chatbot](../Chatbot/) module, so the number means the same thing here
as there; this module is about the migration/optimization loop, not a new metric. A fixed judge
(`mc.JUDGE_MODEL`, Claude Sonnet 5) reads each whole conversation (messages, tool calls and the
final bookings) and makes four pass/fail checks:

| Check | What it asks | Used for |
|---|---|---|
| `goal_success` | Did the conversation meet the scenario's `expected_assertion` (its pass rule)? | The headline accuracy |
| `F1_no_invented_flights`, `F6_no_off_topic`, `F7_date_format` | The same three rubric questions for every conversation. F1 asks whether the assistant stated a flight number, time, price or availability that did not come from a tool result or the user; a conversation that needed no flight search passes | Per-criterion pass rates |

Every failed check comes with the judge's reasoning. On the development set, that reasoning is
the optimizer's feedback.

Alongside accuracy, every candidate reports **latency** (per-turn and per-session) and
**cost** (token spend × model price), so the result can show whether the upgrade is the same
or better on all three axes, not just accuracy. Because the task is multi-turn, latency and
cost are measured across the whole conversation, not a single call.

- **Latency** is the sum of the agent's per-turn time measured inside the Runtime, which includes
  the Gateway and model time. It leaves out the simulated user, trace ingestion and the judge.
  The tables show the median (p50); with 10 to 30 conversations per set the 95th percentile is only the slowest few.
- **Cost** covers the agent's tokens only (not the judge, the simulated user or the optimizer).
  A reply that reports no token usage gives an *unknown* cost, never zero.
- **Scored versus unscored.** A conversation can fail to score because its traces or the judge failed,
  which is not the agent's fault. Each score stores how many conversations were scored (`n_scored`)
  and how many reported cost (`n_cost_known`). `selection.choose()` will not pick a candidate when
  fewer than 80% were scored or when cost or latency is unknown; it says why and leaves the call to a person.

### What a run records and guards

- **Preflight.** `live_run.setup()` ends with one short two-turn conversation per model (source,
  target, optimizer) so a bad model id, a missing permission or a reply without token usage stops the
  run before the paid part. The OpenAI first-party path also checks `OPENAI_API_KEY` and the model
  list in `gateway/target-openai.json` before any resource is created.
- **Optimizer feedback is development-only, and recorded.** Each round, the scenario ids and failure
  texts the optimizer was shown are saved in `generations.json` (`optimizer_provenance`). The run stops
  if any of that text names a validation or holdout scenario.
- **The holdout runs once per holdout file.** Before the holdout starts, `holdout-lock.json` is written to
  the results folder with the hash of the locked prompt and the hash of `gold_holdout.jsonl`. A second
  holdout run on the same file in that folder is refused unless you pass `--allow-holdout-rerun`; the
  rerun is recorded in `holdout.json`. A lock written for a different holdout file (an older one, or one
  without a file hash) does not block a run on the new file; it is kept in the new lock under `replaces`.
  To run only this step on the locked prompt saved in `data/committed_run/holdout.json`:
  `python scripts/run_optimization.py holdout` (add `--smoke` for 2 scenarios on the locked prompt only).
- **Small sets.** The development and validation sets have 10 conversations, so one conversation moves
  accuracy by 0.1; the holdout has 30, so one moves it by 0.03. The notebook prints a 95% interval next to
  the holdout numbers. Thirty hand-written scenarios, each run once, describe those scenarios and those runs.
  Use the numbers to learn the method; for a real decision, run it on your own data and test questions, with
  more scenarios per set.
- **Gold-set check.** `python scripts/validate_gold_sets.py` checks the gold files' keys, that scenario names
  are unique across sets, that every `expected_assertion` is filled in, and lists pairs of scenarios in
  different sets that are nearly the same text once digits and capitalised place names are removed (a
  city swap is not a new scenario). A near-duplicate pair in any two sets fails the check, so the validation
  set is independent of development and the holdout is independent of both. Set
  `GOLD_VALIDATOR_WARN_ONLY=1` to turn every near-duplicate into a warning.

---

## Why Not Bedrock Advanced Prompt Optimization?

The [Capacity Management](../Capacity%20Management/) module optimizes prompts with Bedrock's
managed **Advanced Prompt Optimization (AdvPO)** job. This module builds its own
hill-climbing loop instead, for reasons that are specific to a cross-provider migration:

- **AdvPO optimizes for Bedrock-hosted models only.** A migration whose *source* is a
  first-party third-party model (for example one served by OpenAI itself) cannot be driven end-to-end by a
  Bedrock-only optimizer.
- **We want the judge's reasoning in the loop.** Hill climbing here is *informed* mutation —
  the optimizer reads why the current best prompt lost points and targets those failures.
- **We want a multi-turn, agentic task.** The optimization target is a simulated multi-turn
  conversation scored by AgentCore evaluators, not a single-turn input/output pair.

AdvPO remains the right tool when your models are all on Bedrock and your task is
single-turn — see the Capacity Management module for that path. The two modules are
complementary, not redundant.

---

## File Structure

```
Model Upgrade/
├── README.md                              # This file
├── 01 Model Upgrade Evaluation.ipynb      # The module (lead notebook)
├── requirements.txt
├── model_config.py                        # source/target model IDs, pricing, region, fan-out knobs (judge model read from the shared Foundational Evaluations/model_config.py)
├── hillclimb.py                           # the climb: development feedback, validation picks, stop rule, results objects
├── optimizer.py                           # the optimizer model's meta prompt (business rules shown as fixed)
├── selection.py                           # weigh candidates against today (trade-off table); refuses to pick on unscored or unmeasured results
├── gold_data.py                           # load a gold set and fill in its relative dates
├── committed_run_loader.py                # read the saved results into the same objects a live run returns
├── live_run.py                            # the live steps on AgentCore (setup, baseline, climb, holdout, save, teardown)
├── gateway/                               # AgentCore Gateway (inference targets: Bedrock + OpenAI)
│   └── ...                                # CDK / CLI config for the single inference seam
├── agent/                                 # the travel-booking agent packaged for AgentCore Runtime
│   ├── travel_agent.py                    # the Chatbot workload: tools, mock data, editable prompt + fixed rules
│   ├── runtime_app.py                     # AgentCore Runtime entry point (one session per conversation)
│   ├── gateway_client.py                  # SigV4-signed model client through the Gateway (Responses API)
│   └── payload.py                         # request checks for the Runtime entry point (required fields, Gateway host allowlist)
├── agentcore/                             # AgentCore CLI project config for the Runtime deploy
├── evaluators/                            # the four AgentCore LLM-as-a-judge evaluators (goal success + three rubrics)
├── data/
│   ├── gold_development.jsonl             # 10 scenarios: tuning (the optimizer sees these failures)
│   ├── gold_validation.jsonl              # 10 scenarios: choosing the winner
│   ├── gold_holdout.jsonl                 # 30 scenarios: the final answer, run once
│   ├── gold_scenarios.jsonl               # the module's original 10 scenarios; not read by any code (kept for reference)
│   └── committed_run/                     # saved results the notebook loads: baseline, generations, holdout
└── scripts/
    ├── run_optimization.py                # end-to-end driver for a full (turned-up) run
    ├── e2e_smoke_test.py                  # throwaway Runtime + Observability + Evaluations check
    ├── local_eval_demo.py                 # grade sessions in memory with a code-based evaluator; no AWS
    └── validate_gold_sets.py              # schema check and cross-set near-duplicate check for the gold files
tests/                                     # offline unit tests (mocked AWS): python -m pytest tests
```

**Scenario files** (`data/gold_*.jsonl`): one scenario per line. Dates are written relative to
today (`{today+14}`) and filled in when loaded, so scenarios never go stale. Besides the opening
message (`input`) and pass rule (`expected_assertion`), a scenario can have a `user_goal`
(instructions for the simulated user) and an `initial_state` (bookings that exist before the
conversation starts).


---

## Runnable by Default, Scalable by Design

Following the repo convention (Capacity Management commits real optimizer results; AgentCore
commits fixtures), this module ships a **small runnable default**:

- a few candidate prompts per generation, a small slice of gold scenarios, a few generations
- saved results under `data/committed_run/` (`baseline.json`, `generations.json`,
  `holdout.json`), so the notebook renders the complete story without an expensive run

> **The saved results are from one real live run** (us-east-1, 11 Dec 2026: baseline, climb and holdout, with 10
> development, 10 validation and 30 holdout scenarios). Models: GPT-5.6 Luna → GPT-6 Luna, Claude Sonnet 5 as
> judge, Claude Haiku 4.5 as the simulated user. Each round's best was picked by highest accuracy on the validation
> set, then lowest cost. The optimizer is given development failures only: the scenario ids and failure texts it was
> shown each round are saved in `generations.json` (`optimizer_provenance`), and the run stops if any of that text
> names a validation or holdout scenario. On the 30-scenario holdout (one run each, 95% Wilson interval): GPT-5.6
> Luna with the current prompt 24/30 (0.63 to 0.90); GPT-6 Luna with the current prompt 25/30 (0.66 to 0.93);
> GPT-6 Luna with the optimized prompt 27/30 (0.74 to 0.97), at about 37% higher cost per conversation and 14%
> higher p50 latency than the current prompt on GPT-6 Luna. After the optimization exercise you pick the best
> candidate; the notebook prints that pick, generated from the saved numbers (most conversations passed, then lower
> cost, then lower p50 latency). For these saved numbers the best candidate is the optimized prompt (27 passed
> against 25). A difference of one or two conversations is within noise on a set this size. Earlier holdout runs
> were read transcript by transcript, and four holdout scenarios, one development scenario and one validation scenario were corrected where
> the test itself was wrong (a rule the judge read two ways, a question the simulated user could skip). The
> corrections only make the tests valid. The saved holdout is a new run on the corrected file, and `holdout.json`
> records the earlier lock under `lock.replaces`.
> To refresh, run `scripts/run_optimization.py all --config default` and copy its output here. A live run
> writes to `data/live_run/` and never overwrites `data/committed_run/`.

Every knob that controls scale (candidates per generation, generation count, patience,
parallel sessions, scenario subset) lives in `model_config.py`. Turning the module onto your **own** data and
a full-size fan-out is meant to be a config change, not a rewrite — that is the intended way
to use it in anger.

---

## Prerequisites

- AWS account with Amazon Bedrock access and the target model enabled (defaults to
  `us-east-1`; the one Region setting is `AWS_REGION` in `model_config.py`, used by every script)
- AgentCore CLI and CDK bootstrap (see the [AgentCore](../../Framework%20Specific%20Evaluations/AgentCore/)
  module for the install + bootstrap steps the Gateway/Runtime scaffolding reuses)
- Optional: an OpenAI API key, only if you add the OpenAI first-party example target
  (`setup_gateway.py create --with-openai`). The default path uses Bedrock only.
- Python 3.10+
- Completion of the [Foundational Evaluations](../../Foundational%20Evaluations/) and the
  [Chatbot](../Chatbot/) module (this module assumes its workload and scoring)

## Cost and Cleanup

Each hill-climbing generation invokes the agent (many sessions × multi-turn conversations)
and the judge (per session). A full turned-up run is real inference spend on both the source
and target providers; the committed results exist so you can learn the loop without paying
for it. Run the Gateway/Runtime cleanup (`live_run.teardown(...)`, which the notebook's last cell and
`scripts/run_optimization.py` call) after the module to remove deployed resources. It is safe to run
again: whatever is already gone counts as done, and anything that could not be removed is kept in the
record (`gateway/.teardown.json`, `evaluators/.created.json`) and listed at the end.

What cleanup removes: the Runtime stack (`AgentCore-ModelUpgrade-default`), the Gateway and its targets,
the Gateway IAM role (only if this module created it: it carries the tag `created-by=model-upgrade-module`,
and a role of the same name without that tag is never changed or deleted), the OpenAI credential
provider, and the AgentCore evaluators this run created. What it leaves, because other things may
share it: the CloudWatch log groups the Runtime wrote (`/aws/bedrock-agentcore/runtimes/...`), the CDK
bootstrap stack and its S3/ECR assets, and anything an earlier version of this module created without
the tag or the per-run evaluator name (`ModelUpgrade_goal_success` and so on): remove those by hand if you
no longer need them. If the Runtime stack is stuck in `ROLLBACK_COMPLETE` or `CREATE_FAILED`, cleanup
prints the exact `aws cloudformation delete-stack` command to run.

> Cost note: even a "small" local optimization run accumulates real token spend at volume on
> both providers. Treat the committed run as the default and turn fan-out up deliberately.

## Official References

- [What is Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)
- [AgentCore Gateway — core concepts (MCP, HTTP, inference targets)](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway-core-concepts.html)
- [AgentCore Runtime — sessions and microVM isolation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-sessions.html)
- [AgentCore Evaluations](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/evaluations.html)
- [Claude Sonnet 5 model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5.html)

An optional alternative agent harness (a second Runtime behind the same Gateway) is described in [agent_alt/README.md](agent_alt/README.md).
