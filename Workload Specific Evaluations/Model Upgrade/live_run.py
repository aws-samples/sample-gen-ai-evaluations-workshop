"""The live path: every step of the experiment run for real on AWS.

The notebook and scripts/run_optimization.py call these same functions, so a live
run and the saved results go through one code path:

    setup()          create the Gateway, deploy the agent to AgentCore Runtime and create
                     the AgentCore evaluators
    run_baseline()   current prompt on the source and target models, development + validation
    run_climb()      hill climb on the target model: feedback from development, each
                     round's best picked on validation
    run_validation() every candidate's validation score (already measured by the climb)
    run_holdout()    the locked winner (and both current setups) on the holdout set, once
    save_run()       write the results in the format committed_run_loader.py reads
    teardown()       remove everything setup() created

How one scenario runs (live):
  - the travel agent runs on AgentCore Runtime (agent/runtime_app.py), one Runtime
    session per conversation, its model calls signed and sent through the Gateway;
  - a simulated user (Strands Evals ActorSimulator, mc.SIMULATOR_MODEL) plays the
    customer from the scenario's `user_goal`, one Runtime call per user turn;
  - the agent's traces go to CloudWatch (AgentCore Observability). Once a session's
    traces are in, four AgentCore Evaluations evaluators (evaluators/custom_evaluators.py,
    judge mc.JUDGE_MODEL) score it: goal_success against the scenario's
    `expected_assertion`, and the three rubric checks.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.config import Config

import model_config as mc
from evaluators.custom_evaluators import EVALUATOR_INSTRUCTIONS, delete_evaluators, ensure_evaluators
from gold_data import load_gold
from hillclimb import CandidateScore, HillClimbResult, run_hill_climb

MODULE_ROOT = Path(__file__).resolve().parent
AGENTCORE_DIR = MODULE_ROOT / "agentcore"
CONFIG_PATH = AGENTCORE_DIR / "agentcore.json"
TARGETS_PATH = AGENTCORE_DIR / "aws-targets.json"
STATE_PATH = AGENTCORE_DIR / ".cli" / "deployed-state.json"
GATEWAY_RESOLVED = MODULE_ROOT / "gateway" / ".resolved.json"
GATEWAY_RECORD = MODULE_ROOT / "gateway" / ".teardown.json"    # what setup_gateway.py created
RUNTIME_NAME = "TravelAgent"
TARGET_NAME = "default"

DEFAULT_USER_GOAL = ("Get help with your request and answer the assistant's questions. If it says it "
                     "can't help, or offers anything you didn't ask for, say no thanks and end the conversation.")

_cache: dict[tuple, dict] = {}            # (prompt, model, split, scenario) -> conversation record
_lock = threading.Lock()


# --- setup and teardown -------------------------------------------------------

def _agentcore(*args: str) -> subprocess.CompletedProcess:
    command = ["agentcore", *args]
    print("  $", " ".join(command), flush=True)
    return subprocess.run(command, cwd=MODULE_ROOT, check=True, stdin=subprocess.DEVNULL)


def setup(run_config) -> dict:
    """Create the Gateway (if needed) and deploy the agent to AgentCore Runtime."""
    # Add the OpenAI first-party target only when a model in this run is on it (needs OPENAI_API_KEY).
    with_openai = any(m.provider == "openai" for m in (mc.SOURCE_MODEL, mc.TARGET_MODEL, mc.OPTIMIZER_MODEL))
    if not GATEWAY_RESOLVED.exists():
        print("1/3 Gateway ...")
        subprocess.run([sys.executable, "gateway/setup_gateway.py", "create"] + (["--with-openai"] if with_openai else []),
                       cwd=MODULE_ROOT, check=True)
    elif with_openai and "openai_target_id" not in json.loads(
            (GATEWAY_RECORD.read_text() if GATEWAY_RECORD.exists() else "{}")):
        raise RuntimeError("This run uses an OpenAI first-party model, but the existing Gateway has no OpenAI target. "
                           "Run `python gateway/setup_gateway.py teardown`, then start again.")
    else:
        print("1/3 Gateway already set up:", json.loads(GATEWAY_RESOLVED.read_text())["gateway_id"])
    account = boto3.client("sts").get_caller_identity()["Account"]
    TARGETS_PATH.write_text(json.dumps([{"name": TARGET_NAME, "description": "Model Upgrade module",
                                         "account": account, "region": mc.AWS_REGION}], indent=2) + "\n")
    print("2/3 Deploy the travel agent to AgentCore Runtime (a CDK deploy, several minutes) ...")
    _agentcore("deploy", "--target", TARGET_NAME, "--yes")
    info = runtime_info()
    print("Runtime ready:", info["runtime_arn"])
    print(f"3/3 AgentCore evaluators (judge: {mc.JUDGE_MODEL.label}):", ", ".join(evaluator_ids()))
    return info


def runtime_info() -> dict:
    if not STATE_PATH.exists():
        raise RuntimeError("The agent is not deployed. Run live_run.setup(mc.RUN) first.")
    state = json.loads(STATE_PATH.read_text())
    runtime = state["targets"][TARGET_NAME]["resources"]["runtimes"][RUNTIME_NAME]
    return {"runtime_arn": runtime["runtimeArn"], "runtime_id": runtime["runtimeId"],
            "gateway_url": json.loads(GATEWAY_RESOLVED.read_text())["inference_base_url"]}


def teardown(run_config) -> None:
    """Remove the Runtime deployment (deploy an empty project, then restore the config),
    the Gateway and the AgentCore evaluators. Same approach as the AgentCore module's
    src/cleanup.py.

    Each step runs even if an earlier one fails (a setup that failed partway leaves only
    some of these resources), and any failures are reported together at the end."""
    failed: list[str] = []
    if TARGETS_PATH.exists():
        original = CONFIG_PATH.read_bytes()
        config = json.loads(original)
        for key in [k for k, v in config.items() if isinstance(v, list)]:
            config[key] = []
        CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")
        try:
            print("1/3 Remove the Runtime. The AgentCore CLI has no delete command: it deploys an empty\n"
                  "    project, which tears the stack down. Its 'Deployed' message below means removed.")
            _agentcore("deploy", "--target", TARGET_NAME, "--yes")
        except Exception as e:
            failed.append(f"Runtime ({e})")
        finally:
            CONFIG_PATH.write_bytes(original)
    if GATEWAY_RESOLVED.exists() or GATEWAY_RECORD.exists():
        print("2/3 Remove the Gateway ...")
        try:
            subprocess.run([sys.executable, "gateway/setup_gateway.py", "teardown"], cwd=MODULE_ROOT, check=True)
        except Exception as e:
            failed.append(f"Gateway ({e})")
    try:
        print("3/3 Remove the AgentCore evaluators:", ", ".join(delete_evaluators(_control_client())) or "none found")
        _evaluator_ids.clear()
    except Exception as e:
        failed.append(f"evaluators ({e})")
    if failed:
        raise RuntimeError("Teardown incomplete; run it again to retry: " + "; ".join(failed))
    print("Teardown complete. Retained CloudWatch log groups, if any, are not removed.")


# --- one conversation -----------------------------------------------------------

def _runtime_client():
    return boto3.client("bedrock-agentcore", region_name=mc.AWS_REGION,
                        config=Config(read_timeout=300, retries={"total_max_attempts": 4, "mode": "adaptive"}))


def run_conversation(scenario: dict, editable_prompt: str, model_spec, run_config, info: dict) -> dict:
    """Play one scenario against the agent on Runtime with a simulated user."""
    from strands_evals import ActorSimulator
    from strands_evals.types.simulation.actor import ActorProfile

    client = _runtime_client()
    session_id = f"mu-{uuid.uuid4().hex}-{uuid.uuid4().hex[:8]}"   # Runtime needs >= 33 chars
    simulator = ActorSimulator(
        actor_profile=ActorProfile(
            traits={}, context="You are a traveller talking to a travel booking assistant.",
            actor_goal=(f"Your first message was: \"{scenario['input']}\". {scenario.get('user_goal') or DEFAULT_USER_GOAL} "
                        "Keep replying until that is done: stop only once the assistant has finished what you "
                        "asked for (for a booking, after it confirms the booking reference), or says it can't help.")),
        initial_query=scenario["input"], model=mc.SIMULATOR_MODEL.model_id, max_turns=run_config.max_turns)

    turns, usage, error, bookings = [], {}, None, None
    message, first = scenario["input"], True
    started = datetime.now(timezone.utc)
    while simulator.has_next():
        payload = {"action": "turn", "message": message}
        if first:
            payload.update(action="start", model=model_spec.gateway_model, editable_prompt=editable_prompt,
                           initial_state=scenario.get("initial_state"), today=date.today().isoformat(),
                           gateway_url=info["gateway_url"])
        response = client.invoke_agent_runtime(agentRuntimeArn=info["runtime_arn"], qualifier="DEFAULT",
                                               runtimeSessionId=session_id,
                                               payload=json.dumps(payload).encode("utf-8"))
        out = json.loads(response["response"].read())
        first = False
        if "error" in out:
            error = out["error"]
            break
        turns.append({"user": message, "agent": out["reply"], "tool_calls": out["tool_calls"],
                      "latency_s": out["latency_s"]})
        usage, bookings = out["usage"], out.get("bookings")
        message = str(simulator.act(out["reply"]).structured_output.message)
    try:
        client.stop_runtime_session(agentRuntimeArn=info["runtime_arn"], qualifier="DEFAULT",
                                    runtimeSessionId=session_id)
    except Exception:
        pass
    cost = (usage.get("inputTokens", 0) * model_spec.price_in_per_1m
            + usage.get("outputTokens", 0) * model_spec.price_out_per_1m) / 1e6
    return {"scenario": scenario["name"], "session_id": session_id, "turns": turns, "error": error,
            "final_bookings": bookings, "usage": usage, "cost_usd": round(cost, 6),
            "latency_s": round(sum(t["latency_s"] for t in turns), 3),
            "started": started.isoformat(), "ended": datetime.now(timezone.utc).isoformat()}


# --- scoring: AgentCore Evaluations on the session's CloudWatch traces ---------------

TRACE_WAIT_S = 600      # how long to wait for a session's traces; ingestion usually takes 2-5 minutes
TRACE_POLL_S = 20
# Concurrency across EVERYTHING running at once (several prompts and sets score in parallel):
#  - conversations in flight (Runtime sessions; each turn also calls the agent model and the
#    simulated user), set by run_config.max_concurrent_sessions;
#  - CloudWatch Logs Insights queries. The span collector swallows query errors (for example
#    the account's concurrent-query limit) and returns no spans, which would look like missing
#    traces, so queries are capped well under the account limit;
#  - sessions waiting for traces / being judged (mostly sleeping, so this can be large).
TRACE_QUERY_SLOTS = threading.BoundedSemaphore(8)
SCORE_WORKERS = 30
EVAL_ATTEMPTS = 3
_talk_slots: threading.BoundedSemaphore | None = None
_evaluator_ids: dict[str, str] = {}


def _talk_semaphore(run_config) -> threading.BoundedSemaphore:
    global _talk_slots
    with _lock:
        if _talk_slots is None:
            _talk_slots = threading.BoundedSemaphore(run_config.max_concurrent_sessions)
        return _talk_slots


def _control_client():
    return boto3.client("bedrock-agentcore-control", region_name=mc.AWS_REGION)


def _evaluation_client():
    return boto3.client("bedrock-agentcore", region_name=mc.AWS_REGION,
                        config=Config(read_timeout=300, retries={"total_max_attempts": 10, "mode": "adaptive"}))


def evaluator_ids() -> dict[str, str]:
    """{check: evaluatorId} for the four AgentCore evaluators, created on first use."""
    with _lock:
        for attempt in range(5):
            if _evaluator_ids:
                break
            try:
                _evaluator_ids.update(ensure_evaluators(_control_client(), mc.JUDGE_MODEL.model_id))
            except Exception as e:  # noqa: BLE001
                # Two processes starting at once can both update an evaluator ("Concurrent
                # Modification of Evaluator"); wait and try again.
                if "ConflictException" not in type(e).__name__ + str(e) or attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))
        return dict(_evaluator_ids)


def _agent_turns(spans: list[dict]) -> int:
    return sum(1 for s in spans if (s.get("attributes") or {}).get("gen_ai.operation.name") == "invoke_agent")


def _tool_spans(spans: list[dict]) -> int:
    return sum(1 for s in spans if (s.get("attributes") or {}).get("gen_ai.operation.name") == "execute_tool"
               or str(s.get("name", "")).startswith("execute_tool"))


def session_traces(conversation: dict, info: dict) -> list[dict]:
    """The session's spans and log events from CloudWatch, once every turn has arrived."""
    from bedrock_agentcore.evaluation.agent_span_collector import CloudWatchAgentSpanCollector

    collector = CloudWatchAgentSpanCollector(
        log_group_name=f"/aws/bedrock-agentcore/runtimes/{info['runtime_id']}-DEFAULT",
        region=mc.AWS_REGION, max_wait_seconds=TRACE_WAIT_S, poll_interval_seconds=TRACE_POLL_S)
    start = datetime.fromisoformat(conversation["started"]) - timedelta(minutes=1)
    end = datetime.fromisoformat(conversation["ended"]) + timedelta(minutes=1)
    deadline = time.monotonic() + TRACE_WAIT_S
    previous = -1
    # The Runtime reports every tool call it made, so we know how many tool spans to expect.
    expected_tools = sum(len(t.get("tool_calls") or []) for t in conversation["turns"])
    while True:
        with TRACE_QUERY_SLOTS:    # each collect runs two Logs Insights queries
            spans = collector.collect(session_id=conversation["session_id"], start_time=start, end_time=end)
        # Complete = every turn's agent span and every tool span the Runtime reported are in, AND
        # the count stopped growing since the last check. (A throttled CloudWatch query returns
        # nothing, so a stable count alone can be a partial trace.)
        complete = (_agent_turns(spans) >= len(conversation["turns"]) and _tool_spans(spans) >= expected_tools
                    and len(spans) == previous)
        if complete or time.monotonic() > deadline:
            return spans
        previous = len(spans)
        time.sleep(TRACE_POLL_S)


def _evaluate(client, check: str, evaluator_id: str, spans: list[dict], session_id: str,
              rule: str) -> tuple[bool | None, str]:
    """(passed, reason). passed is None when the JUDGE failed (error or no label after
    EVAL_ATTEMPTS tries): an evaluator problem is not counted against the agent."""
    request = {"evaluatorId": evaluator_id, "evaluationInput": {"sessionSpans": spans}}
    if check == "goal_success":   # the scenario's pass rule, sent as AgentCore ground truth
        request["evaluationReferenceInputs"] = [{"context": {"spanContext": {"sessionId": session_id}},
                                                 "assertions": [{"text": rule}]}]
    problem = "no result"
    for attempt in range(EVAL_ATTEMPTS):
        try:
            result = (client.evaluate(**request).get("evaluationResults") or [{}])[0]
            if result.get("label") and not result.get("errorMessage"):
                return result["label"].upper() == "PASS", str(result.get("explanation", "")).strip()
            problem = result.get("errorMessage") or "no result"
        except Exception as e:  # noqa: BLE001 - any judge-side failure is retried, then reported
            problem = f"{type(e).__name__}: {e}"
        time.sleep(5 * (attempt + 1))
    return None, f"evaluator error after {EVAL_ATTEMPTS} tries: {problem}"


def score_conversation(scenario: dict, conversation: dict, info: dict) -> dict:
    """{"goal_success": (passed, reason), "F1_...": ..., ...} for one conversation.
    passed is None (unscored) when the traces or the judge, not the agent, failed."""
    checks = list(EVALUATOR_INSTRUCTIONS)
    if conversation["error"] or not conversation["turns"]:
        reason = f"conversation failed: {conversation['error'] or 'no turns'}"
        return {name: (False, reason) for name in checks}
    spans = session_traces(conversation, info)
    if not spans:
        return {name: (None, f"no traces in CloudWatch after {TRACE_WAIT_S} s") for name in checks}
    client, ids = _evaluation_client(), evaluator_ids()
    with ThreadPoolExecutor(max_workers=len(checks)) as pool:   # the four checks at once
        futures = {name: pool.submit(_evaluate, client, name, ids[name], spans, conversation["session_id"],
                                     scenario["expected_assertion"]) for name in checks}
        return {name: f.result() for name, f in futures.items()}


# --- scoring a prompt on a set ----------------------------------------------------

def _scenarios(split: str, run_config) -> list[dict]:
    rows = load_gold(split)
    return [rows[i] for i in run_config.scenario_subset] if run_config.scenario_subset else rows


def _converse(args) -> tuple:
    scenario, prompt, model_spec, split, run_config, info, _label = args
    key = (prompt, model_spec.gateway_model, split, scenario["name"])
    with _lock:
        if key in _cache:
            return key, None
    with _talk_semaphore(run_config):
        return key, run_conversation(scenario, prompt, model_spec, run_config, info)


def _score(item) -> dict:
    (key, conversation), (scenario, prompt, model_spec, split, run_config, info, label) = item
    if conversation is None:
        with _lock:
            return _cache[key]
    scores = score_conversation(scenario, conversation, info)
    record = {"split": split, "model": model_spec.gateway_model, "prompt": prompt, **conversation,
              "scores": {k: {"passed": p, "reasoning": r} for k, (p, r) in scores.items()}}
    with _lock:
        _cache[key] = record
    passed = scores["goal_success"][0]
    status = "UNSCORED" if passed is None else ("PASS" if passed else "fail")
    print(f"    [{split[:3]}] {(label or model_spec.label).split(':')[0].split(' (')[0][:14]:14} "
          f"{scenario['name'][:38]:38} {status}  {len(conversation['turns'])} turns  "
          f"${conversation['cost_usd']:.4f}", flush=True)
    return record


def score_prompt(prompt: str, model_spec, split: str, run_config, label: str = "") -> CandidateScore:
    """Run and score one prompt on one set. Each conversation is scored as soon as it ends
    (its trace wait overlaps the other conversations); records stay in scenario order, so
    the feedback order the optimizer sees is unchanged."""
    info = runtime_info()
    work = [(s, prompt, model_spec, split, run_config, info, label) for s in _scenarios(split, run_config)]
    with ThreadPoolExecutor(max_workers=len(work)) as talk, \
            ThreadPoolExecutor(max_workers=min(SCORE_WORKERS, len(work))) as score:
        talking = {talk.submit(_converse, w): i for i, w in enumerate(work)}
        scoring: list = [None] * len(work)
        for done in as_completed(talking):
            i = talking[done]
            scoring[i] = score.submit(_score, (done.result(), work[i]))
        records = [f.result() for f in scoring]
    n = len(records)
    scored = {name: [r for r in records if r["scores"][name]["passed"] is not None] for name in records[0]["scores"]}
    unscored = n - len(scored["goal_success"])
    if unscored:
        print(f"    WARNING: {unscored}/{n} {split} conversations for {label or model_spec.label} could not be "
              "scored (traces or judge failed); accuracy uses the scored ones only.", flush=True)
    rates = {name: (sum(r["scores"][name]["passed"] for r in rs) / len(rs) if rs else 0.0)
             for name, rs in scored.items()}
    reasons = [f"goal_success: passed {sum(r['scores']['goal_success']['passed'] for r in scored['goal_success'])}"
               f"/{len(scored['goal_success'])}."]
    for r in records:
        for name, s in r["scores"].items():
            if s["passed"] is False:
                reasons.append(f"{name}: failed {r['scenario']}: {s['reasoning']}")
    latencies = sorted(r["latency_s"] for r in records)
    return CandidateScore(
        prompt=prompt, accuracy=round(rates["goal_success"], 3), criterion_pass_rates=rates,
        judge_reasoning=reasons, latency_p50_s=round(statistics.median(latencies), 2),
        latency_p95_s=round(latencies[min(n - 1, int(0.95 * n))], 2),
        cost_usd_per_session=round(statistics.mean(r["cost_usd"] for r in records), 6), n_sessions=n, label=label)


def _parallel(jobs: dict) -> dict:
    """Run {name: zero-arg callable} at the same time; return {name: result}."""
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futures = {k: pool.submit(fn) for k, fn in jobs.items()}
        return {k: f.result() for k, f in futures.items()}


# --- the five steps -----------------------------------------------------------------

def run_baseline(run_config) -> dict:
    from agent.travel_agent import SEED_PROMPT
    sides = (("source", mc.SOURCE_MODEL), ("target_unoptimized", mc.TARGET_MODEL))
    sets = ("development", "validation")
    print("Baseline: current prompt on", " and ".join(spec.label for _, spec in sides), "(all four sets at once)")
    scores = _parallel({(side, s): (lambda spec=spec, s=s: score_prompt(SEED_PROMPT, spec, s, run_config, spec.label))
                        for side, spec in sides for s in sets})
    return {side: {s: scores[(side, s)] for s in sets} for side, _ in sides}


def _optimizer_complete(meta_prompt: str) -> str:
    from agent.gateway_client import sync_client
    r = sync_client(mc.AWS_REGION).chat.completions.create(
        model=mc.OPTIMIZER_MODEL.gateway_model, messages=[{"role": "user", "content": meta_prompt}],
        max_completion_tokens=6000)
    return r.choices[0].message.content or ""


def run_climb(run_config, seed_prompt: str) -> HillClimbResult:
    """Hill climb on the TARGET model.

    Every prompt is scored on DEVELOPMENT (its failures are the optimizer's only feedback)
    and on VALIDATION (its headline scores, used to pick each round's best).
    """
    import dataclasses
    from agent.travel_agent import POLICY_RULES
    from optimizer import CHANGES, make_mutate_fn
    labels = {seed_prompt: "seed: current production prompt"}
    rounds = {"n": 0}
    base_mutate = make_mutate_fn(_optimizer_complete, POLICY_RULES)

    def mutate(incumbent: str, judge_reasoning: list[str], k: int) -> list[str]:
        # Label candidates when they are proposed, so labels don't depend on scoring order
        # (a round's candidates are scored at the same time).
        proposals = base_mutate(incumbent, judge_reasoning, k)
        rounds["n"] += 1
        for j, p in enumerate(proposals, 1):
            labels.setdefault(p, f"g{rounds['n']}-c{j}" + (f": {CHANGES[p]}" if CHANGES.get(p) else ""))
        return proposals

    def fanout(prompt: str) -> CandidateScore:
        label = labels[prompt]
        print(f"Climb: scoring {label} on development and validation")
        both = _parallel({s: (lambda s=s: score_prompt(prompt, mc.TARGET_MODEL, s, run_config, label))
                          for s in ("development", "validation")})
        return dataclasses.replace(both["validation"], judge_reasoning=[], development=both["development"])

    return run_hill_climb(
        seed_prompt=seed_prompt, mutate_fn=mutate,
        fanout_score_fn=fanout, candidates_per_generation=run_config.candidates_per_generation,
        max_generations=run_config.max_generations,
        min_accuracy_gain_to_continue=run_config.min_accuracy_gain_to_continue, patience=run_config.patience,
        max_feedback_reasons=run_config.max_feedback_reasons, parallel_candidates=True)


def run_validation(run_config, climb_result: HillClimbResult) -> dict[str, CandidateScore]:
    """Every candidate's (and the seed's) VALIDATION score, keyed by label.

    The climb already scored each prompt on validation, so nothing runs here.
    """
    return {c.label: c for c in climb_result.all_candidates}


def run_holdout(run_config, prompt: str, label: str = "final prompt") -> dict:
    """The locked winner and both current setups on the HOLDOUT set, once."""
    from agent.travel_agent import SEED_PROMPT
    print("Holdout: final prompt", label)
    scores = _parallel({
        "source_current": lambda: score_prompt(SEED_PROMPT, mc.SOURCE_MODEL, "holdout", run_config, mc.SOURCE_MODEL.label),
        "target_current": lambda: score_prompt(SEED_PROMPT, mc.TARGET_MODEL, "holdout", run_config, mc.TARGET_MODEL.label),
        "target_locked": lambda: score_prompt(prompt, mc.TARGET_MODEL, "holdout", run_config, label),
    })
    return {"prompt": prompt, "label": label, **scores}


# --- writing results --------------------------------------------------------------

def _score_dict(c: CandidateScore) -> dict:
    d = asdict(c)
    for k in ("prompt", "label", "development"):
        d.pop(k, None)
    return d


def save_run(run_config, baseline, climb, validation, holdout, choice) -> Path:
    """Write the run in the same format as data/committed_run/."""
    from agent.travel_agent import SEED_PROMPT
    out = MODULE_ROOT / run_config.results_dir
    out.mkdir(parents=True, exist_ok=True)
    note = (f"LIVE run on {date.today().isoformat()}. Scenarios per set: {baseline['source']['development'].n_sessions}. "
            "Prices from model_config.py; cost covers the agent's tokens only, not the judge, simulated user or optimizer.")
    sizes = {s: len(_scenarios(s, run_config)) for s in ("development", "validation", "holdout")}
    (out / "baseline.json").write_text(json.dumps({
        "_comment": note, "sample_results": False, "judge_model": mc.JUDGE_MODEL.model_id,
        "seed_prompt": SEED_PROMPT, "set_sizes": sizes,
        "results": {side: {"model_label": spec.label, "gateway_model": spec.gateway_model,
                           **{s: _score_dict(baseline[side][s]) for s in ("development", "validation")}}
                    for side, spec in (("source", mc.SOURCE_MODEL), ("target_unoptimized", mc.TARGET_MODEL))},
    }, indent=2) + "\n")

    def entry(c):
        return {"prompt_label": c.label, "prompt": c.prompt, "development": _score_dict(c.development),
                "validation": _score_dict(c)}
    (out / "generations.json").write_text(json.dumps({
        "_comment": note, "sample_results": False, "target_model_label": mc.TARGET_MODEL.label,
        "gateway_model": mc.TARGET_MODEL.gateway_model, "judge_model": mc.JUDGE_MODEL.model_id,
        "min_accuracy_gain_to_continue": run_config.min_accuracy_gain_to_continue, "patience": run_config.patience,
        "seed": entry(climb.baseline),
        "generations": [{"index": g.index, "candidates": [entry(c) for c in g.candidates]} for g in climb.generations],
        "stopped_reason": climb.stopped_reason,
        "selection": "each round's best = highest validation accuracy, then lowest cost",
        "selected": climb.best.label,
        "choice": {"summary": choice.summary, "verdicts": [asdict(v) for v in choice.verdicts]},
    }, indent=2) + "\n")
    if holdout is not None:
        (out / "holdout.json").write_text(json.dumps({
            "_comment": note, "sample_results": False, "locked_prompt_label": holdout["label"],
            "locked_prompt": holdout["prompt"],
            "results": {k: {"model_label": v.label, **_score_dict(v)} for k, v in holdout.items()
                    if k not in ("prompt", "label")},
        }, indent=2) + "\n")
    print("Results written to", out)
    return out
