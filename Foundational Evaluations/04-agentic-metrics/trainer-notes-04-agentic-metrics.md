# Agents Evaluation Framework - Trainer's Guide: From Single-Agent Baselines to Meta-Evaluation Orchestration

> **Audience:** Workshop trainers delivering Module 04 (Agentic Metrics).
> One notebook in this section: `01-Agentic-Metrics.ipynb`.

## At a Glance

| Item | Detail |
|------|--------|
| **Notebooks** | `01-Agentic-Metrics.ipynb` (13 sections, ground truth through advanced metrics) |
| **Prerequisites** | Module 01 (operational metrics), Module 02 (quality metrics, LLM-as-Judge), Module 03 (failure patterns). Bedrock access for Nova Micro, Nova 2 Lite, Nova Pro, Claude Haiku 4.5, Claude Sonnet 5. AgentCore access for Section 11 code interpreter. |
| **Key Takeaway** | Accuracy alone is half the picture. Agentic systems need concurrent measurement of correctness, cost, latency, and tool selection, and the Strands SDK gives you all four out of the box. |

---

## The Real-World Hook: The Restaurant Health Inspector

Before opening notebooks, tell this story:

> "Think about a restaurant health inspector. They don't just taste the food. They check the kitchen temperature logs, watch how staff handle raw ingredients, time how long food sits under the heat lamp, and verify that the cleaning checklist is actually followed. A restaurant could serve a perfect meal while violating six health codes. Same thing with agents: the answer can be correct while the agent burned 50,000 tokens, made 12 unnecessary web searches, and took 45 seconds to respond. This module teaches you to be the health inspector, not just the food critic."

```mermaid
flowchart LR
    subgraph Critic["Food Critic (Accuracy Only)"]
        direction LR
        A1["Taste the\nfinal answer"] ~~~ A2["Pass/Fail"]
    end

    subgraph Inspector["Health Inspector (Full Evaluation)"]
        direction LR
        B1["Accuracy\nvs ground truth"] ~~~ B2["Token cost\nper query"] ~~~ B3["Latency\nper cycle"] ~~~ B4["Tool selection\ncorrectness"]
    end

    Critic --> |"This module\nadds"| Inspector

    style A1 fill:#6B7B8F,stroke:#556575,color:#fff
    style A2 fill:#6B7B8F,stroke:#556575,color:#fff
    style B1 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style B2 fill:#C17C4E,stroke:#A0663D,color:#fff
    style B3 fill:#7B6B8D,stroke:#5F5570,color:#fff
    style B4 fill:#5B9279,stroke:#4A7A64,color:#fff

    linkStyle default stroke:#4A5568,stroke-width:2px
```

---

## Module Progression

```mermaid
flowchart LR
    subgraph Phase1["Ground Truth + Core Eval"]
        direction LR
        S1["Load city_pop.csv\n(346 cities)"] --> S2["evaluate_city_guess\n(XML parse + % error)"]
    end

    subgraph Phase2["Agent Building"]
        direction LR
        S3["web_search +\nget_page tools"] --> S4["Single agent\nbaseline (Nova Micro)"]
    end

    subgraph Phase3["Scaling Evaluation"]
        direction LR
        S5["eval_model tool\n(meta-agent pattern)"] --> S6["Multi-model +\nmulti-city comparison"]
    end

    subgraph Phase4["Tool + Judge Eval"]
        direction LR
        S7["Tool selection\naccuracy (20 cases)"] --> S8["LLM-as-Judge\n(binary pass/fail)"]
    end

    subgraph Phase5["Observability"]
        direction LR
        S9["metrics.get_summary\n(cycles, tokens, tools)"]
    end

    Phase1 --> |"WHY: Can't evaluate\nwithout a baseline"| Phase2
    Phase2 --> |"WHY: One model isn't\nenough to compare"| Phase3
    Phase3 --> |"WHY: Accuracy alone\nmisses tool correctness"| Phase4
    Phase4 --> |"WHY: Need production-\nready monitoring"| Phase5

    style S1 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style S2 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style S3 fill:#C17C4E,stroke:#A0663D,color:#fff
    style S4 fill:#C17C4E,stroke:#A0663D,color:#fff
    style S5 fill:#7B6B8D,stroke:#5F5570,color:#fff
    style S6 fill:#7B6B8D,stroke:#5F5570,color:#fff
    style S7 fill:#5B9279,stroke:#4A7A64,color:#fff
    style S8 fill:#5B9279,stroke:#4A7A64,color:#fff
    style S9 fill:#B8A44C,stroke:#9A8A3D,color:#fff

    linkStyle default stroke:#4A5568,stroke-width:2px
```

---

## Notebook 1: 01-Agentic-Metrics.ipynb

### Real-World Hook

> "In Module 01 you measured latency and tokens. In Module 02 you judged response quality. In Module 03 you found the failure patterns hiding in traces. Now you combine all three lenses and add something new: tool selection accuracy. This is the closest the workshop gets to a production evaluation pipeline."

### Architecture Visual

```mermaid
flowchart LR
    subgraph DataLayer["Data Layer"]
        direction LR
        CSV["city_pop.csv\n346 cities"] ~~~ DS["dataset.json\n20 tool test cases"]
    end

    subgraph AgentLayer["Agent Under Test"]
        direction LR
        WS["web_search\n(DuckDuckGo)"] ~~~ GP["get_page\n(BeautifulSoup)"] ~~~ CALC["calculate\n(safe eval)"]
    end

    subgraph EvalLayer["Evaluation Layer"]
        direction LR
        ECG["evaluate_city_guess\n(% error + metrics)"] ~~~ TSA["Tool selection\naccuracy checker"] ~~~ JUDGE["LLM-as-Judge\n(JUDGE_MODEL_ID,\nClaude Haiku 4.5)"]
    end

    subgraph MetaLayer["Meta-Agent Orchestration"]
        direction LR
        EM["eval_model tool"] ~~~ EMM["eval_model_multi tool"] ~~~ META["Evaluator agent\n(Nova Micro)"]
    end

    DataLayer --> AgentLayer --> EvalLayer
    EvalLayer --> MetaLayer

    style CSV fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style DS fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style WS fill:#C17C4E,stroke:#A0663D,color:#fff
    style GP fill:#C17C4E,stroke:#A0663D,color:#fff
    style CALC fill:#C17C4E,stroke:#A0663D,color:#fff
    style ECG fill:#5B9279,stroke:#4A7A64,color:#fff
    style TSA fill:#5B9279,stroke:#4A7A64,color:#fff
    style JUDGE fill:#5B9279,stroke:#4A7A64,color:#fff
    style EM fill:#7B6B8D,stroke:#5F5570,color:#fff
    style EMM fill:#7B6B8D,stroke:#5F5570,color:#fff
    style META fill:#7B6B8D,stroke:#5F5570,color:#fff

    linkStyle default stroke:#4A5568,stroke-width:2px
```

### Say Before They Run

> "This notebook is the longest in the workshop and it hits Bedrock hard. Sections 1 through 8 are safe for everyone to run at once. Sections 9 and 10 make many model calls one after another, and with the whole room running them at once that adds up, so we'll stagger those. I'll call out when to pause. One more thing: Section 11 creates actual files on your disk and needs AgentCore access for the code interpreter. If that's not set up, don't worry, we'll demo that section live."

### Section-by-Section Delivery

#### Sections 1-3: Setup and Ground Truth (Cells 0-6)

Run these quickly. The interesting teaching moment is the dataset itself.

> Say: "346 US cities with population and land area. This is our answer key. Every number the agent produces gets compared against this CSV. Notice the data cleaning step: Wikipedia puts commas in numbers and bracket annotations on city names. If you skip the cleaning, your percent-error math breaks silently. This is a real-world pattern: ground truth data always needs scrubbing."

#### Section 4: Core Evaluation Function (Cell 8)

This is the backbone of the entire notebook. Walk through it line by line.

```mermaid
flowchart LR
    A["Agent response\n(raw text)"] --> B["Regex extracts\npop + area\nfrom XML tags"]
    B --> C["Strands metrics\n(tokens, time,\ntool calls)"]
    C --> D["Match city\nin dataset"]
    D --> E["Calculate\npercent error"]

    style A fill:#6B7B8F,stroke:#556575,color:#fff
    style B fill:#C17C4E,stroke:#A0663D,color:#fff
    style C fill:#7B6B8D,stroke:#5F5570,color:#fff
    style D fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style E fill:#5B9279,stroke:#4A7A64,color:#fff

    linkStyle default stroke:#4A5568,stroke-width:2px
```

> Say: "This function does two things at once: it checks accuracy *and* extracts operational metrics. The accuracy check is the regex parsing XML tags from the agent's response. The operational check pulls tokens, time, and tool calls from the Strands metrics object. In production, you'd split these into separate collectors. Here they're combined to keep the notebook compact."

**Point out the fragility:** The regex expects `<pop>` and `<area>` XML tags with pure numbers inside. Smaller models often fail this (in one run, Nova Micro missed the tags on 2 of 3 cities). They'll add commas, write "approximately 8.4 million", or skip the tags entirely. When that happens, the function raises a `ValueError`, and the code that calls it catches the error and counts the case as a failed answer (Section 7 prints `Outcome: failed`, Section 10 counts it under `failed`). The point to make: structured output is a capability you have to evaluate, not assume, so a format failure is recorded as a result, not left to stop the run.

#### Section 5: Agent Tools (Cell 10)

> Say: "Two tools: `web_search` and `get_page`. Notice `web_search` uses subprocess to call DuckDuckGo. Why not call the library directly? Isolation. If DDGS hangs or leaks memory, it dies in the subprocess, not in your agent process. The tradeoff is that error messages from subprocess failures are opaque. If search silently fails, the agent will either hallucinate an answer or admit it can't find data. Both are interesting evaluation outcomes."

#### Section 6: Bedrock Configuration (Cell 12)

Quick pass. The key insight is that timeout tuning is an evaluation design choice, not just an ops concern.

> Say: "The `quick_config` has zero retries and a 20-second read timeout. That's aggressive. In a production system you'd want retries. But for evaluation, you want the opposite: if a model can't respond in 20 seconds, you want that recorded as a failure, not masked by a retry that adds latency. The evaluation framework's config should be stricter than production, not more lenient."

#### Section 7: Single Agent Baseline (Cells 14-17)

This is the first live execution. **Expect failures some of the time.** The notebooks ship without saved outputs, so what participants see depends on the run. A common failure: the web search tool returns an error or no results, Nova Micro answers `<pop>N/A</pop>` or `<area>unknown</area>`, and cell 17 prints `Failed (XML tags not found in reply)` and `Outcome: failed` instead of the error percentages.

> Say (if it failed): "Look at what just happened, and read the trace before you blame the model. If the web search tool returned an error, the tool failed, not Nova Micro. The model then said it couldn't find the data and put N/A in the XML tags, and our evaluation counted the answer as failed because it got N/A instead of a number. Record those as two separate findings: a tool failure, and a format failure that the evaluation caught and scored. One run doesn't tell you how reliable Nova Micro is with web search. You need more runs for that, which is where Section 10 goes."

**Loop limits.** Every agent call has Strands `limits` (set in Section 6: 6 turns and 15,000 tokens for one city question). If an agent reaches a limit, it stops between turns with `stop_reason` `limit_turns` or `limit_total_tokens`, and the notebook prints "Budget exceeded" instead of a score. Point out that this is a third kind of outcome: not a right answer and not a wrong one. Counting it separately keeps cost problems from showing up as accuracy problems.

**The callback handler** (cell 15) is worth a quick explanation. It shows streaming text plus tool calls as they happen. Participants find this useful for understanding what the agent is doing.

#### Section 8: Single Model Eval Tool (Cell 19)

> Say: "We just wrapped the evaluation into a Strands @tool. Why? Because we want an *agent* to call it. Think about that: a tool that evaluates an agent, callable by another agent. This is the setup for the meta-agent pattern coming next."

#### Section 9: Multi-Model Comparison - Meta-Agent Pattern (Cells 21-22)

**This is the conceptual highlight of the module.** Slow down here.

```mermaid
flowchart LR
    subgraph Outer["Evaluator Agent (Nova Micro)"]
        direction LR
        E["Receives model list\n+ instructions"]
    end

    subgraph Tool["eval_model tool"]
        direction LR
        T1["Creates inner agent\nwith target model"] --> T2["Runs city query"] --> T3["Returns metrics string"]
    end

    subgraph Models["Models Under Test"]
        direction LR
        M1["Nova Micro"] ~~~ M2["Nova 2 Lite"] ~~~ M3["Nova Pro"] ~~~ M4["Haiku 4.5"] ~~~ M5["Sonnet 5"]
    end

    Outer --> |"Calls for\neach model"| Tool
    Tool --> |"Tests"| Models

    style E fill:#7B6B8D,stroke:#5F5570,color:#fff
    style T1 fill:#C17C4E,stroke:#A0663D,color:#fff
    style T2 fill:#C17C4E,stroke:#A0663D,color:#fff
    style T3 fill:#C17C4E,stroke:#A0663D,color:#fff
    style M1 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style M2 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style M3 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style M4 fill:#4A6FA5,stroke:#3A5A8A,color:#fff
    style M5 fill:#4A6FA5,stroke:#3A5A8A,color:#fff

    linkStyle default stroke:#4A5568,stroke-width:2px
```

> Say: "This is an agent whose only job is to evaluate other agents. It receives a list of model names, calls the eval_model tool for each one, handles failures with retries, and compiles a comparison table. The evaluator itself runs on Nova Micro, which is the cheapest option. You don't need a strong model to orchestrate tool calls in sequence. You need a strong model to *answer hard questions*. These are different jobs."

**Gotcha for the classroom:** This section fires 5+ Bedrock API calls in sequence. With 20 participants running simultaneously, that's 100+ concurrent calls. **Stagger execution.** Have half the room run while the other half watches, then swap. Or pre-run and show the output.

> Say: "Notice the evaluator prompt asks for retry logic: 'If a model fails to evaluate, retry up to 3 times.' The agent is implementing its own retry strategy, and the prompt tells it not to retry a run that came back as budget exceeded. That is convenient for a demo, but be careful with it in a real comparison: an LLM orchestrator decides when to retry and writes the comparison table itself. If you want numbers you can compare across runs, keep the test inputs fixed and compute the table in code. The orchestrator is a good way to show the pattern, not a replacement for a fixed eval set."

**Orchestrator limits.** The orchestrator has its own limits (25 turns, 100,000 tokens). Those count only the orchestrator's own model calls: each `eval_model` call runs a separate inner agent under its own limits, so the outer number is not a cap on the total cost of the section.

#### Section 10: Multi-City Evaluation (Cells 23-31)

Two new pieces: the `calculate` tool and multi-city random sampling.

> Say: "We've been testing one city per model. That's a sample size of one. You wouldn't ship a model comparison based on a single test case. This section samples 3 cities randomly per model and averages the errors. It also adds a calculator tool so the agent can do arithmetic without hallucinating math."

**Point out the `eval()` concern:** The calculator tool uses Python's `eval()` with a character allowlist. This is a teaching moment.

> Say: "Yes, this uses eval(). In production, never do this. The character allowlist mitigates injection but doesn't eliminate it. For a workshop notebook it's fine. In production, use a proper expression parser or a sandboxed code interpreter. Section 11 shows both."

**Random sampling without a seed:** Results will differ between participants. Frame this as a feature, not a bug.

> Say: "Everyone's going to get different cities. That's intentional. Compare your results with your neighbor. If Nova Micro gets 2% error for New York but 40% for Philadelphia, that tells you something about the model's training data coverage. Inconsistency across cities is itself a metric worth tracking."

#### Section 11: Tool Call Evaluation (Cells 32-34)

**Completely different evaluation approach.** Make sure participants feel the shift.

> Say: "Everything up to now measured *answer accuracy*: was the population number close enough? Now we're measuring something different: *did the agent pick the right tool?* This is like testing whether a mechanic reaches for the right wrench, regardless of whether the bolt gets tightened correctly. Tool selection is a separate capability from answer quality, and you need to evaluate both."

The 20-case dataset spans 5 categories:

| Category | Count | Expected Tool |
|----------|-------|---------------|
| Math problems | 6 | calculator |
| File reading | 4 | file_read |
| File writing | 4 | file_write |
| Code execution | 4 | code_interpreter |
| General knowledge | 2 | none |

**The tools in cell 34:**

| Tool | Where it comes from | What to point out |
|------|---------------------|-------------------|
| `calculator` | A local `@tool` in the cell | It parses the expression with Python's `ast` module and allows only numbers, arithmetic operators and `sqrt()`. Compare it with the `eval()` calculator in Section 10. |
| `file_read`, `file_write` | `make_read(name="file_read")` and `make_write(name="file_write")` from `strands.vended_tools` | The Strands SDK ships these tools (strands-agents 1.63.0 or later). The `name=` argument keeps the names the dataset expects. They take absolute paths only, so the agent is told the notebook's folder. |
| `code_interpreter` | A local `@tool` over `code_session` from `bedrock-agentcore` | The code runs in an Amazon Bedrock AgentCore Code Interpreter sandbox, not on the participant's laptop. Each call starts a session and stops it before returning. |
| Current date and folder | The `ContextInjector` plugin from `strands.vended_plugins` | It adds the date and the folder to each prompt, so the agent needs no tool call for them. |

> Say: "Notice that the file tools and the date come from the SDK itself. The code interpreter is a ten-line tool we wrote, because we want the code to run in an isolated AgentCore sandbox, not on your laptop. When you evaluate your own agent, the tool names the agent sees are part of what you test: the dataset labels say `file_read`, so we name the tool `file_read`."

**Each case runs on a fresh agent** (`make_tool_agent()`). An agent's `tool_metrics` add up across every call made to it, so a reused agent would report every tool from earlier cases as used again, and later cases would pass by accident. A "none" case passes only when the agent used no tool at all. Sections 12 and 13 use fresh agents for the same reason, and Section 12 also makes a new judge per case so one verdict cannot sway the next.

The cell also passes `record_direct_tool_call=True`. That is the Strands default, and it only controls whether direct `agent.tool.X()` calls are written to the message history. It does not affect `tool_metrics`, and this section never calls a tool directly. If a participant asks, it is safe to leave out.

**Old installs:** cell 34 needs strands-agents 1.63.0 or later. If someone sees `ImportError: cannot import name 'make_read' from 'strands.vended_tools'`, their kernel has an older SDK: rerun `%pip install -r ../requirements.txt` and restart the kernel.

**Section 11 writes real files.** The `file_write` cases write `hello.txt`, `core.txt`, `log.txt` and `status.txt` in the notebook's folder. The repository already has copies with the same text, so participants may see them change in `git status` if the agent writes slightly different text (for example, without a final newline).

**AgentCore dependency:** The `code_interpreter` tool requires Amazon Bedrock AgentCore access in the same Region as the Bedrock models. If participants don't have it, the tool returns an access error, and the 4 code_interpreter cases may still count as correct tool selection (the agent called the right tool), but the answers will be wrong. The rest of the evaluation still runs. No cleanup step is needed: each call stops its own session, even when the code fails.

#### Section 12: LLM-as-Judge (Cell 36)

> Say: "We've come full circle. Module 02 taught you how to build an LLM-as-Judge. Module 03 taught you to write binary questions instead of rating scales. Now we're deploying that pattern here with four binary checks: Accuracy, Relevance, Completeness, Tool Usage. The judge model is `JUDGE_MODEL_ID` from `model_config.py` (Claude Haiku 4.5 by default), grading the answers of the agent from Section 11, which runs on `DEFAULT_MODEL_ID` (Claude Sonnet 5). The overall verdict passes only if all four checks pass. This is deliberately strict."

Be clear about what this judge is not: it has not been validated against human labels. Module 02 notebook 03 shows how to do that, and until you have, its verdicts are another model's opinion. A bigger judge model is not automatically a better one; agreement with human labels is what tells you whether to trust it.

Connect back to Module 02 notebook 03:

> Say: "Remember the reasoning from Module 02 about why binary verdicts beat rating scales? This is that principle in action. A 1-5 scale on 'Tool Usage' means nothing actionable. 'PASS: correct tool selected and used appropriately' or 'FAIL: used calculator when file_read was needed' is something you can act on immediately."

**This section is slow.** It runs 20 agent calls plus 20 judge calls. That's 40 Bedrock invocations per participant. Consider demoing this live rather than having everyone run it.

#### Section 13: Advanced Metrics Analysis (Cell 38)

> Say: "Everything we've been extracting manually from response.metrics, this function pulls out in one call. `get_summary()` gives you cycles, duration, per-tool stats with success rates, token breakdown, and latency. In production, you'd pipe this into CloudWatch or your observability stack. The Strands SDK exposes this natively; you don't have to build the instrumentation yourself."

Walk through the output fields:

| Metric | What It Tells You | Production Use |
|--------|-------------------|----------------|
| `total_cycles` | How many think-act loops the agent ran | Detect infinite loops, compare efficiency |
| `cycle_durations` | Time per loop iteration | Find slow tool calls dragging down the agent |
| `tool_metrics` (count, success rate, avg time) | Per-tool reliability | Identify flaky tools, optimize slow ones |
| `accumulated_usage` (input/output/total tokens) | Cost driver | Budget alerting, model cost comparison |
| `latencyMs` | End-to-end response time | SLA monitoring |

### Key Concepts to Explain

| Concept | Explanation |
|---------|-------------|
| **Ground truth validation** | You need a known-correct dataset to compute error. Without it, you're judging vibes. The city CSV is simple by design: population and area are verifiable numbers, not subjective quality. Pick ground truth data types where "correct" has exactly one answer. |
| **Structured output via XML tags** | Asking the agent to wrap answers in `<pop>` and `<area>` tags lets you extract numbers programmatically. This is a capability test in itself: smaller models are more likely to break the format. When structured output fails, your evaluation pipeline fails, and that failure is data. |
| **Percent error** | `abs(actual - guessed) / actual * 100`. Normalizes across different magnitudes. A 50,000-person error on NYC (pop 8.4M) is 0.6%. The same absolute error on Boise (pop 235K) is 21%. Percent error makes cross-city comparison fair. |
| **Meta-agent pattern** | An agent that orchestrates other agents via tool calls. The evaluator agent doesn't know anything about cities; its only tool is `eval_model`. This separation of concerns means you can swap evaluation targets without touching the orchestrator. |
| **Tool selection accuracy** | Measures whether the agent chose the right tool, independent of answer quality. An agent can pick the right tool and still get a wrong answer (bad parameters), or pick the wrong tool and stumble into a correct answer (general knowledge). Both dimensions matter. |
| **Strands SDK observability** | `response.metrics` gives you `accumulated_usage`, `cycle_durations`, `tool_metrics`, and `get_summary()` out of the box. No custom instrumentation needed. This is the difference between Strands and rolling your own agent loop: the eval surface area comes for free. |
| **Binary LLM-as-Judge** | Four independent pass/fail checks (Accuracy, Relevance, Completeness, Tool Usage) instead of a single 1-5 score. Granular enough to diagnose *what* failed. Overall verdict is AND logic: one failure means overall fail. One judge prompt that checks four criteria at once is a shortcut: Module 03 recommends one binary question per failure mode, because a multi-criteria judge is more likely to give inconsistent verdicts. Validate it before you rely on it. |
| **Botocore config as eval design** | Strict timeouts and zero retries during evaluation are deliberate. You want to observe the real failure mode, not mask it behind retry logic. Production config should be more lenient; evaluation config should be more honest. |

### Gotchas to Pre-empt

- **DuckDuckGo rate limiting (Sections 7-10):** With 20 participants all running `web_search` concurrently, DDGS will throttle or block requests. Some agents will get "Search error" or "No search results found" and fall back to training data or admit failure. This is actually useful for showing how tool failures cascade, but warn participants so they don't think their setup is broken.
- **XML tag parsing failures (Sections 7-10):** Nova Micro frequently fails to produce clean XML tags. It adds commas, writes words instead of numbers, or skips tags entirely. The notebook counts these as failed answers (Section 7 prints `Outcome: failed`, and Section 10 counts them under `failed`) and keeps running. Tell participants this is a normal result and that XML compliance is itself an evaluation signal.
- **Section 9 Bedrock API load:** Five model evaluations per participant, sequential. With a full room, stagger execution or demo this section live. Consider having participants run only 2-3 models instead of all 5 if capacity is tight.
- **Section 10 random city selection:** No seed means different results per participant. Some will see great accuracy (they got easy cities), others will see terrible accuracy (they got cities with Wikipedia annotation quirks). Use the variance as a teaching moment about sample size.
- **Section 11 file writes:** The `file_write` test cases write real files (`hello.txt`, `core.txt`, `log.txt`, `status.txt`) in the notebook's folder. Not harmful, but participants may notice them change.
- **Section 12 output:** Section 12 saves its verdicts to `outputs/evaluation_results.json`, which git ignores. The `evaluation_results.json` in the module folder is an example from an earlier run, so participants can compare their verdicts with it.
- **Budget exceeded (Sections 7-10):** A run that reaches its loop limit prints "Budget exceeded" with `limit_turns` or `limit_total_tokens`. This is expected now and then, more often for models that read many pages. It is not an error in the participant's setup. If it happens on every run, check that `strands-agents` is 1.42.0 or later and that the limits in Section 6 were not lowered.
- **Old Strands install:** `limits` needs strands-agents 1.42.0 or later. Older versions accept the argument with only a deprecation warning and apply no cap, so a reused kernel with an old install can still hang. `requirements.txt` asks for 1.42.0 or later; restart the kernel after installing.
- **AgentCore access:** Section 11's code interpreter tests require AgentCore. If participants don't have access, those 4 test cases fail. The rest of the notebook still works. Mention this upfront so people don't spend time debugging access issues.
- **Section 12 is expensive:** 20 agent calls + 20 judge calls = 40 Bedrock invocations per participant. The agent calls run on Claude Sonnet 5, so token costs add up. Consider demoing this section live or having participants run a subset (first 5 cases).

---

## Delivery Strategy Summary

| Section | Delivery Mode |
|---------|---------------|
| Sections 1-4 (Setup, Ground Truth, Core Eval) | **Instructor-led walkthrough.** Run cells on the projector. Pause at `evaluate_city_guess` and trace the logic line by line. Participants follow along but don't need to run anything yet. |
| Section 5-6 (Tools, Bedrock Config) | **Quick run-through.** Have participants run these cells to set up their environment. Flag the subprocess pattern and timeout configs but don't dwell. |
| Section 7 (Single Baseline) | **Everyone runs together.** First live agent execution. Expect failures. Use failures as teaching moments about structured output and tool reliability. |
| Section 8 (Eval Tool) | **Conceptual bridge.** Explain the pattern: wrapping evaluation in a @tool so an agent can call it. Run the cell, but spend the time explaining *why*, not watching it execute. |
| Section 9 (Multi-Model Comparison) | **Staggered or demo.** Heavy API load. Split the room in half, or run it live on the projector while participants read the code. Discuss the meta-agent pattern during execution. |
| Section 10 (Multi-City) | **Staggered or demo.** Same API load concern. Have participants compare their random city selections with neighbors. Use variance to motivate larger sample sizes. |
| Section 11 (Tool Selection) | **Run together, with setup check.** Verify everyone has strands-agents 1.63.0 or later and AgentCore access before running. Demo the AgentCore code interpreter if some participants lack access. |
| Section 12 (LLM-as-Judge) | **Demo only.** Too expensive for 20 simultaneous runs. Run on projector, discuss the binary verdict design, connect back to Module 02. |
| Section 13 (Advanced Metrics) | **Everyone runs.** Quick, single Bedrock call. Walk through the output fields and discuss production observability. |

---

## Quick Module Check - Audience Q&A

| # | Ask the Room | Expected Answer |
|---|-------------|-----------------|
| 1 | "Why do we use percent error instead of absolute error for city population?" | Absolute error doesn't normalize for city size. A 50K error on NYC is trivial (0.6%), but the same error on a city of 200K is catastrophic (25%). Percent error makes cross-city comparison meaningful. |
| 2 | "The evaluator agent in Section 9 runs on Nova Micro, the cheapest model. Why not use Sonnet 5 for the orchestrator?" | The orchestrator's job is to call a tool repeatedly and compile results. It doesn't need reasoning power; it needs to follow instructions. Using the cheapest model for orchestration and reserving expensive models for the actual evaluation is a cost optimization pattern. |
| 3 | "What happens to your evaluation pipeline when a model doesn't produce valid XML tags?" | `evaluate_city_guess` raises a `ValueError`, and the notebook catches it and records the case as a failed answer. That failure is data: it tells you the model did not follow the structured output instructions. Record it as a format compliance failure rather than skipping the test case, as the notebook does. |
| 4 | "Section 11 measures tool selection accuracy separately from answer accuracy. When would those diverge?" | A model can pick the right tool but pass wrong parameters (correct tool, wrong answer). Or it can skip the tool entirely and answer from training data (wrong tool, possibly correct answer). Measuring both dimensions independently reveals failure modes that a single accuracy metric hides. |
| 5 | "Why binary pass/fail in the judge instead of a 1-5 quality score?" | Binary verdicts are reproducible: two runs of the same judge on the same response usually agree. Rating scales drift between runs, invite middle-value hedging (everything gets a 3), and are harder to act on. "Failed the Accuracy check" is a clear signal. "Got a 3 out of 5 on Accuracy" is not. |

---

## Cheat Sheet: Common Participant Questions

| Question | Answer |
|----------|--------|
| "Why does web_search use subprocess instead of importing DDGS directly?" | Isolation. If the DuckDuckGo library hangs, crashes, or leaks memory, the subprocess dies without taking down the agent process. The tradeoff is opaque error messages. In production you'd use a proper sandboxed tool runtime (like AgentCore Gateway), but subprocess is a lightweight version of the same principle. |
| "My baseline run failed. Is the notebook broken?" | Probably not. Nova Micro is the deliberately weak model in this module, and web search can fail on its own (rate limits, timeouts). Look at the trace to see which one it was. The failure demonstrates why you need evaluation in the first place: you can't know how reliable a model is until you test it systematically, over more than one run. |
| "Can I use a different ground truth dataset?" | Yes, and you should for your own use cases. The pattern is what matters: a CSV with known-correct values, a prompt that demands structured output, and an evaluation function that computes error against the ground truth. Swap city populations for product prices, API response times, or any domain where you have a verifiable answer. |
| "What's the cost of running this entire notebook?" | The heaviest sections are 9, 10, and 12. Section 9 runs 5 model evaluations (each with web search tool calls). Section 10 runs 2 models x 3 cities. Section 12 runs 40 Bedrock calls (20 agent + 20 judge). For a single participant, expect a few dollars in Bedrock charges total. With 20 participants running everything, that scales linearly. |
| "Why not just use accuracy and skip all the operational metrics?" | Because in production, a model that's 98% accurate but costs 10x more tokens and takes 3x longer than a 95% accurate alternative is the wrong choice. Operational metrics (tokens, latency, tool calls) drive cost and user experience. Accuracy is necessary but not sufficient. |
| "The calculator tool uses eval(). Isn't that dangerous?" | Yes. The character allowlist mitigates the worst injection vectors, but eval() is fundamentally unsafe. This is a workshop shortcut. In production, use a sandboxed expression evaluator or the AgentCore code interpreter shown in Section 11. The notebook actually demonstrates both approaches so you can see the difference. |
| "What does record_direct_tool_call=True do?" | It controls whether direct tool calls you make from code (`agent.tool.calculator(...)`) are written to the agent's message history. It is `True` by default. It does not change `tool_metrics`, so the tool selection accuracy in Section 11 does not depend on it. |
| "What does 'Budget exceeded' mean?" | The agent reached one of its Strands `limits` (turns or total tokens) and stopped between turns before giving a final answer. The notebook counts these runs separately from wrong answers, so a run that ran out of budget is not scored as a model mistake. |
| "How do I adapt the meta-agent pattern for my own evaluation?" | Replace `eval_model` with a tool that tests your specific agent on your specific task. The pattern stays the same: an outer agent receives a list of configurations to test, calls the evaluation tool for each one, handles failures, and compiles a comparison. The outer agent handles orchestration; the tool handles evaluation logic. |
| "Section 11 creates files on disk. Is there a cleanup step?" | No. The notebook writes `hello.txt`, `core.txt`, `log.txt` and `status.txt` in its folder and leaves them there. The repository already has copies with the same text, so restore them with `git checkout -- hello.txt core.txt log.txt status.txt` in the module folder if they changed. In a production evaluation harness, you'd use a temp directory or container sandbox. |
