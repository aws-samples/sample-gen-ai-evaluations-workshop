# Alternative agent harness (optional)

The module's travel agent runs on Strands by default, and nothing here changes for you unless you ask for it.
This folder is a second way to run the *same* agent under test: a different agent harness on its own AgentCore
Runtime, behind the same Gateway, scored by the same four evaluators. You might choose it when the agent you
plan to ship runs on a harness other than Strands and you want the model comparison to exercise that harness's
way of calling models and tools.

## What changes, and what stays the same

One run setting selects it:

```python
import dataclasses, model_config as mc
run = dataclasses.replace(mc.RUN, harness="codex")      # the default is "strands"
live_run.setup(run)
```

or `python scripts/run_optimization.py all --harness codex`. With the alternative harness:

| Changes | Why |
|---|---|
| One extra Runtime (`TravelAgentAlt`), its IAM role and an S3 bucket for its code package | The harness runs as a program next to the app, so it ships as its own code package. The default Runtime is still deployed. |
| A signing relay inside the Runtime (`signing_relay.py`) | The harness can call an OpenAI-style URL but cannot sign AWS requests. The relay listens on loopback only, requires a per-session random bearer token, checks each request, signs it with the Runtime role's credentials (the same SigV4 hook as `agent/gateway_client.py`) and forwards it to the Gateway. |
| The tools are served over MCP (`travel_mcp_server.py`) | The harness calls tools through MCP. The six tool functions, their descriptions and the mock data are the ones the default agent uses (`agent/travel_tools.py`). |
| The package is installed at build time | `build_zip.py` downloads the pinned `openai-codex==0.175.0` and the packages it needs as linux/arm64 builds. Nothing it downloads is stored in the repository. |
| Spans are written by the app (`otel_emit.py`) | The default agent's framework exports spans on its own. Here the app writes the same `invoke_agent` and `execute_tool` spans and log records after each turn. |

Stays the same: the Gateway and its models, the simulated user, the scenarios and pass rules, the four AgentCore
evaluators and the span collector (they run unchanged), the request/answer contract of the Runtime
(`action: start|turn`, `reply`, `tool_calls`, `latency_s`, `usage`, `bookings`), the optimizer and the results
format. The system prompt is the same text; the harness delivers it as developer instructions.

## Build and run

```bash
python agent_alt/build_zip.py        # needs pip; writes agent_alt/build/agent_alt.zip (about 150 MiB zipped, 370 MiB unzipped)
python scripts/run_optimization.py baseline --harness codex     # or live_run.setup(...) from the notebook
```

`live_run.setup()` builds the package if it is missing or out of date, uploads it, creates the Runtime and waits
until it is ready (several minutes, in addition to the default deploy). The build stays within the Runtime's
code package limits (250 MB zipped, 750 MB unzipped) and keeps the executable bit on the harness binary and on
`opentelemetry-instrument`; it fails if a limit is exceeded or a bit is lost.

Why does the module not deploy this runtime with the AgentCore CLI like the default one? The CLI's package loses the
executable bit of the harness binary, and the Runtime then fails to start it ("Permission denied"). `deploy.py`
creates the Runtime with direct API calls instead. It records what it creates in `agent_alt/.deployed.json` and
repeating `setup()` updates that Runtime.

## What to expect

- **First turn of each session.** Each Runtime session starts the relay, the harness process and the tool server
  before it answers, so its first turn takes longer than the first turn of the default agent, and the time varies
  more. In our test runs (one account, one Region, models called through the Gateway) the first turn of a
  session took 5 to 10 seconds when sessions started one after another and about 37 seconds for some of the
  sessions started together (setup alone took 33 seconds, the rest of the sessions 2 to 3 seconds), against 4 to
  11 seconds for the default agent. Later turns took under two seconds in the same runs, as for the default agent. Plan
  for a first turn of up to a minute when many sessions start at once; the module waits up to 300 seconds for a turn.
- **Cost, latency and cold start are not comparable between harnesses.** Each harness adds its own tool
  definitions and wrapper text to every model call, counts usage in its own way and has its own start-up work.
  Compare models within one harness; do not compare a number from one harness with a number from the other.
- Token usage is a running total over the session, like the default agent's, so `cost_usd` is computed the same way.
- The harness runs read-only with no shell, patch or web tools. The six travel tools are its only tools. A few
  built-in tools of the harness cannot be switched off in the version we pin, and no call to them was seen.

## Clean up

`live_run.teardown(run)` (or the cleanup cell in the notebook, or the end of `run_optimization.py`) removes the
alternative Runtime, its role, its code bucket and its log group, then the rest as before. It deletes only what
`agent_alt/.deployed.json` lists, tries every step even if one fails, and can be run again safely: a second run
finds nothing recorded and does nothing. Spans the Runtime wrote to the account's shared `aws/spans` log group
stay there, as they do for the default agent.

## Licence

The harness is installed at build time from the pinned `openai-codex` package and the binary package it depends
on. Both are licensed under Apache-2.0; their licence and notice files are inside the installed packages and so
inside the zip you build. This repository contains no part of them.

## Not tested

More than 5 concurrent sessions; conversations longer than 4 turns (the module's default is up to 6 simulated
user turns); a container image instead of a code package; a version of the harness other than the pinned one.
The pin matters: the request shape the harness sends can change between versions.

## Files

| File | What it is |
|---|---|
| `alt_runtime_app.py` | Runtime entry point, same contract as `agent/runtime_app.py` |
| `session.py` | One conversation: the harness process, its thread, the tool server |
| `signing_relay.py` | The loopback relay that signs model calls |
| `travel_mcp_server.py` | The six travel tools over MCP, with a receipt per call |
| `otel_emit.py` | Spans and log records in the shape the evaluators read |
| `build_zip.py`, `requirements.txt` | Build-time install and packaging |
| `deploy.py` | Direct create/update and teardown of the Runtime, role and bucket |
