# Module routing

Use this table to point at workshop modules once error analysis has shown (or the user's
description strongly suggests) which workload type applies. It lists only signals and paths.
**Read the module's own `README.md` from the workshop at run time** for what it teaches, its
best practices and its current notebooks; do not describe a module from memory.

Every path below is relative to the workshop repository root and is checked by
`plugins/eval-advisor/tests/test_routing_paths.py`. If the workshop READMEs list a module that
is not in this table, consider it too (modules are added and renamed).

## Foundational modules (every workload)

| Step | Module | Path | Tutor lesson (optional) |
|---|---|---|---|
| Look at traces, find and rank failures (always first) | 03 Understanding Failures | `Foundational Evaluations/03-understanding-failures/` | `Interactive Learning/foundational evaluations/SKILL-understanding-failures.md` |
| Build and validate judges (TPR/TNR on held-out data) | 02 Quality Metrics | `Foundational Evaluations/02-quality-metrics/` | `Interactive Learning/foundational evaluations/SKILL-quality.md` |
| Cost, latency, throughput | 01 Operational Metrics | `Foundational Evaluations/01-operational-metrics/` | `Interactive Learning/foundational evaluations/SKILL-operational.md` |
| Agents that use tools | 04 Agentic Metrics | `Foundational Evaluations/04-agentic-metrics/` | `Interactive Learning/foundational evaluations/SKILL-agentic.md` |

Key notebooks: error analysis is
`Foundational Evaluations/03-understanding-failures/01_Discovering_Failure_Patterns.ipynb`
(sample data in `Foundational Evaluations/03-understanding-failures/data/raw_traces.json`);
judge validation is
`Foundational Evaluations/02-quality-metrics/03_Evaluating_your_Judge.ipynb`.

## Workload signals

| If the user describes... | Workload | Path | Tutor lesson (optional) |
|---|---|---|---|
| Answers from documents or a knowledge base | RAG | `Workload Specific Evaluations/Basic RAG/` | `Interactive Learning/workload evals/SKILL-rag-evaluation.md` |
| RAG over images, audio or video | Multimodal RAG | `Workload Specific Evaluations/MultiModal RAG/` | `Interactive Learning/workload evals/SKILL-rag-evaluation.md` |
| Calls tools, APIs or functions | Agent with tools | `Workload Specific Evaluations/Tool Calling/` | `Interactive Learning/workload evals/SKILL-tool-calling.md` |
| Tools reached through MCP servers | Agent with MCP tools | `Workload Specific Evaluations/MCP Tool Calling/` | `Interactive Learning/workload evals/SKILL-tool-calling.md` |
| Back-and-forth assistant or support bot | Multi-turn chatbot | `Workload Specific Evaluations/Chatbot/` | `Interactive Learning/workload evals/SKILL-chatbot.md` |
| Pulls fields out of documents, forms, invoices | Document processing | `Workload Specific Evaluations/Intelligent Document Processing/` | `Interactive Learning/workload evals/SKILL-structured-data.md` |
| Reviews pull requests or writes code | Coding assistant | `Workload Specific Evaluations/Coding Assistant/` | `Interactive Learning/workload evals/SKILL-coding-assistant.md` |
| Must block disallowed content or never say X | Guardrails | `Workload Specific Evaluations/Guardrails/` | `Interactive Learning/workload evals/SKILL-guardrails.md` |
| Must provably follow written policy rules | Automated reasoning | `Workload Specific Evaluations/Automated Reasoning Evaluations/` | `Interactive Learning/workload evals/SKILL-speech-reasoning.md` |
| Voice in, voice out | Speech to speech | `Workload Specific Evaluations/Speech to Speech/` | `Interactive Learning/workload evals/SKILL-speech-reasoning.md` |
| Several agents sharing context | Multi-agent | `Workload Specific Evaluations/Multiagent Shared Context Evaluation/` | `Interactive Learning/workload evals/SKILL-multiagent-context.md` |
| Adversarial or security testing | Red teaming | `Workload Specific Evaluations/Red Teaming/` | `Interactive Learning/workload evals/SKILL-red-teaming.md` |
| Very high request volume, quotas, routing across models | Capacity | `Workload Specific Evaluations/Capacity Management/` | none |
| Retail or consumer goods scenario | Industry: Retail and CPG | `Industry Specific Evaluations/Retail and CPG/` | none |
| Banking, lending, insurance servicing, agent assist, escalation | Industry: Financial Services and Insurance | `Industry Specific Evaluations/Financial Services and Insurance/` | none |

## Framework signals (only when the user already uses the framework)

| Framework | Path | Tutor lesson (optional) |
|---|---|---|
| Amazon Bedrock AgentCore | `Framework Specific Evaluations/AgentCore/` | `Interactive Learning/framework evals/SKILL-agentcore.md` |
| Strands Agents / Strands Evals | `Framework Specific Evaluations/Strands/` | `Interactive Learning/framework evals/SKILL-strands.md` |
| DeepEval | `Framework Specific Evaluations/DeepEval/` | none |
| DSPy | `Framework Specific Evaluations/DSPy/` | `Interactive Learning/framework evals/SKILL-dspy.md` |
| MLflow | `Framework Specific Evaluations/MLflow/` | `Interactive Learning/framework evals/SKILL-mlflow.md` |
| Promptfoo | `Framework Specific Evaluations/Prompt Foo/` | `Interactive Learning/framework evals/SKILL-promptfoo.md` |

## Not yet on main

A Model Upgrade module is under development on a workshop branch. If the workshop you read has a
`Workload Specific Evaluations/Model Upgrade/` folder, use it when the user wants to swap or
upgrade a model (after they have looked at what fails today); otherwise do not mention it.

## Notes

- Compound workloads are common (a RAG assistant that calls tools). Pick the module for the
  failure that matters most first; do not plan every module at once.
- A free-form generation app with no retrieval or tools still needs error analysis most of all.
  The foundational modules are the route; there is no separate workload module.
- Treat this table as a hint for where to look. The failure taxonomy from real traces decides
  which modules matter, not the workload label.
- Tutor lessons are for users who want to learn a topic before or while doing it. They are an
  option, never a gate.
