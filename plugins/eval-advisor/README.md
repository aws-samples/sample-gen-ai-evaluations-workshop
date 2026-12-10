# eval-advisor

The **advise** mode of the GenAI Evaluations Workshop. It talks with you to decide *what*
evaluation framework to build for your own workload, then writes a short brief with an ordered
list of next steps. The first step is always to look at real traces (error analysis).

Install it next to your own repository and run it there. It reads local files read-only (traces,
logs, prompts, existing evals) from paths you give it or that it finds, and never runs your
workload.

## Install

Same as the `eval-builder` (see [Interactive Learning/README.md](../../Interactive%20Learning/README.md)):

- **Claude Code**
  ```bash
  claude plugin marketplace add aws-samples/sample-gen-ai-evaluations-workshop
  claude plugin install eval-advisor@genai-evals-workshop
  ```
- **Codex**
  ```bash
  codex plugin marketplace add aws-samples/sample-gen-ai-evaluations-workshop
  codex plugin add eval-advisor@genai-evals-workshop
  ```
- **Kiro**: clone this repo, then run `kiro-cli powers install <clone>/plugins/eval-advisor`, or in
  the Kiro IDE choose **Powers > Add Custom Power > Import power from a folder** and select
  `plugins/eval-advisor`.

Start a new session after installing.

## Use

1. `cd` into the repository with the workload you want to evaluate.
2. Say "help me decide what to evaluate" or "where should I start with evals?".
3. Answer a few questions at a time. The advisor inspects your repo, explains how to do error
   analysis (and can walk you through a first pass), and writes `evals/eval-brief.md`.
4. To continue later, say "continue from my eval brief". To build the evals, start the
   `eval-builder` and tell it to read `evals/eval-brief.md` first.

## Files

- `skills/eval-advisor/SKILL.md`: the conversation.
- `skills/eval-advisor/references/`: module routing table, follow-up questions, brief template.
- `tests/test_routing_paths.py`: checks every path in the routing table exists.
  Run `python3 plugins/eval-advisor/tests/test_routing_paths.py` from the repository root.

Sample sizes and judge-validation guidance follow the
[AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/) by Hamel Husain and Shreya Shankar.

License: MIT-0 (see the repository `LICENSE`).
