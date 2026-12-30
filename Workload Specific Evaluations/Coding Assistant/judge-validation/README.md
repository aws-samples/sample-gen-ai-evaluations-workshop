# Judge validation

The PR-review grader credits an agent finding when a model judge says it describes the same defect as a
reference finding. Every credited finding depends on that answer. This folder checks the judge.

It answers three questions:

- **Is the judge right?** The true positive rate (TPR, also called recall), the true negative rate (TNR), accuracy,
  and precision against pairs of findings that a person labeled.
- **Does it change its mind?** The flip rate: the share of pairs where the answer changes between repeated runs.
- **Do two judges agree?** Cohen's kappa between the majority answers of two runs, for example two models.

Everything uses the Python standard library. The `live` mode loads the grader's own `LiveJudge` from
`score.py`, so the judge under test is the judge the grader uses, votes included.

## Run it

From the `Coding Assistant` folder.

**1. Offline baseline.** No AWS. A word-overlap rule judges the pairs. It is not a candidate judge. It shows
that the harness works and that the pairs can tell a weak judge from a good one.

```bash
python3 judge-validation/validate_judge.py run --judge baseline --runs 3 --out baseline.json
```

**2. The grader's judge on Bedrock.** Needs Python 3.11 or later (`score.py` uses `tomllib`), AWS credentials
that can call Bedrock, and `boto3`. Step 2's `.venv` has all three.

```bash
export AWS_REGION=us-east-1
step2-run-evals/.venv/bin/python judge-validation/validate_judge.py run --judge live --runs 5 --out live.json
```

`JUDGE_MODEL_ID` replaces the model, as it does in the grader. Each run asks the judge about every pair, and the
judge asks the model `votes` times (3 by default). With 30 pairs, 5 runs, and 3 votes, that is 450 model calls.
A 3-run check with the default judge (30 pairs, 270 calls) used about 51,000 input and 24,000 output tokens
on Bedrock, by its CloudWatch metrics.

**3. Compare two judges.** Run step 2 above once per `JUDGE_MODEL_ID`, each with its own `--out` file, then:

```bash
python3 judge-validation/validate_judge.py compare live-haiku.json live-other.json
```

`compare` lists the pairs where the two majorities differ, under the keys `first` and `second`. Choose a judge by
its TPR and TNR against the labels, not by how much it agrees with another judge: two judges can agree and both
be wrong. Use `compare` to see where two judges differ.

## Read the result

For a live run, the report prints the model, the number of model calls, the split-vote rate, and whether
`temperature` was sent, under the first line. The JSON file from `--out` has the same fields.

| What you see | What it means |
|---|---|
| Low **TPR** (recall) | The judge withholds credit for findings that do match. The grader under-credits agents. |
| Low **TNR** | The judge credits findings that do not match. The grader over-credits agents. |
| Low **precision** | Of the matches the judge credits, many are wrong. Unlike TPR and TNR, precision and accuracy move when the share of matching pairs changes, so they shift as pairs are added even if the judge does not. |
| High **flip rate** | The same question gets different answers. Scores move between runs without any change in the agent. |
| **Wrong on every run** | A stable error. More votes will not fix it. Look at the pair. |
| `split-vote rate` (live only) | Share of judge decisions where the 3 votes disagreed. The majority hides these. |
| `temperature sent: no` (live only) | The model rejected `temperature`, or made no call, so its default was used. |

Borderline pairs are left out of the headline numbers ("core"). The full result file has every answer.

## The labeled pairs

`labeled_pairs.json` has 30 pairs from the `awslabs__mcp__pr4615-reject` task: 12 describe the same defect
as the reference, 18 do not. The reference statements are copied from that task's `tests/oracle.json`. The agent
statements are hand-written.

| Category | What it tests |
|---|---|
| `paraphrase` | Same defect, different words. |
| `terse` | Same defect, stated in one short line. |
| `near_miss` | A different defect in the same file. |
| `near_miss_hard` | A different defect that reuses the reference's vocabulary. This is where a lenient judge fails. |
| `vague` | A generic remark that names no defect. |
| `unrelated` | Not about the defect at all. |

**Limits.** One labeler wrote the labels in one pass, so some may be wrong or reflect one person's judgment.
In your own work, have a second labeler label a sample of the pairs, compare the two sets, and resolve each
disagreement before you trust the numbers. The pairs come from one task, so the numbers say little about other repositories.
At 30 pairs, one answer moves accuracy by about three points, so ignore differences of a few points.

**Use these pairs as a development set.** They are for choosing or changing the judge: its model, its prompt,
its number of votes. Once you have made such a choice by looking at these pairs, their numbers are no longer an
unbiased measure of the judge. A final number needs a separate held-out test set that no prompt or model choice
has seen. A judge needs 100 to 200 labeled pairs in total, with enough matching and non-matching pairs in each of
the development and test sets to report both TPR and TNR (about 30 to 50 of each). Treat these 30 pairs as a
starter set. Pairs taken from real agent runs are more representative than hand-written ones: the grader records
each judge decision in `judge.json`, and the agent statements are in `findings.json`.

## Add pairs

Append objects to `pairs` in `labeled_pairs.json`. Each needs `id`, `label` (true when the agent statement
describes the same defect), `category`, `reference`, `agent`, `path`, `line_start`, and `line_end`. Optional:
`borderline` (true for judgment calls), `severity`, and `finding`. The tests check the file.

## Tests

No AWS and no model:

```bash
python3 -m pytest -q judge-validation/tests
```

Two tests build the grader's own `OracleFinding` and `AgentFinding` from `score.py`. They skip on Python older
than 3.11.

## What this does not cover

It checks the PR-review match judge only. It does not check the coding tasks' validation agent, rubric judge,
or taste judge. It does not check whether the human review that the oracle came from is complete.
