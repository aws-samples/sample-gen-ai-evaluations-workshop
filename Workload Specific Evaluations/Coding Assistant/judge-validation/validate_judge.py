#!/usr/bin/env python3
"""Check the PR-review match judge against labeled finding pairs.

The PR-review grader asks a model whether an agent finding and a reference finding describe the same
defect. Every credited finding depends on that answer. This script measures how often the judge is right
and how often it changes its answer when asked again. It uses only the standard library.

    python3 validate_judge.py run --judge baseline --runs 3 --out baseline.json
    python3 validate_judge.py run --judge live --runs 5 --out haiku.json
    python3 validate_judge.py compare baseline.json haiku.json

`--judge baseline` is a word-overlap rule. It needs no AWS and shows that the harness works. It is not a
candidate judge. `--judge live` loads the grader's own LiveJudge from score.py, so the judge under test is
the judge the grader uses, with its voting. It needs AWS_REGION and Bedrock access.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PAIRS = HERE / "labeled_pairs.json"
DEFAULT_SCORE = HERE.parent / "step2-run-evals" / "datasets" / "_shared" / "pr-review" / "tests" / "score.py"
DEFAULT_JUDGE_TOML = DEFAULT_SCORE.parent / "judge.toml"
CATEGORIES = ("paraphrase", "terse", "near_miss", "near_miss_hard", "vague", "unrelated")
REQUIRED = ("id", "label", "category", "reference", "agent", "path", "line_start", "line_end")


# -- pairs ---------------------------------------------------------------------------------------------

def load_pairs(path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = data["pairs"] if isinstance(data, dict) else data
    seen = set()
    for i, pair in enumerate(pairs):
        missing = [key for key in REQUIRED if key not in pair]
        if missing:
            raise ValueError(f"pair {i}: missing {', '.join(missing)}")
        if not isinstance(pair["label"], bool):
            raise ValueError(f"pair {pair['id']}: label must be true or false")
        if pair["id"] in seen:
            raise ValueError(f"duplicate pair id {pair['id']}")
        seen.add(pair["id"])
        pair.setdefault("borderline", False)
        pair["idx"] = i
    return pairs


# -- metrics -------------------------------------------------------------------------------------------

def _ratio(num, den):
    return round(num / den, 4) if den else None


def metrics(labels, answers) -> dict:
    tp = sum(1 for lab, ans in zip(labels, answers) if lab and ans)
    fp = sum(1 for lab, ans in zip(labels, answers) if not lab and ans)
    fn = sum(1 for lab, ans in zip(labels, answers) if lab and not ans)
    tn = sum(1 for lab, ans in zip(labels, answers) if not lab and not ans)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(labels),
            "accuracy": _ratio(tp + tn, len(labels)), "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn), "tpr": _ratio(tp, tp + fn), "tnr": _ratio(tn, tn + fp),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn)}


def repeat_stats(labels, runs) -> dict:
    """Stability over repeated runs. `runs` is a list of runs, each a list of answers in pair order."""
    n = len(runs)
    columns = list(zip(*runs)) if runs else []
    unstable = [i for i, col in enumerate(columns) if len(set(col)) > 1]
    stable_wrong = [i for i, col in enumerate(columns) if len(set(col)) == 1 and col[0] != labels[i]]
    majority = [sum(col) * 2 > n for col in columns]
    return {"runs": n, "flip_rate": _ratio(len(unstable), len(labels)) if n > 1 else None,
            "unstable": unstable, "stable_wrong": stable_wrong, "majority": majority}


def kappa(first, second):
    """Cohen's kappa for two lists of yes/no answers. None when chance agreement is total."""
    n = len(first)
    if n == 0 or n != len(second):
        return None
    observed = sum(1 for a, b in zip(first, second) if a == b) / n
    pa, pb = sum(first) / n, sum(second) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 4)


# -- judges --------------------------------------------------------------------------------------------

_STOP = frozenset("a an and are as at be but by for from if in into is it its not of on or so than that the "
                  "then this to was were which while with without".split())


def _words(text):
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in _STOP and len(w) > 1}


def baseline_judge(threshold: float = 0.2):
    def judge(pair):
        ref, agent = _words(pair["reference"]), _words(pair["agent"])
        return bool(ref and agent) and len(ref & agent) / len(ref | agent) >= threshold
    judge.info = {"name": "baseline-overlap", "threshold": threshold}
    return judge


def noisy_judge(base, flip_p: float, seed: int = 0):
    """Wrap a judge so that it flips its answer with probability flip_p. For tests and demos."""
    rng = random.Random(seed)

    def judge(pair):
        answer = bool(base(pair))
        return (not answer) if rng.random() < flip_p else answer
    judge.info = {"name": "noisy", "flip_p": flip_p, "seed": seed}
    return judge


def findings_for(score, pair):
    """Build the grader's own OracleFinding and AgentFinding for one pair. Ids are unique per pair."""
    i, severity = pair["idx"], pair.get("severity", "low")
    oracle = score.OracleFinding(id=i, statement=pair["reference"], severity=severity, reference_only=False,
                                 locations=(score.Location(pair["path"], pair["line_start"], pair["line_end"]),))
    agent = score.AgentFinding(index=i, path=pair["path"], line=pair["line_start"],
                               statement=pair["agent"], severity=severity)
    return oracle, agent


def pair_judge(score, finding_judge):
    """Adapt a score.py judge, which takes (OracleFinding, AgentFinding), to one that takes a pair."""
    def judge(pair):
        oracle, agent = findings_for(score, pair)
        return bool(finding_judge(oracle, agent))
    return judge


def load_score(path):
    import importlib.util  # lazy: only the live judge needs the grader's code
    spec = importlib.util.spec_from_file_location("review_score", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def live_judge(score_path=DEFAULT_SCORE, judge_toml=DEFAULT_JUDGE_TOML):
    score = load_score(score_path)
    live = score.LiveJudge.from_config(Path(judge_toml))
    judge = pair_judge(score, live)
    judge.live = live
    judge.info = {"name": "live", "model": live.model, "votes": live.votes,
                  "temperature_configured": live.temperature, "region": live.region}
    return judge


# -- run and report ------------------------------------------------------------------------------------

def run_judge(pairs, judge, runs: int):
    return [[bool(judge(pair)) for pair in pairs] for _ in range(runs)]


def summarize(pairs, run_answers) -> dict:
    labels = [p["label"] for p in pairs]
    core = [i for i, p in enumerate(pairs) if not p["borderline"]]

    def part(idx, answers):
        return metrics([labels[i] for i in idx], [answers[i] for i in idx])

    stats = repeat_stats(labels, run_answers)
    majority = stats.pop("majority")
    by_category = {}
    for cat in sorted({p["category"] for p in pairs}):
        idx = [i for i, p in enumerate(pairs) if p["category"] == cat]
        by_category[cat] = {"n": len(idx), "majority_accuracy": _ratio(sum(1 for i in idx if majority[i] == labels[i]), len(idx))}
    return {"per_run": [{"all": part(range(len(pairs)), a), "core": part(core, a)} for a in run_answers],
            "majority": {"all": part(range(len(pairs)), majority), "core": part(core, majority)},
            "stability": {"runs": stats["runs"], "flip_rate": stats["flip_rate"],
                          "unstable": [pairs[i]["id"] for i in stats["unstable"]],
                          "stable_wrong": [pairs[i]["id"] for i in stats["stable_wrong"]]},
            "by_category": by_category}


def build_result(pairs, judge, run_answers, extra=None) -> dict:
    return {"schema": 1, "judge": {**judge.info, **(extra or {})}, "runs": len(run_answers), "n_pairs": len(pairs),
            "pairs": [{"id": p["id"], "label": p["label"], "category": p["category"], "borderline": p["borderline"],
                       "answers": [run[i] for run in run_answers]} for i, p in enumerate(pairs)],
            "summary": summarize(pairs, run_answers)}


def _f(x):
    return "n/a" if x is None else f"{x:.2f}"


def judge_lines(j) -> list[str]:
    """Extra report lines for a live run: the model, the call count, and how steady its votes were."""
    if j.get("name") != "live":
        return []
    sent = j.get("temperature_sent")
    temperature = "no (the model rejected it, or made no call)" if sent is None else str(sent)
    return [f"Model: {j.get('model')}   votes per pair: {j.get('votes')}   region: {j.get('region')}",
            f"Model calls: {j.get('calls')}   split-vote rate: {_f(j.get('split_vote_rate'))}   "
            f"temperature sent: {temperature}", ""]


def report(result) -> str:
    s, j = result["summary"], result["judge"]
    out = [f"Judge: {j.get('name')}   runs: {result['runs']}   pairs: {result['n_pairs']}", ""]
    out += judge_lines(j)
    out += ["Per run, core pairs (borderline pairs left out):", "",
            "| run | accuracy | TPR (recall) | TNR | precision | F1 |", "|---|---|---|---|---|---|"]
    for i, run in enumerate(s["per_run"], 1):
        c = run["core"]
        out.append(f"| {i} | {_f(c['accuracy'])} | {_f(c['tpr'])} | {_f(c['tnr'])} | {_f(c['precision'])} "
                   f"| {_f(c['f1'])} |")
    m = s["majority"]["core"]
    out += ["", f"Majority of runs, core: accuracy {_f(m['accuracy'])}, TPR (recall) {_f(m['tpr'])}, "
                f"TNR {_f(m['tnr'])}, precision {_f(m['precision'])}. "
                f"Confusion: TP {m['tp']}, FP {m['fp']}, FN {m['fn']}, TN {m['tn']}."]
    st = s["stability"]
    out += ["", f"Flip rate over {st['runs']} runs: {_f(st['flip_rate'])} "
                f"(share of pairs where the answer changed at least once).",
            f"Unstable pairs: {', '.join(st['unstable']) or 'none'}",
            f"Wrong on every run: {', '.join(st['stable_wrong']) or 'none'}", "",
            "| category | pairs | majority accuracy |", "|---|---|---|"]
    for cat, v in s["by_category"].items():
        out.append(f"| {cat} | {v['n']} | {_f(v['majority_accuracy'])} |")
    return "\n".join(out)


def majority_by_id(result) -> dict:
    return {p["id"]: sum(p["answers"]) * 2 > len(p["answers"]) for p in result["pairs"]}


def compare(first, second) -> dict:
    a, b = majority_by_id(first), majority_by_id(second)
    ids = [i for i in a if i in b]
    labels = {p["id"]: p["label"] for p in first["pairs"]}
    one, two = [a[i] for i in ids], [b[i] for i in ids]
    # Fixed keys: two live runs share the judge name "live", so keying by name would drop one answer.
    return {"first": first["judge"], "second": second["judge"], "n_shared": len(ids),
            "agreement": _ratio(sum(1 for x, y in zip(one, two) if x == y), len(ids)),
            "kappa": kappa(one, two),
            "disagreements": [{"id": i, "label": labels[i], "first": a[i], "second": b[i]}
                              for i in ids if a[i] != b[i]]}


# -- command line --------------------------------------------------------------------------------------

def _cmd_run(args) -> int:
    pairs = load_pairs(args.pairs)
    judge = baseline_judge(args.threshold) if args.judge == "baseline" else live_judge(args.score, args.judge_toml)
    answers = run_judge(pairs, judge, args.runs)
    extra = {}
    live = getattr(judge, "live", None)
    if live is not None:
        decisions = live.call_log["decisions"]
        split = sum(1 for d in decisions if len(set(d["answers"])) > 1)
        extra = {"calls": live.call_log["calls"], "temperature_sent": live.temperature_sent(),
                 "split_vote_rate": _ratio(split, len(decisions))}
    result = build_result(pairs, judge, answers, extra)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(report(result))
    return 0


def _cmd_compare(args) -> int:
    first, second = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.first, args.second))
    print(json.dumps(compare(first, second), indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="validate_judge", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Judge every labeled pair, several times, and report.")
    run.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    run.add_argument("--judge", choices=["baseline", "live"], default="baseline")
    run.add_argument("--runs", type=int, default=5)
    run.add_argument("--threshold", type=float, default=0.2, help="baseline only")
    run.add_argument("--score", default=str(DEFAULT_SCORE), help="live only: path to score.py")
    run.add_argument("--judge-toml", default=str(DEFAULT_JUDGE_TOML), help="live only")
    run.add_argument("--out", help="write the full result as JSON")
    run.set_defaults(func=_cmd_run)
    cmp_ = sub.add_parser("compare", help="Agreement between the majority answers of two result files.")
    cmp_.add_argument("first")
    cmp_.add_argument("second")
    cmp_.set_defaults(func=_cmd_compare)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
