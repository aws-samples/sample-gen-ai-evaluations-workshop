"""Tables and summaries the notebook displays. Display only: nothing here changes results."""
from __future__ import annotations

import math

import pandas as pd

from hillclimb import HillClimbResult, _better

GRAYS = ["#ffffff", "#ececec", "#d9d9d9", "#c6c6c6"]   # one shade per round


def by_round(df: pd.DataFrame):
    """One table, no index, each round's rows in its own shade of gray."""
    def shade(r):
        return [f"background-color: {GRAYS[r['round'] % len(GRAYS)]}; color: black"] * len(r)
    accuracy_cols = [c for c in df.columns if "accuracy" in c]
    return (df.style.apply(shade, axis=1).hide(axis="index")
            .format(precision=1, subset=accuracy_cols)
            .format("{:.6f}", subset=["cost / conversation"]))


def climb_table(result: HillClimbResult) -> pd.DataFrame:
    """Every prompt the climb tried, by round, with which one was kept."""
    def row(rnd, cand, name, note=""):
        return {"round": rnd, "candidate": name, "dev accuracy": cand.development.accuracy,
                "val accuracy": cand.accuracy, "cost / conversation": cand.cost_usd_per_session,
                "result": note}

    incumbent = result.baseline
    rows = [row(0, incumbent, "current prompt", "starting point")]
    for g in result.generations:
        best = g.best
        kept = _better(best, incumbent)
        for cand in g.candidates:
            note = ""
            if cand is best:
                note = "best this round -> kept" if kept else "best this round, but no better -> not kept"
            rows.append(row(g.index, cand, cand.label.split(":")[0], note))
        if kept:
            incumbent = best
    return pd.DataFrame(rows)


def climb_summary(result: HillClimbResult, run_config) -> str:
    """Which prompt was picked, and why the climb stopped, in plain words."""
    picked = result.best
    rounds = len(result.generations)
    lines = [f"Picked: {picked.label.split(':')[0]} (validation accuracy {picked.accuracy:.1f}, "
             f"up from {result.baseline.accuracy:.1f} for the current prompt)"]
    if "gain" in result.stopped_reason:
        lines.append(f"Stopped after round {rounds}: the best validation score did not go up by at least "
                     f"{run_config.min_accuracy_gain_to_continue} for {run_config.patience} round(s) in a row.")
    else:
        lines.append(f"Stopped after round {rounds}: reached the limit of {run_config.max_generations} rounds.")
    return "\n".join(lines)


def candidates_table(result: HillClimbResult) -> pd.DataFrame:
    """Every prompt's validation accuracy, cost and latency, by round (for weighing trade-offs)."""
    rows = [{"round": 0, "candidate": "current prompt", "val accuracy": result.baseline.accuracy,
             "cost / conversation": result.baseline.cost_usd_per_session,
             "latency p50 (s)": result.baseline.latency_p50_s}]
    for g in result.generations:
        for cand in g.candidates:
            rows.append({"round": g.index, "candidate": cand.label.split(":")[0], "val accuracy": cand.accuracy,
                         "cost / conversation": cand.cost_usd_per_session,
                         "latency p50 (s)": cand.latency_p50_s})
    return pd.DataFrame(rows)


# --- sentences generated from the numbers (never typed by hand) -----------------------------

def money(x: float | None) -> str:
    return "unknown" if x is None else f"${x:.6f}"


def wilson_interval(passed: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate of `passed` (0..1) over `n` conversations."""
    if n <= 0:
        return (0.0, 1.0)
    centre = (passed + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(passed * (1 - passed) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _delta(a: float | None, b: float | None, unit: str, digits: int, percent: bool = True) -> str:
    """'a -> b (change)'; unknown stays unknown."""
    if a is None or b is None:
        return "unknown"
    text = f"{a:.{digits}f}{unit} -> {b:.{digits}f}{unit}"
    if percent and a:
        text += f" ({(b - a) / a:+.0%})"
    elif not percent:
        text += f" ({b - a:+.{digits}f})"
    return text


def short_verdict(choice) -> str:
    """The selection tool's verdict on one line: candidate names only, not their change descriptions."""
    if choice.winner_label:
        return choice.summary
    names = [v.label.split(":")[0] for v in choice.verdicts if v.outcome == "needs a person"]
    if names:
        return (f"No clear winner. {len(names)} candidates are trade-offs a person should weigh "
                f"({', '.join(names)}); none is better on every measure.")
    return choice.summary


def baseline_summary(source, target, source_name: str, target_name: str) -> str:
    """One paragraph on the baseline: the same prompt on the old and the new model (development set)."""
    a, b = source.accuracy, target.accuracy
    if abs(b - a) < 1e-9:
        verdict = f"scores the same on development ({a:.1f}) on {target_name} as on {source_name}"
    elif b < a:
        verdict = f"scores lower on {target_name} ({b:.1f}) than on {source_name} ({a:.1f}) on development"
    else:
        verdict = f"scores higher on {target_name} ({b:.1f}) than on {source_name} ({a:.1f}) on development"
    return (f"With the current prompt unchanged, the result {verdict} (the committed run). A newer model is not "
            "worse in general; the prompt was written and tuned for the current model, and the new model may follow "
            "it differently. That is why a target model often needs prompt optimization before you switch to it.")


def _count(c) -> str:
    """'18/30' passed over the conversations that were scored."""
    n = c.n_scored if c.n_scored is not None else c.n_sessions
    return f"{round(c.accuracy * n)}/{n}"


def holdout_summary(holdout: dict, verdict: str, source_name: str, target_name: str) -> str:
    """Section 10 text from the holdout numbers: today's setup versus the new model with the optimized
    prompt, on accuracy, cost and p50 latency, then the selection tool's own verdict (a validation-set
    result) and what a set this small can and cannot show."""
    today, new = holdout["source_current"], holdout["target_locked"]
    lines = [
        f"On the holdout set, today's setup ({source_name}, current prompt) against {target_name} with the optimized prompt:",
        f"  accuracy        {_delta(today.accuracy, new.accuracy, '', 2, percent=False)}"
        f" ({_count(today)} -> {_count(new)} conversations passed)",
        f"  cost / convers. {_delta(today.cost_usd_per_session, new.cost_usd_per_session, '', 6)}",
        f"  latency p50 (s) {_delta(today.latency_p50_s, new.latency_p50_s, '', 2)}",
    ]
    same = holdout.get("target_current")
    if same is not None:     # the prompt's own effect: same model, only the prompt differs
        lines += [
            f"On {target_name} alone, current prompt against optimized prompt:",
            f"  accuracy        {_delta(same.accuracy, new.accuracy, '', 2, percent=False)}"
            f" ({_count(same)} -> {_count(new)} conversations passed)",
            f"  cost / convers. {_delta(same.cost_usd_per_session, new.cost_usd_per_session, '', 6)}",
            f"  latency p50 (s) {_delta(same.latency_p50_s, new.latency_p50_s, '', 2)}",
        ]
    lines.append(f"The selection tool's own verdict (validation set): {verdict}")
    n = new.n_sessions
    if n:
        lo, hi = wilson_interval(new.accuracy, n)
        lo0, hi0 = wilson_interval(today.accuracy, today.n_sessions or n)
        overlap = "overlap" if max(lo, lo0) <= min(hi, hi0) else "do not overlap"
        lines.append(f"With {n} conversations in the set, one conversation moves accuracy by {1 / n:.2f}. The 95% "
                     f"intervals ({lo0:.2f} to {hi0:.2f} today, {lo:.2f} to {hi:.2f} optimized) {overlap}, "
                     "so treat a gap this size as a signal to confirm on a larger set, not as proof.")
    unscored = [(name, r.n_sessions - r.n_scored) for name, r in (("today", today), ("optimized", new))
                if r.n_scored is not None and r.n_scored < r.n_sessions]
    if unscored:
        lines.append("Not every conversation could be scored: " + ", ".join(f"{k} {v}" for k, v in unscored) + " unscored.")
    return "\n".join(lines)
