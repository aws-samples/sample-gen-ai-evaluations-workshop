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
                note = "best this round -> kept" if kept else "best this round, not ahead of the kept prompt -> not kept"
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
    return (f"With the current prompt unchanged, the result {verdict} (the committed run). The prompt was written and "
            "tuned for the current model, and a different model may follow it differently, so the same prompt can "
            "score differently on the new model. That is the reason to evaluate the new model, and to optimize the "
            "prompt for it, before you switch.")


def _count(c) -> str:
    """'18/30' passed over the conversations that were scored."""
    n = c.n_scored if c.n_scored is not None else c.n_sessions
    return f"{round(c.accuracy * n)}/{n}"


def _passed(c) -> int:
    n = c.n_scored if c.n_scored is not None else c.n_sessions
    return round(c.accuracy * n)


def pick_best(candidates: dict) -> str:
    """The label of the best candidate: most conversations passed, then lower cost, then lower p50 latency.
    Unknown cost or latency ranks after a known one. A tie keeps the earlier entry."""
    inf = float("inf")
    def key(item):
        c = item[1]
        return (-_passed(c), inf if c.cost_usd_per_session is None else c.cost_usd_per_session,
                inf if c.latency_p50_s is None else c.latency_p50_s)
    return min(candidates.items(), key=key)[0]


def _setup_line(name: str, c) -> str:
    n = c.n_scored if c.n_scored is not None else c.n_sessions
    lo, hi = wilson_interval(c.accuracy, n)
    latency = "unknown" if c.latency_p50_s is None else f"{c.latency_p50_s:.2f}"
    return (f"  {name:<17} {_passed(c)}/{n} passed (95% interval {lo:.2f} to {hi:.2f}), "
            f"cost {money(c.cost_usd_per_session)} / conversation, p50 latency {latency} s")


def _why_selected(best, other) -> str:
    """One sentence on which part of the rule separated the selected candidate from the other one."""
    if _passed(best) != _passed(other):
        return f"it passed more conversations ({_passed(best)} against {_passed(other)})"
    if best.cost_usd_per_session != other.cost_usd_per_session:
        return f"both passed {_passed(best)} and it had the lower cost per conversation"
    if best.latency_p50_s != other.latency_p50_s:
        return f"both passed {_passed(best)} at the same cost and it had the lower p50 latency"
    return "the two are equal on passed conversations, cost and p50 latency, so the first one listed is kept"


def _criteria_line(current, optimized) -> str | None:
    shared = [k for k in current.criterion_pass_rates if k in optimized.criterion_pass_rates and k != "goal_success"]
    if not shared:
        return None
    def count(c, k):
        n = c.n_scored if c.n_scored is not None else c.n_sessions
        return f"{round(c.criterion_pass_rates[k] * n)}/{n}"
    return "Rubric checks passed (current prompt, optimized prompt): " + "; ".join(
        f"{k} {count(current, k)}, {count(optimized, k)}" for k in shared) + "."


def holdout_summary(holdout: dict, verdict: str, source_name: str, target_name: str) -> str:
    """Section 10 text, generated from the saved holdout numbers: the candidates on the new model, which one
    the selection rule picks and why, today's setup against the selected one (accuracy, cost, p50 latency),
    the selection tool's own validation-set result, and a reminder about what a set this small can show."""
    today, optimized = holdout["source_current"], holdout["target_locked"]
    current = holdout.get("target_current")
    lines = []
    if current is not None:
        label = {"current prompt": current, "optimized prompt": optimized}
        best_name = pick_best(label)
        selected = label[best_name]
        other = optimized if selected is current else current
        seed = "the prompt you start from" if selected is current else "a prompt written by the optimizer"
        lines += [f"Candidates on {target_name}, scored on the holdout set:",
                  _setup_line("current prompt", current), _setup_line("optimized prompt", optimized)]
        criteria = _criteria_line(current, optimized)
        if criteria:
            lines.append(criteria)
        lines.append(f"Best candidate: the {best_name} ({seed}), because {_why_selected(selected, other)}. "
                     "The rule is most conversations passed, then lower cost, then lower p50 latency.")
    else:
        selected, best_name = optimized, "optimized prompt"
    new = selected
    lines += [
        f"Today's setup ({source_name}, current prompt) against {target_name} with the {best_name}:",
        f"  accuracy        {_delta(today.accuracy, new.accuracy, '', 2, percent=False)}"
        f" ({_count(today)} -> {_count(new)} conversations passed)",
        f"  cost / convers. {_delta(today.cost_usd_per_session, new.cost_usd_per_session, '', 6)}",
        f"  latency p50 (s) {_delta(today.latency_p50_s, new.latency_p50_s, '', 2)}",
    ]
    if current is not None:     # the prompt's own effect: same model, only the prompt differs
        lines += [
            f"On {target_name} alone, current prompt against optimized prompt:",
            f"  accuracy        {_delta(current.accuracy, optimized.accuracy, '', 2, percent=False)}"
            f" ({_count(current)} -> {_count(optimized)} conversations passed)",
            f"  cost / convers. {_delta(current.cost_usd_per_session, optimized.cost_usd_per_session, '', 6)}",
            f"  latency p50 (s) {_delta(current.latency_p50_s, optimized.latency_p50_s, '', 2)}",
        ]
    lines.append(f"The selection tool's own result (validation set): {verdict}")
    n = new.n_sessions
    if n:
        lo, hi = wilson_interval(new.accuracy, n)
        lo0, hi0 = wilson_interval(today.accuracy, today.n_sessions or n)
        overlap = "overlap" if max(lo, lo0) <= min(hi, hi0) else "do not overlap"
        lines.append(f"With {n} conversations in the set, one conversation moves accuracy by {1 / n:.2f}. The 95% "
                     f"intervals ({lo0:.2f} to {hi0:.2f} today, {lo:.2f} to {hi:.2f} for the {best_name}) {overlap}. "
                     "On a set this size, a difference of one or two conversations is within noise. "
                     "For a real decision, run these steps on your own data and test questions.")
    unscored = [(name, r.n_sessions - r.n_scored) for name, r in (("today", today), ("selected", new))
                if r.n_scored is not None and r.n_scored < r.n_sessions]
    if unscored:
        lines.append("Not every conversation could be scored: " + ", ".join(f"{k} {v}" for k, v in unscored) + " unscored.")
    return "\n".join(lines)
