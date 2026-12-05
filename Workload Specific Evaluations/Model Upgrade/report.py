"""Tables and summaries the notebook displays. Display only: nothing here changes results."""
from __future__ import annotations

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
