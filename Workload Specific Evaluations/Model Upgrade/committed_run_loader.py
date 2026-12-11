"""Load the committed run into hillclimb types.

Lets the notebook read the SAME objects (CandidateScore / Generation /
HillClimbResult) whether it ran live or is reading the committed run, so every
section renders identically either way.

Each prompt carries one score per set:
  - development  the optimizer's feedback (the judge reasoning it saw)
  - validation   the headline score: each round's best is the highest validation accuracy,
                 then the lowest cost
  - holdout      only for the locked winner and the two current setups, run once
"""
from __future__ import annotations

import json
from pathlib import Path

from hillclimb import CandidateScore, Generation, HillClimbResult

_COMMITTED = Path(__file__).resolve().parent / "data" / "committed_run"


def _read(name: str) -> dict:
    return json.loads((_COMMITTED / name).read_text())


def _candidate(d: dict, prompt: str = "", label: str = "") -> CandidateScore:
    return CandidateScore(
        prompt=prompt,
        accuracy=d["accuracy"],
        criterion_pass_rates=d.get("criterion_pass_rates", {}),
        judge_reasoning=d.get("judge_reasoning", []),
        latency_p50_s=d.get("latency_p50_s"),
        latency_p95_s=d.get("latency_p95_s"),
        cost_usd_per_session=d.get("cost_usd_per_session"),
        n_sessions=d.get("n_sessions", 0),
        n_scored=d.get("n_scored"),
        n_cost_known=d.get("n_cost_known"),
        label=label,
    )


def load_committed_baseline() -> dict:
    """The current prompt on both models, per set.

    Returns {'source': {'development': CandidateScore, 'validation': CandidateScore},
             'target_unoptimized': {...}, 'meta': {...}}.
    """
    data = _read("baseline.json")
    seed = data.get("seed_prompt", "")
    out = {"meta": {k: v for k, v in data.items() if k != "results"}}
    for side in ("source", "target_unoptimized"):
        r = data["results"][side]
        out[side] = {s: _candidate(r[s], seed, r.get("model_label", side)) for s in ("development", "validation")}
    return out


def _entry(e: dict) -> CandidateScore:
    """Validation scores as the headline, with the development score attached."""
    dev = _candidate(e["development"], e["prompt"], e["prompt_label"])
    val = _candidate({**e["validation"], "judge_reasoning": []}, e["prompt"], e["prompt_label"])
    return CandidateScore(**{**val.__dict__, "development": dev})


def load_committed_hill_climb() -> HillClimbResult:
    """The hill climb: each prompt's validation score, with its development score attached."""
    data = _read("generations.json")
    baseline = _entry(data["seed"])
    generations = [Generation(index=g["index"], candidates=[_entry(c) for c in g["candidates"]])
                   for g in data["generations"]]
    return HillClimbResult(baseline=baseline, generations=generations, stopped_reason=data["stopped_reason"])


def load_committed_holdout() -> dict:
    """The one holdout run: the prompt it was run for, and the three setups' scores."""
    data = _read("holdout.json")
    r = data["results"]
    return {
        "prompt": data["locked_prompt"],
        "label": data["locked_prompt_label"],
        "source_current": _candidate(r["source_current"], "", r["source_current"].get("model_label", "")),
        "target_current": _candidate(r["target_current"], "", r["target_current"].get("model_label", "")),
        "target_locked": _candidate(r["target_locked"], data["locked_prompt"], data["locked_prompt_label"]),
    }
