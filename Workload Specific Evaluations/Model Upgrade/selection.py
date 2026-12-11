"""Weigh candidates against today's setup.

The hill climb picks its best prompt by validation accuracy, then cost (hillclimb.py).
That is a simple rule. In practice accuracy, cost and latency are trade-offs, so
`choose()` lays every candidate's VALIDATION scores next to what runs in production
today (the SOURCE model with the current prompt) to help a person decide:

  - Below the minimum quality bar          -> rejected, however cheap or fast.
  - No worse on accuracy, cost and latency,
    and better on at least one            -> a clear improvement ("eligible").
  - Better on one measure, worse on another -> a trade-off a person should weigh.
  - Worse, and better on nothing          -> rejected.

If another eligible candidate is within `close_margin` of the best one's accuracy, it is
listed as a close call.

A score is only used when it can be trusted. A candidate whose cost or latency was not measured,
or where too few conversations were scored (the judge or the traces failed, see `n_scored`),
is never picked: it is marked "needs a person" and the reason says which measure is missing.
If the current setup's own score is untrustworthy, no candidate is picked at all.

This is plain arithmetic on saved scores, so it runs instantly even in offline mode.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from hillclimb import CandidateScore

_EPS = 1e-9
MIN_SCORED_FRACTION = 0.8   # at least this share of a prompt's conversations must have been scored


@dataclass(frozen=True)
class Verdict:
    label: str
    accuracy: float
    cost_usd_per_session: float | None
    latency_p50_s: float | None
    outcome: str  # "eligible" | "rejected" | "needs a person"
    reason: str


@dataclass(frozen=True)
class Choice:
    winner_label: str | None
    winner: CandidateScore | None
    verdicts: list[Verdict]
    close_calls: list[str] = field(default_factory=list)
    summary: str = ""


def _compare(c: CandidateScore, current: CandidateScore,
             cost_tolerance: float, latency_tolerance: float) -> tuple[list[str], list[str]]:
    """Return (better_on, worse_on) versus the current setup."""
    better, worse = [], []
    if c.accuracy > current.accuracy + _EPS:
        better.append("accuracy")
    elif c.accuracy < current.accuracy - _EPS:
        worse.append("accuracy")
    cost_limit = current.cost_usd_per_session * (1 + cost_tolerance)
    if c.cost_usd_per_session < current.cost_usd_per_session - _EPS:
        better.append("cost")
    elif c.cost_usd_per_session > cost_limit + _EPS:
        worse.append("cost")
    latency_limit = current.latency_p50_s * (1 + latency_tolerance)
    if c.latency_p50_s < current.latency_p50_s - _EPS:
        better.append("latency")
    elif c.latency_p50_s > latency_limit + _EPS:
        worse.append("latency")
    return better, worse


def _untrusted(c: CandidateScore, min_scored_fraction: float) -> str | None:
    """Why this score cannot be used for a decision, or None when it can."""
    if c.cost_usd_per_session is None:
        return "cost was not measured (no conversation reported token usage)"
    if c.latency_p50_s is None:
        return "latency was not measured"
    if c.n_scored is not None and c.n_sessions and c.n_scored / c.n_sessions < min_scored_fraction - _EPS:
        return (f"only {c.n_scored} of {c.n_sessions} conversations were scored "
                f"(need at least {min_scored_fraction:.0%}); the judge or the traces failed")
    return None


def choose(
    candidates: dict[str, CandidateScore],
    current: CandidateScore,
    *,
    min_quality: float,
    close_margin: float = 0.0,
    cost_tolerance: float = 0.0,
    latency_tolerance: float = 0.0,
    min_scored_fraction: float = MIN_SCORED_FRACTION,
) -> Choice:
    """Apply the selection rule to validation scores.

    `candidates` maps a label to that prompt's VALIDATION score on the target model.
    `current` is the source model with the current prompt, on the same validation set.
    `cost_tolerance` / `latency_tolerance` let "no worse" allow a small fractional
    increase (e.g. 0.05 = up to 5% more); both default to 0, a strict comparison.
    """
    problem = _untrusted(current, min_scored_fraction)
    if problem:
        verdicts = [Verdict(label, c.accuracy, c.cost_usd_per_session, c.latency_p50_s, "needs a person",
                            "today's setup cannot be compared: " + problem) for label, c in candidates.items()]
        return Choice(None, None, verdicts, [], "No winner picked: today's setup's own score is not "
                      f"trustworthy ({problem}). Fix that and run the comparison again.")

    verdicts: list[Verdict] = []
    eligible: list[tuple[str, CandidateScore]] = []
    for label, c in candidates.items():
        problem = _untrusted(c, min_scored_fraction)
        if problem:
            outcome, reason = "needs a person", "not compared: " + problem
        elif c.accuracy < min_quality - _EPS:
            outcome, reason = "rejected", f"below the quality bar ({c.accuracy:.1f} < {min_quality:.1f})"
        else:
            better, worse = _compare(c, current, cost_tolerance, latency_tolerance)
            if not worse and better:
                outcome, reason = "eligible", "no worse on any measure; better on " + ", ".join(better)
                eligible.append((label, c))
            elif not worse:
                outcome, reason = "rejected", "no better than the current setup on any measure"
            elif better:
                outcome, reason = "needs a person", f"better on {', '.join(better)}, worse on {', '.join(worse)}"
            else:
                outcome, reason = "rejected", "worse on " + ", ".join(worse)
        verdicts.append(Verdict(label, c.accuracy, c.cost_usd_per_session, c.latency_p50_s, outcome, reason))

    if not eligible:
        trade_offs = [v.label for v in verdicts if v.outcome == "needs a person"]
        summary = ("No clear winner: a person should weigh the trade-offs of " + ", ".join(trade_offs) + "."
                   if trade_offs else "Keep the current model and prompt: no candidate meets the rule.")
        return Choice(None, None, verdicts, [], summary)

    eligible.sort(key=lambda lc: (-lc[1].accuracy, lc[1].cost_usd_per_session, lc[1].latency_p50_s))
    winner_label, winner = eligible[0]
    close = [label for label, c in eligible[1:] if winner.accuracy - c.accuracy <= close_margin + _EPS]
    summary = f"Upgrade: use {winner_label}."
    if close:
        summary += f" Close call with {', '.join(close)}: re-run them side by side before deciding."
    return Choice(winner_label, winner, verdicts, close, summary)
