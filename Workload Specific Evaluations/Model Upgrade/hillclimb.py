"""Notebook-driven hill-climbing prompt optimizer for a model migration.

The control loop lives here so the lead notebook stays thin and readable. It is
deliberately NOT a managed service: every step is inspectable, and the mutation
step is *informed* by the judge's reasoning on where the current best prompt
loses points, so this is hill climbing rather than random search.

Seams the notebook wires in (so this file has no AWS dependency and is unit-testable):
  - `mutate_fn(incumbent, judge_reasoning, k)  -> list[str]`     propose K candidate prompts
  - `fanout_score_fn(prompt)                   -> CandidateScore` run a prompt across AgentCore
                                                                  sessions and score it

`run_hill_climb` only orchestrates: mutate → fan out+score → select → check stop rule.

Two sets, two jobs, every round:
  - DEVELOPMENT gives the feedback. The judge reasoning fed to `mutate_fn` comes only
    from each prompt's development failures (`CandidateScore.development`).
  - VALIDATION picks each round's best prompt. A candidate's headline scores
    (`accuracy`, cost, latency) are its validation scores; the incumbent is the one with
    the highest validation accuracy, ties broken by lower cost.
The final answer comes from the holdout set, run once on the locked winner, so it never
leaks into the tuning or the choosing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class CandidateScore:
    """Scores for one candidate prompt, as returned by the judge.

    `accuracy` is the headline session-level goal-completion rate (0..1) that the
    hill climb optimizes. `criterion_pass_rates` and `judge_reasoning` are the
    per-criterion signal used to explain *why* a score moved and to steer the next
    mutation. Latency and cost ride along so the recommendation covers all three axes.
    """

    prompt: str
    accuracy: float                                   # session-level goal-completion rate
    criterion_pass_rates: dict[str, float] = field(default_factory=dict)
    judge_reasoning: list[str] = field(default_factory=list)
    latency_p50_s: float | None = None                # per-session, whole multi-turn conversation; None = unknown
    latency_p95_s: float | None = None
    cost_usd_per_session: float | None = None         # mean over sessions that reported usage; None = unknown, not zero
    n_sessions: int = 0
    # How many of the n_sessions conversations were scored (the judge or the traces can fail), and
    # how many reported their token usage. None = not recorded (results saved before these existed).
    n_scored: int | None = None
    n_cost_known: int | None = None
    label: str = ""                                   # short name for tables, e.g. "g2-c3: ..."
    # The same prompt's DEVELOPMENT score. Its judge_reasoning is the only feedback
    # the optimizer sees; the headline fields above are the VALIDATION scores.
    development: "CandidateScore | None" = None


@dataclass
class Generation:
    index: int
    candidates: list[CandidateScore]

    @property
    def best(self) -> CandidateScore:
        return min(self.candidates, key=_rank)


@dataclass
class HillClimbResult:
    baseline: CandidateScore                          # the seed prompt, scored on the target model
    generations: list[Generation]
    stopped_reason: str
    # What the optimizer was shown each round (scenario ids and failure texts); see optimizer.py.
    optimizer_provenance: list = field(default_factory=list)

    @property
    def best(self) -> CandidateScore:
        best = self.baseline
        for gen in self.generations:
            if _better(gen.best, best):
                best = gen.best
        return best

    @property
    def accuracy_gain(self) -> float:
        return self.best.accuracy - self.baseline.accuracy

    @property
    def all_candidates(self) -> list[CandidateScore]:
        """The seed plus every candidate the climb produced, in order: the shortlist
        that gets scored on the validation set."""
        return [self.baseline] + [c for g in self.generations for c in g.candidates]


class MutateFn(Protocol):
    def __call__(self, incumbent: str, judge_reasoning: list[str], k: int) -> list[str]: ...


class FanoutScoreFn(Protocol):
    def __call__(self, prompt: str) -> CandidateScore: ...


def run_hill_climb(
    *,
    seed_prompt: str,
    mutate_fn: MutateFn,
    fanout_score_fn: FanoutScoreFn,
    candidates_per_generation: int,
    max_generations: int,
    min_accuracy_gain_to_continue: float,
    patience: int = 1,
    max_feedback_reasons: int = 12,
    parallel_candidates: bool = False,
) -> HillClimbResult:
    """Climb from `seed_prompt` toward the highest-accuracy prompt on the target model.

    Stops when `patience` generations in a row each improve on the best so far by less
    than `min_accuracy_gain_to_continue`, or when `max_generations` is reached.
    `patience=1` stops at the first such generation.
    `parallel_candidates=True` scores a generation's candidates at the same time (results
    stay in proposal order, so labels and tie-breaks are unchanged).
    """
    if patience < 1:
        raise ValueError("patience must be at least 1")
    baseline = fanout_score_fn(seed_prompt)
    generations: list[Generation] = []
    incumbent = baseline
    stopped_reason = "max_generations reached"
    flat_rounds = 0

    for gen_index in range(1, max_generations + 1):
        reasoning = _losing_reasons(incumbent, max_feedback_reasons)
        proposals = mutate_fn(incumbent.prompt, reasoning, candidates_per_generation)
        if parallel_candidates and len(proposals) > 1:
            with ThreadPoolExecutor(max_workers=len(proposals)) as pool:
                scored = list(pool.map(fanout_score_fn, proposals))
        else:
            scored = [fanout_score_fn(p) for p in proposals]
        generation = Generation(index=gen_index, candidates=scored)
        generations.append(generation)

        gen_best = generation.best
        gain = gen_best.accuracy - incumbent.accuracy
        if _better(gen_best, incumbent):
            incumbent = gen_best
        flat_rounds = flat_rounds + 1 if gain < min_accuracy_gain_to_continue else 0
        if flat_rounds >= patience:
            stopped_reason = (
                f"validation accuracy gain {gain:+.3f} < threshold "
                f"{min_accuracy_gain_to_continue:.3f} at generation {gen_index} "
                f"({flat_rounds} generation(s) in a row; patience = {patience})"
            )
            break

    return HillClimbResult(
        baseline=baseline, generations=generations, stopped_reason=stopped_reason
    )


def _cost(c: CandidateScore) -> float:
    return c.cost_usd_per_session if c.cost_usd_per_session is not None else float("inf")


def _rank(c: CandidateScore) -> tuple:
    """Highest validation accuracy first, then lowest cost."""
    return (-c.accuracy, _cost(c))


def _better(a: CandidateScore, b: CandidateScore) -> bool:
    """`a` replaces `b`: higher accuracy, or the same accuracy at a lower cost."""
    return _rank(a) < _rank(b)


def _losing_reasons(candidate: CandidateScore, max_reasons: int = 12) -> list[str]:
    """The judge reasoning most worth feeding the optimizer: failures first.

    Uses the DEVELOPMENT score only (never validation). The "passed N/M" summary line is
    skipped so the budget goes to actual failures.

    Prefers reasoning tied to the lowest-passing criteria so the next mutation
    targets where the incumbent actually loses points.
    """
    if candidate.development is not None:
        candidate = candidate.development
    reasons = [r for r in candidate.judge_reasoning if ": failed" in r] or candidate.judge_reasoning
    if not candidate.criterion_pass_rates:
        return reasons[:max_reasons]
    weakest = sorted(candidate.criterion_pass_rates.items(), key=lambda kv: kv[1])
    weak_names = {name for name, _ in weakest[: max(1, len(weakest) // 2)]}
    prioritized = [r for r in reasons if any(w in r for w in weak_names)]
    rest = [r for r in reasons if r not in prioritized]
    return (prioritized + rest)[:max_reasons]
