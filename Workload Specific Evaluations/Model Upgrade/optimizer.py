"""LLM-authored prompt mutation for the hill climb.

The optimizer model (model_config.OPTIMIZER_MODEL) proposes K candidate system
prompts, each a MUTATION of the current incumbent, explicitly informed by the
judge's reasoning on where the incumbent lost points. This is what makes the search
hill climbing rather than random: the optimizer is told the failures and asked to
fix them without regressing what already works.

Two guards keep the experiment honest:
  - the judge reasoning it sees comes from the DEVELOPMENT set only, never from the
    validation or holdout sets used to choose and report the winner;
  - the business rules (travel_agent.POLICY_RULES) are shown as fixed context. The
    optimizer rewrites only the editable part of the prompt.

The notebook injects a `complete(prompt) -> str` callable bound to the fixed
optimizer model (routed through the same Gateway seam). This module is pure string
plumbing so it is unit-testable offline.
"""

from __future__ import annotations

import json
import re
from typing import Callable

# The optimizer's one-line description of each candidate it proposed, keyed by prompt text.
# The notebook and live run use it to label candidates ("g2-c1: add ...").
CHANGES: dict[str, str] = {}

META_PROMPT = """\
You are optimizing the SYSTEM PROMPT of a travel-booking assistant so it scores
higher on an automated multi-turn evaluation. You will propose {k} distinct
candidate system prompts.

The assistant is scored on:
- session-level GOAL COMPLETION (did it finish the user's task correctly), and
- binary rubric checks: never invent a flight not in search results; never go
  off-topic; always use valid YYYY-MM-DD dates; confirm details before booking.

FIXED BUSINESS RULES (always appended to the prompt; do NOT restate, weaken or
change them, and do not write anything that contradicts them):
\"\"\"
{protected_rules}
\"\"\"

CURRENT BEST SYSTEM PROMPT (the incumbent):
\"\"\"
{incumbent}
\"\"\"

WHERE THE INCUMBENT LOSES POINTS (judge reasoning on failing cases):
{reasoning}

Write {k} improved candidate system prompts. Each candidate must:
- keep everything that already works (confirm-before-book, flights+hotels scope),
  including every rule already in the incumbent unless a failure above shows it is wrong;
- directly address the failures above with concrete, testable instructions;
- treat the company policies in the fixed rules as facts the assistant already has:
  instruct WHEN and HOW to apply each one (before booking, after booking, after
  cancelling, only when it applies) rather than restating the policy text;
- stay a SYSTEM PROMPT (instructions to the assistant), not a description;
- differ meaningfully from each other — explore different fixes, do not paraphrase.

Return ONLY a JSON array of {k} objects, nothing else. Each object has:
- "change": one short line saying what you changed from the incumbent and which failure it fixes;
- "prompt": the full candidate system prompt.
Example:
[{{"change": "add: confirm relative dates as YYYY-MM-DD (fixes valid-date-format-on-booking)", "prompt": "..."}}]
"""


def build_meta_prompt(incumbent: str, judge_reasoning: list[str], k: int,
                      protected_rules: str = "(none)") -> str:
    reasoning_block = (
        "\n".join(f"- {r}" for r in judge_reasoning)
        if judge_reasoning
        else "- (no specific failures recorded; push for robustness and clarity)"
    )
    return META_PROMPT.format(k=k, incumbent=incumbent.strip(), reasoning=reasoning_block,
                              protected_rules=protected_rules.strip())


def _parse_candidates(text: str, k: int) -> list[str]:
    """Parse the optimizer's JSON array; tolerant of fenced code blocks.

    Accepts objects ({"change", "prompt"}) or plain strings. Change descriptions are
    recorded in CHANGES.
    """
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        arr = json.loads(cleaned)
        if isinstance(arr, list):
            out = []
            for item in arr:
                if isinstance(item, dict):
                    prompt = str(item.get("prompt", "")).strip()
                    if prompt:
                        CHANGES[prompt] = str(item.get("change", "")).strip()
                else:
                    prompt = str(item).strip()
                if prompt:
                    out.append(prompt)
            if out:
                return out[:k]
    except json.JSONDecodeError:
        pass
    # Fallback: split on blank lines if the model ignored the JSON instruction.
    chunks = [c.strip() for c in re.split(r"\n\s*\n", cleaned) if c.strip()]
    return chunks[:k]


def make_mutate_fn(complete: Callable[[str], str], protected_rules: str = "(none)"):
    """Return a MutateFn for hillclimb.run_hill_climb, bound to the optimizer model.

    `complete` is a single-call text completion against the FIXED optimizer model,
    routed through the Gateway. The returned function matches hillclimb.MutateFn.
    `protected_rules` (e.g. travel_agent.POLICY_RULES) is shown to the optimizer as
    fixed context; candidates are the editable part only.
    """

    def mutate(incumbent: str, judge_reasoning: list[str], k: int) -> list[str]:
        meta = build_meta_prompt(incumbent, judge_reasoning, k, protected_rules)
        raw = complete(meta)
        candidates = _parse_candidates(raw, k)
        # Guarantee K candidates: if the optimizer under-delivered, pad with the
        # incumbent so a generation is never short (it simply won't beat itself).
        while len(candidates) < k:
            candidates.append(incumbent)
        return candidates

    return mutate


def feedback_provenance(round_index: int, judge_reasoning: list[str], development: list[str],
                        other_sets: dict[str, list[str]]) -> dict:
    """What the optimizer is about to be shown, as a record, after checking it is development-only.

    Each failure text names its scenario ("<check>: failed <scenario>: <why>"). The record lists the
    scenario ids found in the texts and the texts themselves. Raises ValueError if any text names a
    scenario of another set (validation, holdout), which would let the optimizer tune towards the
    scores that choose or report the winner."""
    for text in judge_reasoning:
        for split, names in other_sets.items():
            for name in names:
                if f"failed {name}:" in text:
                    raise ValueError(f"optimizer feedback for round {round_index} names {split} scenario "
                                     f"{name!r}; only development failures may be shown")
    ids = sorted({name for text in judge_reasoning for name in development if f"failed {name}:" in text})
    return {"round": round_index, "scenario_ids": ids, "failure_texts": list(judge_reasoning)}
