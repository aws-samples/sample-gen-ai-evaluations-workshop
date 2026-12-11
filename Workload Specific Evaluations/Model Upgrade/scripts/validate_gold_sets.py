"""Check the gold scenario files before spending anything on a run.

    python scripts/validate_gold_sets.py              # strict by default: a near-duplicate of the holdout fails
    GOLD_VALIDATOR_WARN_ONLY=1 python scripts/validate_gold_sets.py   # opt out: every near-duplicate is a warning

Checks, over data/gold_development.jsonl, gold_validation.jsonl and gold_holdout.jsonl:
  1. every line is JSON with the required keys (`name`, `input`, `expected_assertion`, `metadata`);
  2. scenario names are unique across all sets;
  3. every `expected_assertion` is a non-empty string;
  4. no two scenarios in DIFFERENT sets are near-duplicates. A scenario is reduced to its opening
     message, pass rule and user goal, with digits and capitalised words (place and person names,
     sentence starts, airport codes) removed; two scenarios whose reduced text has a
     difflib similarity ratio above NEAR_DUPLICATE_THRESHOLD are reported. A holdout that only swaps
     the city of a validation scenario is not a new test, and this is what catches it.

Checks 1 to 3 always fail the run (exit 1). Check 4 is an ERROR by default for any pair that involves the
holdout (a holdout that repeats a development or validation scenario is not held out). A pair of development
and validation scenarios is reported as a WARNING: the committed development and validation sets are city
swaps of each other, which weakens validation as an independent check but is not changed here.
GOLD_VALIDATOR_WARN_ONLY=1 turns every near-duplicate into a warning.
"""
from __future__ import annotations

import difflib
import itertools
import json
import os
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SPLITS = ("development", "validation", "holdout")
REQUIRED_KEYS = ("name", "input", "expected_assertion", "metadata")
# Chosen from the committed sets: scenarios that differ only in city, date and name score 0.94 to 1.00;
# across the 300 cross-set pairs the median is 0.08 and the highest pair below 0.85 is 0.77.
NEAR_DUPLICATE_THRESHOLD = 0.85
# A near-duplicate pair that involves one of these sets is an error. The committed development and validation
# sets share templates, so only the holdout is strict today. Once the validation set is rewritten, set this to
# SPLITS: any near-duplicate across any two sets then fails the check.
STRICT_SETS = ("holdout",)

_CAPITALISED = re.compile(r"\b[A-Z][A-Za-z]*\b")
_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Lower-cased text without digits, capitalised words or placeholders like {today+9}."""
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = _DIGITS.sub(" ", text)
    text = _CAPITALISED.sub(" ", text)
    return _SPACE.sub(" ", text.lower()).strip()


def fingerprint(scenario: dict) -> str:
    return normalise(" ".join(str(scenario.get(k, "")) for k in ("input", "expected_assertion", "user_goal")))


def load(data_dir: Path = DATA) -> tuple[dict[str, list[dict]], list[str]]:
    """({split: scenarios}, errors) from the three gold files."""
    sets: dict[str, list[dict]] = {}
    errors: list[str] = []
    for split in SPLITS:
        path = data_dir / f"gold_{split}.jsonl"
        rows = []
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"{path.name}:{n}: not valid JSON ({e})")
        sets[split] = rows
    return sets, errors


def check_schema(sets: dict[str, list[dict]]) -> list[str]:
    errors, seen = [], {}
    for split, rows in sets.items():
        for i, row in enumerate(rows):
            where = f"{split}[{i}] {row.get('name', '?')!r}"
            missing = [k for k in REQUIRED_KEYS if k not in row]
            if missing:
                errors.append(f"{where}: missing key(s) {', '.join(missing)}")
            assertion = row.get("expected_assertion")
            if not isinstance(assertion, str) or not assertion.strip():
                errors.append(f"{where}: expected_assertion is empty")
            name = row.get("name")
            if name in seen:
                errors.append(f"{where}: name also used in {seen[name]}")
            seen.setdefault(name, split)
    return errors


def near_duplicates(sets: dict[str, list[dict]], threshold: float = NEAR_DUPLICATE_THRESHOLD) -> list[tuple]:
    """[(ratio, (split_a, name_a), (split_b, name_b))] for pairs in different sets above `threshold`."""
    prints = [(split, row.get("name", "?"), fingerprint(row)) for split, rows in sets.items() for row in rows]
    pairs = []
    for (sa, na, fa), (sb, nb, fb) in itertools.combinations(prints, 2):
        if sa == sb:
            continue
        ratio = difflib.SequenceMatcher(None, fa, fb).ratio()
        if ratio > threshold:
            pairs.append((round(ratio, 3), (sa, na), (sb, nb)))
    return sorted(pairs, reverse=True)


def main() -> int:
    sets, errors = load()
    errors += check_schema(sets)
    for e in errors:
        print("ERROR  ", e)
    pairs = near_duplicates(sets)
    warn_only = os.environ.get("GOLD_VALIDATOR_WARN_ONLY") == "1"
    failing = 0
    for ratio, a, b in pairs:
        is_error = not warn_only and (a[0] in STRICT_SETS or b[0] in STRICT_SETS)
        failing += is_error
        known = "" if is_error or a[0] in STRICT_SETS or b[0] in STRICT_SETS else "  [known, unchanged: development and validation share templates]"
        print(f"{'ERROR  ' if is_error else 'WARNING'} near-duplicate across sets ({ratio:.2f} > {NEAR_DUPLICATE_THRESHOLD}): "
              f"{a[0]}/{a[1]}  ~  {b[0]}/{b[1]}{known}")
    total = sum(len(r) for r in sets.values())
    print(f"{total} scenarios in {len(sets)} sets: {len(errors)} error(s), {len(pairs)} near-duplicate pair(s), "
          f"{failing} of them an error"
          + (" (GOLD_VALIDATOR_WARN_ONLY=1: warnings only)" if warn_only else ""))
    return 1 if errors or failing else 0


if __name__ == "__main__":
    sys.exit(main())
