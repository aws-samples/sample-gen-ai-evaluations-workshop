"""Load the gold scenarios, split by hand into three sets with three jobs.

    development  -> tuning. The optimizer sees these failures and the judge's reasons.
    validation   -> choosing. Candidates are compared here; the optimizer never sees it.
    holdout      -> the final answer. Run once, on the locked winning prompt.

Each set is its own file under data/, so the optimizer code can only ever open the
development file. Dates are written relative to today (`{today+14}`) so scenarios never
go stale; `load_gold` fills them in as YYYY-MM-DD.
"""
from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path

SPLITS = ("development", "validation", "holdout")
_DATA = Path(__file__).resolve().parent / "data"
_PLACEHOLDER = re.compile(r"\{today\+(\d+)\}")


def _fill_dates(value, today: date):
    """Replace every `{today+N}` in strings (recursively) with an ISO date."""
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda m: (today + timedelta(days=int(m.group(1)))).isoformat(), value)
    if isinstance(value, list):
        return [_fill_dates(v, today) for v in value]
    if isinstance(value, dict):
        return {k: _fill_dates(v, today) for k, v in value.items()}
    return value


def load_gold(split: str, today: date | None = None) -> list[dict]:
    """Return the scenarios in one set, with dates filled in relative to `today`."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    today = today or date.today()
    path = _DATA / f"gold_{split}.jsonl"
    return [_fill_dates(json.loads(line), today) for line in path.read_text().splitlines() if line.strip()]
