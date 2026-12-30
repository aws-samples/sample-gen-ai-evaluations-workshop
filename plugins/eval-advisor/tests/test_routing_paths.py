#!/usr/bin/env python3
"""Check that every workshop path named in references/module-routing.md exists.

Run from anywhere: python3 plugins/eval-advisor/tests/test_routing_paths.py
Also collected by pytest (test_routing_paths_exist). No third-party dependencies.

shortcut: only backticked tokens that look like paths are checked, and the "Not yet on main"
section is skipped on purpose. Upgrade to a full curriculum cross-check if the table drifts again.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PLUGIN = HERE.parents[1]
REPO = HERE.parents[3]
ROUTING = PLUGIN / "skills" / "eval-advisor" / "references" / "module-routing.md"
PATH_HINT = re.compile(r"(/|\.md$|\.ipynb$|\.json$)")


def routing_paths() -> list[str]:
    paths: list[str] = []
    skip = False
    for line in ROUTING.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            skip = line.lstrip("# ").strip().lower() == "not yet on main"
        if skip:
            continue
        for token in re.findall(r"`([^`]+)`", line):
            if PATH_HINT.search(token):
                paths.append(token)
    return sorted(set(paths))


def missing_paths() -> list[str]:
    return [p for p in routing_paths() if not (REPO / p).exists()]


def test_routing_paths_exist() -> None:
    assert routing_paths(), "no paths found in module-routing.md"
    assert missing_paths() == []


if __name__ == "__main__":
    found = routing_paths()
    bad = missing_paths()
    print(f"checked {len(found)} paths from {ROUTING.relative_to(REPO)}")
    for p in bad:
        print(f"  MISSING: {p}")
    sys.exit(1 if bad else 0)
