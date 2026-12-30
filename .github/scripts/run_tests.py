"""Find and run every module's offline unit tests. Needs no AWS credentials.

Usage, from the repository root:

    python .github/scripts/run_tests.py

A test suite is any directory named tests that holds test_*.py files (see CONTRIBUTING.md,
"Unit tests (optional)"). For each suite, in sorted order, this script installs <suite>/requirements.txt
when it exists, then runs `python -m pytest -q <suite>` from the suite's parent directory, so a
module's pytest.ini applies. When that parent is a Python package (it has __init__.py), the
script runs from the first directory above it that is not, so imports such as
`from harbor_env import ...` resolve. pytest exit code 5 (no tests collected) counts as a pass.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = {".git", "node_modules", "datasets"}


def suites() -> list[Path]:
    found = []
    for path in ROOT.rglob("tests"):
        parts = path.relative_to(ROOT).parts
        if SKIP_PARTS.intersection(parts) or any(p.startswith(".") for p in parts):
            continue
        if path.is_dir() and any(path.glob("test_*.py")):
            found.append(path)
    return sorted(found, key=lambda p: p.relative_to(ROOT).as_posix())


def run_dir(suite: Path) -> Path:
    cwd = suite.parent
    while (cwd / "__init__.py").exists() and cwd != ROOT:
        cwd = cwd.parent
    return cwd


def main() -> int:
    results = []
    for suite in suites():
        rel = suite.relative_to(ROOT).as_posix()
        print(f"::group::{rel}", flush=True)
        ok = True
        requirements = suite / "requirements.txt"
        if requirements.exists():
            install = [sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)]
            ok = subprocess.run(install).returncode == 0
        if ok:
            cwd = run_dir(suite)
            pytest = [sys.executable, "-m", "pytest", "-q", str(suite.relative_to(cwd))]
            code = subprocess.run(pytest, cwd=cwd).returncode
            ok = code in (0, 5)
        print("::endgroup::", flush=True)
        print(f"{'PASS' if ok else 'FAIL'} {rel}", flush=True)
        results.append((ok, rel))

    failed = [rel for ok, rel in results if not ok]
    print(f"\n{len(results) - len(failed)} of {len(results)} test suite(s) passed")
    for rel in failed:
        print(f"::error::tests failed in {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
