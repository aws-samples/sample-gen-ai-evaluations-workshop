"""Build the alternative harness's code package (a zip for AgentCore Runtime) for linux/arm64.

    python agent_alt/build_zip.py            # writes agent_alt/build/agent_alt.zip

Nothing the zip contains is committed to the repository. At build time this script
  1. downloads the pinned packages in requirements.txt as linux/arm64 wheels (including the harness's
     binary) with pip, for the Runtime's Python version, whatever machine you build on;
  2. drops the helper programs of the harness's binary package that the agent does not use;
  3. copies the app's own files (this folder plus the shared files from agent/);
  4. writes the zip with Unix permission bits kept: the binary and the `opentelemetry-instrument`
     script must stay executable, or the Runtime fails to start them.
It checks the result against the Runtime's code package limits (250 MB zipped, 750 MB unzipped) and fails if over.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent / "agent"
BUILD = HERE / "build"
ZIP_PATH = BUILD / "agent_alt.zip"
PYTHON_VERSION = "3.12"           # runtimeVersion PYTHON_3_12
PLATFORMS = ("manylinux2014_aarch64", "manylinux_2_17_aarch64", "manylinux_2_28_aarch64")
MAX_ZIPPED, MAX_UNZIPPED = 250 * 1024 * 1024, 750 * 1024 * 1024
OWN_FILES = [HERE / n for n in ("alt_runtime_app.py", "session.py", "signing_relay.py", "travel_mcp_server.py", "otel_emit.py")]
SHARED_FILES = [AGENT_DIR / n for n in ("travel_tools.py", "payload.py", "gateway_client.py")]
KEEP_IN_BINARY_DIR = {"codex"}    # the other programs in that folder are not used by this app
MUST_BE_EXECUTABLE = ("codex_cli_bin/bin/codex", "bin/opentelemetry-instrument")


def needs_build() -> bool:
    """True when there is no zip yet or a source file is newer than it."""
    if not ZIP_PATH.exists():
        return True
    return any(p.stat().st_mtime > ZIP_PATH.stat().st_mtime for p in OWN_FILES + SHARED_FILES + [HERE / "requirements.txt"])


def install_dependencies(target: Path) -> None:
    command = [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target), "--python-version", PYTHON_VERSION,
               "--only-binary=:all:", "--requirement", str(HERE / "requirements.txt")]
    for platform in PLATFORMS:
        command += ["--platform", platform]
    print("Downloading linux/arm64 packages (the harness binary is about 170 MB; a few minutes the first time) ...", flush=True)
    subprocess.run(command, check=True)


def prune(package_dir: Path) -> None:
    for pycache in package_dir.rglob("__pycache__"):
        shutil.rmtree(pycache, ignore_errors=True)
    binary_dir = package_dir / "codex_cli_bin" / "bin"
    for extra in binary_dir.iterdir():
        if extra.name not in KEEP_IN_BINARY_DIR:
            extra.unlink()


def write_zip(package_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo.from_file(path, path.relative_to(package_dir).as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                mode = 0o755 if os.access(path, os.X_OK) else 0o644
                info.external_attr = (stat.S_IFREG | mode) << 16
                z.writestr(info, path.read_bytes(), compresslevel=6)


def main() -> None:
    package = BUILD / "package"
    shutil.rmtree(package, ignore_errors=True)
    package.mkdir(parents=True)
    install_dependencies(package)
    prune(package)
    for source in OWN_FILES + SHARED_FILES:
        shutil.copy2(source, package / source.name)
    for relative in MUST_BE_EXECUTABLE:   # pip keeps the bits from the wheel; make sure, then check the zip too
        (package / relative).chmod(0o755)
    write_zip(package, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        for relative in MUST_BE_EXECUTABLE:
            if not (z.getinfo(relative).external_attr >> 16) & 0o111:
                sys.exit(f"{relative} lost its executable bit in the zip")
        unzipped = sum(i.file_size for i in z.infolist())
    zipped = ZIP_PATH.stat().st_size
    print(f"{ZIP_PATH}: {zipped / 2**20:.0f} MiB zipped (limit {MAX_ZIPPED // 2**20}), {unzipped / 2**20:.0f} MiB unzipped (limit {MAX_UNZIPPED // 2**20})")
    if zipped > MAX_ZIPPED or unzipped > MAX_UNZIPPED:
        sys.exit("The package is over the Runtime's code package limits.")


if __name__ == "__main__":
    main()
