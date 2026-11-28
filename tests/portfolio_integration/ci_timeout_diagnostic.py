"""Retain isolated post-failure observations without changing qualification."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def run_diagnostic(command: list[str], root: Path, directory: Path, *, timeout: float = 1200) -> int:
    """Run a supplemental child with separate coverage, reports and failures.

    Parameters
    ----------
    command : list of str
        Trusted fixed argument vector; no shell or request-selected executable.
    root : pathlib.Path
        Source checkout used as the child's working directory.
    directory : pathlib.Path
        Fresh diagnostic directory. Existing evidence is never overwritten.
    timeout : float, optional
        Supplemental wall seconds, default1200. Original per-test limits remain.

    Returns
    -------
    int
        Actual subprocess return code (negative for a POSIX signal), or124 for
        the separate diagnostic time limit.

    Raises
    ------
    FileExistsError, OSError
        Evidence already exists or the child/log cannot be created.

    Notes
    -----
    This is not a complete test run or a replacement for a failed primary gate.
    The coverage database is isolated; the caller supplies separate report
    paths. Missing phase files remain missing. A successful diagnostic does not
    change the primary job outcome.
    """
    directory.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, "COVERAGE_FILE": str(directory / ".coverage")}
    started = time.monotonic()
    timed_out = False
    log = directory / "pytest.log"
    try:
        with log.open("x", encoding="utf-8") as output:
            result = subprocess.run(
                command,
                cwd=root,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        code = result.returncode
    except subprocess.TimeoutExpired:
        timed_out, code = True, 124
    finally:
        if log.exists():
            print(log.read_text(encoding="utf-8"), end="", flush=True)
    (directory / "outcome.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "qualification": False,
                "command": command,
                "exit_code": code,
                "diagnostic_timed_out": timed_out,
                "elapsed_seconds": time.monotonic() - started,
                "coverage_file": environment["COVERAGE_FILE"],
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return code


def main() -> int:
    """Observe the unchanged installed flows after primary Linux failure.

    Returns
    -------
    int
        Supplemental pytest status, without changing any qualification result.

    Notes
    -----
    Requires the workflow's locked environment and RUNNER_TEMP. No environment
    dump, provider replacement, extra serial phase or resource-limit change is
    performed. The original four loadfile workers and test deadlines remain.
    """
    root = Path(__file__).absolute().parents[2]
    directory = Path(os.environ["RUNNER_TEMP"]) / "coleman-timeout-diagnostic"
    if directory.exists():
        raise FileExistsError("Existing supplemental evidence must remain intact")
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-n",
        "4",
        "--dist=loadfile",
        "tests/portfolio_integration/test_installed_portfolio.py",
        "--cov=coleman",
        "--cov-branch",
        "--cov-fail-under=0",
        "--cov-report=xml:" + str(directory / "coverage.xml"),
        "--junitxml=" + str(directory / "tests.xml"),
        "--basetemp=" + str(directory / "pytest"),
        "-o",
        "junit_family=legacy",
    ]
    print("Supplemental failure diagnostic only; primary qualification remains failed.", flush=True)
    metadata = {
        "schema_version": 1,
        "qualification": False,
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "tree": subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=root, text=True).strip(),
        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root)),
        "python": sys.version,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "load_average": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "cgroup": {
            name: path.read_text(encoding="utf-8").strip() if path.is_file() else None
            for name, path in (
                ("cpu_quota_and_period_us", Path("/sys/fs/cgroup/cpu.max")),
                ("memory_max_bytes", Path("/sys/fs/cgroup/memory.max")),
            )
        },
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in (
                "pyproject.toml",
                "uv.lock",
                "coleman/core/_wire.py",
                "coleman/state/components.py",
                "tests/portfolio_integration/installed_driver.py",
                "tests/portfolio_integration/test_installed_portfolio.py",
            )
        },
    }
    print(json.dumps(metadata, sort_keys=True), flush=True)
    code = run_diagnostic(command, root, directory)
    (directory / "environment.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
