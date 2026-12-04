#!/usr/bin/env python3
"""Select a deterministic, disjoint shard of pytest files for parallel CI runners.

Keeps the two original serial installed-corpus modules excluded for the final
serial coverage-completion phase and places the heaviest integration modules on
separate shards so they do not contend for the same runner's CPUs.
"""

from __future__ import annotations

import sys
from pathlib import Path

SERIAL_CORPUS_MODULES: frozenset[str] = frozenset(
    {
        "tests/corpus/test_installed_public_ci.py",
        "tests/corpus/test_installed_westermo.py",
    }
)

# Pin the heaviest integration suites to distinct shards so each gets its own
# 4-vCPU runner under --cov --cov-branch without competing against the others.
PINNED_HEAVY_MODULES: tuple[tuple[str, ...], ...] = (
    (
        "tests/portfolio_integration/test_installed_portfolio.py",
        # Keep one tiny non-integration unit module on shard 0 so
        # `-m "not integration"` runs never exit 5 (zero collected tests)
        # while adding <0.2s and zero contention to test_installed_portfolio.py.
        "tests/test_select_test_shard.py",
    ),
    ("tests/learning/test_collection.py",),
    ("tests/registry/test_installed.py",),
    (
        "tests/corpus/test_admission_families.py",
        "tests/continuous_integration/test_installed.py",
    ),
)


def _discover_test_files(tests_root: Path, repo_root: Path) -> list[str]:
    """Return all sorted relative test file paths excluding serial corpus modules."""
    paths: list[str] = []
    for candidate in sorted(tests_root.rglob("*.py")):
        name = candidate.name
        if not (name.startswith("test_") or name.endswith("_test.py")):
            continue
        rel = candidate.relative_to(repo_root).as_posix()
        if rel in SERIAL_CORPUS_MODULES:
            continue
        paths.append(rel)
    return paths


def select_shard(
    shard_index: int,
    total_shards: int,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Return the sorted list of test files assigned to ``shard_index``."""
    if total_shards <= 0:
        raise ValueError(f"total_shards must be positive, got {total_shards}")
    if not 0 <= shard_index < total_shards:
        raise ValueError(f"shard_index must be in [0, {total_shards - 1}], got {shard_index}")

    root = (repo_root or Path.cwd()).resolve()
    all_files = _discover_test_files(root / "tests", root)
    present = set(all_files)

    buckets: list[list[str]] = [[] for _ in range(total_shards)]
    pinned: set[str] = set()
    for group_idx, modules in enumerate(PINNED_HEAVY_MODULES):
        target_bucket = group_idx % total_shards
        for module in modules:
            if module in present:
                buckets[target_bucket].append(module)
                pinned.add(module)

    remaining = [path for path in all_files if path not in pinned]
    if total_shards >= 2:
        # Keep shard 0 dedicated to test_installed_portfolio.py so its
        # 180s subprocess integration fences never contend with other workers.
        for idx, path in enumerate(remaining):
            buckets[1 + (idx % (total_shards - 1))].append(path)
    else:
        buckets[0].extend(remaining)

    return sorted(buckets[shard_index])


def main(argv: list[str] | None = None) -> int:
    """Print selected test file paths (one per line) for the requested shard."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("Usage: select_test_shard.py <shard_index> <total_shards>")
    shard_index = int(args[0])
    total_shards = int(args[1])
    for path in select_shard(shard_index, total_shards):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
