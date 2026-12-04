"""Tests for deterministic CI test sharding completeness and separation."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.select_test_shard import PINNED_HEAVY_MODULES, SERIAL_CORPUS_MODULES, select_shard

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_four_shards_are_disjoint_complete_and_exclude_serial_corpus():
    shards = [select_shard(index, 4, repo_root=REPO_ROOT) for index in range(4)]
    combined = [path for shard in shards for path in shard]
    assert len(combined) == len(set(combined)), "Duplicate test file assigned across shards"

    expected = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "tests").rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    } - SERIAL_CORPUS_MODULES
    assert set(combined) == expected
    assert not (set(combined) & SERIAL_CORPUS_MODULES)


def test_pinned_heavy_integration_suites_land_on_distinct_shards():
    shards = [set(select_shard(index, 4, repo_root=REPO_ROOT)) for index in range(4)]
    assert shards[0] == {
        "tests/portfolio_integration/test_installed_portfolio.py",
        "tests/test_select_test_shard.py",
    }
    for expected_shard, group in enumerate(PINNED_HEAVY_MODULES):
        for module in group:
            assert (REPO_ROOT / module).is_file(), f"Missing pinned module {module}"
            assert module in shards[expected_shard]
            for other in range(4):
                if other != expected_shard:
                    assert module not in shards[other]


@pytest.mark.parametrize(("index", "total"), [(-1, 4), (4, 4), (0, 0), (0, -2)])
def test_select_shard_rejects_invalid_bounds(index, total):
    with pytest.raises(ValueError):
        select_shard(index, total, repo_root=REPO_ROOT)


def test_shard_zero_retains_runnable_tests_when_integration_marker_excluded():
    shard_zero = select_shard(0, 4, repo_root=REPO_ROOT)
    assert "tests/test_select_test_shard.py" in shard_zero
    assert any(not path.startswith("tests/portfolio_integration/") for path in shard_zero)
