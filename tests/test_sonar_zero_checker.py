"""Unit tests for the internal stdlib exact-head Sonar zero maintenance gate."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "check_sonar_zero.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_sonar_zero", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sonar_zero_script_uses_stdlib_only_and_no_argparse():
    """Maintain internal stdlib-only boundary without argparse or SDK imports."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "argparse" not in imported
    assert "coleman" not in imported
    assert "click" not in imported


def test_sonar_zero_passes_on_matching_pr_head_with_zero_findings():
    """Require matching revision, OK gate, zero issues, zero hotspots, zero workarounds."""
    mod = _load_module()
    sha = "a" * 40

    def fake_fetch(url: str, _headers: dict[str, str]) -> dict[str, Any]:
        if "project_pull_requests/list" in url:
            return {"pullRequests": [{"key": "429", "commit": {"sha": sha}}]}
        if "qualitygates/project_status" in url:
            return {"projectStatus": {"status": "OK"}}
        if "issues/search" in url:
            return {"total": 0, "issues": []}
        if "hotspots/search" in url:
            return {"paging": {"total": 0}, "hotspots": []}
        raise AssertionError(f"Unexpected URL: {url}")

    code, receipt = mod.evaluate_sonar_zero(
        {"SONAR_PULL_REQUEST": "429", "SONAR_EXPECTED_REVISION": sha},
        fetcher=fake_fetch,
    )
    assert code == 0
    assert receipt["passed"] is True
    assert receipt["analyzed_revision"] == sha
    assert receipt["unresolved_issues"] == 0
    assert receipt["open_hotspots"] == 0


def test_sonar_zero_fails_closed_on_green_gate_with_unresolved_or_stale_head():
    """A green quality gate alone cannot pass when issues exist or revision is stale."""
    mod = _load_module()
    expected = "b" * 40
    stale = "c" * 40

    def fake_fetch(url: str, _headers: dict[str, str]) -> dict[str, Any]:
        if "project_analyses/search" in url:
            return {"analyses": [{"revision": stale}]}
        if "qualitygates/project_status" in url:
            return {"projectStatus": {"status": "OK"}}
        if "issueStatuses=ACCEPTED" in url:
            return {"total": 1, "issues": [{"key": "NEW-WORKAROUND-1"}]}
        if "issues/search" in url:
            return {"total": 2, "issues": [{"key": "ISS-1"}, {"key": "ISS-2"}]}
        if "hotspots/search" in url:
            return {"paging": {"total": 1}, "hotspots": [{"key": "HS-1"}]}
        raise AssertionError(f"Unexpected URL: {url}")

    code, receipt = mod.evaluate_sonar_zero(
        {"SONAR_BRANCH": "main", "SONAR_EXPECTED_REVISION": expected},
        fetcher=fake_fetch,
    )
    assert code == 1
    assert receipt["passed"] is False
    assert receipt["unresolved_issues"] == 2
    assert receipt["open_hotspots"] == 1
    assert receipt["unapproved_workarounds"] == ["NEW-WORKAROUND-1"]
    assert len(receipt["errors"]) == 4


def test_sonar_zero_preserves_explicitly_allowed_legacy_workarounds_and_rejects_bad_env(tmp_path, capsys):
    """Allowlisted legacy decisions pass while invalid environment fails with exit 2."""
    mod = _load_module()
    sha = "d" * 40

    def fake_fetch(url: str, _headers: dict[str, str]) -> dict[str, Any]:
        if "project_analyses/search" in url:
            return {"analyses": [{"revision": sha}]}
        if "qualitygates/project_status" in url:
            return {"projectStatus": {"status": "OK"}}
        if "issueStatuses=ACCEPTED" in url:
            return {"total": 1, "issues": [{"key": "LEGACY-OK"}]}
        if "issues/search" in url:
            return {"total": 0, "issues": []}
        if "hotspots/search" in url:
            return {"paging": {"total": 0}, "hotspots": []}
        raise AssertionError(f"Unexpected URL: {url}")

    code, receipt = mod.evaluate_sonar_zero(
        {"SONAR_BRANCH": "main", "SONAR_EXPECTED_REVISION": sha, "SONAR_ALLOWED_LEGACY_KEYS": "LEGACY-OK"},
        fetcher=fake_fetch,
    )
    assert code == 0
    assert receipt["passed"] is True

    bad_code = mod.main({"SONAR_PULL_REQUEST": "429", "SONAR_BRANCH": "main"})
    assert bad_code == 2
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is False

    with pytest.raises(ValueError, match="Unsupported Sonar API origin"):
        mod._http_fetch("http://example.com/api", {})

    handler = mod._NoRedirectHandler()
    with pytest.raises(ValueError, match="Refused HTTP 302 redirect"):
        handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example/steal")


def test_sonar_zero_fails_closed_on_truncated_workaround_page():
    """Fail closed when ACCEPTED/FALSE_POSITIVE total exceeds the returned page size."""
    mod = _load_module()
    sha = "e" * 40

    def fake_fetch(url: str, _headers: dict[str, str]) -> dict[str, Any]:
        if "project_analyses/search" in url:
            return {"analyses": [{"revision": sha}]}
        if "qualitygates/project_status" in url:
            return {"projectStatus": {"status": "OK"}}
        if "issueStatuses=ACCEPTED" in url:
            return {"total": 105, "issues": [{"key": "LEGACY-OK"}]}
        if "issues/search" in url:
            return {"total": 0, "issues": []}
        if "hotspots/search" in url:
            return {"paging": {"total": 0}, "hotspots": []}
        raise AssertionError(f"Unexpected URL: {url}")

    code, receipt = mod.evaluate_sonar_zero(
        {"SONAR_BRANCH": "main", "SONAR_EXPECTED_REVISION": sha, "SONAR_ALLOWED_LEGACY_KEYS": "LEGACY-OK"},
        fetcher=fake_fetch,
    )
    assert code == 1
    assert receipt["passed"] is False
    assert any("truncated" in err for err in receipt["errors"])
