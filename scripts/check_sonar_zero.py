#!/usr/bin/env python3
"""Verify exact-head zero unresolved SonarCloud findings via stdlib environment inputs.

Internal maintenance gate (no COLEMAN SDK imports, no argparse). Supports PR-scoped
or canonical main new-code verification against SonarCloud Automatic Analysis.
Fails closed on missing/pending analysis, revision mismatch, unresolved issues,
open security hotspots, or newly accepted/false-positive workarounds.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

DEFAULT_API_BASE = "https://sonarcloud.io/api"
DEFAULT_PROJECT_KEY = "jacksonpradolima_coleman4hcs"
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_DIGITS = re.compile(r"^[0-9]+$")

Fetcher = Callable[[str, Mapping[str, str]], dict[str, Any]]


class _SonarContext(NamedTuple):
    """Validated query inputs and headers for a single SonarCloud check."""

    api_base: str
    project_key: str
    pr_number: str
    branch: str
    expected_revision: str | None
    allowed_legacy: frozenset[str]
    headers: Mapping[str, str]

    @property
    def scope_params(self) -> dict[str, str]:
        """Return SonarCloud PR or branch query parameter."""
        if self.pr_number:
            return {"pullRequest": self.pr_number}
        return {"branch": self.branch}

    @property
    def scoped_search_params(self) -> dict[str, str]:
        """Return PR scope or branch new-code-period search parameters."""
        params = dict(self.scope_params)
        if not self.pr_number:
            params["inNewCodePeriod"] = "true"
        return params


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail closed on any HTTP redirect so tokens and requests never leave sonarcloud.io."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        raise ValueError(f"Refused HTTP {code} redirect to {newurl!r}")


def _http_fetch(url: str, headers: Mapping[str, str], *, timeout: float = 30.0) -> dict[str, Any]:
    """Fetch bounded UTF-8 JSON from SonarCloud over HTTPS without redirects."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "sonarcloud.io":
        raise ValueError(f"Unsupported Sonar API origin: {url!r}")
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    with opener.open(request, timeout=timeout) as response:
        payload = response.read(4 * 1024 * 1024 + 1)
    if len(payload) > 4 * 1024 * 1024:
        raise ValueError("Sonar API response exceeded 4 MiB safety limit")
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from Sonar API")
    return data


def _build_url(api_base: str, endpoint: str, params: Mapping[str, str]) -> str:
    query = urllib.parse.urlencode(sorted(params.items()))
    return f"{api_base.rstrip('/')}/{endpoint.lstrip('/')}?{query}"


def _parse_context(env: Mapping[str, str]) -> _SonarContext:
    project_key = env.get("SONAR_PROJECT_KEY", DEFAULT_PROJECT_KEY).strip() or DEFAULT_PROJECT_KEY
    api_base = env.get("SONAR_API_BASE", DEFAULT_API_BASE).strip() or DEFAULT_API_BASE
    pr_number = env.get("SONAR_PULL_REQUEST", "").strip()
    branch = env.get("SONAR_BRANCH", "").strip()
    expected_revision = env.get("SONAR_EXPECTED_REVISION", "").strip() or None
    legacy_raw = env.get("SONAR_ALLOWED_LEGACY_KEYS", "")
    allowed_legacy = frozenset(k.strip() for k in legacy_raw.split(",") if k.strip())

    if bool(pr_number) == bool(branch):
        raise ValueError("Set exactly one of SONAR_PULL_REQUEST or SONAR_BRANCH")
    if pr_number and not _DIGITS.fullmatch(pr_number):
        raise ValueError(f"Invalid SONAR_PULL_REQUEST: {pr_number!r}")
    if expected_revision and not _HEX_40.fullmatch(expected_revision.lower()):
        raise ValueError(f"SONAR_EXPECTED_REVISION must be a 40-hex commit SHA, got {expected_revision!r}")

    headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "coleman-sonar-zero-gate/1",
    }
    token = env.get("SONAR_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    return _SonarContext(
        api_base=api_base,
        project_key=project_key,
        pr_number=pr_number,
        branch=branch,
        expected_revision=expected_revision,
        allowed_legacy=allowed_legacy,
        headers=headers,
    )


def _check_pr_revision(ctx: _SonarContext, fetcher: Fetcher) -> tuple[str | None, list[str]]:
    url = _build_url(ctx.api_base, "project_pull_requests/list", {"project": ctx.project_key})
    prs = fetcher(url, ctx.headers).get("pullRequests", [])
    match = next((row for row in prs if str(row.get("key")) == ctx.pr_number), None)
    if match is None:
        return None, [f"SonarCloud pull request #{ctx.pr_number} analysis not found"]
    commit = match.get("commit") or {}
    revision = commit.get("sha") if isinstance(commit, dict) else None
    if not revision:
        return None, [f"SonarCloud pull request #{ctx.pr_number} lacks a completed commit SHA"]
    if ctx.expected_revision and revision.lower() != ctx.expected_revision.lower():
        msg = (
            f"SonarCloud PR #{ctx.pr_number} analyzed revision {revision} differs from expected {ctx.expected_revision}"
        )
        return revision, [msg]
    return revision, []


def _check_branch_revision(ctx: _SonarContext, fetcher: Fetcher) -> tuple[str | None, list[str]]:
    params = {"project": ctx.project_key, "branch": ctx.branch, "ps": "1"}
    url = _build_url(ctx.api_base, "project_analyses/search", params)
    analyses = fetcher(url, ctx.headers).get("analyses", [])
    if not analyses:
        return None, [f"No completed SonarCloud analysis found for branch {ctx.branch!r}"]
    revision = analyses[0].get("revision")
    if not revision:
        return None, [f"SonarCloud branch {ctx.branch!r} analysis lacks a recorded revision"]
    if ctx.expected_revision and revision.lower() != ctx.expected_revision.lower():
        msg = (
            f"SonarCloud branch {ctx.branch!r} analyzed revision {revision} "
            f"differs from expected {ctx.expected_revision}"
        )
        return revision, [msg]
    return revision, []


def _check_quality_gate(ctx: _SonarContext, fetcher: Fetcher) -> tuple[str | None, list[str]]:
    params = {"projectKey": ctx.project_key, **ctx.scope_params}
    url = _build_url(ctx.api_base, "qualitygates/project_status", params)
    gate_status = (fetcher(url, ctx.headers).get("projectStatus") or {}).get("status")
    if gate_status != "OK":
        return gate_status, [f"SonarCloud quality gate status is {gate_status!r}, expected 'OK'"]
    return gate_status, []


def _check_workarounds(
    ctx: _SonarContext,
    fetcher: Fetcher,
    search_scope: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    params = {
        "componentKeys": ctx.project_key,
        "issueStatuses": "ACCEPTED,FALSE_POSITIVE",
        "ps": "100",
        **search_scope,
    }
    data = fetcher(_build_url(ctx.api_base, "issues/search", params), ctx.headers)
    issues = data.get("issues", [])
    total = int(data.get("total", len(issues)))
    if total > len(issues):
        errors.append(f"SonarCloud workaround inventory truncated ({len(issues)}/{total})")
    unexpected = [str(item.get("key", "")) for item in issues if str(item.get("key", "")) not in ctx.allowed_legacy]
    if unexpected:
        errors.append(f"Found {len(unexpected)} unapproved accepted/false-positive issue(s)")
    return unexpected, errors


def _check_findings(
    ctx: _SonarContext,
    fetcher: Fetcher,
) -> tuple[int, list[str], int, list[str]]:
    errors: list[str] = []
    search_scope = ctx.scoped_search_params

    issue_params = {
        "componentKeys": ctx.project_key,
        "resolved": "false",
        "ps": "100",
        **search_scope,
    }
    unresolved_data = fetcher(_build_url(ctx.api_base, "issues/search", issue_params), ctx.headers)
    unresolved_total = int(unresolved_data.get("total", len(unresolved_data.get("issues", []))))
    if unresolved_total != 0:
        errors.append(f"Found {unresolved_total} unresolved SonarCloud issue(s)")

    unexpected_workarounds, workaround_errors = _check_workarounds(ctx, fetcher, search_scope)
    errors.extend(workaround_errors)

    hotspot_params = {
        "projectKey": ctx.project_key,
        "status": "TO_REVIEW",
        "ps": "100",
        **search_scope,
    }
    hotspot_data = fetcher(
        _build_url(ctx.api_base, "hotspots/search", hotspot_params),
        ctx.headers,
    )
    paging = hotspot_data.get("paging") or {}
    hotspot_total = int(paging.get("total", len(hotspot_data.get("hotspots", []))))
    if hotspot_total != 0:
        errors.append(f"Found {hotspot_total} unreviewed SonarCloud security hotspot(s)")

    return unresolved_total, unexpected_workarounds, hotspot_total, errors


def evaluate_sonar_zero(
    env: Mapping[str, str],
    *,
    fetcher: Fetcher = _http_fetch,
) -> tuple[int, dict[str, Any]]:
    """Evaluate exact-head zero unresolved SonarCloud findings from environment inputs."""
    ctx = _parse_context(env)
    errors: list[str] = []

    rev_checker = _check_pr_revision if ctx.pr_number else _check_branch_revision
    analyzed_revision, rev_errors = rev_checker(ctx, fetcher)
    errors.extend(rev_errors)

    gate_status, gate_errors = _check_quality_gate(ctx, fetcher)
    errors.extend(gate_errors)

    unresolved_total, unexpected_workarounds, hotspot_total, finding_errors = _check_findings(ctx, fetcher)
    errors.extend(finding_errors)

    receipt = {
        "schema_version": 1,
        "project_key": ctx.project_key,
        "scope": "pull_request" if ctx.pr_number else "branch_new_code",
        "target": ctx.pr_number or ctx.branch,
        "expected_revision": ctx.expected_revision,
        "analyzed_revision": analyzed_revision,
        "quality_gate": gate_status,
        "unresolved_issues": unresolved_total,
        "unapproved_workarounds": unexpected_workarounds,
        "open_hotspots": hotspot_total,
        "passed": not errors,
        "errors": errors,
    }
    return (0 if not errors else 1), receipt


def main(env: Mapping[str, str] | None = None) -> int:
    """Run the environment-driven Sonar zero gate and print canonical JSON."""
    active_env = os.environ if env is None else env
    try:
        code, receipt = evaluate_sonar_zero(active_env)
    except (ValueError, KeyError, OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        error_receipt = {"schema_version": 1, "passed": False, "errors": [str(exc)]}
        print(json.dumps(error_receipt, sort_keys=True))
        return 2
    rendered = json.dumps(receipt, sort_keys=True)
    receipt_path = active_env.get("SONAR_RECEIPT_PATH", "").strip()
    if receipt_path:
        target = Path(receipt_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
