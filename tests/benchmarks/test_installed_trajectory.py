"""Noneditable installed-wheel E2E execution for cross-domain trajectory benchmarks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from coleman.benchmarks.trajectory import TrajectoryReport

ROOT = Path(__file__).parents[2]


def _run(args: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, env=env, check=True, capture_output=True, text=True, timeout=240)


def test_installed_base_wheel_runs_cross_domain_trajectory_benchmarks_outside_checkout(tmp_path):
    uv = shutil.which("uv")
    assert uv is not None
    env = {**os.environ, "UV_LINK_MODE": "copy", "UV_NO_PROGRESS": "1"}
    dist = tmp_path / "dist"
    _run([uv, "build", "--out-dir", str(dist)], ROOT, env)
    venv = tmp_path / "installed"
    _run([uv, "venv", str(venv), "--python", sys.executable], tmp_path, env)
    python = venv / "bin/python"
    wheel = next(dist.glob("*.whl"))
    _run([uv, "pip", "install", "--python", str(python), str(wheel)], tmp_path, env)

    outside = tmp_path / "outside"
    outside.mkdir()
    script = (
        "import json\n"
        "from pathlib import Path\n"
        "import coleman\n"
        "from coleman.artifacts import ArtifactWriter\n"
        "from coleman.benchmarks.trajectory import (\n"
        "    TrajectoryReport, default_trajectory_manifest,\n"
        "    publish_trajectory_report, run_trajectory_benchmarks,\n"
        ")\n"
        "manifest = default_trajectory_manifest()\n"
        "report = run_trajectory_benchmarks(manifest)\n"
        "path = publish_trajectory_report(report, ArtifactWriter(Path.cwd() / 'artifacts'))\n"
        "restored = TrajectoryReport.from_json(path.read_bytes())\n"
        "assert restored.mathematical_identity == report.mathematical_identity\n"
        "print(json.dumps({\n"
        "    'coleman_file': str(Path(coleman.__file__).resolve()),\n"
        "    'status': report.status,\n"
        "    'math_id': report.mathematical_identity,\n"
        "    'artifact': str(path),\n"
        "    'families': len(report.family_outcomes),\n"
        "    'ledger': len(report.manifest.expansion_ledger.families),\n"
        "}))\n"
    )
    out1 = json.loads(_run([str(python), "-c", script], outside, env).stdout.strip().splitlines()[-1])
    out2 = json.loads(_run([str(python), "-c", script], outside, env).stdout.strip().splitlines()[-1])

    assert Path(out1["coleman_file"]).is_relative_to(venv)
    assert not outside.is_relative_to(ROOT)
    assert out1["status"] == "complete"
    assert out1["families"] == 6
    assert out1["ledger"] == 18
    assert out1["math_id"] == out2["math_id"]

    loaded = TrajectoryReport.from_json(Path(out1["artifact"]).read_bytes())
    assert loaded.overall_statuses.mechanics == "passed"
    assert loaded.overall_statuses.compatibility == "passed"
    assert loaded.overall_statuses.operational == "passed"
    assert loaded.overall_statuses.empirical_efficacy == "not_qualified"
