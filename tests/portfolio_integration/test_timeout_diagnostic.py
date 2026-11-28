"""Supplemental observations cannot overwrite or reinterpret primary evidence."""

import json
import sys

import pytest

from tests.portfolio_integration.ci_timeout_diagnostic import run_diagnostic


@pytest.mark.parametrize("code", [0, 3])
def test_actual_child_status_and_separate_coverage_preserve_primary_files(tmp_path, code):
    primary = tmp_path / "primary"
    primary.mkdir()
    for name in (".coverage", "coverage.xml", "junit.xml"):
        (primary / name).write_bytes(b"original failed qualification")
    directory = tmp_path / "diagnostic"
    program = (
        "import json,os,sys;"
        "print(json.dumps({'coverage':os.environ['COVERAGE_FILE']}));"
        "raise SystemExit(int(sys.argv[1]))"
    )
    command = [sys.executable, "-I", "-B", "-c", program, str(code)]
    result = run_diagnostic(command, primary, directory, timeout=5)
    assert result == code
    observed = json.loads((directory / "outcome.json").read_text())
    assert observed["qualification"] is False
    assert observed["exit_code"] == code
    assert observed["diagnostic_timed_out"] is False
    child = json.loads((directory / "pytest.log").read_text())
    assert child["coverage"] == str(directory / ".coverage")
    for name in (".coverage", "coverage.xml", "junit.xml"):
        assert (primary / name).read_bytes() == b"original failed qualification"


def test_diagnostic_deadline_is_failure_and_does_not_replace_primary_evidence(tmp_path):
    primary = tmp_path / "primary"
    primary.mkdir()
    report = primary / "junit.xml"
    report.write_bytes(b"original timeout")
    directory = tmp_path / "diagnostic"
    command = [sys.executable, "-I", "-B", "-c", "import time;time.sleep(2)"]
    assert run_diagnostic(command, primary, directory, timeout=0.05) == 124
    observed = json.loads((directory / "outcome.json").read_text())
    assert observed["qualification"] is False
    assert observed["diagnostic_timed_out"] is True
    assert report.read_bytes() == b"original timeout"


def test_existing_diagnostic_evidence_is_never_reused_or_overwritten(tmp_path):
    directory = tmp_path / "diagnostic"
    directory.mkdir()
    retained = directory / "outcome.json"
    retained.write_bytes(b"retained negative evidence")
    command = [sys.executable, "-I", "-B", "-c", "raise AssertionError('must not start')"]
    with pytest.raises(FileExistsError):
        run_diagnostic(command, tmp_path, directory)
    assert retained.read_bytes() == b"retained negative evidence"
