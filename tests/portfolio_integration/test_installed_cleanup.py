"""Failure-only cleanup uses real scoped task metadata and kernel ownership."""

from __future__ import annotations

import builtins
import importlib.util
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from coleman.application import execution_lifecycle as lifecycle
from coleman.application.baseline_lock import baseline_lock
from coleman.application.execution_views import changed
from coleman.application.tasks import TaskService
from coleman.tasks.contracts import TaskJobRecord
from tests.portfolio_integration import installed_driver
from tests.portfolio_integration import test_installed_portfolio as installed_tests
from tests.tasks.test_lifecycle import _retain
from tests.tasks.test_storage_records import _native, _plans, _task


@pytest.fixture
def copied_driver(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    path = outside / "driver.py"
    shutil.copyfile(Path(installed_driver.__file__), path)
    spec = importlib.util.spec_from_file_location("owned_cleanup_driver", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(outside=outside, module=module)


def _owned_task(copied_driver):
    native, plan = _plans()
    root = copied_driver.outside / "task-owned"
    service = TaskService(root)
    job = _retain(service.store, plan, _task(plan, owner=service.owner, job_id="owned-task"))
    assert isinstance(job, TaskJobRecord)
    return root, service, job, native, plan


@pytest.mark.parametrize("state", ["queued", "awaiting_evaluation"])
def test_cleanup_cancels_only_its_owned_task_and_retains_other_metadata(copied_driver, state):
    root, service, job, native, plan = _owned_task(copied_driver)
    if state != "queued":
        with service.store.transaction() as connection:
            service.store.save_record(connection, changed(job, state=state))
    foreign = _retain(service.store, plan, _task(plan, owner="another-owner", job_id="foreign-task"))
    native_job = _retain(service.store, native, _native(native, owner=service.owner))
    result = copied_driver.module._cleanup_owned_jobs(root)
    assert result["all_released"]
    assert [row["job_id"] for row in result["jobs"]] == [job.job_id]
    assert result["jobs"][0]["cancel_requested"] == (state == "queued")
    assert result["jobs"][0]["before_status"]["job"]["state"] == state
    assert result["jobs"][0]["last_status"]["job"]["state"] == (
        "cancelled" if state == "queued" else "awaiting_evaluation"
    )
    with closing(service.store.connect()) as connection:
        records = {row.job_id: row for row in service.store.records(connection)}
    assert records[foreign.job_id].to_json() == foreign.to_json()
    assert records[native_job.job_id].to_json() == native_job.to_json()


def test_cleanup_observes_real_active_kernel_ownership_until_cancelled_release(copied_driver):
    root, service, job, _native_plan, _task_plan = _owned_task(copied_driver)
    ready, stop = Event(), Event()

    def active_owner():
        with baseline_lock(root / "locks" / f"{job.job_id}.lock"):
            with service.store.transaction() as connection:
                service.store.save_record(connection, changed(job, state="running", invocations=1))
            ready.set()
            deadline = time.monotonic() + 3
            while not stop.is_set() and time.monotonic() < deadline:
                with closing(service.store.connect()) as connection:
                    current = lifecycle.owned_record(service.store, connection, job.job_id, service.owner)
                if current.state == "cancelled":
                    return
                stop.wait(0.005)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(active_owner)
        try:
            assert ready.wait(2)
            result = copied_driver.module._cleanup_owned_jobs(root)
        finally:
            stop.set()
        future.result(timeout=2)
    assert result["all_released"]
    record = result["jobs"][0]
    assert record["before_status"]["worker_active"]
    assert record["before_status"]["job"]["state"] == "running"
    assert record["cancel_requested"]
    assert not record["last_status"]["worker_active"]
    assert service.status(job.job_id).job.state == "cancelled"


def test_completed_job_and_retained_artifact_are_not_cancelled_or_deleted(copied_driver, monkeypatch):
    root, service, job, _native_plan, _task_plan = _owned_task(copied_driver)
    completed = changed(
        job,
        state="completed",
        completed_coordinates=job.total_coordinates,
        result_digest="sha256:" + "9" * 64,
    )
    with service.store.transaction() as connection:
        service.store.save_record(connection, completed)
    artifact = root / "jobs" / job.job_id / "complete.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"retained completed-artifact bytes")

    def forbidden_cancel(*_args, **_kwargs):
        raise AssertionError("Completed evidence must not be cancelled")

    monkeypatch.setattr(TaskService, "cancel", forbidden_cancel)
    result = copied_driver.module._cleanup_owned_jobs(root)
    assert result["all_released"]
    assert not result["jobs"][0]["cancel_requested"]
    assert service.status(job.job_id).job.to_json() == completed.to_json()
    assert artifact.read_bytes() == b"retained completed-artifact bytes"


def test_cleanup_refuses_a_workspace_outside_its_copied_driver_scope(copied_driver, tmp_path):
    unrelated = tmp_path / "unrelated"
    with pytest.raises(ValueError, match="isolated child workspace"):
        copied_driver.module._cleanup_owned_jobs(unrelated)
    assert not unrelated.exists()


def test_cleanup_uses_only_metadata_without_requesting_a_provider_or_optional_transport(copied_driver, monkeypatch):
    root, _service, _job, _native_plan, _task_plan = _owned_task(copied_driver)
    original_import = builtins.__import__
    forbidden = ("coleman_synthetic_portfolio", "examples.synthetic_portfolio", "mcp", "numpy", "pyarrow")

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
            raise AssertionError("Cleanup imported a provider or optional runtime: " + name)
        return original_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as boundary:
        boundary.setattr(builtins, "__import__", guarded)
        result = copied_driver.module._cleanup_owned_jobs(root)
    assert result["all_released"]


@pytest.mark.parametrize("failure", ["timeout", "failure"])
def test_parent_failure_keeps_the_original_exception_when_cleanup_also_fails(copied_driver, monkeypatch, failure):
    original = (
        subprocess.TimeoutExpired(["actual-driver"], 180) if failure == "timeout" else AssertionError("driver failed")
    )
    captured = []

    def failing_driver(arguments, _environment, _cwd):
        captured.append(arguments)
        raise original

    def failing_cleanup(arguments, **options):
        assert options["timeout"] == 15
        assert arguments[-2] == "cleanup"
        raise subprocess.TimeoutExpired(arguments, options["timeout"])

    monkeypatch.setattr(installed_tests, "command", failing_driver)
    monkeypatch.setattr(installed_driver.subprocess, "run", failing_cleanup)
    installed = {
        "virtual": copied_driver.outside / "selected-wheel-image",
        "outside": copied_driver.outside,
        "environment": {},
    }
    with pytest.raises(type(original)) as caught:
        installed_tests.invoke(installed, "task")
    assert caught.value is original
    assert "Owned test job cleanup failed: TimeoutExpired" in "\n".join(getattr(original, "__notes__", ()))
    assert captured[0][-2] == "task"
    assert Path(captured[0][-1]).parent == copied_driver.outside
    assert Path(captured[0][-1]).is_dir()


def test_completed_parent_invocations_retain_distinct_workspaces_without_cleanup(copied_driver, monkeypatch):
    roots = []

    def completed_driver(arguments, _environment, _cwd):
        roots.append(Path(arguments[-1]))
        return '{"complete":true}'

    def forbidden_cleanup(*_args, **_kwargs):
        raise AssertionError("A successful invocation must not run cleanup")

    monkeypatch.setattr(installed_tests, "command", completed_driver)
    monkeypatch.setattr(installed_tests, "_cleanup_after_failure", forbidden_cleanup)
    installed = {"virtual": copied_driver.outside / "image", "outside": copied_driver.outside, "environment": {}}
    assert installed_tests.invoke(installed, "task") == {"complete": True}
    assert installed_tests.invoke(installed, "task") == {"complete": True}
    assert roots[0] != roots[1]
    assert all(root.is_dir() for root in roots)


def test_wait_failure_retains_last_actual_typed_status_without_extending_the_fence(copied_driver, monkeypatch):
    _root, service, job, _native_plan, _task_plan = _owned_task(copied_driver)
    instants = iter((0.0, 1.0, 121.0))
    monkeypatch.setattr(
        copied_driver.module, "time", SimpleNamespace(monotonic=lambda: next(instants), sleep=lambda _seconds: None)
    )
    with pytest.raises(TimeoutError, match="original120-second fence") as caught:
        copied_driver.module._wait(service, job.job_id)
    note = next(note for note in caught.value.__notes__ if note.startswith("Last observed typed task status:"))
    assert '"job_id":"owned-task"' in note
    assert '"state":"queued"' in note
