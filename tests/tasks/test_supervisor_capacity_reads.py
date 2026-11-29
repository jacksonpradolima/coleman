"""Real scheduler reservations are read when admitting work, without poll caches.

SQLite readers, approval checks and kernel ownership are real. Only detached
spawn is replaced; duplicating its actual descriptor retains worker ownership.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, closing

import pytest

from coleman.application import execution_lifecycle as lifecycle
from coleman.application import workflow_supervisor as supervision
from coleman.application.baseline_lock import baseline_lock
from coleman.application.execution_bootstrap import bind_host, profile_observed
from coleman.application.execution_views import changed
from coleman.application.workflow_ownership import worker_active
from coleman.application.workflow_store import WorkflowStore
from coleman.tasks.contracts import TaskFrontier, TaskPlan
from coleman.tasks.identity import HostBootstrapProfile
from coleman.workflows.lifecycle import HostPolicy
from tests.tasks.test_storage_records import FIXTURES, _native, _plans, _task

MIB = 1024**2


def _plan(family, memory):
    """Revalidate a complete fixture plan with an explicit memory reservation."""
    native, task = _plans()
    selected = task if family == "task" else native
    data = selected.model_dump(mode="python")
    limits = data["limits"] if family == "task" else data["request"]["limits"]
    limits["max_memory_bytes"] = memory * MIB
    return type(selected).model_validate(data)


def _store(root, *, running=4, memory=512):
    """Register an actual immutable host profile and the shared capacity policy."""
    store = WorkflowStore(root, HostPolicy(schema_version=1, max_running=running, max_active_memory_bytes=memory * MIB))
    profile = HostBootstrapProfile.from_json((FIXTURES / "bootstrap.json").read_bytes())
    bind_host(store, profile, None)
    return store, profile


def _retain(store, plan, name, *, state="queued"):
    """Admit a real record and retain any declared active task frontier."""
    constructor = _task if isinstance(plan, TaskPlan) else _native
    record = constructor(plan, job_id=name, request_id=name + "-request")
    lifecycle.save_plan(store, plan, record.owner)
    record = lifecycle.admit_record(store, plan, record)
    if state != "queued":
        updates = {"state": state, "invocations": 1}
        if isinstance(plan, TaskPlan):
            coordinate = plan.coordinates[0]
            updates.update(
                attempts=1,
                current_coordinate=coordinate.fingerprint,
                frontier=TaskFrontier(profile=coordinate.target.profile, coordinate=coordinate.reference, position=1),
            )
        record = changed(record, **updates)
        with store.transaction() as connection:
            store.save_record(connection, record)
    return record


def _records(store):
    """Read actual retained records without interpreting a provider checkpoint."""
    with closing(store.connect()) as connection:
        return store.records(connection)


def _request(store, generation):
    """Retain a real bounded generation awaiting this scheduler transaction."""
    with store.transaction() as connection:
        supervision._save_progress(
            connection,
            supervision._SupervisionProgress(schema_version=1, requested=generation, observed=generation - 1),
        )


def _observed(store, profile, generation):
    """Require committed progress and the exact actually supplied approval."""
    with closing(store.connect()) as connection:
        progress = supervision._progress(connection)
        assert progress.requested == progress.observed == generation
        assert profile_observed(connection, profile, generation)


def _plan_reads(store, monkeypatch):
    """Observe real SQL plan reads without substituting the selected reader."""
    reads = []
    connect = store.connect

    def observe(statement):
        if statement.startswith("SELECT payload FROM plans WHERE id="):
            reads.append(statement)

    def actual_connection(**kwargs):
        connection = connect(**kwargs)
        connection.set_trace_callback(observe)
        return connection

    monkeypatch.setattr(store, "connect", actual_connection)
    return reads


@pytest.mark.parametrize("family", ("native", "task"))
@pytest.mark.parametrize("state", ("running", "cancelled"))
def test_no_queue_keeps_live_ownership_and_ack_without_reading_unused_plans(tmp_path, monkeypatch, family, state):
    store, profile = _store(tmp_path)
    plan = _plan(family, 128)
    original = _retain(store, plan, "active", state=state)
    _request(store, 3)
    reads = _plan_reads(store, monkeypatch)
    with baseline_lock(tmp_path / "locks" / "active.lock"):
        assert supervision._schedule(store, -1, bootstrap_profile=profile)
        assert reads == []
        assert worker_active(tmp_path, original.job_id)
        assert _records(store) == (original,)
        _observed(store, profile, 3)


@pytest.mark.parametrize("active_family", ("native", "task"))
@pytest.mark.parametrize("queued_family", ("native", "task"))
def test_full_running_slot_retains_queue_validation_without_active_plan_scan(
    tmp_path, monkeypatch, active_family, queued_family
):
    store, profile = _store(tmp_path, running=1)
    active_plan, queued_plan = _plan(active_family, 256), _plan(queued_family, 128)
    active = _retain(store, active_plan, "active", state="running")
    queued = _retain(store, queued_plan, "queued")
    _request(store, 4)
    reads = _plan_reads(store, monkeypatch)
    with baseline_lock(tmp_path / "locks" / "active.lock"):
        assert supervision._schedule(store, -1, bootstrap_profile=profile)
        assert all(active.plan_id not in statement for statement in reads)
        assert bool(reads) == (queued_family == "task")
        assert all(queued.plan_id in statement for statement in reads)
        assert _records(store) == (active, queued)
        assert worker_active(tmp_path, active.job_id)
        assert not worker_active(tmp_path, queued.job_id)
        _observed(store, profile, 4)


@pytest.mark.parametrize("cancelled_family", ("native", "task"))
@pytest.mark.parametrize("queued_family", ("native", "task"))
def test_each_admission_poll_recounts_live_cancelled_memory_and_new_claims(
    tmp_path, monkeypatch, cancelled_family, queued_family
):
    store, profile = _store(tmp_path, memory=384)
    other_family = "task" if cancelled_family == "native" else "native"
    cancelled_plan, running_plan = _plan(cancelled_family, 128), _plan(other_family, 256)
    queued_plan = _plan(queued_family, 64)
    cancelled = _retain(store, cancelled_plan, "cancelled", state="cancelled")
    running = _retain(store, running_plan, "running", state="running")
    queued = tuple(_retain(store, queued_plan, "queued-" + str(index)) for index in range(3))
    reads = _plan_reads(store, monkeypatch)
    spawned = []
    with ExitStack() as owners:
        owners.enter_context(baseline_lock(tmp_path / "locks" / "running.lock"))

        def retain_spawn(root, descriptor, job_id, bootstrap_profile):
            assert root == tmp_path
            assert bootstrap_profile == profile
            owners.callback(os.close, os.dup(descriptor))
            spawned.append(job_id)

        monkeypatch.setattr(supervision, "_spawn_owned_worker", retain_spawn)
        with baseline_lock(tmp_path / "locks" / "cancelled.lock"):
            for generation in (5, 6):
                _request(store, generation)
                reads.clear()
                assert supervision._schedule(store, -1, bootstrap_profile=profile)
                assert sum(cancelled.plan_id in statement for statement in reads) == 1
                assert sum(running.plan_id in statement for statement in reads) == 1
                assert _records(store) == (cancelled, running, *queued)
                assert spawned == []
                _observed(store, profile, generation)
        # A real released kernel owner removes128MiB; two new64MiB claims fit
        # exactly beside the still-owned256MiB worker. A third would exceed384.
        _request(store, 7)
        reads.clear()
        assert supervision._schedule(store, -1, bootstrap_profile=profile)
        assert all(cancelled.plan_id not in statement for statement in reads)
        assert sum(running.plan_id in statement for statement in reads) == 1
        assert spawned == [queued[0].job_id, queued[1].job_id]
        actual = _records(store)
        assert actual[:2] == (cancelled, running)
        assert [job.state for job in actual[2:]] == ["running", "running", "queued"]
        assert [job.invocations for job in actual[2:]] == [1, 1, 0]
        assert all(worker_active(tmp_path, job.job_id) for job in actual[1:4])
        assert not worker_active(tmp_path, actual[4].job_id)
        _observed(store, profile, 7)


@pytest.mark.parametrize("approval", ("missing", "different"))
def test_full_slot_does_not_bypass_current_queued_task_approval(tmp_path, monkeypatch, approval):
    store, profile = _store(tmp_path, running=1)
    active_plan, queued_plan = _plan("native", 256), _plan("task", 128)
    active = _retain(store, active_plan, "active", state="running")
    queued = _retain(store, queued_plan, "queued")
    _request(store, 8)
    current = None
    if approval == "different":
        data = profile.model_dump(mode="python")
        data["reference"]["version"] = "unapproved"
        current = HostBootstrapProfile.model_validate(data)
    reads = _plan_reads(store, monkeypatch)
    with baseline_lock(tmp_path / "locks" / "active.lock"):
        with pytest.raises(ValueError, match="matching explicit current host bootstrap"):
            supervision._schedule(store, -1, bootstrap_profile=current)
        assert reads == []
        assert _records(store) == (active, queued)
        assert worker_active(tmp_path, active.job_id)
        with closing(store.connect()) as connection:
            progress = supervision._progress(connection)
            assert (progress.requested, progress.observed) == (8, 7)
            assert not profile_observed(connection, profile, 8)


@pytest.mark.parametrize("active_family", ("native", "task"))
def test_queued_admission_still_reads_and_rejects_a_changed_live_plan(tmp_path, monkeypatch, active_family):
    store, profile = _store(tmp_path)
    active_plan, queued_plan = _plan(active_family, 128), _plan("native", 64)
    active = _retain(store, active_plan, "active", state="running")
    queued = _retain(store, queued_plan, "queued")
    changed_plan = _plan(active_family, 256)
    with store.transaction() as connection:
        connection.execute("UPDATE plans SET payload=? WHERE id=?", (changed_plan.to_json(), active.plan_id))
    _request(store, 9)
    reads = _plan_reads(store, monkeypatch)
    with baseline_lock(tmp_path / "locks" / "active.lock"):
        with pytest.raises(ValueError, match="Saved plan identity mismatch"):
            supervision._schedule(store, -1, bootstrap_profile=profile)
        assert any(active.plan_id in statement for statement in reads)
        assert _records(store) == (active, queued)
        assert worker_active(tmp_path, active.job_id)
        assert not worker_active(tmp_path, queued.job_id)
        with closing(store.connect()) as connection:
            progress = supervision._progress(connection)
            assert (progress.requested, progress.observed) == (9, 8)
