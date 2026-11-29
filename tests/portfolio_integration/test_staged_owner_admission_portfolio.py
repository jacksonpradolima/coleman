"""Private staging candidates still require real complete selected admission."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import Context

import pytest

from coleman.core.primitives import fingerprint
from coleman.objectives.bindings import DefinitionBinding
from coleman.state.components import ComponentValue, _state_signature
from coleman.state.contracts import StateBinding
from coleman.state.storage_contracts import CommitIntent, CommitRequest
from examples.synthetic_portfolio import _owner, _state, model
from examples.synthetic_portfolio._state import PortfolioOwner
from examples.synthetic_portfolio.flow_contracts import ExperimentStateV2
from examples.synthetic_portfolio.task_contracts import PortfolioCheckpointV2
from tests.portfolio_integration.test_task_state_portfolio import real_layout as real_layout


@contextmanager
def _selected_reads():
    """Observe the unchanged actual selected reader without replacing it."""
    code = PortfolioCheckpointV2.from_json.__func__.__code__
    calls = []
    tool = next(index for index in (4, 3, 2, 5, 0, 1) if sys.monitoring.get_tool(index) is None)
    sys.monitoring.use_tool_id(tool, "private-portfolio-selected-reader")

    def entered(_code, _offset):
        if sys._getframe(1).f_locals["cls"] is PortfolioCheckpointV2:
            calls.append("actual-complete-selected-reader")

    try:
        sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, entered)
        sys.monitoring.set_local_events(tool, code, sys.monitoring.events.PY_START)
        yield calls
    finally:
        sys.monitoring.free_tool_id(tool)


def _original_owner(layout, store):
    """Use the actual private factory and unchanged complete restore boundary."""
    selected = layout.binding
    owner = selected.new_owner()
    assert type(owner) is _state._StagedPortfolioOwner
    assert type(owner).restore_state is PortfolioOwner.restore_state
    owner.restore_state(layout.checkpoint(store))
    return selected, owner


@pytest.mark.parametrize("phase", ["virgin", "emitted", "feedback_ready"])
def test_private_candidate_preserves_every_typed_field_through_actual_component_admission(real_layout, phase):
    layout, store = real_layout
    selected, owner = _original_owner(layout, store)
    if phase != "virgin":
        owner.experiment.step(0)
        owner.experiment.step(1)
        if phase == "feedback_ready":
            owner.experiment.apply_feedback(2)

    candidate = owner.export_state()
    assert type(candidate) is PortfolioCheckpointV2
    assert type(candidate.binding) is StateBinding
    assert type(candidate.source) is DefinitionBinding
    assert candidate.binding is owner._initial.binding
    assert candidate.source is owner._initial.source
    assert candidate.rows is owner._initial.rows
    assert (candidate.experiment.ready_observation is not None) == (phase == "feedback_ready")

    # This is the actual admission boundary, not a supplied validation witness.
    with _selected_reads() as readers:
        admitted = ComponentValue(selected.codec, candidate)
    assert readers == ["actual-complete-selected-reader"]
    encoded = selected.codec.encode(admitted.value)
    decoded = selected.codec.decode(encoded.content)
    assert _state_signature(candidate) == _state_signature(decoded)
    assert decoded.to_json().encode() == encoded.content

    # An unchanged public owner independently audits the same complete state.
    public = PortfolioOwner(layout.initial)
    public.restore_state(decoded)
    expected = public.export_state()
    assert _state_signature(candidate) == _state_signature(expected)
    assert expected.to_json().encode() == encoded.content
    assert public.experiment.export_normalized_state().to_json() == decoded.experiment.to_json()
    assert public.experiment.export_state().to_json() == decoded.experiment.to_legacy().to_json()
    assert layout.checkpoint(store).experiment.next_index == 0  # Local capture is never an ACK.


@pytest.mark.parametrize("damage", ["future", "nonfinite"])
def test_public_owner_and_normalized_exports_still_audit_private_inner_capture(real_layout, monkeypatch, damage):
    layout, store = real_layout
    owner = PortfolioOwner(layout.initial)
    owner.restore_state(layout.checkpoint(store))
    owner.experiment.step(0)
    original = owner.experiment._capture_normalized_state()
    changed = original.model_copy(update={"schema_version": 3} if damage == "future" else {"strength": float("nan")})
    head = store.read_head()
    # Inject malformed input at the private assembly boundary only. Both real
    # public enclosing validators still execute without any replacement codec.
    with monkeypatch.context() as patch:
        patch.setattr(owner.experiment, "_capture_normalized_state", lambda: changed)
        with pytest.raises(ValueError):
            owner.export_state()
        with pytest.raises(ValueError):
            owner.experiment.export_normalized_state()
    assert owner.export_state().experiment.next_index == 1
    assert store.read_head() == head


@pytest.mark.parametrize("refuses", [False, True])
def test_private_factory_preserves_customized_public_export_hook(real_layout, monkeypatch, refuses):
    layout, store = real_layout
    selected, owner = _original_owner(layout, store)
    original = PortfolioOwner.export_state
    calls = []

    def customized(current):
        calls.append(current)
        if refuses:
            raise LookupError("Actual customized owner export refused")
        return original(current)

    with monkeypatch.context() as patch:
        patch.setattr(PortfolioOwner, "export_state", customized)
        if refuses:
            with pytest.raises(LookupError, match="Actual customized"):
                owner.export_state()
        else:
            candidate = owner.export_state()
            assert selected.codec.decode(selected.codec.encode(candidate).content).to_json() == candidate.to_json()
    assert calls == [owner]


def _poison_staged_owner(owner, damage):
    """Alter real staged fields after valid restore, before actual codec export."""
    if damage == "outer_future":
        owner._initial = owner._initial.model_copy(update={"schema_version": 3})
    elif damage == "nested_future":
        period = owner.experiment.periods[0].model_copy(update={"schema_version": 3})
        owner.experiment.periods = (period,)
    elif damage == "nonfinite":
        owner.experiment.strength = float("nan")
    elif damage == "typed_header":
        # Semantically similar JSON does not authorize losing a typed field.
        owner._initial = owner._initial.model_copy(update={"binding": owner._initial.binding.model_dump()})
    else:
        assert damage == "foreign_binding"
        changed = owner._initial.binding.model_copy(update={"owner": model.ref("foreign-staging-owner")})
        owner._initial = owner._initial.model_copy(update={"binding": changed})


@pytest.mark.parametrize("damage", ["outer_future", "nested_future", "nonfinite", "typed_header", "foreign_binding"])
def test_real_commit_refuses_invalid_private_candidate_before_a_new_ack(real_layout, damage):
    layout, store = real_layout
    selected = layout.binding
    before = store.read_head()
    assert before is not None
    original = layout.checkpoint(store).to_json()
    request = CommitRequest(
        schema_version=1,
        expected=before,
        intent=CommitIntent(
            schema_version=1,
            generation=before.generation + 1,
            kind="transition",
            content_fingerprint=fingerprint({"actual-staged-admission-regression": damage}),
        ),
    )
    bodies = []

    def observe(stage):
        owner = stage.owner(selected)
        assert type(owner) is _state._StagedPortfolioOwner
        owner.experiment.step(0)
        bodies.append("actual-original-period")
        _poison_staged_owner(owner, damage)

    with pytest.raises((ValueError, TypeError)):
        store.commit_transition(request, (selected,), observe, compatibility=layout.context.preparation.compatibility)
    assert bodies == ["actual-original-period"]
    assert store.read_head() == before
    assert layout.checkpoint(store).to_json() == original
    assert not (layout.context.artifact_directory / "coordinate-result.json").exists()


def test_private_factory_inherits_full_restore_refusal_without_changing_live_math(real_layout):
    layout, store = real_layout
    selected, owner = _original_owner(layout, store)
    owner.experiment.step(0)
    original = selected.codec.encode(owner.export_state()).content
    checkpoint = selected.codec.decode(original)
    malformed = checkpoint.model_copy(
        update={"experiment": checkpoint.experiment.model_copy(update={"schema_version": 3})}
    )
    with pytest.raises(ValueError):
        owner.restore_state(malformed)
    assert selected.codec.encode(owner.export_state()).content == original
    assert layout.checkpoint(store).experiment.next_index == 0


def test_actual_retained_transition_never_repeats_original_private_owner_work(real_layout):
    layout, store = real_layout
    selected = layout.binding
    before = store.read_head()
    assert before is not None
    request = CommitRequest(
        schema_version=1,
        expected=before,
        intent=CommitIntent(
            schema_version=1,
            generation=before.generation + 1,
            kind="transition",
            content_fingerprint=fingerprint({"actual-staged-admission-regression": "retained-original-period"}),
        ),
    )
    bodies = []

    def observe(stage):
        owner = stage.owner(selected)
        assert type(owner) is _state._StagedPortfolioOwner
        owner.experiment.step(0)
        bodies.append("actual-original-period")

    accepted = store.commit_transition(
        request, (selected,), observe, compatibility=layout.context.preparation.compatibility
    )
    original = layout.checkpoint(store).to_json()

    def forbidden(_stage):
        pytest.fail("An actual retained command must not execute a private owner body again")

    retained = store.commit_transition(
        request, (selected,), forbidden, compatibility=layout.context.preparation.compatibility
    )
    assert accepted.status == "new"
    assert retained.status == "retained"
    assert accepted.accepted_head == retained.accepted_head == retained.current_head == store.read_head()
    assert bodies == ["actual-original-period"]
    assert layout.checkpoint(store).to_json() == original
    assert layout.checkpoint(store).experiment.next_index == 1


@pytest.mark.parametrize("phase", ["virgin", "emitted", "feedback_ready"])
def test_fresh_context_reboxes_only_ridge_and_keeps_real_admission_before_ack(real_layout, phase):
    """An equivalent generic wrapper changes no original field or ACK boundary."""
    layout, store = real_layout
    before = store.read_head()
    assert before is not None
    original = layout.checkpoint(store).to_json()

    def fresh_context():
        selected, owner = _original_owner(layout, store)
        if phase != "virgin":
            owner.experiment.step(0)
            owner.experiment.step(1)
            if phase == "feedback_ready":
                owner.experiment.apply_feedback(2)
        raw = owner.experiment._capture_normalized_state()
        declared = ExperimentStateV2.model_fields["ridge"].annotation
        assert type(raw.ridge) is not declared
        represented = _owner._ridge_representation(raw.ridge)
        assert type(represented) is declared
        for field in ("schema_version", "binding", "payload"):
            assert getattr(represented, field) is getattr(raw.ridge, field)
        assert _owner._ridge_representation(represented) is represented
        candidate = owner.export_state()
        assert type(candidate.experiment.ridge) is declared
        assert candidate.binding is owner._initial.binding
        assert candidate.source is owner._initial.source
        assert candidate.rows is owner._initial.rows
        with _selected_reads() as reads:
            admitted = ComponentValue(selected.codec, candidate)
        assert reads == ["actual-complete-selected-reader"]
        encoded = selected.codec.encode(admitted.value)
        decoded = selected.codec.decode(encoded.content)
        assert _state_signature(candidate) == _state_signature(decoded)
        public = PortfolioOwner(layout.initial)
        public.restore_state(decoded)
        assert public.export_state().to_json().encode() == encoded.content
        assert store.read_head() == before
        assert layout.checkpoint(store).to_json() == original
        request = CommitRequest(
            schema_version=1,
            expected=before,
            intent=CommitIntent(
                schema_version=1,
                generation=before.generation + 1,
                kind="transition",
                content_fingerprint=fingerprint({"actual-fresh-context-ridge": phase}),
            ),
        )
        accepted = store.commit_transition(
            request,
            (selected,),
            lambda stage: stage.owner(selected).restore_state(decoded),
            compatibility=layout.context.preparation.compatibility,
        )
        assert accepted.status == "new"
        assert layout.checkpoint(store).to_json().encode() == encoded.content
        return accepted.current_head

    with ThreadPoolExecutor(max_workers=1) as executor:
        after = executor.submit(Context().run, fresh_context).result(timeout=60)
    assert after != before
    assert store.read_head() == after


@pytest.mark.parametrize("damage", ["outer_future", "nested_future", "nonfinite", "typed_header", "foreign_binding"])
def test_fresh_context_preserves_existing_poison_refusal_before_real_ack(real_layout, damage):
    """Generic reboxing cannot normalize any malformed non-ridge field."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(
            Context().run, test_real_commit_refuses_invalid_private_candidate_before_a_new_ack, real_layout, damage
        ).result(timeout=60)


@pytest.mark.parametrize("damage", ["version", "binding", "payload", "stored_extra", "declared_extra", "other_profile"])
def test_fresh_context_ridge_rebox_preserves_malformed_fields_and_extra_wrappers(real_layout, monkeypatch, damage):
    """Only generic identity is translated; malformed child evidence stays raw."""
    layout, store = real_layout
    before = store.read_head()
    assert before is not None
    original = layout.checkpoint(store).to_json()

    def fresh_context():
        selected = layout.binding
        request = CommitRequest(
            schema_version=1,
            expected=before,
            intent=CommitIntent(
                schema_version=1,
                generation=before.generation + 1,
                kind="transition",
                content_fingerprint=fingerprint({"actual-fresh-context-ridge-poison": damage}),
            ),
        )
        with monkeypatch.context() as patch:

            def observe(stage):
                owner = stage.owner(selected)
                owner.experiment.step(0)
                raw = owner.experiment._capture_normalized_state()
                ridge = raw.ridge
                if damage == "version":
                    changed = ridge.model_copy(update={"schema_version": 3})
                elif damage == "binding":
                    changed = ridge.model_copy(update={"binding": ridge.binding.model_dump()})
                elif damage == "payload":
                    changed = ridge.model_copy(
                        update={"payload": ridge.payload.model_copy(update={"schema_version": 3})}
                    )
                elif damage == "stored_extra":
                    changed = ridge.model_copy(update={"unrecorded_evidence": 19})
                elif damage == "declared_extra":
                    base = type(ridge)

                    class ExtendedRidge(base):
                        extra_evidence: int = 19

                    changed = ExtendedRidge.model_validate(ridge.model_dump(mode="python"))
                else:
                    assert damage == "other_profile"
                    changed = raw.references[0].state
                represented = _owner._ridge_representation(changed)
                if damage in {"stored_extra", "declared_extra", "other_profile"}:
                    assert represented is changed
                else:
                    for field in ("schema_version", "binding", "payload"):
                        assert getattr(represented, field) is getattr(changed, field)
                poisoned = raw.model_copy(update={"ridge": changed})
                patch.setattr(owner.experiment, "_capture_normalized_state", lambda: poisoned)

            with pytest.raises((ValueError, TypeError)):
                store.commit_transition(
                    request, (selected,), observe, compatibility=layout.context.preparation.compatibility
                )
        assert store.read_head() == before
        assert layout.checkpoint(store).to_json() == original
        assert not (layout.context.artifact_directory / "coordinate-result.json").exists()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(Context().run, fresh_context).result(timeout=60)
