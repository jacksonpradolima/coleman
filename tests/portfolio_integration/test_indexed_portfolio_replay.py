"""Closed provider metadata retains complete public replay reconstruction.

The principal portfolio host and replay engine are real. Monitoring observes
actual validators; explicit custom-hook cases verify their original fallback.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import FunctionType
from typing import cast

import pytest
from pydantic import ValidationError

from coleman.core.decisions import ExecutedDecision
from coleman.core.primitives import fingerprint
from coleman.replay import revisions
from coleman.replay.codec import read_continuation
from coleman.replay.contracts import ReplayState
from coleman.replay.revisions import _drain_producers
from examples.synthetic_portfolio import _indexed_replay as indexed
from examples.synthetic_portfolio import model
from examples.synthetic_portfolio import replay as provider
from tests.core.test_graph_builtin_dispatch import _calls


def _start(host_type=provider.PortfolioReplayHost):
    """Construct the real closed host and its original explicit replay policy."""
    host = host_type(source_fingerprint=fingerprint([list(row) for row in model.PRICE_ROWS]))
    replay = indexed._PortfolioReplay(
        host,
        provider.ReplayPolicy(
            schema_version=1,
            stream=provider.TASK,
            lineage=model.ref("portfolio-replay-lineage"),
            parent=None,
            source=provider.SOURCE,
            capability=host.capability,
            delivery="synchronous",
            specialists=False,
        ),
        state_type=host.state_type,
        state_codec=provider.CODEC,
    )
    replay.admit_history(provider.source_history())
    return host, replay


@pytest.fixture(scope="module")
def real_frontiers():
    """Retain actual virgin, pending and applied-ready public continuations."""
    host, replay = _start()
    virgin = replay.export_continuation()
    first = replay.emit(replay.prepare(provider.opportunity(replay, 0)), execution="offline_identity_v1")
    pending = replay.export_continuation()
    event = provider.feedback(first, model.PRICE_ROWS[1])
    replay.admit_feedback((event,))
    at = model.START + timedelta(days=1)
    replay.advance(eligible_through=at, apply_at=at)
    ready = replay.export_continuation()
    assert host.experiment.ridge.export_state().payload.sample_count == 1
    return virgin, pending, ready


@pytest.mark.parametrize("frontier", (0, 1, 2))
def test_every_private_admission_writer_and_fingerprint_reconstructs_current_fields(real_frontiers, frontier):
    """Actual complete indexed reconstruction runs anew at every boundary."""
    public = real_frontiers[frontier].state
    with _calls(revisions._validate_complete_state, revisions._feedback_index) as calls:
        candidate = indexed._IndexedPortfolioReplayState.model_validate(public.model_dump(mode="python"))
        wire = candidate.to_json()
        digest = candidate.fingerprint
    assert calls["_validate_complete_state"] == 3
    assert calls["_feedback_index"] == 3
    assert wire == public.to_json() == ReplayState.from_json(wire).to_json()
    independent = json.dumps(
        candidate.model_dump(mode="json"), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    assert wire == independent
    assert digest == "sha256:" + hashlib.sha256(independent.encode()).hexdigest() == public.fingerprint
    assert type(candidate.model_copy()) is indexed._IndexedPortfolioReplayState
    assert not candidate.__pydantic_private__


@pytest.mark.parametrize("through_json", (False, True))
def test_actual_cold_restore_readmits_private_metadata_and_continues_the_same_next_decision(
    real_frontiers, through_json
):
    """Full public reader/restore precedes indexed admission and real suffix."""
    saved = real_frontiers[2]
    if through_json:
        saved = read_continuation(saved.to_json(), state_type=provider.PortfolioReplayState)
    host = provider.PortfolioReplayHost(source_fingerprint=saved.host_state.experiment.tape_fingerprint)
    selected = host.state_type.model_validate(saved.host_state.model_dump(mode="python"))
    # The exact dynamic host-state codec is selected by this fresh owner, never
    # by a serialized class name. Keep the same public admission as resume().
    continuation_type = cast(
        type[provider.ReplayContinuation[provider.PortfolioReplayState]],
        provider.ReplayContinuation.__class_getitem__(host.state_type),
    )
    envelope = continuation_type(schema_version=1, state=saved.state, host_state=selected)
    restored = indexed._PortfolioReplay.from_continuation(
        host, envelope, state_type=host.state_type, state_codec=provider.CODEC
    )
    assert type(restored.state) is indexed._IndexedPortfolioReplayState
    assert restored.export_continuation().to_json() == saved.to_json()
    assert type(restored.export_continuation().state) is ReplayState
    next_record = restored.emit(restored.prepare(provider.opportunity(restored, 1)), execution="offline_identity_v1")
    assert next_record.executed.proposal.request.round == 1
    assert type(restored.state) is indexed._IndexedPortfolioReplayState
    assert host.experiment.ridge.export_state().payload.sample_count == 1


@pytest.mark.parametrize("route", ("dict", "copy", "construct"))
def test_future_version_and_nonfinite_nested_content_cannot_reuse_prior_admission(real_frontiers, route):
    """No old metadata object, copy or unchecked instance acts as a witness."""
    original = indexed._IndexedPortfolioReplayState.model_validate(real_frontiers[1].state.model_dump(mode="python"))
    for updates in ({"schema_version": 2}, {"host_fingerprint": "sha256:invalid"}):
        candidate = original.model_dump(mode="python") | updates
        if route == "copy":
            candidate = original.model_copy(update=updates)
        elif route == "construct":
            candidate = indexed._IndexedPortfolioReplayState.model_construct(**candidate)
        with pytest.raises(ValidationError):
            indexed._IndexedPortfolioReplayState.model_validate(candidate)
    document = json.loads(original.to_json())
    document["decisions"][0]["executed"]["proposal"]["action"]["values"][0]["value"] = float("nan")
    with pytest.raises((ValueError, TypeError)):
        indexed._IndexedPortfolioReplayState.from_json(json.dumps(document))


def test_multiple_invalid_invariants_preserve_original_primary_refusal(real_frontiers):
    """An eager index cannot replace the original causal-order diagnostic."""
    raw = real_frontiers[2].state.model_dump(mode="python")
    first = real_frontiers[2].state.decisions[0]
    raw["decisions"] = (first.model_copy(update={"sequence": 99}),)
    existing = real_frontiers[2].state.feedback[0]
    forked = existing.model_copy(
        update={"batch": existing.batch.model_copy(update={"revision_id": "other-root", "supersedes": None})}
    )
    raw["feedback"] = (*raw["feedback"], forked)
    failures = []
    for state_type in (ReplayState, indexed._IndexedPortfolioReplayState):
        with pytest.raises(ValidationError) as caught:
            state_type.model_validate(raw)
        failures.append(caught.value.errors(include_input=False, include_context=False))
    assert failures[0] == failures[1]
    assert "causal sequences" in failures[0][0]["msg"]


def test_changed_actual_drain_helper_selects_original_route_before_indexed_callbacks(real_frontiers, monkeypatch):
    """Custom helper events retain actual original order and multiplicity."""
    raw = real_frontiers[2].state.model_dump(mode="python")
    original = revisions._drain_producers
    events = []

    def observed(state, drain):
        events.append((drain.sequence, state.decision_count))
        return original(state, drain)

    monkeypatch.setattr(revisions, "_drain_producers", observed)
    ReplayState.model_validate(raw)
    expected = tuple(events)
    assert expected
    events.clear()
    with _calls(revisions._feedback_index) as calls:
        indexed._IndexedPortfolioReplayState.model_validate(raw)
    assert calls["_feedback_index"] == 0
    assert tuple(events) == expected


def test_in_place_actual_drain_code_keeps_the_original_callback_trace(real_frontiers, monkeypatch):
    """An unchanged function identity cannot conceal a new instrumented body."""
    raw = real_frontiers[2].state.model_dump(mode="python")
    original = revisions._drain_producers
    delegate = FunctionType(
        original.__code__, original.__globals__, argdefs=original.__defaults__, closure=original.__closure__
    )
    events = []

    def observed(state, drain):
        _drain_producers.__dict__["_review_events"].append((drain.sequence, state.decision_count))
        return _drain_producers.__dict__["_review_original"](state, drain)

    monkeypatch.setattr(original, "_review_events", events, raising=False)
    monkeypatch.setattr(original, "_review_original", delegate, raising=False)
    monkeypatch.setattr(original, "__code__", observed.__code__)
    assert revisions._drain_producers is original
    assert all(
        len(vars(owner)) == len(namespace) and all(vars(owner).get(name) is member for name, member in namespace)
        for owner, namespace in indexed._NAMESPACES
    )
    assert not indexed._stock_dispatch()
    ReplayState.model_validate(raw)
    expected = tuple(events)
    assert expected
    events.clear()
    with _calls(revisions._feedback_index) as calls:
        indexed._IndexedPortfolioReplayState.model_validate(raw)
    assert calls["_feedback_index"] == 0
    assert tuple(events) == expected


@pytest.mark.parametrize("changed", ("defaults", "keyword_defaults", "keyword_member"))
def test_in_place_default_dispatch_changes_select_the_original_path(monkeypatch, changed):
    """Function identities do not replace code/default dispatch identities."""
    assert indexed._stock_dispatch()
    if changed == "defaults":
        selected = cast(FunctionType, vars(json.encoder)["_make_iterencode"])
        assert selected.__defaults__
        monkeypatch.setattr(selected, "__defaults__", tuple(list(selected.__defaults__)))
    else:
        selected = cast(FunctionType, revisions._validate_complete_state)
        keywords = selected.__kwdefaults__
        assert keywords is not None
        assert keywords == {"indexed": False}
        if changed == "keyword_defaults":
            monkeypatch.setattr(selected, "__kwdefaults__", dict(keywords))
        else:
            monkeypatch.setitem(keywords, "indexed", True)
    assert not indexed._stock_dispatch()


@pytest.mark.parametrize("accessor", ("ordinary", "static", "class", "get", "set", "delete"))
def test_function_dispatch_unwraps_each_stock_descriptor_accessor(monkeypatch, accessor):
    """Every actual Python accessor is checked without invoking descriptors."""

    def ordinary(*_arguments):
        return None

    def changed(*_arguments):
        return None

    namespace = (
        ("ordinary", ordinary),
        ("static", staticmethod(ordinary)),
        ("class", classmethod(ordinary)),
        ("get", property(ordinary)),
        ("set", property(fset=ordinary)),
        ("delete", property(fdel=ordinary)),
    )
    selected = next(row for row in namespace if row[0] == accessor)
    snapshot = indexed._function_dispatch((selected,))
    assert len(snapshot) == 1
    assert snapshot[0][0] is ordinary
    assert indexed._stock_functions(snapshot)
    monkeypatch.setattr(ordinary, "__code__", changed.__code__)
    assert not indexed._stock_functions(snapshot)


def test_changed_nested_fingerprint_method_keeps_original_callback_trace(real_frontiers, monkeypatch):
    """An exact host alone cannot authorize fewer custom nested writer calls."""
    raw = real_frontiers[2].state.model_dump(mode="python")
    original = ExecutedDecision.fingerprint.fget
    assert original is not None
    events = []

    def observed(value):
        events.append(value.proposal.request.round)
        return original(value)

    monkeypatch.setattr(ExecutedDecision, "fingerprint", property(observed))
    ReplayState.model_validate(raw)
    expected = tuple(events)
    events.clear()
    with _calls(revisions._feedback_index) as calls:
        indexed._IndexedPortfolioReplayState.model_validate(raw)
    assert expected
    assert tuple(events) == expected
    assert calls["_feedback_index"] == 0


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        (json.JSONEncoder, "encode"),
        (json.JSONEncoder, "iterencode"),
        (json.JSONDecoder, "decode"),
        (json.JSONDecoder, "raw_decode"),
        (vars(json)["_default_encoder"], "encode"),
        (vars(json)["_default_decoder"], "decode"),
        (vars(json)["_default_decoder"], "scan_once"),
    ],
)
def test_changed_json_dispatch_uses_legacy_reconstruction_before_index(real_frontiers, monkeypatch, owner, name):
    """Class and default-instance hooks cannot hide behind module identities."""
    raw = real_frontiers[2].state.model_dump(mode="python")
    original = getattr(owner, name)
    events = []

    def observed(*arguments, **keywords):
        events.append(name)
        return original(*arguments, **keywords)

    monkeypatch.setattr(owner, name, observed)
    assert not indexed._stock_dispatch()
    ReplayState.model_validate(raw)
    expected = tuple(events)
    events.clear()
    with _calls(revisions._feedback_index) as calls:
        indexed._IndexedPortfolioReplayState.model_validate(raw)
    assert calls["_feedback_index"] == 0
    assert tuple(events) == expected
    if owner is not vars(json)["_default_encoder"]:
        assert expected  # The complete reconstruction really invokes this hook.


def test_changed_private_model_writer_falls_back_before_its_callback(real_frontiers, monkeypatch):
    """New private type methods retain their actual invoked writer behavior."""
    state = indexed._IndexedPortfolioReplayState.model_validate(real_frontiers[2].state.model_dump(mode="python"))
    original = indexed._IndexedPortfolioReplayState.model_dump
    events = []

    def observed(value, *arguments, **keywords):
        events.append(keywords.get("mode"))
        return original(value, *arguments, **keywords)

    monkeypatch.setattr(indexed._IndexedPortfolioReplayState, "model_dump", observed)
    assert not indexed._stock_dispatch()
    with _calls(revisions._feedback_index) as calls:
        state.to_json()
    assert calls["_feedback_index"] == 0
    assert events == ["json"]


def test_custom_metadata_subclass_and_timestamp_forms_do_not_select_the_index(real_frontiers):
    """Unchecked custom forms cannot claim the closed stock representation."""

    class CustomState(indexed._IndexedPortfolioReplayState):
        """A new metadata type retains the original complete validator."""

    with _calls(revisions._feedback_index) as calls:
        CustomState.model_validate(real_frontiers[2].state.model_dump(mode="python"))
    assert calls["_feedback_index"] == 0

    class CustomTime(datetime):
        """A subclass may have custom clock hooks; it is outside the profile."""

    stock = indexed._IndexedPortfolioReplayState.model_validate(real_frontiers[2].state.model_dump(mode="python"))
    custom = CustomTime(2024, 1, 1, tzinfo=UTC)
    assert not indexed._closed_state(stock.model_copy(update={"apply_at": custom}))


def test_custom_host_class_and_instance_export_keep_public_metadata(real_frontiers, monkeypatch):
    """Select the unchanged engine route before any private indexed admission."""

    class CustomHost(provider.PortfolioReplayHost):
        """Preserve explicit consumer extension behavior."""

    with _calls(revisions._feedback_index) as calls:
        _host, replay = _start(host_type=CustomHost)
    assert type(replay.state) is ReplayState
    assert calls["_feedback_index"] == 0
    host = provider.PortfolioReplayHost(source_fingerprint=real_frontiers[0].host_state.experiment.tape_fingerprint)
    export = host.export_state
    monkeypatch.setattr(host, "export_state", lambda: export())
    with _calls(revisions._feedback_index) as calls:
        selected = indexed._PortfolioReplay(
            host, real_frontiers[0].state.policy, state_type=host.state_type, state_codec=provider.CODEC
        )
    assert type(selected.state) is ReplayState
    assert calls["_feedback_index"] == 0
