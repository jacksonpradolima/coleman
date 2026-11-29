"""Real transition acquisition preserves complete ACK, fault and dispatch boundaries."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from types import MethodType

import pytest

from coleman.state.local import LocalStateStore
from tests.state.support import command
from tests.state.test_publication_admission import (
    _case,
    _change,
    _Codec,
    _InterruptedError,
    _Probe,
    _reset,
    _State,
    _Store,
)


@pytest.fixture(autouse=True)
def reset_shared_probe():
    """Keep the existing real selected-reader observer local to each witness."""
    _reset()
    yield
    _reset()


def _assert_acknowledged_content(case, receipt, prepared, expected):
    """Join actual immutable bytes and complete typed state to the returned ACK."""
    manifest = prepared.manifest
    assert manifest.intent.generation == receipt.current_head.generation
    assert manifest.fingerprint == receipt.current_head.manifest_fingerprint
    assert [value.value.value for value in prepared.values] == expected
    for binding, reference in zip(case.bindings, manifest.components, strict=True):
        state = prepared.component(binding.codec)
        path = case.store.root / "blobs" / (reference.fingerprint[7:] + ".json")
        raw = path.read_bytes()
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == reference.fingerprint
        assert len(raw) == reference.byte_count
        assert json.loads(raw)["value"] == state.value
        assert state.hidden == 5
        assert state.amount.as_tuple().exponent == -2
        assert state.zero.hex() == "-0x0.0p+0"
        assert state.pending == (-2, 0)
        assert state.nullable is None


def test_transition_acquisition_returns_actual_complete_ack_and_invalidates_stage(state_example, tmp_path):
    case = _case(state_example, tmp_path / "new")
    calls, stages = [], []

    def transition(stage):
        stages.append(stage)
        _change(case, calls=calls)(stage)

    request = command(1, case.initial.current_head)
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert receipt.status == "new"
    assert receipt.accepted_head == receipt.current_head
    assert case.store.read_head() == receipt.current_head
    assert calls == ["actual-transition"]
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])
    binding = case.bindings[0]
    with pytest.raises(ValueError, match="no longer active"):
        stages[0].owner(binding)


def test_retained_old_command_acquires_current_generation_without_repeating_callback(state_example, tmp_path):
    case = _case(state_example, tmp_path / "retained")
    calls = []
    request = command(1, case.initial.current_head)
    first, _ = case.store.commit_transition_and_load(
        request, case.bindings, _change(case, calls=calls), compatibility=case.compatibility
    )
    second = case.store.commit_transition(
        command(2, first.current_head),
        case.bindings,
        _change(case, shift=3, calls=calls),
        compatibility=case.compatibility,
    )
    _Probe.events.clear()
    retained, prepared = case.store.commit_transition_and_load(
        request, case.bindings, _change(case, calls=calls), compatibility=case.compatibility
    )
    assert calls == ["actual-transition", "actual-transition"]
    assert retained.status == "retained"
    assert retained.accepted_head == first.accepted_head
    assert retained.current_head == second.current_head
    assert any(event[0] == "reader" for event in _Probe.events)
    _assert_acknowledged_content(case, retained, prepared, [-4, -5])


def test_after_commit_blob_corruption_refuses_acquisition_without_reversing_actual_ack(state_example, tmp_path):
    case = _case(state_example, tmp_path / "corrupt")
    corrupted, calls = [], []

    def damage(phase, _component):
        if phase == "after_commit":
            fresh = sorted(
                path for path in (case.store.root / "blobs").iterdir() if path.name not in case.original_blobs
            )
            assert len(fresh) == 2
            corrupted.append(fresh[0])
            fresh[0].write_bytes(b"after-commit-corruption")

    case.store.hook = damage
    request = command(1, case.initial.current_head)
    transition = _change(case, calls=calls)
    with pytest.raises(ValueError, match="digest|fingerprint|component|changed"):
        case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert calls == ["actual-transition"]
    assert len(corrupted) == 1
    case.store.hook = None
    with closing(sqlite3.connect(case.store.root / "acknowledgements.sqlite3")) as database:
        row = database.execute("SELECT head FROM state WHERE singleton=1").fetchone()
    assert row is not None
    assert json.loads(row[0])["generation"] == 1
    with pytest.raises(ValueError, match="digest|fingerprint"):
        case.store.read_head()
    with pytest.raises(ValueError, match="digest|fingerprint"):
        case.store.load(case.bindings, compatibility=case.compatibility)


def test_after_commit_excluded_field_mutation_cannot_escape_in_returned_prepared_state(state_example, tmp_path):
    case = _case(state_example, tmp_path / "hidden")
    held, calls, wire_pairs = [], [], []

    def mutate(phase, _component):
        if phase == "after_commit":
            original_wire = held[0].to_json()
            object.__setattr__(held[0], "hidden", 6)
            wire_pairs.append((original_wire, held[0].to_json()))

    case.store.hook = mutate
    request = command(1, case.initial.current_head)
    transition = _change(case, held=held, calls=calls)
    with pytest.raises(ValueError, match="changed|state|signature|admission"):
        case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert calls == ["actual-transition"]
    assert wire_pairs[0][0] == wire_pairs[0][1]
    case.store.hook = None
    assert case.store.read_head().generation == 1
    actual = case.store.load(case.bindings, compatibility=case.compatibility)
    assert actual.component(case.bindings[0].codec).hidden == 5


def test_after_commit_selected_reader_alias_mutation_cannot_be_returned_as_admitted(
    state_example, tmp_path, monkeypatch
):
    case = _case(state_example, tmp_path / "decoded")
    decoded = []
    monkeypatch.setattr(_Probe, "read_hook", decoded.append)

    def mutate(phase, _component):
        if phase == "after_commit":
            assert decoded
            object.__setattr__(decoded[-1], "hidden", 6)

    case.store.hook = mutate
    request = command(1, case.initial.current_head)
    transition = _change(case)
    with pytest.raises(ValueError, match="changed|state|signature|admission"):
        case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    case.store.hook = None
    monkeypatch.setattr(_Probe, "read_hook", None)
    assert case.store.read_head().generation == 1
    actual = case.store.load(case.bindings, compatibility=case.compatibility)
    assert all(item.value.hidden == 5 for item in actual.values)


def test_changed_selected_reader_after_ack_executes_refusal_then_reconciles_original_command(
    state_example, tmp_path, monkeypatch
):
    case = _case(state_example, tmp_path / "reader-after-ack")
    calls, observed = [], []

    def refusing_reader(cls, payload):
        observed.append("actual-post-ack-reader")
        raise RuntimeError("authored-post-ack-reader-refusal")

    request = command(1, case.initial.current_head)
    transition = _change(case, calls=calls)
    with monkeypatch.context() as changed:

        def replace_reader(phase, _component):
            if phase == "after_commit":
                changed.setattr(case.state_type, "from_json", classmethod(refusing_reader))

        case.store.hook = replace_reader
        with pytest.raises(RuntimeError, match="authored-post-ack-reader-refusal"):
            case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert observed == ["actual-post-ack-reader"]
    assert calls == ["actual-transition"]
    case.store.hook = None
    with closing(sqlite3.connect(case.store.root / "acknowledgements.sqlite3")) as database:
        row = database.execute("SELECT head FROM state WHERE singleton=1").fetchone()
    assert row is not None
    assert json.loads(row[0])["generation"] == 1
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert receipt.status == "retained"
    assert calls == ["actual-transition"]
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])


def _post_ack_frontier_mutation_case(state_example, tmp_path, monkeypatch, *, change_reader):
    case = _case(state_example, tmp_path / "inspector-after-ack")
    original_reader = case.state_type.from_json
    post_ack = False
    calls, observed, reader_calls = [], [], []

    def changed_reader(cls, payload):
        reader_calls.append("actual-fallback-reader")
        return original_reader(payload)

    def inspect(state):
        if post_ack:
            observed.append(state.key)
            object.__setattr__(state, "hidden", 6)

    request = command(1, case.initial.current_head)
    transition = _change(case, calls=calls)
    with monkeypatch.context() as changed:

        def mark(phase, _component):
            nonlocal post_ack
            if phase == "after_commit":
                post_ack = True
                if change_reader:
                    changed.setattr(case.state_type, "from_json", classmethod(changed_reader))

        changed.setattr(_Probe, "frontier_hook", inspect)
        case.store.hook = mark
        with pytest.raises(ValueError, match="changed|state|signature|admission"):
            case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert observed
    if change_reader:
        assert reader_calls
    assert calls == ["actual-transition"]
    case.store.hook = None
    assert case.store.read_head().generation == 1
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert receipt.status == "retained"
    assert calls == ["actual-transition"]
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])


def test_post_ack_frontier_inspector_cannot_mutate_the_admitted_returned_state(state_example, tmp_path, monkeypatch):
    _post_ack_frontier_mutation_case(state_example, tmp_path, monkeypatch, change_reader=False)


def test_changed_reader_fallback_frontier_inspector_cannot_mutate_its_fresh_decoded_state(
    state_example, tmp_path, monkeypatch
):
    _post_ack_frontier_mutation_case(state_example, tmp_path, monkeypatch, change_reader=True)


def test_fallback_inspector_cannot_change_selected_reader_after_its_valid_decode(state_example, tmp_path, monkeypatch):
    case = _case(state_example, tmp_path / "fallback-reader-after-inspector")
    original_reader = case.state_type.from_json
    post_ack = False
    calls, readers, inspected = [], [], []

    def valid_reader(cls, payload):
        readers.append("actual-fallback-reader")
        return original_reader(payload)

    def refusing_reader(cls, payload):
        raise RuntimeError("reader-replaced-by-post-ack-inspector")

    request = command(1, case.initial.current_head)
    transition = _change(case, calls=calls)
    with monkeypatch.context() as changed:

        def mark(phase, _component):
            nonlocal post_ack
            if phase == "after_commit":
                post_ack = True
                changed.setattr(case.state_type, "from_json", classmethod(valid_reader))

        def inspect(state):
            if post_ack:
                inspected.append(state.key)
                changed.setattr(case.state_type, "from_json", classmethod(refusing_reader))

        changed.setattr(_Probe, "frontier_hook", inspect)
        case.store.hook = mark
        with pytest.raises(ValueError, match="Selected reader changed during fresh acknowledged acquisition"):
            case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert readers
    assert inspected
    assert calls == ["actual-transition"]
    case.store.hook = None
    with closing(sqlite3.connect(case.store.root / "acknowledgements.sqlite3")) as database:
        row = database.execute("SELECT head FROM state WHERE singleton=1").fetchone()
    assert row is not None
    assert json.loads(row[0])["generation"] == 1
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert receipt.status == "retained"
    assert calls == ["actual-transition"]
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])


def test_custom_codec_acquisition_runs_actual_post_ack_selected_reader_and_codec_hooks(state_example, tmp_path):
    case = _case(state_example, tmp_path / "codec", count=1, codec_type=_Codec)
    marker = ("acquisition", "after_commit")

    def mark(phase, _component):
        if phase == "after_commit":
            _Probe.events.append(marker)

    case.store.hook = mark
    request = command(1, case.initial.current_head)
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, _change(case), compatibility=case.compatibility
    )
    after = _Probe.events[_Probe.events.index(marker) + 1 :]
    assert any(event[0] == "reader" for event in after)
    assert ("codec", -1) in after
    _assert_acknowledged_content(case, receipt, prepared, [-1])


def test_custom_publication_dispatch_runs_and_acquires_actual_published_state(state_example, tmp_path, monkeypatch):
    case = _case(state_example, tmp_path / "publish")
    original = LocalStateStore._publish
    events = []

    def publish(store, database, request, prepared):
        events.append(("publish", prepared.manifest.intent.generation))
        return original(store, database, request, prepared)

    monkeypatch.setattr(case.store, "_publish", MethodType(publish, case.store))
    request = command(1, case.initial.current_head)
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, _change(case), compatibility=case.compatibility
    )
    assert events == [("publish", 1)]
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])


def test_custom_legacy_transition_override_is_not_bypassed_by_acquisition(state_example, tmp_path, monkeypatch):
    case = _case(state_example, tmp_path / "legacy-override")
    original = LocalStateStore.commit_transition
    events = []

    def legacy_transition(store, request, bindings, transition, *, compatibility):
        events.append(("legacy-transition", request.intent.generation))
        return original(store, request, bindings, transition, compatibility=compatibility)

    monkeypatch.setattr(case.store, "commit_transition", MethodType(legacy_transition, case.store))
    receipt, prepared = case.store.commit_transition_and_load(
        command(1, case.initial.current_head),
        case.bindings,
        _change(case),
        compatibility=case.compatibility,
    )
    assert events == [("legacy-transition", 1)]
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])


@pytest.mark.parametrize("operation", ["legacy", "acquired"])
def test_in_place_publication_refusal_runs_for_legacy_and_acquired_transition(
    state_example, tmp_path, monkeypatch, operation
):
    case = _case(state_example, tmp_path / operation)
    original = LocalStateStore._publish
    calls = []

    def refusing_publish(self, database, request, prepared):
        raise RuntimeError("authored-in-place-publication-refusal")

    monkeypatch.setattr(original, "__code__", refusing_publish.__code__)
    request = command(1, case.initial.current_head)
    transition = _change(case, calls=calls)
    principal = case.store.commit_transition if operation == "legacy" else case.store.commit_transition_and_load
    with pytest.raises(RuntimeError, match="authored-in-place-publication-refusal"):
        principal(request, case.bindings, transition, compatibility=case.compatibility)
    assert calls == ["actual-transition"]
    assert case.store.read_head() == case.initial.current_head


def test_after_commit_binding_mutation_refuses_acquisition_without_rewriting_accepted_bytes(state_example, tmp_path):
    case = _case(state_example, tmp_path / "binding")
    binding = case.bindings[0].codec.binding
    original = binding.state_codec

    def mutate(phase, _component):
        if phase == "after_commit":
            object.__setattr__(binding, "state_codec", state_example.reference("other-codec"))

    case.store.hook = mutate
    request = command(1, case.initial.current_head)
    transition = _change(case)
    try:
        with pytest.raises(ValueError, match="binding|changed|state|admission"):
            case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    finally:
        object.__setattr__(binding, "state_codec", original)
    case.store.hook = None
    head = case.store.read_head()
    assert head.generation == 1
    retained, actual = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert retained.status == "retained"
    assert retained.current_head == head
    _assert_acknowledged_content(case, retained, actual, [-1, -2])


def test_after_commit_concrete_codec_change_cannot_relabel_retained_reader_objects(state_example, tmp_path):
    class SameWireState(_State):
        """A distinct concrete reader retains the same JSON field grammar."""

    case = _case(state_example, tmp_path / "concrete-codec")
    codec = case.bindings[0].codec
    original_type = codec.state_type

    def mutate(phase, _component):
        if phase == "after_commit":
            object.__setattr__(codec, "state_type", SameWireState)

    case.store.hook = mutate
    request = command(1, case.initial.current_head)
    transition = _change(case)
    try:
        with pytest.raises((TypeError, ValueError), match="type|codec|binding|changed|state|admission"):
            case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    finally:
        object.__setattr__(codec, "state_type", original_type)
    case.store.hook = None
    head = case.store.read_head()
    assert head.generation == 1
    retained, actual = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert retained.status == "retained"
    _assert_acknowledged_content(case, retained, actual, [-1, -2])


@pytest.mark.parametrize("poison", ["future", "nonfinite"])
def test_transition_acquisition_rejects_invalid_typed_output_before_acceptance(state_example, tmp_path, poison):
    case = _case(state_example, tmp_path / poison)
    calls = []

    def transition(stage):
        calls.append("transition")
        for index, binding in enumerate(case.bindings):
            state = case.state_type(schema_version=1, key=index, value=-index - 1)
            changed = {"schema_version": 99} if poison == "future" else {"zero": float("nan")}
            stage.owner(binding).value = state.model_copy(update=changed)

    request = command(1, case.initial.current_head)
    with pytest.raises(ValueError):
        case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert calls == ["transition"]
    assert case.store.read_head() == case.initial.current_head
    loaded = case.store.load(case.bindings, compatibility=case.compatibility)
    assert [item.value.value for item in loaded.values] == [0, 0]


def test_after_commit_response_loss_reconciles_exact_original_command_without_another_transition(
    state_example, tmp_path
):
    case = _case(state_example, tmp_path / "response")
    case.store.fault = ("after_commit", None)
    calls = []
    request = command(1, case.initial.current_head)
    transition = _change(case, calls=calls)
    with pytest.raises(_InterruptedError, match="after_commit"):
        case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert case.store.read_head().generation == 1
    case.store = _Store.open(case.store.root)
    receipt, prepared = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert calls == ["actual-transition"]
    assert receipt.status == "retained"
    assert receipt.accepted_head == receipt.current_head
    _assert_acknowledged_content(case, receipt, prepared, [-1, -2])


def test_head_advanced_after_commit_refuses_stale_acquisition_and_reconciles_current_state(state_example, tmp_path):
    case = _case(state_example, tmp_path / "race")
    attempting, rival_done = Event(), Event()
    calls, completed = [], []

    def rival():
        attempting.set()
        other = LocalStateStore.open(case.store.root)
        head = other.read_head()
        result = other.commit_transition_and_load(
            command(2, head), case.bindings, _change(case, shift=3, calls=calls), compatibility=case.compatibility
        )
        rival_done.set()
        return result

    with ThreadPoolExecutor(max_workers=1) as pool:

        def advance_after_commit(phase, _component):
            if phase == "after_commit":
                future = pool.submit(rival)
                assert attempting.wait(timeout=5)
                completed.append(future.result(timeout=10))

        case.store.hook = advance_after_commit
        request = command(1, case.initial.current_head)
        transition = _change(case, calls=calls)
        with pytest.raises(ValueError, match="head|changed|acknowledged|generation"):
            case.store.commit_transition_and_load(request, case.bindings, transition, compatibility=case.compatibility)
    assert rival_done.is_set()
    assert calls == ["actual-transition", "actual-transition"]
    second, second_state = completed[0]
    assert second.current_head.generation == 2
    assert case.store.read_head() == second.current_head
    _assert_acknowledged_content(case, second, second_state, [-4, -5])
    case.store.hook = None
    retained, current = case.store.commit_transition_and_load(
        request, case.bindings, transition, compatibility=case.compatibility
    )
    assert calls == ["actual-transition", "actual-transition"]
    assert retained.status == "retained"
    assert retained.accepted_head.generation == 1
    assert retained.current_head == second.current_head
    _assert_acknowledged_content(case, retained, current, [-4, -5])


def test_prepare_publication_customized_before_store_import_preserves_actual_refusal(tmp_path):
    program = """
import importlib.util
import sys
from pathlib import Path
from coleman.state import _prepare
assert 'coleman.state.local' not in sys.modules
observed = []
def refusing(publication, limits):
    observed.append('actual-publication-hook')
    raise RuntimeError('pre-store-import publication refusal')
_prepare._publication_content = refusing
assert 'coleman.state.local' not in sys.modules
from coleman.state.local import LocalStateStore
source = Path(sys.argv[1])
sys.path.insert(0, str(source))
from tests.state.test_publication_admission import _case, _change
from tests.state.support import command
name = 'coleman_transition_acquisition_bootstrap_ci'
spec = importlib.util.spec_from_file_location(name, source / 'examples/state/ci.py')
assert spec is not None
assert spec.loader is not None
example = importlib.util.module_from_spec(spec)
sys.modules[name] = example
spec.loader.exec_module(example)
case = _case(example, Path(sys.argv[2]), count=1)
assert isinstance(case.store, LocalStateStore)
request = command(1, case.initial.current_head)
calls = []
for principal in (case.store.commit_transition, case.store.commit_transition_and_load):
    try:
        principal(request, case.bindings, _change(case, calls=calls), compatibility=case.compatibility)
    except RuntimeError as error:
        assert str(error) == 'pre-store-import publication refusal'
    else:
        raise AssertionError('The real pre-import publication hook was bypassed')
    assert case.store.read_head() == case.initial.current_head
assert calls == ['actual-transition', 'actual-transition']
assert observed == ['actual-publication-hook', 'actual-publication-hook']
print('both-real-pre-import-publication-refusals')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, str(Path(__file__).parents[2]), str(tmp_path / "store")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "both-real-pre-import-publication-refusals"
