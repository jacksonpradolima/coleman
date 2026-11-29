"""In-place Python dispatch changes retain actual constructor/restore behavior."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import FunctionType

import pytest

from coleman.core import base
from coleman.state import _prepare
from coleman.state.components import ComponentValue, StagedCollection, _dispatch_snapshot
from tests.state.test_component_reader_values import CountedState, DeclaredState, codec_for, reset_counted
from tests.state.test_stage_restore_admission import CompleteState, captured_stages, case_for

PAYLOAD = b'{"schema_version":1,"value":7}'


@pytest.fixture(autouse=True)
def clear_observations():
    reset_counted()
    CompleteState.events = []
    CompleteState.reads = 0
    CompleteState.change_on = None
    CompleteState.mutate_target = None
    yield
    reset_counted()
    CompleteState.events = []
    CompleteState.reads = 0
    CompleteState.change_on = None
    CompleteState.mutate_target = None


def _refusing_post(self):
    raise RuntimeError("changed component construction hook")


def _observed_post(self):
    type(self.value).events.append("changed-post")
    self.codec.encode(self.value)


def _replace_function(monkeypatch, target, replacement):
    """Change actual code/defaults while retaining the public function object."""
    monkeypatch.setattr(target, "__code__", replacement.__code__)
    monkeypatch.setattr(target, "__defaults__", replacement.__defaults__)
    monkeypatch.setattr(target, "__kwdefaults__", replacement.__kwdefaults__)


def _refusing_writer(self):
    raise RuntimeError("writer refusal")


@pytest.mark.parametrize("hook", ["in-place", "replacement", "canonicalizer"])
def test_inherited_codec_writer_keeps_actual_public_refusals(monkeypatch, hook):
    codec = codec_for(DeclaredState)
    payload = b'{"amount":"2.00","nullable":null,"schema_version":1,"signed":-3,"zero":-0.0}'
    state = codec.decode(payload)
    if hook == "in-place":
        _replace_function(monkeypatch, base.VersionedContract.to_json, _refusing_writer)
    elif hook == "replacement":
        monkeypatch.setattr(base.VersionedContract, "to_json", _refusing_writer)
    else:
        monkeypatch.setattr(base, "canonical_json", _refusing_writer)
    with pytest.raises(RuntimeError, match="writer refusal"):
        state.to_json()
    for operation in (
        lambda: codec.encode(state),
        lambda: codec.decode(payload),
        lambda: ComponentValue.from_bytes(codec, payload),
    ):
        with pytest.raises(RuntimeError, match="writer refusal"):
            operation()


@pytest.mark.parametrize("hook", ["replacement", "in-place"])
def test_core_writer_customized_before_state_import_still_controls_admission(hook):
    program = """
import sys
from coleman.core import base
def refusing(self):
    raise RuntimeError('pre-import writer refusal')
if sys.argv[1] == 'replacement':
    base.VersionedContract.to_json = refusing
else:
    base.VersionedContract.to_json.__code__ = refusing.__code__
from tests.state.test_component_reader_values import DeclaredState, codec_for
from coleman.state.components import ComponentValue
payload = b'{"amount":"2.00","nullable":null,"schema_version":1,"signed":-3,"zero":-0.0}'
state = DeclaredState.from_json(payload)
codec = codec_for(DeclaredState)
for operation in (lambda: state.to_json(), lambda: codec.encode(state),
                  lambda: codec.decode(payload), lambda: ComponentValue.from_bytes(codec, payload)):
    try:
        operation()
    except RuntimeError as error:
        assert str(error) == 'pre-import writer refusal'
    else:
        raise AssertionError('Actual pre-import public writer was bypassed')
print('all-four-actual-refusals')
"""
    result = subprocess.run(
        [sys.executable, "-c", program, hook],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "all-four-actual-refusals"


def test_in_place_refusing_post_init_matches_the_actual_ordinary_constructor(monkeypatch):
    codec = codec_for(CountedState)
    hook = ComponentValue.__post_init__
    _replace_function(monkeypatch, hook, _refusing_post)
    decoded = codec.decode(PAYLOAD)
    with pytest.raises(RuntimeError, match="changed component construction hook"):
        ComponentValue(codec, decoded)
    ordinary = tuple(CountedState.events)
    reset_counted()
    with pytest.raises(RuntimeError, match="changed component construction hook"):
        ComponentValue.from_bytes(codec, PAYLOAD)
    assert ComponentValue.__post_init__ is hook
    assert tuple(CountedState.events) == ordinary


def test_in_place_observed_post_init_retains_the_full_reader_writer_sequence(monkeypatch):
    codec = codec_for(CountedState)
    hook = ComponentValue.__post_init__
    _replace_function(monkeypatch, hook, _observed_post)
    original = ComponentValue(codec, codec.decode(PAYLOAD))
    ordinary = tuple(CountedState.events)
    reset_counted()
    restored = ComponentValue.from_bytes(codec, PAYLOAD)
    assert tuple(CountedState.events) == ordinary
    assert restored.value.to_json() == original.value.to_json()
    assert ordinary == ("reader", "writer", "changed-post", "writer", "reader", "writer")


@pytest.mark.parametrize("kind", ["defaults", "keywords", "keyword-member"])
def test_changed_default_metadata_retains_the_ordinary_constructor_sequence(monkeypatch, kind):
    codec = codec_for(CountedState)
    hook = ComponentValue.__post_init__
    if kind == "defaults":
        monkeypatch.setattr(hook, "__defaults__", (None,))
    else:
        keywords = {}
        monkeypatch.setattr(hook, "__kwdefaults__", keywords)
        if kind == "keyword-member":
            keywords["unused"] = object()
    original = ComponentValue(codec, codec.decode(PAYLOAD))
    ordinary = tuple(CountedState.events)
    reset_counted()
    restored = ComponentValue.from_bytes(codec, PAYLOAD)
    assert restored.value.value == original.value.value
    assert tuple(CountedState.events) == ordinary
    assert ordinary == ("reader", "writer", "writer", "reader", "writer")


def _initializer_cell():
    function = ComponentValue.__init__
    closure = function.__closure__
    assert closure is not None
    cells = dict(zip(function.__code__.co_freevars, closure, strict=True))
    return cells["__dataclass_builtins_object__"]


def test_changed_dataclass_initializer_cell_retains_real_field_assignment_hooks(monkeypatch):
    codec = codec_for(CountedState)

    class ObservedObject:
        def __setattr__(self, name, value):
            CountedState.events.append("set:" + name)
            object.__setattr__(self, name, value)

    monkeypatch.setattr(_initializer_cell(), "cell_contents", ObservedObject)
    original = ComponentValue(codec, codec.decode(PAYLOAD))
    ordinary = tuple(CountedState.events)
    reset_counted()
    restored = ComponentValue.from_bytes(codec, PAYLOAD)
    assert restored.value.value == original.value.value
    assert tuple(CountedState.events) == ordinary
    assert ordinary == ("reader", "writer", "set:codec", "set:value", "writer", "reader", "writer")


def test_empty_dataclass_initializer_cell_retains_the_actual_constructor_error(monkeypatch):
    codec = codec_for(CountedState)
    monkeypatch.delattr(_initializer_cell(), "cell_contents")
    decoded = codec.decode(PAYLOAD)
    with pytest.raises(NameError, match="free variable"):
        ComponentValue(codec, decoded)
    ordinary = tuple(CountedState.events)
    reset_counted()
    with pytest.raises(NameError, match="free variable"):
        ComponentValue.from_bytes(codec, PAYLOAD)
    assert tuple(CountedState.events) == ordinary


def _refusing_export(self):
    raise RuntimeError("changed staged export hook")


@pytest.mark.parametrize("kind", ["refusal", "observed", "defaults", "keywords"])
def test_in_place_stage_export_changes_retain_ordinary_restore_sequence(state_example, monkeypatch, kind):
    hook = StagedCollection._export
    baseline = FunctionType(hook.__code__, hook.__globals__, hook.__name__, hook.__defaults__, hook.__closure__)
    if kind == "refusal":
        _replace_function(monkeypatch, hook, _refusing_export)
    elif kind == "observed":

        def observed(self, original=baseline):
            type(self._entries[0][1].value).events.append("changed-export")
            return original(self)

        _replace_function(monkeypatch, hook, observed)
    elif kind == "defaults":
        monkeypatch.setattr(hook, "__defaults__", (None,))
    else:
        monkeypatch.setattr(hook, "__kwdefaults__", {"unused": object()})

    class OrdinaryStage(StagedCollection):
        pass

    expected = case_for(state_example, count=2)
    with monkeypatch.context() as ordinary_patch:
        captured_stages(ordinary_patch, subclass=OrdinaryStage)
        if kind == "refusal":
            with pytest.raises(RuntimeError, match="changed staged export hook"):
                _prepare.stage(expected.prepared, expected.bindings)
        else:
            _prepare.stage(expected.prepared, expected.bindings)._close()
    ordinary = tuple(expected.events)
    actual = case_for(state_example, count=2)
    stages = captured_stages(monkeypatch)
    if kind == "refusal":
        with pytest.raises(RuntimeError, match="changed staged export hook"):
            _prepare.stage(actual.prepared, actual.bindings)
        assert not stages[0]._active
    else:
        _prepare.stage(actual.prepared, actual.bindings)._close()
    assert StagedCollection._export is hook
    assert tuple(actual.events) == ordinary
    if kind == "observed":
        assert ordinary.count("changed-export") == 1


def test_changed_private_restore_helper_uses_the_original_complete_export_path(state_example, monkeypatch):
    case = case_for(state_example)
    _replace_function(monkeypatch, StagedCollection._export_for_restore, _refusing_export)
    stage = _prepare.stage(case.prepared, case.bindings)
    try:
        assert stage.owner(case.bindings[0]).value.hidden == 5
        assert CompleteState.reads == 3
        assert case.events[:3] == ["factory:0", "restore:0", "export:0"]
    finally:
        stage._close()


def test_in_place_export_change_during_restore_reaches_the_changed_ordinary_hook(state_example, monkeypatch):
    case = case_for(state_example)
    original_factory = case.bindings[0].new_owner

    def factory():
        owner = original_factory()
        original_restore = owner.restore_state

        def restoring(value):
            original_restore(value)
            _replace_function(monkeypatch, StagedCollection._export, _refusing_export)

        monkeypatch.setattr(owner, "restore_state", restoring)
        return owner

    bindings = (replace(case.bindings[0], new_owner=factory),)
    stages = captured_stages(monkeypatch)
    with pytest.raises(RuntimeError, match="changed staged export hook"):
        _prepare.stage(case.prepared, bindings)
    assert len(stages) == 1
    assert not stages[0]._active


def test_shallow_keyword_default_members_are_observed_without_deep_equality():
    class NoEquality:
        def __eq__(self, other):
            raise AssertionError("Dispatch checks compare identities only")

    def configured(_self=None, *, marker=None):
        return marker

    first, second = NoEquality(), NoEquality()
    keywords = configured.__kwdefaults__
    assert keywords is not None
    keywords["marker"] = first
    states = _dispatch_snapshot((staticmethod(configured), classmethod(configured), property(configured)))
    assert len(states) == 3
    assert all(state.unchanged() for state in states)
    keywords["marker"] = second
    assert not any(state.unchanged() for state in states)
    assert configured() is second


@pytest.mark.parametrize("hook", ["replacement", "in-place"])
def test_changed_inherited_writer_retains_the_full_ordinary_restore_sequence(state_example, monkeypatch, hook):
    writer = base.VersionedContract.to_json
    original = FunctionType(
        writer.__code__, writer.__globals__, writer.__name__, writer.__defaults__, writer.__closure__
    )
    original.__kwdefaults__ = writer.__kwdefaults__
    expected = case_for(state_example, count=2)
    actual = case_for(state_example, count=2)

    def observed(self, original=original):
        if type(self).__name__ == "CompleteState":
            type(self).events.append("inherited-writer:" + str(self.signed))
        return original(self)

    if hook == "replacement":
        monkeypatch.setattr(base.VersionedContract, "to_json", observed)
    else:
        _replace_function(monkeypatch, writer, observed)

    class OrdinaryStage(StagedCollection):
        pass

    expected.events.clear()
    monkeypatch.setattr(CompleteState, "events", expected.events)
    with monkeypatch.context() as ordinary_patch:
        captured_stages(ordinary_patch, subclass=OrdinaryStage)
        _prepare.stage(expected.prepared, expected.bindings)._close()
    ordinary = tuple(expected.events)
    assert ordinary.count("inherited-writer:0") == 6
    assert ordinary.count("inherited-writer:-3") == 6

    actual.events.clear()
    monkeypatch.setattr(CompleteState, "events", actual.events)
    monkeypatch.setattr(CompleteState, "reads", 0)
    _prepare.stage(actual.prepared, actual.bindings)._close()
    assert tuple(actual.events) == ordinary
