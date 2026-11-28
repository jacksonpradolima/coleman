"""Exact builtin routing preserves complete recursive and custom-access semantics.

Literal signatures and the retained pre-optimization walker are independent
references. Call counts check traversal completeness, never runtime performance.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import CodeType
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel, Field, PrivateAttr

from coleman.state import components
from tests.state.test_signature_builtin_dispatch import _old_state_signature


@contextmanager
def _signature_calls() -> Iterator[dict[CodeType, int]]:
    """Count actual visitor entries without wrapping either recursive function.

    Yields
    ------
    dict
        Separate code-object entry counts for the current and original walkers.

    Notes
    -----
    Uses one available interpreter-monitoring slot and always releases it.
    No reader, signature implementation or traversal is replaced.
    """
    codes = (components._state_signature.__code__, _old_state_signature.__code__)
    calls = dict.fromkeys(codes, 0)
    tool = next(index for index in (4, 3, 2, 5, 0, 1) if sys.monitoring.get_tool(index) is None)

    def entered(code: CodeType, _offset: int) -> None:
        calls[code] += 1

    sys.monitoring.use_tool_id(tool, "coleman-builtin-signature-paths")
    try:
        sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, entered)
        for code in codes:
            sys.monitoring.set_local_events(tool, code, sys.monitoring.events.PY_START)
        yield calls
    finally:
        sys.monitoring.free_tool_id(tool)


def test_nested_builtin_signature_matches_independent_literal_with_exact_float_bits():
    value = {
        "sequence": (1.25, [-0.0, 0.0]),
        "set": {0.5, 2.0},
        "frozen": frozenset((0.25, 4.0)),
    }
    expected = (
        dict,
        frozenset(
            (
                (
                    (str, "sequence"),
                    (
                        tuple,
                        (
                            (float, "0x1.4000000000000p+0"),
                            (list, ((float, "-0x0.0p+0"), (float, "0x0.0p+0"))),
                        ),
                    ),
                ),
                (
                    (str, "set"),
                    (set, frozenset(((float, "0x1.0000000000000p-1"), (float, "0x1.0000000000000p+1")))),
                ),
                (
                    (str, "frozen"),
                    (
                        frozenset,
                        frozenset(((float, "0x1.0000000000000p-2"), (float, "0x1.0000000000000p+2"))),
                    ),
                ),
            )
        ),
    )
    assert components._state_signature(value) == expected
    assert _old_state_signature(value) == expected


def test_shared_builtin_occurrences_keep_all_seventeen_recursive_visits_and_live_changes():
    leaf = [0.5]
    shared = [(-0.0, 1.25), {"leaf": leaf}]
    value = (shared, shared)
    with _signature_calls() as calls:
        expected = _old_state_signature(value)
        actual = components._state_signature(value)
    assert actual == expected
    assert tuple(calls.values()) == (17, 17)

    # Shared references are visited again; neither a shared subtree nor a prior
    # complete signature grants a reusable comparison result.
    leaf.append(-0.25)
    with _signature_calls() as calls:
        changed = components._state_signature(value)
        assert changed == _old_state_signature(value)
    assert changed != actual
    assert tuple(calls.values()) == (19, 19)


def test_mapping_and_set_order_metamorphisms_do_not_change_sequence_or_container_types():
    first = {"values": [0.5, -0.0], "members": {0.25, 2.0}, "frozen": frozenset((1.0, 4.0))}
    reordered = {"frozen": frozenset((4.0, 1.0)), "members": {2.0, 0.25}, "values": [0.5, -0.0]}
    expected = components._state_signature(first)
    assert components._state_signature(reordered) == expected
    assert expected == _old_state_signature(first)
    assert components._state_signature({**first, "values": [-0.0, 0.5]}) != expected
    assert components._state_signature({**first, "values": (0.5, -0.0)}) != expected
    assert components._state_signature({**first, "members": frozenset((0.25, 2.0))}) != expected


@pytest.mark.parametrize(
    "number", [float("inf"), -float("inf"), float("nan")], ids=["infinity", "negative-infinity", "nan"]
)
@pytest.mark.parametrize("container", [tuple, list, set, frozenset])
def test_each_builtin_container_still_rejects_its_nonfinite_float_child(container, number):
    value = container((number,))
    for visit in (components._state_signature, _old_state_signature):
        with pytest.raises(ValueError, match="Component state requires finite float values"):
            visit(value)


def test_nonfinite_mapping_key_refuses_before_its_custom_value_is_visited():
    events = []

    class Later(float):
        def hex(self):
            events.append("late-hex")
            return super().hex()

    value = {float("inf"): Later(1.25)}
    with _signature_calls() as calls:
        for visit in (components._state_signature, _old_state_signature):
            with pytest.raises(ValueError, match="Component state requires finite float values"):
                visit(value)
    assert events == []
    assert tuple(calls.values()) == (2, 2)


@pytest.mark.parametrize("base", [tuple, list, dict, set, frozenset])
def test_builtin_subclasses_keep_original_introspection_iteration_and_scalar_hook_order(base):
    events = []

    class Number(float):
        def hex(self):
            events.append("number.hex")
            return super().hex()

    class Sequence(base):
        def __iter__(self):
            events.append("subtype.__iter__")
            return super().__iter__()

        def items(self):
            events.append("subtype.items")
            return tuple(reversed(tuple(super().items())))

    class Mapping(dict):
        def items(self):
            events.append("outer.items")
            return tuple(reversed(tuple(super().items())))

    nested = Sequence({"one": 1.25}) if base is dict else Sequence((0.5, -0.0))
    value = Mapping(nested=nested, later=Number(1.25))
    expected = _old_state_signature(value)
    original_events = tuple(events)
    events.clear()
    actual = components._state_signature(value)
    assert actual == expected
    assert tuple(events) == original_events
    assert original_events == ("outer.items", "number.hex", "subtype.items" if base is dict else "subtype.__iter__")


@dataclass
class _ListRecord(list):
    label: str

    def __iter__(self):
        raise AssertionError("Declared dataclass fields must precede list iteration")


@dataclass
class _FloatRecord(float):
    label: str

    def __new__(cls, label):
        return float.__new__(cls, 1.25)

    def hex(self):
        raise AssertionError("Declared dataclass fields must precede float fallback")


@pytest.mark.parametrize("record_type", [_ListRecord, _FloatRecord])
def test_dataclass_builtin_subtypes_keep_declared_fields_before_container_or_float_dispatch(record_type):
    value = record_type("original-field")
    expected = (record_type, (("label", (str, "original-field")),))
    assert components._state_signature(value) == expected
    assert _old_state_signature(value) == expected


class _FieldModel(BaseModel):
    first: Any
    excluded: float = Field(exclude=True)
    _cache: object = PrivateAttr(default=None)
    events: ClassVar[list[str]] = []

    def __getattribute__(self, name):
        if name in ("first", "excluded"):
            type(self).events.append(name)
        return super().__getattribute__(name)

    def __eq__(self, other):
        raise AssertionError("Declared fields cannot be replaced by model equality")


def test_models_keep_each_declared_getter_and_excluded_field_without_reading_private_cache():
    value = _FieldModel(first=(0.5, [-0.0]), excluded=1.25)
    _FieldModel.events.clear()
    expected = _old_state_signature(value)
    original_events = tuple(_FieldModel.events)
    _FieldModel.events.clear()
    assert components._state_signature(value) == expected
    assert tuple(_FieldModel.events) == original_events == ("first", "excluded")
    value._cache = object()
    assert components._state_signature(value) == expected
    object.__setattr__(value, "excluded", -1.25)
    assert components._state_signature(value) != expected
    assert components._state_signature(value) == _old_state_signature(value)


def test_rejecting_model_getter_keeps_error_visit_count_and_later_hook_unreached():
    events = []

    class Rejected(BaseModel):
        first: float
        second: float
        fail: ClassVar[bool] = False

        def __getattribute__(self, name):
            if name in ("first", "second"):
                events.append(name)
                if name == "second" and type(self).fail:
                    raise LookupError("authored-declared-field-refusal")
            return super().__getattribute__(name)

    class Later(float):
        def hex(self):
            events.append("late-hex")
            return super().hex()

    model = Rejected(first=0.5, second=1.25)
    Rejected.fail = True
    value = [model, Later(2.5)]
    observed = []
    with _signature_calls() as calls:
        for visit in (components._state_signature, _old_state_signature):
            events.clear()
            with pytest.raises(LookupError, match="authored-declared-field-refusal"):
                visit(value)
            observed.append(tuple(events))
    assert observed == [("first", "second"), ("first", "second")]
    assert tuple(calls.values()) == (3, 3)
