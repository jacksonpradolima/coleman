"""Canonical routing preserves legacy depth, occurrence and callback semantics.

The original recursive serializer in the existing serialization suite supplies
an independent oracle. Timing belongs to the bounded author experiment, not a
machine-dependent unit-test threshold.
"""

from __future__ import annotations

import json
import sys

import pytest

from coleman.core import primitives
from tests.core.test_canonical_serialization import _failure, _hooked_graph, _reference_json


@pytest.mark.parametrize("kind", ["list", "dict"])
@pytest.mark.parametrize("depth", [0, 1, 63, 64, 65])
def test_container_allowance_counts_only_containers_and_keeps_legacy_fallback(kind, depth):
    value = -0.0
    for _ in range(depth):
        value = [value] if kind == "list" else {"value": value}
    assert primitives._plain_json_tree(value) is (depth <= 64)
    assert primitives.canonical_json(value) == _reference_json(value)
    assert primitives._plain_json_tree(value, remaining=0) is (depth == 0)


@pytest.mark.parametrize("position", [0, 127, 255])
@pytest.mark.parametrize("poison", [None, "nonfinite", "unsupported", "nonstring-key"])
def test_every_wide_array_occurrence_is_checked_and_later_calls_are_fresh(position, poison):
    shared = {"values": [0, -0.0, False, None, "ação"]}
    value = list[object]([shared] * 256)
    if poison is not None:
        invalid = {
            "nonfinite": float("inf"),
            "unsupported": object(),
            "nonstring-key": {1: "not-a-JSON-key"},
        }[poison]
        value[position] = invalid
        assert _failure(primitives.canonical_json, value) == _failure(_reference_json, value)
        value[position] = shared
    first = primitives.canonical_json(value)
    assert first == _reference_json(value)
    shared["values"].append("later mutation")
    assert primitives.canonical_json(value) == _reference_json(value)
    assert primitives.canonical_json(value) != first
    assert all(item is shared for item in value)


@pytest.mark.parametrize("kind", ["dict", "list", "stateful-list", "key", "key-raise", "class-probe"])
def test_nonplain_subtree_keeps_whole_root_callback_and_failure_order(kind):
    expected_events, actual_events = [], []
    expected = ["ordinary-prefix", _hooked_graph(kind, expected_events), {1: "later invalid key"}]
    actual = ["ordinary-prefix", _hooked_graph(kind, actual_events), {1: "later invalid key"}]
    assert _failure(primitives.canonical_json, actual) == _failure(_reference_json, expected)
    assert actual_events == expected_events


@pytest.mark.parametrize("kind", ["str", "int", "float"])
@pytest.mark.parametrize("container", ["list", "dict"])
def test_scalar_subclasses_keep_their_legacy_class_hook_in_each_container(kind, container):
    def payload(events):
        def claimed_class(_self):
            events.append("declared-scalar-class-hook")
            raise RuntimeError("declared-scalar-class-hook")

        scalar_type = {"str": str, "int": int, "float": float}[kind]
        scalar_value = {"str": "ci", "int": 7, "float": -0.0}[kind]
        subtype = type("ScalarSubtype", (scalar_type,), {"__class__": property(claimed_class)})
        value = subtype(scalar_value)
        return [value] if container == "list" else {"value": value}

    expected_events, actual_events = [], []
    expected = _failure(_reference_json, payload(expected_events))
    assert expected == (RuntimeError, "declared-scalar-class-hook")
    assert _failure(primitives.canonical_json, payload(actual_events)) == expected
    assert actual_events == expected_events == ["declared-scalar-class-hook"]


def test_large_integer_still_falls_back_before_a_later_callback_under_real_digit_limit():
    class Later(list):
        def __iter__(self):
            raise AssertionError("The original earlier integer failure must win")

    original = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(sys.int_info.str_digits_check_threshold)
        value = ["prefix", 1 << 2200, Later([0])]
        assert not primitives._plain_json_tree(value)
        expected = _failure(_reference_json, value)
        assert expected[0] is ValueError
        assert "limit" in expected[1]
        assert _failure(primitives.canonical_json, value) == expected
    finally:
        sys.set_int_max_str_digits(original)


@pytest.mark.parametrize("bits", [2048, 2049])
def test_integer_routing_boundary_preserves_the_actual_canonical_number(bits):
    value = {"value": 1 << (bits - 1)}
    assert primitives._plain_json_tree(value) is (bits <= 2048)
    assert primitives.canonical_json(value) == _reference_json(value)


def test_complete_plain_values_keep_literal_bytes_and_object_reordering():
    value = {"z": [None, False, 0, -0.0, "ação/雪"], "a": {"second": -2, "first": True}}
    expected = '{"a":{"first":true,"second":-2},"z":[null,false,0,-0.0,"ação/雪"]}'
    assert primitives.canonical_json(value) == expected
    assert primitives.canonical_json(dict(reversed(tuple(value.items())))) == expected
    assert json.loads(expected)["z"][:3] == [None, False, 0]
