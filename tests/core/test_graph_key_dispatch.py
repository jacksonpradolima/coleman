"""Independent byte/count oracles for exact ASCII field-key dispatch.

Generated and reordered graphs exercise representation laws, not independent
experimental observations. Native JSON sizes come from the standard library.
"""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, model_serializer

from coleman.core import _wire
from tests.core.test_graph_builtin_dispatch import _calls
from tests.core.test_graph_counter_paths import _outcome


def _size(value):
    """Measure native UTF-8 JSON without production string-size helpers."""
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))


@pytest.mark.parametrize(
    "key",
    [
        "field",
        "_",
        "schema_version",
        "field_0123",
        "A9",
        "123",
        "",
        "field-name",
        "field name",
        'field"name',
        "field\\name",
        "field\nname",
        "\x00\x1f\x7f",
        "é",
        "λ_field",
        "雪",
        "😀",
        "\ud7ff\ue000",
    ],
)
def test_key_byte_boundaries_match_native_json_and_original_visitor(key):
    """All local boundaries retain exact counter values and first errors."""
    graph = {key: None}
    size = _size(graph)
    assert _outcome(_wire._visit_plain_graph, graph, size, 3) == (None, size, 3)
    for maximum in range(1, size + 2):
        assert _outcome(_wire._visit_plain_graph, graph, maximum, 3) == _outcome(_wire._visit_graph, graph, maximum, 3)
    _wire.guard_graph(graph, maximum_bytes=size, maximum_items=3)
    with pytest.raises(ValueError, match="byte budget"):
        _wire.guard_graph(graph, maximum_bytes=size - 1, maximum_items=3)


@pytest.mark.parametrize("character", [chr(code) for code in range(128)])
def test_each_ascii_key_character_keeps_the_exact_native_byte_boundary(character):
    """Identifier, escape, control and DEL characters retain their old route."""
    graph = {"field" + character + "value": 0}
    size = _size(graph)
    for maximum in (size - 1, size, size + 1):
        assert _outcome(_wire._visit_plain_graph, graph, maximum, 3) == _outcome(_wire._visit_graph, graph, maximum, 3)
    _wire.guard_graph(graph, maximum_bytes=size, maximum_items=3)


@pytest.mark.parametrize("key", ["a" * 65536, '"' * 65536, "é" * 32768])
def test_oversized_keys_keep_early_helper_refusal_and_unchanged_counters(key):
    """A small allowance reaches the bounded helper without a large encoder."""
    graph = {key: None}
    expected = ((ValueError, "Graph byte budget exceeded by a UTF-8/escaped string"), 2, 2)
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, graph, 8, 3) == expected


@pytest.mark.parametrize("key", ["\ud800", "field\udfff"])
def test_surrogate_keys_preserve_utf8_refusal_and_item_before_byte_order(key):
    """Surrogates reject after the key count and before a key byte charge."""
    graph = {key: None}
    expected = ((ValueError, "Graph strings require valid UTF-8 without lone surrogates"), 2, 2)
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, graph, 100, 3) == expected


def test_item_exhaustion_precedes_key_helper_and_colon_overflow_precedes_value(monkeypatch):
    """Counter and separator failures keep their distinct literal positions."""

    def refuse(*_arguments):
        raise AssertionError("Exhausted item allowance must precede string helper")

    expected = ((ValueError, "Graph item budget exceeded before model validation"), 2, 2)
    with monkeypatch.context() as changed:
        changed.setattr(_wire, "_quoted_size", refuse)
        for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
            assert _outcome(visitor, {"field": object()}, 100, 1) == expected
    # Two container bytes plus seven quoted-key bytes fit exactly; the colon
    # must charge the tenth byte and reject before the opaque value is visited.
    expected = ((ValueError, "Graph byte budget exceeded before model serialization"), 10, 2)
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, {"field": object()}, 9, 3) == expected


def test_only_sufficient_ascii_identifier_keys_inline_the_original_helper():
    """Observe real function entries without replacing the guarded helper."""
    graph = {"identifier_field": 0, "123": 0, "other-key": 0, "é": 0}
    with _calls(_wire._quoted_size) as calls:
        _wire.guard_graph(graph, maximum_bytes=_size(graph), maximum_items=9)
    assert calls["_quoted_size"] == 3


def test_replaced_string_helper_keeps_every_actual_key_callback(monkeypatch):
    """An unchanged-looking identifier cannot bypass a selected replacement."""
    original = _wire._quoted_size
    events = []

    def observed(value, remaining):
        events.append((value, remaining))
        return original(value, remaining)

    monkeypatch.setattr(_wire, "_quoted_size", observed)
    graph = {"first_field": {"next_field": 0}, "last_field": None}
    size = _size(graph)
    expected = _outcome(_wire._visit_graph, graph, size, 7)
    expected_events = tuple(events)
    events.clear()
    assert _outcome(_wire._visit_plain_graph, graph, size, 7) == expected == (None, size, 7)
    assert tuple(events) == expected_events
    assert [key for key, _remaining in events] == ["first_field", "next_field", "last_field"]


def test_replaced_helper_refusal_cannot_be_skipped_for_an_identifier(monkeypatch):
    """Custom refusal propagates before the value or durable admission."""

    def refuse(_value, _remaining):
        raise LookupError("actual-selected-string-refusal")

    monkeypatch.setattr(_wire, "_quoted_size", refuse)
    with pytest.raises(LookupError, match="actual-selected-string-refusal"):
        _wire.guard_graph({"field": object()}, maximum_bytes=100, maximum_items=3)


def test_aliases_key_permutations_and_stored_models_retain_every_occurrence():
    """Stored fields stay observable without invoking a model serializer."""

    class Stored(BaseModel):
        """Keep a genuine stored-field graph with an unusable serializer."""

        payload: object

        @model_serializer
        def refuse_dump(self):
            """Detect any attempt to serialize the unchecked model graph."""
            raise AssertionError("Unchecked graph admission must not serialize")

    shared = {"nested_field": [0, None]}
    model = Stored.model_construct(payload=shared)
    graph = [{"left_field": model, "right_field": shared}, {"right_field": shared, "left_field": model}]
    native_model = {"payload": shared}
    native = [{"left_field": native_model, "right_field": shared}] * 2
    size = _size(native)
    # Each row has sixteen occurrences; the outer list adds one. The two model
    # occurrences contribute two more nodes than their native dictionaries.
    with _calls(_wire.model_storage) as calls:
        assert _outcome(_wire._visit_plain_graph, graph, size, 33) == (None, size, 33)
    assert calls["model_storage"] == 2
    assert _outcome(_wire._visit_graph, graph, size, 33) == (None, size, 33)
    with pytest.raises(ValueError, match="item budget"):
        _wire.guard_graph(graph, maximum_bytes=size, maximum_items=32)
