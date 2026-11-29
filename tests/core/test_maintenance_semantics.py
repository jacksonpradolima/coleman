"""Independent callback/error-order observations for the traversal extraction."""

import json

import pytest

from coleman.core import _wire, primitives


@pytest.mark.parametrize("container", ("object", "array"))
@pytest.mark.parametrize("finite", (False, True))
def test_routing_observes_a_finite_callback_result_once_before_later_values(monkeypatch, container, finite):
    """The finite callback's truth is observed once, including legacy fallback."""
    events = []

    class Truth:
        def __bool__(self):
            events.append(("truth", finite))
            return finite

    def inspect(value):
        events.append(("finite", value))
        return Truth()

    # This later integer selects the original encoder even if the first
    # callback is truthy. It cannot cause a second observation of that result.
    values = [1.25, 1 << 2048]
    payload = dict(zip(("first", "later"), values, strict=True)) if container == "object" else values
    expected = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    monkeypatch.setattr(primitives.math, "isfinite", inspect)
    actual = primitives.canonical_json(payload)
    assert actual == expected
    assert events == [("finite", 1.25), ("truth", finite)]


@pytest.mark.parametrize("child", ("object", "array"))
@pytest.mark.parametrize("remaining", (0, 1))
@pytest.mark.parametrize("accepted", (False, True))
def test_nested_route_observes_only_the_original_child_and_its_single_truth(monkeypatch, child, remaining, accepted):
    """A depth fallback performs no child callback; an admitted child runs once."""
    events = []

    class Truth:
        def __bool__(self):
            events.append(("truth", accepted))
            return accepted

    def inspect(value, budget):
        events.append(("child", value, budget))
        return Truth()

    if child == "object":
        child_value = {}
        monkeypatch.setattr(primitives, "_plain_json_object", inspect)
        actual = primitives._plain_json_array([child_value], remaining)
    else:
        child_value = []
        monkeypatch.setattr(primitives, "_plain_json_array", inspect)
        actual = primitives._plain_json_object({"child": child_value}, remaining)
    assert actual is (accepted if remaining else False)
    if remaining:
        assert events == [("child", child_value, 0), ("truth", accepted)]
    else:
        assert events == []


@pytest.mark.parametrize(
    ("text", "remaining", "expected"),
    (("", 1, 2), ("λ", 4, 4), ('"', 4, 4), ("\x00", 8, 8), ("😀", 6, 6)),
)
def test_generic_quoted_size_preserves_exact_byte_charges_and_empty_remaining(text, remaining, expected):
    """Literal expected UTF-8/escape sizes are independent of production helpers."""
    assert _wire._quoted_size(text, remaining) == expected


@pytest.mark.parametrize(
    ("text", "remaining", "message"),
    (
        ("\ud800", 0, "valid UTF-8"),
        ('"\ud800', 3, "byte budget"),
        ("λ\ud800", 3, "byte budget"),
    ),
)
def test_generic_quoted_scan_retains_first_error_before_later_characters(text, remaining, message):
    """Surrogates and earlier byte exhaustion keep their original precedence."""
    with pytest.raises(ValueError, match=message):
        _wire._quoted_size(text, remaining)
