"""Stable in-place callback changes retain the original graph admission path."""

from types import FunctionType

import pytest

from coleman.core import _wire


def _refuse_counter(self, *arguments):
    raise RuntimeError("changed counter code")


def _refuse_quoted(value, remaining):
    raise RuntimeError("changed quoted code")


@pytest.mark.parametrize("hook", ["item", "charge", "quoted"])
def test_in_place_refusal_keeps_the_original_callback_before_admission(monkeypatch, hook):
    """Changing code without rebinding cannot turn an actual refusal into success."""
    is_quoted = hook == "quoted"
    target = _wire._quoted_size if is_quoted else getattr(_wire._GraphBudget, hook)
    replacement = _refuse_quoted if is_quoted else _refuse_counter
    value = {"ordinary_key": None} if is_quoted else None
    message = "changed quoted code" if is_quoted else "changed counter code"
    monkeypatch.setattr(target, "__code__", replacement.__code__)
    budget = _wire._GraphBudget(100, 100)
    active = set()
    with pytest.raises(RuntimeError, match=message):
        _wire._visit_graph(value, 0, active, budget)
    with pytest.raises(RuntimeError, match=message):
        _wire.guard_graph(value, maximum_bytes=100, maximum_items=100)
    current = _wire._quoted_size if is_quoted else getattr(_wire._GraphBudget, hook)
    assert current is target


def _observed_counter(self, *arguments):
    type(self)._dispatch_events.append(arguments)
    return type(self)._dispatch_original(self, *arguments)


@pytest.mark.parametrize("hook", ["item", "charge"])
def test_in_place_counter_code_keeps_every_original_alias_callback(monkeypatch, hook):
    """The complete virtual-counter trace agrees with the original visitor."""
    target = getattr(_wire._GraphBudget, hook)
    original = FunctionType(
        target.__code__, target.__globals__, target.__name__, target.__defaults__, target.__closure__
    )
    events = []
    monkeypatch.setattr(_wire._GraphBudget, "_dispatch_events", events, raising=False)
    monkeypatch.setattr(_wire._GraphBudget, "_dispatch_original", staticmethod(original), raising=False)
    monkeypatch.setattr(target, "__code__", _observed_counter.__code__)
    shared = {"ordinary_key": [None, 17, "retained"]}
    value = [shared, shared]
    budget = _wire._GraphBudget(1000, 1000)
    _wire._visit_graph(value, 0, set(), budget)
    expected = tuple(events)
    events.clear()
    _wire.guard_graph(value, maximum_bytes=1000, maximum_items=1000)
    assert expected
    assert tuple(events) == expected
    assert getattr(_wire._GraphBudget, hook) is target
