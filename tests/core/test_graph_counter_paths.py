"""Independent graph bounds and retained virtual-counter compatibility.

Native JSON bytes come from the standard library; occurrence counts and lexical
depth are separate oracles. Generated cases are mechanical, not observations.
"""

from __future__ import annotations

import json
import random

import pytest
from pydantic import BaseModel, model_serializer

from coleman.core import _wire
from coleman.evaluation.design import _wire as scientific
from tests.core.test_graph_builtin_dispatch import _calls


def _occurrences(value):
    """Count native nodes and mapping keys, revisiting every shared alias."""
    if type(value) is dict:
        return 1 + sum(1 + _occurrences(item) for item in value.values())
    if type(value) is list:
        return 1 + sum(_occurrences(item) for item in value)
    return 1


def _lexical_depth(text):
    """Read generated JSON with an independent literal quote/escape DFA."""
    level = maximum = 0
    quoted = escaped = False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "[{":
            level += 1
            maximum = max(maximum, level)
        elif character in "]}":
            level -= 1
    assert level == 0
    assert not quoted
    assert not escaped
    return maximum


def _native_oracle(value):
    """Return actual UTF8 bytes, occurrence count and independent depth."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return len(text.encode("utf-8")), _occurrences(value), _lexical_depth(text)


def _outcome(visitor, value, maximum_bytes, maximum_items):
    """Retain counters even when the actual traversal rejects its next step."""
    budget = _wire._GraphBudget(maximum_bytes, maximum_items)
    try:
        visitor(value, 0, set(), budget)
    except (ValueError, TypeError) as error:
        return (type(error), str(error)), budget.bytes, budget.items
    return None, budget.bytes, budget.items


@pytest.mark.parametrize(
    "value",
    [0, -7, True, False, None, -0.0, "", 'quote"\\\n', "é雪😀", [], {}, {"k": [0, None, False]}],
)
def test_native_byte_and_item_boundaries_have_independent_exact_counters(value):
    """Both implementations charge the complete native shape at its bounds."""
    size, items, depth = _native_oracle(value)
    assert depth <= 64
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, value, size, items) == (None, size, items)
        assert _outcome(visitor, value, size + 1, items + 1) == (None, size, items)
    for byte_limit in (size - 1, size, size + 1):
        for item_limit in (items - 1, items, items + 1):
            if byte_limit >= size and item_limit >= items:
                _wire.guard_graph(value, maximum_bytes=byte_limit, maximum_items=item_limit)
            else:
                with pytest.raises(ValueError):
                    _wire.guard_graph(value, maximum_bytes=byte_limit, maximum_items=item_limit)


@pytest.mark.parametrize("case", range(8))
def test_permutation_and_alias_metamorphisms_preserve_each_occurrence(case):
    """Reordering keys and rows preserves independently measured native work."""
    rng = random.Random(379_690 + case)
    atoms = [None, False, -3, -0.0, "é雪😀", 'a"\\\n']
    shared = [rng.choice(atoms) for _ in range(6)]
    original = [{"left": shared, "right": shared}, {"left": shared, "right": shared}]
    permuted = [{"right": shared, "left": shared} for _ in range(2)]
    expected = _native_oracle(original)
    assert _native_oracle(permuted) == expected
    for value in (original, permuted):
        size, items, _depth = expected
        for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
            assert _outcome(visitor, value, size, items) == (None, size, items)
        with pytest.raises(ValueError, match="item budget"):
            _wire.guard_graph(value, maximum_bytes=size, maximum_items=items - 1)


def test_public_stock_dispatch_uses_direct_counters_without_changing_node_work():
    """Observe original code objects without modifying guarded counter hooks."""
    value = [{"k": [None, -0.0]}, {"k": [None, -0.0]}]
    size, items, _depth = _native_oracle(value)
    assert items == 11
    with _calls(
        _wire._visit_graph,
        _wire._visit_plain_graph,
        _wire._GraphBudget.item,
        _wire._GraphBudget.charge,
    ) as calls:
        _wire.guard_graph(value, maximum_bytes=size, maximum_items=items)
    assert calls["_visit_graph"] == calls["item"] == calls["charge"] == 0
    assert calls["_visit_plain_graph"] == 9  # Two additional mapping-key occurrences are charged directly.


def test_retained_scientific_aliases_keep_virtual_counter_methods_and_storage():
    """Direct legacy visitors retain actual subclass calls and original fields."""
    assert scientific._GraphBudget is _wire._GraphBudget
    assert scientific._visit_graph is _wire._visit_graph
    assert scientific._visit_mapping is _wire._visit_mapping
    events = []

    class Observed(scientific._GraphBudget):
        """Declare observable legacy counter callbacks."""

        def item(self):
            """Record every occurrence before the original item update."""
            events.append("item")
            super().item()

        def charge(self, amount):
            """Record every byte charge before the original capacity check."""
            events.append(("charge", amount))
            super().charge(amount)

    budget = Observed(9, 3)
    scientific._visit_graph({"key": 0}, 0, set(), budget)
    assert events == ["item", ("charge", 2), "item", ("charge", 6), "item", ("charge", 1)]
    assert vars(budget) == {"maximum_bytes": 9, "maximum_items": 3, "bytes": 9, "items": 3}


def _change_budget_hook(monkeypatch, name, events):
    """Install one explicit changed implementation for a public fallback case."""
    original = _wire._GraphBudget
    replacement: object
    if name == "__dict__":

        class HiddenDictionary(original):
            """A changed storage descriptor cannot become a stock budget."""

            @property
            def __dict__(self):
                """Refuse any new instance dictionary introspection."""
                raise AssertionError("Counter dispatch must not inspect a custom dictionary")

        monkeypatch.setattr(_wire, "_GraphBudget", HiddenDictionary)
        return
    if name == "__init__":
        initialize = original.__init__
        item = original.item

        def initialize_changed(self, maximum_bytes, maximum_items):
            """Construct normally, retaining a genuine per-instance method."""
            events.append("init")
            initialize(self, maximum_bytes, maximum_items)

            def instance_item():
                """Record the actual custom instance callback."""
                events.append("instance-item")
                item(self)

            object.__setattr__(self, "item", instance_item)

        replacement = initialize_changed
    elif name == "item":
        item = original.item

        def item_changed(self):
            """Keep a changed item method observable."""
            events.append("item")
            item(self)

        replacement = item_changed
    elif name == "charge":
        charge = original.charge

        def charge_changed(self, amount):
            """Keep a changed charge method observable."""
            events.append(("charge", amount))
            charge(self, amount)

        replacement = charge_changed
    elif name == "__getattribute__":

        def lookup_changed(self, attribute):
            """Keep actual legacy method lookup observable."""
            if attribute in ("item", "charge"):
                events.append(("lookup", attribute))
            return object.__getattribute__(self, attribute)

        replacement = lookup_changed
    else:
        assert name == "__setattr__"

        def assignment_changed(self, attribute, value):
            """Keep constructor and counter assignments observable."""
            events.append(("set", attribute, value))
            object.__setattr__(self, attribute, value)

        replacement = assignment_changed

    monkeypatch.setattr(original, name, replacement, raising=False)


@pytest.mark.parametrize("name", ("__init__", "item", "charge", "__getattribute__", "__setattr__", "__dict__"))
def test_public_guard_preserves_changed_budget_implementations(monkeypatch, name):
    """Changed methods, instance shadows and storage use literal legacy calls."""
    events = []
    _change_budget_hook(monkeypatch, name, events)
    with _calls(_wire._visit_graph, _wire._visit_plain_graph) as calls:
        scientific.guard_graph({"key": 0}, maximum_bytes=9, maximum_items=3)
    assert calls["_visit_graph"] == 2
    assert calls["_visit_plain_graph"] == 0
    if name == "__init__":
        assert events == ["init", "instance-item", "instance-item", "instance-item"]
    elif name == "item":
        assert events == ["item"] * 3
    elif name == "charge":
        assert events == [("charge", 2), ("charge", 6), ("charge", 1)]
    elif name != "__dict__":
        assert events


@pytest.mark.parametrize("hook", ("item", "charge"))
def test_custom_budget_refusal_cannot_be_skipped_by_public_dispatch(monkeypatch, hook):
    """A selected legacy counter callback remains a real refusal boundary."""
    original = _wire._GraphBudget

    class Refusing(original):
        """Change exactly one virtual method on a selected custom budget."""

    def refuse(*_arguments):
        """Reject before traversal can silently claim admission."""
        raise LookupError("declared-custom-counter-refusal")

    setattr(Refusing, hook, refuse)
    monkeypatch.setattr(_wire, "_GraphBudget", Refusing)
    with pytest.raises(LookupError, match="declared-custom-counter-refusal"):
        _wire.guard_graph([0], maximum_bytes=3, maximum_items=2)


@pytest.mark.parametrize(
    ("value", "byte_limit", "item_limit", "message", "charged", "visited"),
    [
        ({"k": None}, 9, 3, "Graph byte budget exceeded before model serialization", 10, 3),
        ({"k": None}, 10, 2, "Graph item budget exceeded before model validation", 6, 3),
        ([1, float("inf")], 100, 100, "Graph requires finite numeric values", 4, 3),
        ([1, float("inf")], 100, 2, "Graph item budget exceeded before model validation", 4, 3),
        ({"k": "\ud800"}, 100, 100, "Graph strings require valid UTF-8 without lone surrogates", 6, 3),
        ("", 1, 1, "Graph byte budget exceeded before model serialization", 2, 1),
        ({"": None}, 2, 100, "Graph byte budget exceeded before model serialization", 5, 2),
        ({"a": None}, 2, 100, "Graph byte budget exceeded by a UTF-8/escaped string", 2, 2),
    ],
)
def test_failures_retain_hand_counted_first_error_and_post_failure_counters(
    value, byte_limit, item_limit, message, charged, visited
):
    """Helper failures precede charging; capacity failures retain the increment."""
    expected = ((ValueError, message), charged, visited)
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, value, byte_limit, item_limit) == expected


@pytest.mark.parametrize("depth", (63, 64, 65))
def test_depth_has_independent_lexical_oracle_and_original_boundary(depth):
    """A container at depth64 refuses; exactly64 containers still fit."""
    value = 0
    for _ in range(depth):
        value = [value]
    size, items, measured_depth = _native_oracle(value)
    assert measured_depth == depth
    if depth <= 64:
        _wire.guard_graph(value, maximum_bytes=size, maximum_items=items)
    else:
        expected = ((ValueError, "Graph container depth exceeds 64 before validation"), 128, 65)
        for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
            assert _outcome(visitor, value, size, items) == expected


def test_cycles_and_stored_models_keep_actual_reads_without_serializers():
    """A model contributes its own occurrence plus complete actual storage."""

    class Stored(BaseModel):
        """Forbid any shortcut through a possibly lossy serializer."""

        value: object

        @model_serializer
        def refuse_dump(self):
            """Never serialize an unchecked graph to count its bounds."""
            raise AssertionError("Graph preflight must not serialize")

    model = Stored.model_construct(value=None)
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, model, 14, 4) == (None, 14, 4)
    cycle = []
    cycle.append(cycle)
    object.__setattr__(model, "value", model)
    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, cycle, 100, 100) == ((ValueError, "Cannot validate a cyclic container graph"), 2, 2)
        assert _outcome(visitor, model, 100, 100) == ((ValueError, "Cannot validate a cyclic model graph"), 10, 4)


def test_invalid_key_and_opaque_subclasses_refuse_without_conversion_hooks():
    """First invalid keys precede values and no opaque iterator is executed."""

    class Key(str):
        """A string subtype is still an unsupported graph key."""

    class Opaque(list):
        """Keep subclass iteration unavailable to either traversal."""

        def __iter__(self):
            """Detect accidental conversion before an opaque-value refusal."""
            raise AssertionError("Opaque iteration must not run")

    for visitor in (_wire._visit_graph, _wire._visit_plain_graph):
        assert _outcome(visitor, {Key("key"): object()}, 100, 100) == (
            (TypeError, "Graph object keys must be built-in strings"),
            2,
            1,
        )
        assert _outcome(visitor, Opaque([0]), 100, 100) == (
            (TypeError, "Graph contains an unsupported opaque value before validation"),
            0,
            1,
        )


def test_changed_new_preserves_its_instance_counter_hook(tmp_path):
    """Isolate a real allocation hook without changing this process's type slot."""
    import subprocess
    import sys

    code = """
from coleman.core import _wire

class RefusalError(Exception):
    pass

def allocate(cls, *_args):
    value = object.__new__(cls)
    def refuse():
        raise RefusalError('original-budget-item')
    value.item = refuse
    return value

_wire._GraphBudget.__new__ = staticmethod(allocate)
budget = _wire._GraphBudget(100, 100)
assert not _wire._plain_budget(budget)
try:
    _wire.guard_graph(None, maximum_bytes=100, maximum_items=100)
except RefusalError as error:
    assert str(error) == 'original-budget-item'
else:
    raise AssertionError('The original allocation hook must retain its refusal')
print('original-allocation-refusal-preserved')
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "original-allocation-refusal-preserved\n"
    assert _wire._plain_budget(_wire._GraphBudget(100, 100))
