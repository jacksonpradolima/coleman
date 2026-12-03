"""An inherited writer does not certify normalized fingerprint input.

Custom dump containers and actual JSON/canonicalizer hooks keep their historical
normalization and invocation boundaries. These fixtures prevent a raw-byte hash
shortcut from silently changing the existing content-identity contract.
"""

from __future__ import annotations

import hashlib
import json
from types import MethodType

import pytest

from coleman.core import base, primitives


def _digest(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Ordinary(base.VersionedContract):
    value: int = 2


def test_inherited_writer_custom_dump_keeps_duplicate_key_normalization():
    events = []

    class Duplicated(dict):
        def items(self):
            return [("schema_version", 1), ("value", 1), ("value", 2)]

    class CustomDump(_Ordinary):
        def model_dump(self, **_kwargs):
            events.append("actual-model-dump")
            return Duplicated(value=2)

    value = CustomDump(schema_version=1)
    wire = value.to_json()
    assert wire == '{"schema_version":1,"value":1,"value":2}'
    events.clear()
    assert value.fingerprint == _digest('{"schema_version":1,"value":2}')
    assert value.fingerprint != _digest(wire)
    assert events == ["actual-model-dump", "actual-model-dump"]


def test_inherited_writer_custom_dump_keeps_string_subclass_sort_normalization():
    class Reverse(str):
        def __lt__(self, other):
            return str.__gt__(self, other)

    class CustomDump(_Ordinary):
        def model_dump(self, **_kwargs):
            return {Reverse("a"): 2, Reverse("z"): 3, Reverse("schema_version"): 1}

    value = CustomDump(schema_version=1)
    wire = value.to_json()
    assert wire == '{"z":3,"schema_version":1,"a":2}'
    assert value.fingerprint == _digest('{"a":2,"schema_version":1,"z":3}')
    assert value.fingerprint != _digest(wire)


def test_instance_bound_writer_is_called_once_and_its_json_is_normalized():
    events = []
    value = _Ordinary(schema_version=1)

    def writer(self):
        events.append(self)
        return ' {"value":1e0,"schema_version":1} '

    object.__setattr__(value, "to_json", MethodType(writer, value))
    assert value.fingerprint == _digest('{"schema_version":1,"value":1.0}')
    assert events == [value]


@pytest.mark.parametrize("target", ["writer-canonicalizer", "identity-canonicalizer", "fingerprint"])
def test_actual_custom_canonicalizer_and_identity_hooks_remain_invoked(monkeypatch, target):
    events = []
    value = _Ordinary(schema_version=1)
    canonical = primitives.canonical_json
    ordinary = primitives.fingerprint

    def observed(payload):
        events.append(payload)
        if target == "fingerprint":
            return "sha256:" + "e" * 64
        return canonical(payload)

    with monkeypatch.context() as patch:
        if target == "writer-canonicalizer":
            patch.setattr(base, "canonical_json", observed)
        elif target == "identity-canonicalizer":
            patch.setattr(primitives, "canonical_json", observed)
        else:
            patch.setattr(base, "fingerprint", observed)
        actual = value.fingerprint
    assert events == [{"schema_version": 1, "value": 2}]
    expected = "sha256:" + "e" * 64 if target == "fingerprint" else ordinary(events[0])
    assert actual == expected


@pytest.mark.parametrize("operation", ["loads", "dumps"])
def test_actual_json_parser_and_encoder_hooks_are_not_bypassed(monkeypatch, operation):
    events = []
    original = getattr(json, operation)

    def observed(payload, **kwargs):
        events.append(payload)
        return original(payload, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(json, operation, observed)
        actual = _Ordinary(schema_version=1).fingerprint
    assert actual == _digest('{"schema_version":1,"value":2}')
    expected = (
        ['{"schema_version":1,"value":2}']
        if operation == "loads"
        else [
            {"schema_version": 1, "value": 2},
            {"schema_version": 1, "value": 2},
        ]
    )
    assert events == expected


def test_invalid_constructed_content_still_rejects_before_fingerprinting():
    value = _Ordinary.model_construct(schema_version=2, value=2)
    with pytest.raises(ValueError):
        _ = value.fingerprint
