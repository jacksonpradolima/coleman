"""Native identities retain public refusal outside an exact live reader scope."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import Context, copy_context
from copy import copy
from pathlib import Path
from typing import Any, cast

import pytest

from coleman.core import _wire, base, primitives
from coleman.problems.portfolio import Book, contracts
from coleman.problems.portfolio._identity import _live_native_scope, _native_identity_scope, _NativeIdentity
from examples.synthetic_portfolio import compact_state
from examples.synthetic_portfolio.compact_state import ExperimentBodyV3
from examples.synthetic_portfolio.flow_contracts import ExperimentStateV2
from tests.problems.portfolio.test_accounting import book


@pytest.fixture(scope="module", name="body")
def _body():
    """Read actual two-period evidence without executing or fitting a new run."""
    fixture = Path(__file__).parent / "fixtures/normalized-state-v2/emitted-two-state-v2.json"
    original = ExperimentStateV2.from_json(fixture.read_bytes())
    return ExperimentBodyV3.model_validate(ExperimentBodyV3.capture_candidate(original))


def test_copied_scope_cannot_outlive_interruption_or_cross_an_actual_thread():
    class Interrupted(BaseException):
        """Interrupt the actual metadata context after a live context copy."""

    valid = book()
    unchecked = valid.model_copy(update={"schema_version": 2})
    identity = _NativeIdentity()
    copied: Context | None = None

    def interrupt_live_scope():
        nonlocal copied
        with _native_identity_scope():
            assert _live_native_scope()
            assert identity.of(valid) == valid.fingerprint
            copied = copy_context()
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(copied.run, identity.of, unchecked)
                with pytest.raises(ValueError, match="schema_version"):
                    future.result(timeout=5)
            raise Interrupted

    with pytest.raises(Interrupted):
        interrupt_live_scope()
    assert copied is not None
    assert not _live_native_scope()
    for context in (copy_context(), copied):
        with pytest.raises(ValueError, match="schema_version"):
            context.run(identity.of, unchecked)


@contextmanager
def _unsupported_reader(kind: str) -> Iterator[type[ExperimentBodyV3]]:
    """Use a real widened schema and restore the original compiled reader."""
    if kind == "subclass":

        class WiderBody(ExperimentBodyV3):
            """Consumer extension whose catalogue no longer admits native fields."""

            catalogues: Any

        yield WiderBody
        return

    original = dict(vars(ExperimentBodyV3))
    missing = object()
    fields = dict(ExperimentBodyV3.model_fields)
    fields["catalogues"] = copy(fields["catalogues"])
    cast(Any, fields["catalogues"]).annotation = Any
    try:
        ExperimentBodyV3.__pydantic_fields__ = fields
        ExperimentBodyV3.model_rebuild(force=True)
        yield ExperimentBodyV3
    finally:
        for name in tuple(vars(ExperimentBodyV3)):
            if name not in original:
                delattr(ExperimentBodyV3, name)
        for name, value in original.items():
            if vars(ExperimentBodyV3).get(name, missing) is not value:
                setattr(ExperimentBodyV3, name, value)


@pytest.mark.parametrize("kind", ["subclass", "rebuilt"])
def test_unsupported_body_schema_masks_parent_scope_and_retains_native_refusal(body, kind):
    index = body.periods[0].recipes[0].before
    books = list(body.catalogues.books)
    books[index] = books[index].model_copy(update={"schema_version": 2})
    catalogues = body.catalogues.model_copy(update={"books": tuple(books)})
    supplied = body.model_dump(mode="python") | {"catalogues": catalogues}
    with _native_identity_scope():
        assert _live_native_scope()
        # Any catalogue bypasses nested native admission. The real original
        # fingerprint must still reject its future Book header before an
        # input-digest mismatch can hide the missing native reader.
        with _unsupported_reader(kind) as reader, pytest.raises(ValueError, match="schema_version"):
            reader.model_validate(supplied)
        assert _live_native_scope()
    assert compact_state._NATIVE_READER_DISPATCH.unchanged()
    assert ExperimentBodyV3.model_validate(body).next_index == 2


def _changed_callback(monkeypatch, seam: str, calls: list[str]):
    """Customize a real public callback without replacing the Book principal."""

    def refusing(*_args, **_kwargs):
        calls.append(seam)
        raise RuntimeError("declared native callback refusal")

    if seam == "writer":
        monkeypatch.setattr(base.VersionedContract, "to_json", refusing)
    elif seam == "descriptor":
        monkeypatch.setattr(Book, "cash", property(refusing), raising=False)
    elif seam == "budget":
        monkeypatch.setattr(_wire._GraphBudget, "item", refusing)
    elif seam == "gcd":
        monkeypatch.setattr(contracts, "gcd", refusing)
    else:
        original = primitives._plain_json_tree

        def observed(*args, **kwargs):
            calls.append(seam)
            return original(*args, **kwargs)

        monkeypatch.setattr(primitives, "_plain_json_tree", observed)


@pytest.mark.parametrize("seam", ["writer", "descriptor", "budget", "primitive", "gcd"])
def test_live_scope_preserves_actual_custom_public_refusal_or_callback_trace(monkeypatch, seam):
    value = book()
    calls: list[str] = []
    _changed_callback(monkeypatch, seam, calls)
    expected = None
    if seam == "primitive":
        expected = value.fingerprint
    else:
        with pytest.raises(RuntimeError, match="declared native callback refusal"):
            _ = value.fingerprint
    ordinary = tuple(calls)
    assert ordinary
    calls.clear()
    with _native_identity_scope():
        if seam == "primitive":
            assert _NativeIdentity().of(value) == expected
        else:
            identity = _NativeIdentity()
            with pytest.raises(RuntimeError, match="declared native callback refusal"):
                identity.of(value)
    assert tuple(calls) == ordinary
