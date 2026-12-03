"""Private native identities inside one complete, explicitly scoped reader.

Every mathematical input still passes its actual native reader. The scope stores
only original dispatch eligibility and lifetime, never an input, digest or
admission result. Public portfolio math and fingerprints outside the selected
provider reader keep their original complete validation behavior.
"""

# Selection must not invoke subclass conversion, comparison or getter hooks.
# pylint: disable=unidiomatic-typecheck

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import get_ident
from typing import Any

from coleman.core import _wire, base
from coleman.core._wire import _ORIGINAL_DISPATCH as _WIRE_ORIGIN
from coleman.core.base import _ORIGINAL_DISPATCH as _BASE_ORIGIN
from coleman.core.base import _PYDANTIC_DISPATCH
from coleman.core.identity import _ORIGINAL_DISPATCH as _REFERENCE_ORIGIN
from coleman.core.primitives import _JSON_LIBRARY_DISPATCHES
from coleman.core.primitives import _ORIGINAL_DISPATCH as _PRIMITIVES_ORIGIN
from coleman.core.reading import _ORIGINAL_DISPATCH as _READING_ORIGIN
from coleman.core.temporal import _ORIGINAL_DISPATCH as _TEMPORAL_ORIGIN
from coleman.problems.portfolio.contracts import (
    _NATIVE_CONFIGS,
    _NATIVE_NAMES,
    _NATIVE_SCHEMAS,
    _RATIONAL_DISPATCHES,
    Book,
    Fees,
    PortfolioContract,
    PricePanel,
    Target,
)
from coleman.problems.portfolio.contracts import _ORIGINAL_DISPATCH as _NATIVE_ORIGIN

_ROOTS = (Book, PricePanel, Target, Fees)
_ORIGINS = (
    _BASE_ORIGIN,
    _WIRE_ORIGIN,
    _PRIMITIVES_ORIGIN,
    _READING_ORIGIN,
    _TEMPORAL_ORIGIN,
    _REFERENCE_ORIGIN,
    _NATIVE_ORIGIN,
    _PYDANTIC_DISPATCH,
    *_JSON_LIBRARY_DISPATCHES,
    *_RATIONAL_DISPATCHES,
)


def _same_config(kind: type[Any], original: tuple[tuple[str, Any], ...]) -> bool:
    """Observe shallow immutable configuration values without their equality."""
    current = kind.model_config
    return (
        type(current) is dict
        and len(current) == len(original)
        and all(name in current and current[name] is value for name, value in original)
    )


def _stock_dispatch() -> bool:
    """Inspect complete owning-module metadata once per actual body read."""
    return (
        all(origin.unchanged() for origin in _ORIGINS)
        and all(_same_config(kind, original) for kind, original in _NATIVE_CONFIGS)
        and all(
            kind.__mro__ is ancestry
            and kind.__pydantic_validator__ is validator
            and kind.__pydantic_serializer__ is serializer
            for kind, ancestry, validator, serializer in _NATIVE_SCHEMAS
        )
    )


def _native_shape(value: Any) -> bool:
    """Recognize exact admitted native storage without claiming admission.

    The actual reader has already checked fields and mathematics. Unknown
    storage, subclasses, instance shadows and nonstandard timestamp forms use
    the public fingerprint. This walk invokes no unknown getter, conversion,
    equality or hashing callback and retains every repeated occurrence.
    """
    kind = type(value)
    if kind is str or kind is int or value is None:
        return True
    if kind is datetime:
        return value.tzinfo is UTC
    if kind is tuple:
        return all(_native_shape(child) for child in value)
    for native, names in _NATIVE_NAMES:
        if kind is native:
            stored = _wire.model_storage(value)
            return (
                type(stored) is dict
                and all(type(name) is str for name in stored)
                and stored.keys() == names
                and all(_native_shape(child) for child in stored.values())
            )
    return False


@dataclass
class _ReaderFrame:
    """Retain only code eligibility and the current synchronous reader lifetime."""

    process: int
    thread: int
    stock: bool
    live: bool = True


_FRAME: ContextVar[_ReaderFrame | None] = ContextVar("coleman_native_identity_reader", default=None)


def _live_native_scope() -> bool:
    """Refuse missing, finished, copied-thread and fork-inherited metadata."""
    frame = _FRAME.get()
    return (
        frame is not None
        and frame.live
        and frame.stock
        and frame.process == os.getpid()
        and frame.thread == get_ident()
    )


@contextmanager
def _native_identity_scope() -> Iterator[None]:
    """Scope original dispatch metadata to one complete selected body reader.

    Yields
    ------
    None
        No admission flag, data or mathematical result is returned.

    Notes
    -----
    Only the explicit first-party provider wrap-validator may enter this scope
    after checking its exact outer schema. Every field/catalog reader and the
    complete after-validator audit still execute. The frame is invalidated and
    the ContextVar token reset even for BaseException. Copied contexts cannot
    retain eligibility after completion, across threads or after a process fork.
    Nested scopes reset to their parent's still-current frame on exit.
    """
    frame = _ReaderFrame(os.getpid(), get_ident(), _stock_dispatch())
    token = _FRAME.set(frame)
    try:
        yield
    finally:
        frame.live = False
        _FRAME.reset(token)


@contextmanager
def _without_native_identity_scope() -> Iterator[None]:
    """Mask inherited eligibility while an unsupported outer reader executes.

    Yields
    ------
    None
        Original public native fingerprint behavior remains selected.

    Notes
    -----
    The previous context is restored in finally without changing its lifetime.
    No input, authority flag or cached reader result is accepted.
    """
    token = _FRAME.set(None)
    try:
        yield
    finally:
        _FRAME.reset(token)


class _NativeIdentity:  # pylint: disable=too-few-public-methods
    """Identify native inputs lazily at their original settlement call sites.

    Notes
    -----
    Known native validators only reject or return the same admitted fields;
    normalized exact UTC timestamps are idempotent. The full native readers
    remain mandatory. Trusted callbacks are pure and framework implementations
    remain unchanged during each call; this is not an arbitrary-Python sandbox.
    No result is cached, even for repeated identities of the same object.
    """

    def of(self, value: PortfolioContract) -> str:
        """Return the original normalized identity of an admitted native child.

        Parameters
        ----------
        value : PortfolioContract
            Child already admitted by the running provider reader's actual
            native catalog. Unsupported shapes use the public fingerprint.

        Returns
        -------
        str
            Complete normalized SHA-256 content identity, without I/O or ACK.

        Raises
        ------
        ValueError, TypeError
            The actual public writer, serializer or canonical/JSON operation
            refuses. Callback exceptions retain their original propagation.

        Notes
        -----
        Outside the live same-process/same-thread scope no metadata scan or
        shortcut runs. Within it only redundant native revalidation is omitted;
        actual model_dump, the current writer canonicalizer, JSON parse and
        normalized fingerprint all execute in their original order.
        """
        if _live_native_scope() and any(type(value) is native for native in _ROOTS) and _native_shape(value):
            return base.fingerprint(base.json.loads(base.canonical_json(value.model_dump(mode="json"))))
        return value.fingerprint
