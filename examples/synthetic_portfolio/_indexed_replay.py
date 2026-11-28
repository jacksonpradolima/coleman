"""Fully reconstruct closed portfolio replay metadata with a local index.

This provider implementation retains the public v1 fields, readers, writers and
fingerprints. Dispatch identities describe code, not previously admitted state;
each eligible validation builds its own complete feedback index from scratch.
"""

from __future__ import annotations

# These private implementation seams are shared only with the existing replay.
# pylint: disable=protected-access
# Exact types are essential: subclass callbacks must select the original path.
# pylint: disable=unidiomatic-typecheck
import json
from datetime import UTC, datetime
from decimal import Decimal
from json import decoder, encoder
from types import CodeType, FunctionType, ModuleType
from typing import Any, Self

from pydantic import BaseModel, TypeAdapter, model_validator

from coleman.core import (
    _wire,
    actions,
    base,
    capabilities,
    decisions,
    feedback,
    identity,
    numeric,
    primitives,
    reading,
    sampling,
    splits,
    temporal,
    timing,
    units,
)
from coleman.core.base import CoreContract
from coleman.core.identity import Reference
from coleman.objectives import bindings
from coleman.observations import contracts as observations
from coleman.replay import contracts, revisions
from coleman.replay.contracts import ReplayContinuation, ReplayPolicy, ReplayState
from coleman.replay.engine import CausalReplay, ReplayConsumer
from coleman.results import domain

# The provider imports this private selector after PortfolioReplayHost exists.
# Suppress only this intentional reverse edge; other cycles remain checked.
# pylint: disable-next=cyclic-import
from . import replay as provider


def _namespace(value: ModuleType | type | json.JSONEncoder | json.JSONDecoder) -> tuple[tuple[str, object], ...]:
    """Capture immutable dispatch identities without reading a state instance."""
    return tuple(vars(value).items())


type _FunctionDispatch = tuple[
    FunctionType,
    CodeType,
    tuple[object, ...] | None,
    dict[str, object] | None,
    tuple[tuple[str, object], ...],
]


def _functions(namespace: tuple[tuple[str, object], ...]) -> tuple[FunctionType, ...]:
    """Select stock Python functions and actual descriptor accessors only."""
    selected = []
    for _name, member in namespace:
        if type(member) is FunctionType:
            selected.append(member)
        elif (
            isinstance(member, (staticmethod, classmethod))
            and type(member) in (staticmethod, classmethod)
            and type(member.__func__) is FunctionType
        ):
            selected.append(member.__func__)
        elif type(member) is property:
            selected.extend(value for value in (member.fget, member.fset, member.fdel) if type(value) is FunctionType)
    return tuple(selected)


def _function_dispatch(namespace: tuple[tuple[str, object], ...]) -> tuple[_FunctionDispatch, ...]:
    """Record code/default dispatch, without claiming deep Python immutability."""
    return tuple(
        (value, value.__code__, value.__defaults__, value.__kwdefaults__, tuple((value.__kwdefaults__ or {}).items()))
        for value in _functions(namespace)
    )


def _stock_functions(expected: tuple[_FunctionDispatch, ...]) -> bool:
    """Reject reassigned code/defaults and shallow keyword-default mutations."""
    return all(
        value.__code__ is code
        and value.__defaults__ is defaults
        and value.__kwdefaults__ is keywords
        and (
            keywords is None
            or len(keywords) == len(members)
            and all(name in keywords and keywords[name] is member for name, member in members)
        )
        for value, code, defaults, keywords, members in expected
    )


_MODULES = (
    _wire,
    actions,
    base,
    capabilities,
    decisions,
    feedback,
    identity,
    numeric,
    primitives,
    reading,
    sampling,
    splits,
    temporal,
    timing,
    units,
    bindings,
    observations,
    contracts,
    revisions,
    domain,
    json,
    decoder,
    encoder,
)
_MODELS = frozenset(
    value
    for module in _MODULES
    for value in vars(module).values()
    if isinstance(value, type) and issubclass(value, BaseModel)
)
_NAMESPACES = tuple(
    (value, _namespace(value))
    for value in (
        *_MODULES,
        *_MODELS,
        BaseModel,
        TypeAdapter,
        provider.PortfolioReplayHost,
        json.JSONEncoder,
        json.JSONDecoder,
        vars(json)["_default_encoder"],
        vars(json)["_default_decoder"],
    )
)
_HOST_NAMES = frozenset(provider.PortfolioReplayHost.__dict__)
_complete_validator = revisions._validate_complete_state
_FUNCTION_DISPATCH = tuple(member for _value, namespace in _NAMESPACES for member in _function_dispatch(namespace))


def _stock_dispatch() -> bool:
    """Choose the original path before callbacks when selected code changed."""
    return all(
        len(vars(value)) == len(expected)
        and all(name in vars(value) and vars(value)[name] is member for name, member in expected)
        for value, expected in (*_NAMESPACES, (_IndexedPortfolioReplayState, _INDEXED_NAMESPACE))
    ) and _stock_functions((*_FUNCTION_DISPATCH, *_INDEXED_FUNCTION_DISPATCH))


def _plain_graph(value: Any, active: set[int]) -> bool:  # pylint: disable=too-many-return-statements
    """Recognize exact stored model/scalar forms without getters or writers."""
    kind = type(value)
    if value is None or kind in (str, int, float, bool, Decimal):
        return True
    if kind is datetime:
        return value.tzinfo is UTC
    if kind not in _MODELS and kind is not _IndexedPortfolioReplayState and kind not in (tuple, list, dict):
        return False
    address = id(value)
    if address in active:
        return False
    active.add(address)
    try:
        if kind in _MODELS or kind is _IndexedPortfolioReplayState:
            # Read actual storage without a caller's __dict__ property.
            # pylint: disable-next=unnecessary-dunder-call
            stored = BaseModel.__dict__["__dict__"].__get__(value, kind)
            return all(type(key) is str and _plain_graph(item, active) for key, item in stored.items())
        if kind is dict:
            return all(type(key) is str and _plain_graph(item, active) for key, item in value.items())
        return all(_plain_graph(item, active) for item in value)
    finally:
        active.remove(address)


def _closed_state(value: ReplayState) -> bool:
    """Preselect only the provider's exact immutable public v1 value forms."""
    return (
        type(value) is _IndexedPortfolioReplayState
        and _stock_dispatch()
        and _plain_graph(value, set())
        and value.policy.stream == provider.TASK
        and value.policy.source == provider.SOURCE
        and value.state_codec == provider.CODEC
        and value.policy.parent is None
        and value.policy.delivery == "synchronous"
        and value.policy.specialists is False
    )


def _closed_host(value: object) -> bool:
    """Preserve custom host classes and per-instance method/property hooks."""
    return (
        type(value) is provider.PortfolioReplayHost
        and _stock_dispatch()
        and not _HOST_NAMES.intersection(object.__getattribute__(value, "__dict__"))
    )


class _IndexedPortfolioReplayState(ReplayState):
    """Keep v1 metadata semantics while indexing one full reconstruction.

    Notes
    -----
    Every construction, copy admission, writer and fingerprint revalidates all
    fields and reconstructs the complete trace. Unknown versions still reject.
    Custom code or value forms select the original validator before indexed
    callbacks. This closed trusted provider is not an arbitrary Python sandbox.
    Dispatch checks cover actual Python code/default objects and shallow keyword
    defaults, not arbitrary changes inside mutable globals or default objects.
    Trusted code must remain unchanged throughout one validation operation.
    No state, signature, decision or validation result is cached here.
    """

    @model_validator(mode="after")
    def _state(self) -> Self:
        """Retain original malformed-data authority after stock reconstruction."""
        if not _closed_state(self):
            revisions._validate_complete_state(self)
            return self
        try:
            _complete_validator(self, indexed=True)
        except (TypeError, ValueError):
            # Only unchanged pure stock code entered this branch. The original
            # validator retains its primary malformed-data refusal/diagnostic.
            # Customized callbacks never reach this post-index fallback.
            _complete_validator(self)
        return self


_INDEXED_NAMESPACE = _namespace(_IndexedPortfolioReplayState)
_INDEXED_FUNCTION_DISPATCH = _function_dispatch(_INDEXED_NAMESPACE)


class _PortfolioReplay[S: CoreContract](CausalReplay[S]):
    """Select a complete indexed validator only for this stock provider.

    Parameters
    ----------
    host : ReplayConsumer
        Actual independently owned provider. Custom classes/hooks keep the
        original complete metadata route, without running indexed callbacks.
    policy : ReplayPolicy
        Existing v1 source, capability and explicit clock/lineage contract.
    state_type : type of CoreContract
        Actual complete concrete provider snapshot, never selected by wire data.
    state_codec : Reference
        Existing explicit host-state interpretation.

    Raises
    ------
    ValueError, TypeError
        Any existing complete construction or source/codec/trace invariant fails.

    Notes
    -----
    Base setup and restore still fully admit the public state first. A second
    complete admission chooses this private representation inside the original
    host-failure boundary. Public continuation export/read remains public v1.
    This changes no host arithmetic, writer, causal fingerprint or effect law.
    """

    def __init__(
        self,
        host: ReplayConsumer[S],
        policy: ReplayPolicy,
        *,
        state_type: type[S],
        state_codec: Reference,
    ) -> None:
        """Admit a fresh complete origin before selecting its private validator."""
        super().__init__(host, policy, state_type=state_type, state_codec=state_codec)
        with self._host_boundary():
            self._admit_indexed_metadata()

    def _admit_indexed_metadata(self) -> None:
        """Re-admit the actual fully validated state; retain no caller witness."""
        if type(self) is _PortfolioReplay and _closed_host(self._host):
            self._state = _IndexedPortfolioReplayState.model_validate(self._state.model_dump(mode="python"))

    def _validate_state(self, state: ReplayState) -> ReplayState:
        """Reconstruct each replacement without sharing an earlier admission."""
        if type(self) is _PortfolioReplay and _closed_host(self._host) and type(state) is _IndexedPortfolioReplayState:
            return _IndexedPortfolioReplayState.model_validate(state)
        return super()._validate_state(state)

    @classmethod
    def from_continuation(
        cls,
        host: ReplayConsumer[S],
        continuation: ReplayContinuation[S],
        *,
        state_type: type[S],
        state_codec: Reference,
    ) -> Self:
        """Restore original complete bytes, then admit the selected metadata.

        Parameters
        ----------
        host : ReplayConsumer
            Fresh actual provider, restored through the unchanged base routine.
        continuation : ReplayContinuation
            Complete v1 metadata and concrete host state, with all original
            producer/source/codec joins. JSON-selected imports are unsupported.
        state_type : type of CoreContract
            Trusted concrete snapshot type selected by this fresh host.
        state_codec : Reference
            Existing host-state codec; mismatches refuse before acceptance.

        Returns
        -------
        Self
            Fresh independently owned session. Stock metadata is completely
            re-admitted as the private subtype; custom routes remain public v1.

        Raises
        ------
        ValueError, TypeError
            Any existing reader, restore, binding or complete-state check fails.
        Exception
            Original host failures propagate and invalidate the new session.

        Notes
        -----
        No I/O, durable acknowledgement, source acquisition or state migration
        occurs. Cold base restoration uses ``cls.__new__``, so the explicit
        re-admission also runs here rather than relying on ``__init__``.
        """
        result = super().from_continuation(host, continuation, state_type=state_type, state_codec=state_codec)
        with result._host_boundary():
            result._admit_indexed_metadata()
        return result
