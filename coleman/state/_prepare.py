"""Private complete-inventory validation before fresh owner construction."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any, cast

from coleman.core._dispatch import _ClassState, _dispatch_snapshot, _FunctionState
from coleman.core.protocols import Stateful
from coleman.replay.retained_contracts import RetainedContinuation
from coleman.state import _disk
from coleman.state.components import (
    ComponentBinding,
    ComponentCodec,
    ComponentValue,
    PreparedCollection,
    StagedCollection,
    StateBytes,
    _encode_with_signature,
    _state_signature,
    _stock_restore_exports,
    _stock_restore_stage,
    child_frontier,
)
from coleman.state.storage_contracts import (
    ChildFrontier,
    CollectionDefinition,
    CollectionManifest,
    CommitRequest,
    ComponentSpec,
    ExecutionCompatibility,
    MigrationReceipt,
    StateBlobRef,
    StorageLimits,
)

_COMPONENT_BYTES_EXCEEDED = "Component exceeds its persisted encoded byte ceiling"
_COLLECTION_BYTES_EXCEEDED = "Complete collection exceeds its persisted encoded byte ceiling"

type Bindings = tuple[ComponentBinding[Any, Any], ...]
type Values = tuple[ComponentValue[Any], ...]
type Codecs = tuple[ComponentCodec[Any], ...]


@dataclass(frozen=True)
class _ReaderDispatch:
    """Capture selected-reader class/MRO metadata before actual admission.

    This shallow code/configuration observation covers compiled Pydantic
    reader/serializer bindings and inherited Python entry points. It stores no
    input, validation decision or digest and does not freeze arbitrary globals.
    """

    classes: tuple[_ClassState, ...]
    functions: tuple[_FunctionState, ...]

    @classmethod
    def capture(cls, state_type: type[Any]) -> _ReaderDispatch:
        """Observe exact class bindings without invoking their descriptors."""
        classes = tuple(_ClassState.capture(owner) for owner in type.__getattribute__(state_type, "__mro__"))
        return cls(classes, _dispatch_snapshot(tuple(member for owner in classes for _name, member in owner.members)))

    def unchanged(self) -> bool:
        """Require the original entry points, compiled readers and config."""
        return all(owner.unchanged() for owner in self.classes) and all(
            function.unchanged() for function in self.functions
        )


@dataclass(frozen=True)
class _PublicationValue:
    """Keep this build's actual bytes and pre-reader complete typed signatures."""

    value: ComponentValue[Any]
    encoded: StateBytes
    signature: Hashable
    binding_signature: Hashable
    state_type: type[Any]
    reader: _ReaderDispatch


@dataclass(frozen=True)
class _Publication:
    """Own one build/publication operation; never a public validation witness."""

    prepared: PreparedCollection
    bindings: Bindings
    values: tuple[_PublicationValue, ...] | None
    manifest_fingerprint: str


@dataclass(frozen=True)
class _PublicationReadback:
    """Keep actual second-reader values only through their own publication."""

    publication: _Publication
    decoded: tuple[Any, ...]


def _bounded(values: object) -> None:
    """Reject non-tuple/oversize in-process inventories before enumeration."""
    if type(values) is not tuple or not 1 <= len(values) <= 128:  # pylint: disable=unidiomatic-typecheck
        raise ValueError("Concrete state inventories require a tuple of one through128 components")


def bound_codecs(bindings: Bindings) -> Codecs:
    """Select a finite concrete inventory without invoking any host callback.

    Parameters
    ----------
    bindings : tuple of ComponentBinding
        One through128 explicit trusted in-process component bindings.

    Returns
    -------
    tuple of ComponentCodec
        Concrete codecs in the supplied enumeration order.

    Raises
    ------
    ValueError, TypeError
        Mutable/unbounded inventory or a nonbinding entry, before enumeration
        of an unsupported container or any factory/inspector/restore call.
    """
    _bounded(bindings)
    if any(not isinstance(item, ComponentBinding) for item in bindings):
        raise TypeError("State bindings require concrete ComponentBinding entries")
    return tuple(item.codec for item in bindings)


def inventory(definition: CollectionDefinition, codecs: Codecs) -> Codecs:
    """Require exactly one concrete codec for every declared owner.

    Parameters
    ----------
    definition : CollectionDefinition
        Exact complete component inventory.
    codecs : tuple of ComponentCodec
        Finite caller-selected concrete readers, with no dynamic import lookup.

    Returns
    -------
    tuple of ComponentCodec
        Canonical owner order after exact binding/inventory comparison.

    Raises
    ------
    ValueError
        Missing/duplicate/extra owner or incompatible complete binding.

    Notes
    -----
    Sorts descriptors only; no decoder, factory, owner, file or RNG is called.
    """
    _bounded(codecs)
    if any(not isinstance(item, ComponentCodec) for item in codecs):
        raise TypeError("State inventory requires concrete ComponentCodec entries")
    ordered = tuple(sorted(codecs, key=lambda item: item.binding.owner.id))
    if tuple(item.binding for item in ordered) != tuple(item.binding for item in definition.components):
        raise ValueError("Concrete codecs must match the exact complete declared component inventory")
    return ordered


def encoded(definition: CollectionDefinition, values: Values, limits: StorageLimits) -> tuple[StateBytes, ...]:
    """Encode complete typed values before any fresh owner is constructed.

    Parameters
    ----------
    definition : CollectionDefinition
        Required exact owner inventory.
    values : tuple of ComponentValue
        Actual concrete snapshots selected by trusted caller codecs.
    limits : StorageLimits
        Per-component and total canonical encoded-byte ceilings.

    Returns
    -------
    tuple of StateBytes
        Complete canonical bytes in declared owner order.

    Raises
    ------
    ValueError, TypeError
        Inventory/type/binding mismatch or encoded capacity overflow.

    Notes
    -----
    Calls trusted pure model/codec validation, not factories/restores or file I/O.
    Unknown callback errors propagate; codecs are not a Python sandbox.
    """
    _bounded(values)
    if any(not isinstance(item, ComponentValue) for item in values):
        raise TypeError("State values require concrete ComponentValue entries")
    inventory(definition, tuple(item.codec for item in values))
    ordered = tuple(sorted(values, key=lambda item: item.codec.binding.owner.id))
    result: list[StateBytes] = []
    total = 0
    for item in ordered:
        content = item.codec.encode(item.value)
        if content.byte_count > limits.maximum_component_bytes:
            raise ValueError(_COMPONENT_BYTES_EXCEEDED)
        total += content.byte_count
        if total > limits.maximum_collection_bytes:
            raise ValueError(_COLLECTION_BYTES_EXCEEDED)
        result.append(content)
    return tuple(result)


def frontiers(definition: CollectionDefinition, values: Values, bindings: Bindings) -> tuple[ChildFrontier, ...]:
    """Verify trusted inspectors against each actual replay continuation.

    Parameters
    ----------
    definition : CollectionDefinition
        Complete owner roles, child identities and explicit frontier profiles.
    values : tuple of ComponentValue
        Already validated complete typed snapshots in the candidate inventory.
    bindings : tuple of ComponentBinding
        Exact concrete codecs and trusted pure frontier inspectors.

    Returns
    -------
    tuple of ChildFrontier
        Actual canonical replay-child frontiers; direct components contribute none.

    Raises
    ------
    ValueError, TypeError, KeyError
        Incomplete/wrong inventory, codec mismatch, invalid replay state or a
        declared inspector differing from the standard concrete frontier.

    Notes
    -----
    Calls inspectors and model validation only; no factory/restore/update/file I/O.
    Custom inspectors remain trusted code and must be pure and bounded.
    """
    _bounded(values)
    inventory(definition, bound_codecs(bindings))
    actual = {item.codec.binding.owner.id: item for item in values}
    inspectors = {item.codec.binding.owner.id: item for item in bindings}
    result = []
    for spec in definition.components:
        item = actual[spec.binding.owner.id]
        binding = inspectors[spec.binding.owner.id]
        if binding.codec.state_type is not item.codec.state_type:
            raise ValueError("Supplied component binding has a different concrete state type")
        inspected = binding.frontier(item.value)
        if spec.frontier_profile == "none":
            if inspected is not None:
                raise ValueError("Publication-only owner cannot invent a replay frontier")
        else:
            expected = _replay_frontier(spec, item, inspected)
            result.append(expected)
    return tuple(sorted(result, key=lambda item: item.child.id))


def _replay_frontier(spec: ComponentSpec, item: ComponentValue[Any], inspected: ChildFrontier | None) -> ChildFrontier:
    """Verify one already-inspected replay owner against its concrete state.

    Parameters
    ----------
    spec : ComponentSpec
        Complete declared replay component and its child identity.
    item : ComponentValue
        Validated supplied owner state with the exact caller-selected codec.
    inspected : ChildFrontier or None
        Result of the trusted inspector already called by ``frontiers``.

    Returns
    -------
    ChildFrontier
        Standard frontier derived from the complete actual continuation.

    Raises
    ------
    ValueError, TypeError
        Missing concrete continuation/child or a mismatched inspector result.

    Notes
    -----
    Revalidates and reads declared state only; calls no inspector, factory,
    restore operation, RNG or filesystem API.
    """
    if not isinstance(item.value, RetainedContinuation) or spec.child is None:
        raise ValueError("Replay owner requires a complete concrete RetainedContinuation")
    expected = child_frontier(item.value, child=spec.child)
    if inspected != expected:
        raise ValueError("Inspector differs from the actual replay state frontier")
    return expected


def build(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    definition: CollectionDefinition,
    compatibility: ExecutionCompatibility,
    request: CommitRequest,
    values: Values,
    bindings: Bindings,
    limits: StorageLimits,
    migration: MigrationReceipt | None = None,
) -> PreparedCollection:
    """Validate one complete candidate before publishing any byte.

    Parameters
    ----------
    definition : CollectionDefinition
        Exact current or explicitly proposed migration target inventory.
    compatibility : ExecutionCompatibility
        Explicit actual target runtime and required copied-owner/mapping bindings.
    request : CommitRequest
        Complete command and original acknowledged predecessor.
    values : tuple of ComponentValue
        Every actual concrete owner snapshot, exactly once.
    bindings : tuple of ComponentBinding
        Every exact concrete codec and pure frontier inspector.
    limits : StorageLimits
        Per-component, collection and manifest encoded-byte ceilings.
    migration : MigrationReceipt or None, optional
        Explicit known mapping evidence only for codec_migration.

    Returns
    -------
    PreparedCollection
        Complete validated manifest and concrete values in canonical owner order.

    Raises
    ------
    ValueError, TypeError
        Version/type/binding/inventory/frontier/ancestry mismatch or capacity overflow.

    Notes
    -----
    Encodes and calls trusted inspectors without owner construction, restore,
    publication or acknowledgement. A prepared manifest is not a committed head.
    """
    content = encoded(definition, values, limits)
    actual = frontiers(definition, values, bindings)
    return _assembled(definition, compatibility, request, values, content, actual, limits, migration)


def _assembled(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    definition: CollectionDefinition,
    compatibility: ExecutionCompatibility,
    request: CommitRequest,
    values: Values,
    content: tuple[StateBytes, ...],
    actual: tuple[ChildFrontier, ...],
    limits: StorageLimits,
    migration: MigrationReceipt | None,
) -> PreparedCollection:
    """Apply the original complete manifest assembly after actual encoding."""
    manifest = CollectionManifest(
        schema_version=1,
        definition=definition,
        compatibility=compatibility,
        intent=request.intent,
        predecessor=request.expected,
        components=tuple(
            StateBlobRef(binding=item.binding, fingerprint=item.fingerprint, byte_count=item.byte_count)
            for item in content
        ),
        frontiers=actual,
        migration=migration,
    )
    if len(manifest.to_json().encode("utf-8")) > limits.maximum_manifest_bytes:
        raise ValueError("Complete manifest exceeds its persisted encoded byte ceiling")
    return PreparedCollection(manifest, tuple(sorted(values, key=lambda item: item.codec.binding.owner.id)))


def _build_for_publish(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    definition: CollectionDefinition,
    compatibility: ExecutionCompatibility,
    request: CommitRequest,
    values: Values,
    bindings: Bindings,
    limits: StorageLimits,
) -> _Publication:
    """Retain own stock admission only for the current transition/publication.

    Custom admission uses the original builder and carries no reusable result.
    Every stock value still passes the actual full encoder, selected reader,
    inventory, per-component/aggregate capacities and original manifest checks.
    No caller supplies bytes, signatures or a validation decision here.
    """
    if not _stock_restore_exports(values, bindings):
        prepared = build(definition, compatibility, request, values, bindings, limits)
        return _Publication(prepared, bindings, None, prepared.manifest.fingerprint)
    inventory(definition, tuple(item.codec for item in values))
    captured = []
    total = 0
    for item in sorted(values, key=lambda entry: entry.codec.binding.owner.id):
        binding_signature = _state_signature(item.codec.binding)
        state_type = item.codec.state_type
        reader = _ReaderDispatch.capture(state_type)
        content, signature = _encode_with_signature(item.codec, item.value)
        if content.byte_count > limits.maximum_component_bytes:
            raise ValueError(_COMPONENT_BYTES_EXCEEDED)
        total += content.byte_count
        if total > limits.maximum_collection_bytes:
            raise ValueError(_COLLECTION_BYTES_EXCEEDED)
        captured.append(_PublicationValue(item, content, signature, binding_signature, state_type, reader))
    content = tuple(item.encoded for item in captured)
    prepared = _assembled(
        definition, compatibility, request, values, content, frontiers(definition, values, bindings), limits, None
    )
    return _Publication(prepared, bindings, tuple(captured), prepared.manifest.fingerprint)


def _unchanged_publication_values(values: tuple[_PublicationValue, ...]) -> None:
    """Reject original-state or binding aliases changed by a later callback."""
    if any(
        item.signature != _state_signature(item.value.value)
        or item.binding_signature != _state_signature(item.value.codec.binding)
        for item in values
    ):
        raise ValueError("Publication component changed after its original full admission")


def _publication_content(publication: _Publication, limits: StorageLimits) -> tuple[StateBytes, ...]:
    """Check actual second readers after before_blobs, reusing only own bytes.

    The complete current state and outer bindings must still match the build's
    pre-reader signatures. Every selected reader runs again with the original
    canonical/depth/size checks; later readers cannot mutate earlier originals
    or decoded states undetected. Nothing survives this one publication call.
    """
    return _read_publication(publication, limits)[0]


def _publication_content_and_readback(
    publication: _Publication, limits: StorageLimits
) -> tuple[tuple[StateBytes, ...], _PublicationReadback]:
    """Retain this publication's actual second readers, never caller evidence."""
    content, decoded = _read_publication(publication, limits)
    return content, _PublicationReadback(publication, decoded)


def _read_publication(
    publication: _Publication, limits: StorageLimits
) -> tuple[tuple[StateBytes, ...], tuple[Any, ...]]:
    """Run the unchanged complete publication admission and keep its readback."""
    prepared, captured = publication.prepared, publication.values
    if captured is None or not _stock_restore_exports(prepared.values, publication.bindings):
        raise ValueError("Stock publication admission changed during callbacks")
    if prepared.manifest.fingerprint != publication.manifest_fingerprint or any(
        current is not original.value for current, original in zip(prepared.values, captured, strict=True)
    ):
        raise ValueError("Publication manifest or actual owned inventory changed")
    _unchanged_publication_values(captured)
    decoded = []
    content = []
    for item in captured:
        current = item.value.codec.decode(item.encoded.content)
        if item.signature != _state_signature(current):
            raise ValueError("Publication reader must retain the exact complete declared state")
        decoded.append(current)
        content.append(StateBytes(item.value.codec.binding, item.encoded.content))
    _unchanged_publication_values(captured)
    if any(item.signature != _state_signature(current) for item, current in zip(captured, decoded, strict=True)):
        raise ValueError("Publication reader changed an earlier complete decoded state")
    result = tuple(content)
    _verify_publication_content(prepared, result, limits)
    return result, tuple(decoded)


def _unchanged_publication_readback(readback: _PublicationReadback) -> None:
    """Reject post-admission mutation of original or actually decoded fields."""
    publication = readback.publication
    captured = publication.values
    if captured is None:
        raise ValueError("Publication has no actual complete readback for acknowledged acquisition")
    if publication.prepared.manifest.fingerprint != publication.manifest_fingerprint or any(
        current is not original.value for current, original in zip(publication.prepared.values, captured, strict=True)
    ):
        raise ValueError("Publication manifest or actual owned inventory changed")
    _unchanged_publication_values(captured)
    if any(
        original.value.codec.state_type is not original.state_type
        or type(current) is not original.state_type  # pylint: disable=unidiomatic-typecheck
        or original.signature != _state_signature(current)
        for original, current in zip(captured, readback.decoded, strict=True)
    ):
        raise ValueError("Publication reader changed a complete decoded state before acquisition")


def _publication_readers_unchanged(readback: _PublicationReadback) -> bool:
    """Select reuse only while this operation's actual readers remain intact."""
    publication = readback.publication
    return (
        publication.values is not None
        and _stock_restore_exports(publication.prepared.values, publication.bindings)
        and all(item.reader.unchanged() for item in publication.values)
    )


def _acquire_publication(readback: _PublicationReadback, manifest: CollectionManifest) -> PreparedCollection:
    """Expose actual admitted readback only after its matching durable ACK.

    The local adapter supplies a freshly integrity-checked current manifest
    under newly acquired ownership. Both original and second-reader objects
    must still match their pre-I/O typed signatures. No constructor, reader,
    snapshot, signature or acknowledgement is supplied by an application.
    Custom admission takes the ordinary complete decode route instead.
    """
    _unchanged_publication_readback(readback)
    publication = readback.publication
    if manifest.fingerprint != publication.manifest_fingerprint:
        raise ValueError("Acknowledged acquisition differs from its actual publication manifest")
    values = []
    for original, decoded in zip(publication.prepared.values, readback.decoded, strict=True):
        # These are the real complete selected-reader outputs from this call.
        # The stock constructor/codec guard above retains every custom hook.
        item = object.__new__(ComponentValue)
        object.__setattr__(item, "codec", original.codec)
        object.__setattr__(item, "value", decoded)
        values.append(item)
    return PreparedCollection(manifest, tuple(values))


def _verify_publication_content(
    prepared: PreparedCollection, content: tuple[StateBytes, ...], limits: StorageLimits
) -> None:
    """Bind exactly the bytes to be written to the complete admitted manifest."""
    total = 0
    references = []
    for item in content:
        if item.byte_count > limits.maximum_component_bytes:
            raise ValueError(_COMPONENT_BYTES_EXCEEDED)
        total += item.byte_count
        if total > limits.maximum_collection_bytes:
            raise ValueError(_COLLECTION_BYTES_EXCEEDED)
        references.append(StateBlobRef(binding=item.binding, fingerprint=item.fingerprint, byte_count=item.byte_count))
    if tuple(references) != prepared.manifest.components:
        raise ValueError("Actual publication bytes differ from the complete admitted manifest")


def decode(store: Any, manifest: CollectionManifest, codecs: Codecs) -> PreparedCollection:
    """Acquire every acknowledged payload before constructing any owner.

    Parameters
    ----------
    store : LocalStateStore
        Owned trusted adapter exposing its root and persisted limits.
    manifest : CollectionManifest
        Complete exact acknowledged manifest already selected by actual metadata.
    codecs : tuple of ComponentCodec
        Finite complete trusted reader inventory matching the manifest.

    Returns
    -------
    PreparedCollection
        All concrete decoded states and the original acknowledged manifest.

    Raises
    ------
    ValueError, TypeError, UnicodeError, OSError
        Missing/corrupt/oversized payload, byte/digest mismatch or invalid codec.

    Notes
    -----
    Reads bounded files and invokes trusted decoder/model validation. It never
    constructs/restores an owner or falls back to an older publication.
    """
    ordered = inventory(manifest.definition, codecs)
    if any(item.byte_count > store.limits.maximum_component_bytes for item in manifest.components):
        raise ValueError("Acknowledged component exceeds its persisted encoded byte ceiling")
    if sum(item.byte_count for item in manifest.components) > store.limits.maximum_collection_bytes:
        raise ValueError("Acknowledged collection exceeds its persisted byte ceiling before acquisition")
    blobs = tuple(
        _disk.acquire(
            _disk.artifact(store.root, "blobs", item.fingerprint),
            min(item.byte_count, store.limits.maximum_component_bytes),
            expected=item.fingerprint,
        )
        for item in manifest.components
    )
    if any(len(blob) != item.byte_count for blob, item in zip(blobs, manifest.components, strict=True)):
        raise ValueError("Acknowledged component byte count differs from its manifest")
    if sum(map(len, blobs)) > store.limits.maximum_collection_bytes:
        raise ValueError("Acknowledged collection exceeds its persisted byte ceiling")
    values = tuple(ComponentValue.from_bytes(codec, blob) for codec, blob in zip(ordered, blobs, strict=True))
    return PreparedCollection(manifest, values)


def verify(prepared: PreparedCollection, bindings: Bindings) -> None:
    """Check every concrete frontier before a staging owner factory runs.

    Parameters
    ----------
    prepared : PreparedCollection
        Complete decoded values and their manifest.
    bindings : tuple of ComponentBinding
        Exact trusted concrete codecs and pure frontier inspectors.

    Raises
    ------
    ValueError, TypeError
        Actual decoded frontiers differ from the manifest or a binding is invalid.

    Notes
    -----
    Calls pure inspectors/model validation; no factory, restore, update or I/O.
    """
    if frontiers(prepared.manifest.definition, prepared.values, bindings) != prepared.manifest.frontiers:
        raise ValueError("Actual decoded frontiers differ from the acknowledged manifest")


def stage(prepared: PreparedCollection, bindings: Bindings) -> StagedCollection:
    """Restore distinct fresh owners only after complete typed validation.

    Parameters
    ----------
    prepared : PreparedCollection
        Complete decoded candidate, including every pending/cache/RNG field.
    bindings : tuple of ComponentBinding
        Exact trusted fresh factories, codecs and pure frontier inspectors.

    Returns
    -------
    StagedCollection
        Fresh owners after all restores and complete re-exports match exactly.

    Raises
    ------
    ValueError, TypeError
        Frontier/type/binding mismatch, aliased factory owners or unequal re-export.
    Exception
        Trusted factory/export/restore failures propagate; staged lookups are
        invalidated on restore/export failure and no acknowledgement is produced.

    Notes
    -----
    Never mutates a previous live collection. Factories must be fresh and free
    of external effects; trusted Python can retain references and is not sandboxed.
    """
    stock = _stock_restore_exports(prepared.values, bindings)
    signatures = tuple(_state_signature(item.value) for item in prepared.values) if stock else ()
    verify(prepared, bindings)
    if stock:
        _unchanged_restore_values(prepared.values, signatures)
    ordered = tuple(sorted(bindings, key=lambda item: item.codec.binding.owner.id))
    entries = tuple((binding, binding.new_owner()) for binding in ordered)
    if len({id(owner) for _, owner in entries}) != len(entries):
        raise ValueError("Every component factory must return a distinct fresh owner")
    staged = StagedCollection(entries)
    try:
        for binding, owner in entries:
            cast(Stateful[Any], owner).restore_state(prepared.component(binding.codec))
        if stock and _stock_restore_exports(prepared.values, bindings) and _stock_restore_stage(staged):
            _compare_restore_exports(staged, prepared, bindings, signatures)
        else:
            actual = staged._export()  # pylint: disable=protected-access
            for expected, restored in zip(prepared.values, actual, strict=True):
                if expected.codec.encode(expected.value) != restored.codec.encode(restored.value):
                    raise ValueError("Fresh owner restore did not re-export the exact complete state")
    except BaseException:
        staged._close()  # pylint: disable=protected-access
        raise
    return staged


def _unchanged_restore_values(values: Values, signatures: tuple[Any, ...]) -> None:
    """Reject changes to complete original fields by a later trusted callback."""
    if any(_state_signature(item.value) != signature for item, signature in zip(values, signatures, strict=True)):
        raise ValueError("Prepared component changed during owner restoration")


def _compare_restore_exports(
    staged: StagedCollection, prepared: PreparedCollection, bindings: Bindings, signatures: tuple[Any, ...]
) -> None:
    """Reuse only this operation's own audited actual bytes, never caller proof."""
    if not _stock_restore_exports(prepared.values, bindings):
        raise ValueError("Stock restore admission changed during owner callbacks")
    actual = staged._export_for_restore()  # pylint: disable=protected-access
    _unchanged_restore_values(prepared.values, signatures)
    for expected, restored, signature in zip(prepared.values, actual, signatures, strict=True):
        _unchanged_restore_values((expected,), (signature,))
        expected_bytes = expected.codec.encode(expected.value)
        # The first full actual encode already performed the same canonical and
        # typed-preservation audit. Keep its SECOND actual selected reader and
        # capture-before-reader signature, omitting only an intervening repeat
        # of that unchanged actual object's canonical-state pass.
        decoded = restored.value.codec.decode(restored.encoded.content)
        if (
            restored.signature != _state_signature(decoded)
            or restored.signature != _state_signature(restored.value.value)
            or expected_bytes != StateBytes(restored.value.codec.binding, restored.encoded.content)
        ):
            raise ValueError("Fresh owner restore did not re-export the exact complete state")
    _unchanged_restore_values(prepared.values, signatures)
    if any(item.signature != _state_signature(item.value.value) for item in actual):
        raise ValueError("Restored component changed during a later owner callback")


# Capture these helpers in their owning module, before consumers can customize
# dispatch. These are code metadata only, never a state/admission cache.
_ACQUISITION_HELPERS = tuple(
    (name, globals()[name])
    for name in (
        "_build_for_publish",
        "_publication_content",
        "_publication_content_and_readback",
        "_read_publication",
        "decode",
        "verify",
    )
)
_ACQUISITION_FUNCTIONS = _dispatch_snapshot(tuple(function for _name, function in _ACQUISITION_HELPERS))
