"""Explicit schema3 catalogs and native immutable synthetic state records.

Interior records belong to the schema3 grammar. They do not repeatedly serialize
their entire subtrees. Actual artifact readers bound the complete graph and
validate every native catalog entry and every mathematical/causal join.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ModelWrapValidatorHandler, model_validator

from coleman.core._dispatch import _namespace_snapshot
from coleman.core._wire import model_storage
from coleman.core.actions import Weight
from coleman.core.base import CoreImmutable, VersionedContract
from coleman.core.identity import Reference
from coleman.core.numeric import Binary64, Scalar
from coleman.core.primitives import Fingerprint
from coleman.learning.control_contracts import ControlOutcome
from coleman.objectives.bindings import DefinitionBinding
from coleman.objectives.volatility import Clipping, LossReason, ScaleSelection
from coleman.optimization.continuous_contracts import ContinuousSolution
from coleman.prediction import RidgePayload, RidgePrediction
from coleman.problems.portfolio import Book, Exact, Fees, PricePanel, Target
from coleman.problems.portfolio._identity import _native_identity_scope, _without_native_identity_scope
from coleman.problems.portfolio.contracts import PortfolioContract, Trade
from coleman.state.contracts import AlgorithmState

from . import model
from .diagnostics import ControlObjective
from .flow_contracts import ExperimentState, ExperimentStateV2, NamedControlled, NamedReference

Index = Annotated[int, Field(strict=True, ge=0, le=4095)]
PeriodIndex = Annotated[int, Field(strict=True, ge=0, le=127)]


class _InteriorV3(CoreImmutable):
    """Reject copied unknown fields without serializing an interior subtree."""

    @model_validator(mode="before")
    @classmethod
    def _closed_fields(cls, value: Any) -> Any:
        """Keep unknown constructed/copied fields visible as a rejection."""
        if isinstance(value, BaseModel) and set(model_storage(value)) - set(cls.model_fields):
            raise ValueError("Compact schema3 cannot omit undeclared stored fields")
        return value

    @classmethod
    def model_construct(cls, _fields_set: set[str] | None = None, **values: Any) -> Self:
        """Assemble unchecked known fields without silently discarding extras.

        Parameters
        ----------
        _fields_set : set of str or None, optional
            Standard Pydantic unchecked field-set metadata.
        **values : object
            Declared record fields. The actual reader still audits their values.

        Returns
        -------
        Self
            Unchecked assembly, never a validation decision or ACK.

        Raises
        ------
        ValueError
            Undeclared fields would otherwise be silently discarded.
        """
        if set(values) - set(cls.model_fields):
            raise ValueError("Compact construction cannot discard undeclared fields")
        return super().model_construct(_fields_set=_fields_set, **values)


class CatalogsV3(_InteriorV3):
    """Retain complete native records once under strict local array indices.

    Attributes
    ----------
    books, prices, fees, targets : tuple
        Complete existing exact funded records. References, units, timestamps,
        fee periods, negative trades and availability retain their old meanings.
    selections, outcomes : tuple
        Complete original scale selections and actual controller receipts,
        including their source evidence, fit history, origins and counters.

    Notes
    -----
    Entries use their actual native readers. A local index is a typed structural
    join, never authentication, a durable ACK or a validation witness. Canonical
    order is first use in the declared experiment traversal; unused/duplicate
    entries reject. These are bounded example capacities, not new learner limits.
    """

    books: Annotated[tuple[Book, ...], Field(max_length=289)]
    prices: Annotated[tuple[PricePanel, ...], Field(max_length=16)]
    fees: Annotated[tuple[Fees, ...], Field(max_length=272)]
    targets: Annotated[tuple[Target, ...], Field(max_length=496)]
    selections: Annotated[tuple[ScaleSelection, ...], Field(max_length=48)]
    outcomes: Annotated[tuple[ControlOutcome, ...], Field(max_length=150)]


class BookFrontierV3(_InteriorV3):
    """Join one independently funded name to its complete current book."""

    name: str
    book: Index


class PendingV3(_InteriorV3):
    """Retain the original forecast and three frozen pre-label scale joins.

    Selection indices address the complete original choices, not a later fit.
    Opening values remain exact positive synthetic-credit denominators.
    """

    index: PeriodIndex
    prediction: RidgePrediction
    selections: Annotated[tuple[Index, ...], Field(min_length=3, max_length=3)]
    recipe_opening_values: Annotated[tuple[Exact, ...], Field(min_length=3, max_length=3)]


class ApplicationV3(_InteriorV3):
    """Keep signed input, output/missingness and all original clipping facts."""

    selection: Index
    raw: Scalar
    output: Scalar
    z: Binary64 | None
    preclip_loss: Binary64 | None
    clipping: Clipping
    reason: LossReason


class ControlReceiptV3(_InteriorV3):
    """Join one actual named controller call to its entire retained outcome."""

    name: str
    outcome: Index


class ObservationV3(_InteriorV3):
    """Retain one original accepted label and its explicit eligible inputs.

    The index stays directly readable. Nulls, source clocks, original signed
    values and actual controller-call order are never inferred from a digest.
    """

    index: Annotated[int, Field(strict=True, ge=1, le=15)]
    prices: Index
    raw: Annotated[tuple[Scalar, ...], Field(min_length=3, max_length=3)]
    applications: Annotated[tuple[ApplicationV3, ...], Field(min_length=3, max_length=3)]
    ridge_label: Scalar
    controls: Annotated[tuple[ControlReceiptV3, ...], Field(max_length=10)]


class ValuationV3(_InteriorV3):
    """Keep exact marked credits/ratios and a complete original price join."""

    book_fingerprint: Fingerprint
    prices: Index
    value: Exact | None
    status: Literal["complete", "stale", "unknown"]
    asset_values: Annotated[tuple[Exact | None, ...], Field(max_length=8)]
    drifted_weights: Annotated[tuple[Exact | None, ...], Field(max_length=8)]


class ExecutionV3(_InteriorV3):
    """Retain every exact settlement quantity with shared input/book records.

    Numerical output paths such as ``net_value.numerator`` stay explicit.
    Turnover and paid charges remain synthetic credits; coefficient movement
    and the learner objective are different fields in the candidate record.
    """

    request: Reference
    input_fingerprint: Fingerprint
    before: Index
    after: Index
    valuation: ValuationV3
    target: Index | None
    fees: Index
    status: Literal["executed", "refused"]
    reason: Literal["settled", "missing_price", "stale_price", "missing_fee", "ineligible_fee", "insufficient_funding"]
    # These exact credit/trade fields intentionally retain native Execution's
    # contract. Only shared input links and the enclosing wire grammar differ.
    # pylint: disable=duplicate-code
    trades: Annotated[tuple[Trade, ...], Field(max_length=8)]
    gross_value: Exact | None
    net_value: Exact | None
    turnover: Exact | None
    proportional_paid: Exact | None
    recurring_paid: Exact | None
    # pylint: enable=duplicate-code


class CandidateV3(_InteriorV3):
    """Preserve proposed/executed decisions and the actual original control."""

    name: str
    coefficients: Annotated[tuple[Weight, ...], Field(min_length=3, max_length=3)] | None
    coefficient_movement: Annotated[Binary64, Field(ge=0)] | None
    control: Index | None
    control_objective: ControlObjective | None
    proposed_target: Index | None
    solver: ContinuousSolution | None
    settlement: ExecutionV3


class PeriodV3(_InteriorV3):
    """Retain one complete information/decision/output cycle in original order."""

    index: PeriodIndex
    pending: PendingV3
    observation: ObservationV3 | None
    recipes: Annotated[tuple[ExecutionV3, ...], Field(min_length=3, max_length=3)]
    candidates: Annotated[tuple[CandidateV3, ...], Field(min_length=len(model.MODES), max_length=len(model.MODES))]


class ExperimentBodyV3(_InteriorV3):
    """Keep complete schema3 state inside an explicitly bounded artifact root.

    Attributes
    ----------
    catalogues : CatalogsV3
        Six complete native record tables. Every entry is validated each read.
    books, observed_prices : tuple
        Current independently funded frontiers and the eligible source prefix.
    references, controlled, ridge : tuple or AlgorithmState
        Unchanged complete mathematical snapshots, including all configurations,
        counters, statistics, origins, pending blocks and period usage. This
        deterministic example owns no RNG; no owned field is omitted.
    pending, ready_observation, periods : object
        Original pre-label producers, feedback-ready phase and complete history.

    Notes
    -----
    This interior body is not a standalone wire publication boundary. Use
    ExperimentStateV3 or the explicit schema3 task checkpoint's actual reader
    for complete byte/depth/graph bounds. Every body read performs all native
    mathematical and causal checks, without expanding through legacy readers.
    Reading/conversion grants no image compatibility, execution or durable ACK.
    """

    schema_version: Annotated[int, Field(strict=True, ge=3, le=3)]
    strength: Annotated[Binary64, Field(ge=0, le=100)]
    implementation: DefinitionBinding
    tape_fingerprint: Fingerprint
    next_index: Annotated[int, Field(strict=True, ge=0, le=16)]
    catalogues: CatalogsV3
    books: Annotated[tuple[BookFrontierV3, ...], Field(max_length=17)]
    references: Annotated[tuple[NamedReference, ...], Field(max_length=2)]
    controlled: Annotated[tuple[NamedControlled, ...], Field(max_length=8)]
    ridge: AlgorithmState[RidgePayload]
    pending: PendingV3 | None
    ready_observation: ObservationV3 | None
    observed_prices: Annotated[tuple[Index, ...], Field(max_length=16)]
    periods: Annotated[tuple[PeriodV3, ...], Field(max_length=16)]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        """Apply complete native mathematics and existing original-state joins."""
        from .compact_views import validate_body  # pylint: disable=import-outside-toplevel

        validate_body(self)
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _catalog_identity_scope(cls, value: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Enclose complete native admission and mathematics in one operation.

        Parameters
        ----------
        value : object
            Original untrusted input; the actual selected handler admits it.
        handler : ModelWrapValidatorHandler
            Real Pydantic field and complete mathematical/causal reader.

        Returns
        -------
        Self
            Actual fully read body, without a caller-supplied validation flag.

        Raises
        ------
        ValueError, TypeError
            Any unchanged selected reader or native mathematical check refuses.

        Notes
        -----
        Only the original exact body/standalone schemas qualify. Subclasses or
        changed handlers suspend a parent's eligibility and retain ordinary
        native fingerprint validation. The private scope stores code metadata,
        never inputs, digests or mathematical admission results; it ends even
        on interrupts. Every native catalogue reader and semantic audit runs.
        """
        if not any(cls is native for native in _NATIVE_READERS) or not _NATIVE_READER_DISPATCH.unchanged():
            with _without_native_identity_scope():
                return handler(value)
        with _native_identity_scope():
            return handler(value)

    @property
    def observations(self):
        """Return complete original labels in their unchanged chronological order.

        Returns
        -------
        tuple of Observation
            Read-only resolved labels, including a feedback-ready original.
            The property is a fresh projection and does not cache validation.
        """
        return self.view().observations

    def to_json(self) -> str:
        """Serialize only through the actual bounded standalone schema3 reader.

        Returns
        -------
        str
            Complete canonical schema3 JSON, identical to standalone state data.

        Raises
        ------
        ValueError, TypeError, UnicodeError
            Invalid/unknown fields, versions, mathematics, nonfinite values or
            exceeded standalone byte/depth/graph capacity.

        Notes
        -----
        Interior body construction supplies no publication authority. This
        accessor promotes all actual stored fields through the real bounded
        StateV3 reader and its real public writer on every call; nothing is
        cached, preapproved or silently omitted from unchecked/copied input.
        """
        bounded = ExperimentStateV3.model_validate(model_storage(self))
        return bounded.to_json()

    @property
    def fingerprint(self) -> str:
        """Identify complete admitted schema3 content through its actual writer.

        Returns
        -------
        str
            Standalone schema3 SHA-256 identity, not source authentication or ACK.

        Raises
        ------
        ValueError, TypeError, UnicodeError
            Any actual bounded-reader/writer refusal, including copied poison.

        Notes
        -----
        No raw body JSON is hashed as if already admitted. The standalone
        property retains the actual canonical parse/fingerprint normalization.
        """
        bounded = ExperimentStateV3.model_validate(model_storage(self))
        return bounded.fingerprint

    def view(self) -> ExperimentStateV2:
        """Project complete typed fields without calling a legacy reader.

        Returns
        -------
        ExperimentStateV2
            An unchecked ``model_construct`` view with actual legacy record
            types and complete shared catalog entries. It is not an admitted
            snapshot, validation token, artifact, migration or ACK.

        Raises
        ------
        ValueError, TypeError
            A local index, table order or unchecked record cannot be resolved.

        Notes
        -----
        The schema3 after-validator consumes this view immediately for complete
        semantic checks. A caller using the projection for publication must use
        the actual selected reader; constructing this view grants no authority.
        """
        from .compact_views import state_view  # pylint: disable=import-outside-toplevel

        return state_view(self)

    @classmethod
    def capture_candidate(cls, state: ExperimentStateV2) -> Self:
        """Assemble an unchecked lossless candidate for immediate real admission.

        Parameters
        ----------
        state : ExperimentStateV2
            Complete raw owned capture. No validation result or caller flag is
            accepted. Structural work is bounded before catalog interning.

        Returns
        -------
        Self
            Unchecked body or standalone state, according to the selected class.

        Raises
        ------
        ValueError, TypeError
            Invalid shape/version, unknown copied fields or exceeded capacity.

        Notes
        -----
        This performs no owner execution, restore, publication, I/O or ACK. It
        must be passed to the enclosing actual schema3 reader before acceptance.
        """
        from .compact_views import capture_candidate  # pylint: disable=import-outside-toplevel

        return capture_candidate(cls, state)

    @classmethod
    def from_normalized(cls, state: ExperimentStateV2) -> Self:
        """Explicitly read-convert fully admitted portable schema2 evidence.

        Parameters
        ----------
        state : ExperimentStateV2
            Exact existing schema2 state; its actual lossless codec audits input.

        Returns
        -------
        Self
            Separately versioned complete schema3 representation.

        Raises
        ------
        ValueError, TypeError
            Invalid, lossy, unsupported or incompatible source evidence.

        Notes
        -----
        No old image, collection, digest or checkpoint is rebound or resumed.
        This full conversion boundary is never called by the schema3 decoder.
        """
        from .compact_views import from_normalized  # pylint: disable=import-outside-toplevel

        return from_normalized(cls, state)

    @classmethod
    def from_legacy(cls, state: ExperimentState) -> Self:
        """Explicitly read-convert complete schema1 evidence after its real audit.

        Parameters
        ----------
        state : ExperimentState
            Exact complete old representation; original observations are kept.

        Returns
        -------
        Self
            Complete schema3 read representation, without execution authority.

        Raises
        ------
        ValueError, TypeError
            Invalid or nonportable old evidence or unsupported source versions.
        """
        return cls.from_normalized(ExperimentStateV2.from_legacy(state))

    def to_normalized(self) -> ExperimentStateV2:
        """Explicitly expand through the complete existing schema2 reader.

        Returns
        -------
        ExperimentStateV2
            Fully admitted portable old read representation.

        Raises
        ------
        ValueError, TypeError
            Invalid state, nonportable values or old expanded-format capacity.

        Notes
        -----
        Expansion may exceed an older format's bound even when compact data
        fits. No old digest/image is restored and no durable state is migrated.
        Ordinary schema3 reads never call this full old-format conversion.
        """
        from .compact_views import to_normalized  # pylint: disable=import-outside-toplevel

        return to_normalized(self)

    def to_legacy(self) -> ExperimentState:
        """Return a fully audited explicit schema1 read view without resuming it.

        Returns
        -------
        ExperimentState
            Complete old state with original duplicate observation semantics.

        Raises
        ------
        ValueError, TypeError
            Invalid/lossy evidence or an older format's exceeded bound.
        """
        return self.to_normalized().to_legacy()


# The standalone boundary combines the exact interior grammar and real wire guards.
# pylint: disable-next=too-many-ancestors
class ExperimentStateV3(ExperimentBodyV3, PortfolioContract):
    """Bound complete standalone schema3 state at16MiB/depth64.

    Notes
    -----
    Only version3 is readable here. Original v1/v2 readers and wire meanings
    remain separate; conversion and execution compatibility are explicit.
    The task checkpoint embeds ExperimentBodyV3 under its own actual bounded
    root, avoiding another whole-archive serialization at every interior node.
    The standalone declares the complete effective configuration explicitly;
    neither inherited branch may silently determine a conflicting setting.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    def to_json(self) -> str:
        """Invoke the original versioned writer on this bounded standalone state.

        Returns
        -------
        str
            Complete validated canonical schema3 JSON.

        Raises
        ------
        ValueError, TypeError, UnicodeError
            Any original selected-reader, finite-value or bounded-wire refusal.

        Notes
        -----
        This explicit base call retains stock writer semantics and prevents
        recursion through the body's standalone-promotion accessor. It is a
        wrapper, not the identical inherited function object.
        """
        return VersionedContract.to_json(self)

    fingerprint = VersionedContract.fingerprint


# Exact first-party readers are selected by source, never by a wire tag. Capture
# their compiled fields and callbacks before consumers can customize the module.
_NATIVE_READERS = (ExperimentBodyV3, ExperimentStateV3)
_NATIVE_READER_DISPATCH = _namespace_snapshot(globals())
