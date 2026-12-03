"""Lossless local catalog projection and complete schema3 semantic admission.

No helper returns a validation witness. A reconstructed legacy object is an
unchecked read view; only the actual selected root reader admits a snapshot.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Any, cast

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from coleman.core._wire import HARD_GRAPH_ITEMS, guard_graph, model_storage
from coleman.learning.control_contracts import ControlOutcome
from coleman.objectives.volatility import ScaleSelection, VolatilityApplication
from coleman.prediction import RidgePayload
from coleman.problems.portfolio import Book, Execution, Fees, PricePanel, Target, Valuation
from coleman.state.components import _state_signature
from coleman.state.contracts import AlgorithmState

from . import model

# DTO methods import this companion lazily after their declarations exist.
# Only this intentional dependency edge is excluded; other import cycles remain checked.
# pylint: disable-next=cyclic-import
from .compact_state import (
    ApplicationV3,
    BookFrontierV3,
    CandidateV3,
    CatalogsV3,
    ControlReceiptV3,
    ExecutionV3,
    ExperimentBodyV3,
    ExperimentStateV3,
    ObservationV3,
    PendingV3,
    PeriodV3,
    ValuationV3,
)
from .feedback import ControlReceipt, Observation, Pending
from .flow_contracts import (
    CandidateStep,
    ExperimentStateV2,
    NamedBook,
    Period,
    _admit_original_conversion,
)

_CATALOG_TYPES = {
    "books": Book,
    "prices": PricePanel,
    "fees": Fees,
    "targets": Target,
    "selections": ScaleSelection,
    "outcomes": ControlOutcome,
}


def _fields(value: BaseModel, expected: type[BaseModel], version: int | None = None) -> dict[str, Any]:
    """Refuse a truncated projected class/header before reading its actual getters."""
    if type(value) is not expected:  # pylint: disable=unidiomatic-typecheck
        raise TypeError("Catalog projection requires its exact declared record type")
    names = tuple(expected.model_fields)
    if set(model_storage(value)) != set(names):
        raise ValueError("Catalog projection cannot drop unknown or missing source fields")
    result = {name: getattr(value, name) for name in names}
    if version is not None:
        header = result.get("schema_version")
        if type(header) is not int or header != version:  # pylint: disable=unidiomatic-typecheck
            raise ValueError("Catalog projection cannot replace an unsupported source version")
        del result["schema_version"]
    return result


def _construct[T: BaseModel](selected: type[T], values: dict[str, Any]) -> T:
    """Assemble exactly all declared fields without claiming typed admission."""
    if set(values) != set(selected.model_fields):
        raise ValueError("Catalog assembly must preserve every declared target field")
    return selected.model_construct(**values)


def _sequence(value: object, maximum: int) -> None:
    """Bound local projection loops before allocating their immutable children."""
    if type(value) is not tuple or len(value) > maximum:  # pylint: disable=unidiomatic-typecheck
        raise ValueError("Catalog projection requires a bounded original tuple")


def _closed_storage(value: Any) -> None:
    """Refuse unknown stored model fields before any projection can omit them."""
    kind = type(value)
    if kind is dict:
        for child in value.values():
            _closed_storage(child)
    elif kind is tuple or kind is list or kind is set or kind is frozenset:
        for child in value:
            _closed_storage(child)
    elif isinstance(value, BaseModel):
        stored = model_storage(value)
        if set(stored) != set(type(value).model_fields):
            raise ValueError("Catalog capture cannot omit unknown or missing stored model fields")
        for child in stored.values():
            _closed_storage(child)


def _ridge(value: AlgorithmState[RidgePayload], selected: type[BaseModel]) -> AlgorithmState[RidgePayload]:
    """Rebox an equivalent generic wrapper without dropping its actual fields."""
    fields = cast(dict[str, FieldInfo], selected.model_fields)
    expected = cast(type[AlgorithmState[RidgePayload]], fields["ridge"].annotation)
    actual = type(value)
    if actual is expected:
        return value
    if not isinstance(value, AlgorithmState):
        raise TypeError("Catalog projection requires an actual complete mathematical state")
    original = actual.__pydantic_generic_metadata__
    desired = expected.__pydantic_generic_metadata__
    if original["origin"] is not desired["origin"] or len(original["args"]) != len(desired["args"]):
        raise TypeError("Catalog projection cannot change a mathematical state type")
    if any(left is not right for left, right in zip(original["args"], desired["args"], strict=True)):
        raise TypeError("Catalog projection cannot change mathematical state parameters")
    content = _fields(value, actual)
    if tuple(content) != ("schema_version", "binding", "payload") or tuple(expected.model_fields) != tuple(content):
        raise ValueError("Catalog projection cannot truncate a changed generic state")
    return expected.model_construct(**content)


class _Capture:
    """Own only one local projection's typed record pools and exact signatures."""

    def __init__(self) -> None:
        """Create empty finite local tables; retain no cross-operation state."""
        self.values: dict[str, list[Any]] = {name: [] for name in _CATALOG_TYPES}
        self.indices: dict[str, dict[Hashable, int]] = {name: {} for name in _CATALOG_TYPES}

    def index(self, name: str, value: BaseModel) -> int:
        """Intern complete declared typed fields, never JSON equality or a digest."""
        if type(value) is not _CATALOG_TYPES[name]:  # pylint: disable=unidiomatic-typecheck
            raise TypeError("Catalog entries require their exact declared native types")
        signature = _state_signature(value)
        known = self.indices[name]
        if signature not in known:
            known[signature] = len(self.values[name])
            self.values[name].append(value)
        return known[signature]

    def pending(self, value: Pending | None) -> PendingV3 | None:
        """Keep the full original forecast and every original scale selection."""
        if value is None:
            return None
        data = _fields(value, Pending, 1)
        _sequence(data["selections"], 3)
        data["selections"] = tuple(self.index("selections", item) for item in data["selections"])
        return _construct(PendingV3, data)

    def application(self, value: VolatilityApplication) -> ApplicationV3:
        """Keep original signed/raw/clipped facts and the exact producing choice."""
        data = _fields(value, VolatilityApplication, 1)
        data["selection"] = self.index("selections", data["selection"])
        return _construct(ApplicationV3, data)

    def receipt(self, value: ControlReceipt) -> ControlReceiptV3:
        """Keep an actual controller call's name and complete original outcome."""
        data = _fields(value, ControlReceipt, 1)
        data["outcome"] = self.index("outcomes", data["outcome"])
        return _construct(ControlReceiptV3, data)

    def observation(self, value: Observation | None) -> ObservationV3 | None:
        """Retain the original accepted source, raw outcomes and call sequence."""
        if value is None:
            return None
        data = _fields(value, Observation, 1)
        _sequence(data["applications"], 3)
        _sequence(data["controls"], 10)
        data["prices"] = self.index("prices", data["prices"])
        data["applications"] = tuple(self.application(item) for item in data["applications"])
        data["controls"] = tuple(self.receipt(item) for item in data["controls"])
        return _construct(ObservationV3, data)

    def valuation(self, value: Valuation) -> ValuationV3:
        """Keep all marked quantities while sharing the exact original prices."""
        data = _fields(value, Valuation, 1)
        data["prices"] = self.index("prices", data["prices"])
        return _construct(ValuationV3, data)

    def execution(self, value: Execution) -> ExecutionV3:
        """Retain all original inputs and exact paid/notional output fields."""
        data = _fields(value, Execution, 1)
        data["before"] = self.index("books", data["before"])
        data["after"] = self.index("books", data["after"])
        data["valuation"] = self.valuation(data["valuation"])
        if data["target"] is not None:
            data["target"] = self.index("targets", data["target"])
        data["fees"] = self.index("fees", data["fees"])
        return _construct(ExecutionV3, data)

    def candidate(self, value: CandidateStep) -> CandidateV3:
        """Keep solver/coefficients/objective separate from its own settlement."""
        data = _fields(value, CandidateStep, 1)
        if data["control"] is not None:
            data["control"] = self.index("outcomes", data["control"])
        if data["proposed_target"] is not None:
            data["proposed_target"] = self.index("targets", data["proposed_target"])
        data["settlement"] = self.execution(data["settlement"])
        return _construct(CandidateV3, data)

    def period(self, value: Period) -> PeriodV3:
        """Retain one complete ordered cycle without dropping future fields."""
        data = _fields(value, Period, 1)
        _sequence(data["recipes"], 3)
        _sequence(data["candidates"], len(model.MODES))
        data["pending"] = self.pending(data["pending"])
        data["observation"] = self.observation(data["observation"])
        data["recipes"] = tuple(self.execution(item) for item in data["recipes"])
        data["candidates"] = tuple(self.candidate(item) for item in data["candidates"])
        return _construct(PeriodV3, data)


def capture_candidate[T: ExperimentBodyV3](selected: type[T], state: ExperimentStateV2) -> T:
    """Project bounded raw owned values while preserving every typed field.

    Parameters
    ----------
    selected : type of ExperimentBodyV3
        Exact selected body or standalone state representation.
    state : ExperimentStateV2
        Complete raw owned capture, never a supplied validation witness.

    Returns
    -------
    ExperimentBodyV3
        Unchecked candidate requiring the actual selected schema3 reader.

    Raises
    ------
    ValueError, TypeError
        Invalid source fields/versions, capacity or non-lossless projection.
    """
    guard_graph(state, maximum_bytes=16 * 1024**2, maximum_items=HARD_GRAPH_ITEMS)
    _closed_storage(state)
    data = _fields(state, ExperimentStateV2, 2)
    original = ExperimentStateV2.model_construct(
        schema_version=2, **{**data, "ridge": _ridge(data["ridge"], ExperimentStateV2)}
    )
    for name, maximum in (
        ("books", 17),
        ("references", 2),
        ("controlled", 8),
        ("observed_prices", 16),
        ("periods", 16),
    ):
        _sequence(data[name], maximum)
    capture = _Capture()
    books = []
    for row in data["books"]:
        book = _fields(row, NamedBook, 1)
        books.append(BookFrontierV3.model_construct(name=book["name"], book=capture.index("books", book["state"])))
    data["books"] = tuple(books)
    data["observed_prices"] = tuple(capture.index("prices", row) for row in data["observed_prices"])
    data["pending"] = capture.pending(data["pending"])
    data["ready_observation"] = capture.observation(data["ready_observation"])
    data["periods"] = tuple(capture.period(row) for row in data["periods"])
    data["ridge"] = _ridge(data["ridge"], selected)
    data["catalogues"] = _construct(CatalogsV3, {name: tuple(rows) for name, rows in capture.values.items()})
    data["schema_version"] = 3
    candidate = _construct(selected, data)
    if _state_signature(original) != _state_signature(candidate.view()):
        raise ValueError("Catalog projection must preserve every complete original typed field")
    return candidate


class _Resolve:
    """Resolve typed local links without retaining any admission result."""

    def __init__(self, state: ExperimentBodyV3) -> None:
        """Refuse duplicate typed entries before resolving canonical first use."""
        self.catalogues = state.catalogues
        self.used: dict[str, set[int]] = {name: set() for name in _CATALOG_TYPES}
        for name, expected in _CATALOG_TYPES.items():
            signatures = set()
            for value in getattr(self.catalogues, name):
                if type(value) is not expected:  # pylint: disable=unidiomatic-typecheck
                    raise TypeError("Catalog entries require their exact declared native types")
                signature = _state_signature(value)
                if signature in signatures:
                    raise ValueError("A compact catalogue cannot duplicate a complete typed entry")
                signatures.add(signature)

    def entry(self, name: str, index: int) -> Any:
        """Require an existing strict index and deterministic first-use order."""
        values = getattr(self.catalogues, name)
        if type(index) is not int or not 0 <= index < len(values):  # pylint: disable=unidiomatic-typecheck
            raise ValueError("Compact state has a missing or invalid " + name + " catalogue index")
        used = self.used[name]
        if index not in used:
            if index != len(used):
                raise ValueError("Compact catalogue order must follow its original first use")
            used.add(index)
        return values[index]

    def pending(self, value: PendingV3 | None) -> Pending | None:
        """Construct a complete original producer view without reading old JSON."""
        if value is None:
            return None
        data = _fields(value, PendingV3)
        data["selections"] = tuple(self.entry("selections", index) for index in data["selections"])
        return Pending.model_construct(schema_version=1, **data)

    def application(self, value: ApplicationV3) -> VolatilityApplication:
        """Construct every retained signed-loss operation fact without fitting."""
        data = _fields(value, ApplicationV3)
        data["selection"] = self.entry("selections", data["selection"])
        return VolatilityApplication.model_construct(schema_version=1, **data)

    def receipt(self, value: ControlReceiptV3) -> ControlReceipt:
        """Resolve the actual original controller call, never a last-known proxy."""
        data = _fields(value, ControlReceiptV3)
        data["outcome"] = self.entry("outcomes", data["outcome"])
        return ControlReceipt.model_construct(schema_version=1, **data)

    def observation(self, value: ObservationV3 | None) -> Observation | None:
        """Construct a complete accepted observation view and original call order."""
        if value is None:
            return None
        data = _fields(value, ObservationV3)
        data["prices"] = self.entry("prices", data["prices"])
        data["applications"] = tuple(self.application(item) for item in data["applications"])
        data["controls"] = tuple(self.receipt(item) for item in data["controls"])
        return Observation.model_construct(schema_version=1, **data)

    def valuation(self, value: ValuationV3) -> Valuation:
        """Resolve exact original quotes without inferring marks or missingness."""
        data = _fields(value, ValuationV3)
        data["prices"] = self.entry("prices", data["prices"])
        return Valuation.model_construct(schema_version=1, **data)

    def execution(self, value: ExecutionV3) -> Execution:
        """Construct a complete exact settlement view for the existing kernels."""
        data = _fields(value, ExecutionV3)
        data["before"] = self.entry("books", data["before"])
        data["after"] = self.entry("books", data["after"])
        data["valuation"] = self.valuation(data["valuation"])
        if data["target"] is not None:
            data["target"] = self.entry("targets", data["target"])
        data["fees"] = self.entry("fees", data["fees"])
        return Execution.model_construct(schema_version=1, **data)

    def candidate(self, value: CandidateV3) -> CandidateStep:
        """Resolve every proposed/output field without executing a learner."""
        data = _fields(value, CandidateV3)
        if data["control"] is not None:
            data["control"] = self.entry("outcomes", data["control"])
        if data["proposed_target"] is not None:
            data["proposed_target"] = self.entry("targets", data["proposed_target"])
        data["settlement"] = self.execution(data["settlement"])
        return CandidateStep.model_construct(schema_version=1, **data)

    def period(self, value: PeriodV3) -> Period:
        """Construct one complete original period while retaining every child."""
        data = _fields(value, PeriodV3)
        data["pending"] = self.pending(data["pending"])
        data["observation"] = self.observation(data["observation"])
        data["recipes"] = tuple(self.execution(row) for row in data["recipes"])
        data["candidates"] = tuple(self.candidate(row) for row in data["candidates"])
        return Period.model_construct(schema_version=1, **data)

    def finish(self) -> None:
        """Reject hidden unused definitions or an alternative catalog spelling."""
        if any(len(self.used[name]) != len(getattr(self.catalogues, name)) for name in _CATALOG_TYPES):
            raise ValueError("Compact catalogues cannot retain unused entries")


def state_view(state: ExperimentBodyV3) -> ExperimentStateV2:
    """Construct an unchecked complete V2 projection for local semantic checks.

    Parameters
    ----------
    state : ExperimentBodyV3
        Compact complete fields. Calling this helper conveys no validation.

    Returns
    -------
    ExperimentStateV2
        Complete typed original view assembled without any legacy reader.

    Raises
    ------
    ValueError, TypeError
        Invalid index, unused/duplicate table or unsupported record shape.
    """
    resolve = _Resolve(state)
    books = tuple(
        NamedBook.model_construct(schema_version=1, name=row.name, state=resolve.entry("books", row.book))
        for row in state.books
    )
    prices = tuple(resolve.entry("prices", index) for index in state.observed_prices)
    pending = resolve.pending(state.pending)
    ready = resolve.observation(state.ready_observation)
    periods = tuple(resolve.period(row) for row in state.periods)
    resolve.finish()
    return ExperimentStateV2.model_construct(
        schema_version=2,
        strength=state.strength,
        implementation=state.implementation,
        tape_fingerprint=state.tape_fingerprint,
        next_index=state.next_index,
        books=books,
        references=state.references,
        controlled=state.controlled,
        ridge=_ridge(state.ridge, ExperimentStateV2),
        pending=pending,
        ready_observation=ready,
        observed_prices=prices,
        periods=periods,
    )


def _validate_observation(value: Observation | None) -> None:
    """Check every original signed-loss fact and observation-level identity join."""
    if value is None:
        return
    for application in value.applications:
        cast(Callable[[VolatilityApplication], object], VolatilityApplication._facts)(application)  # pylint: disable=protected-access
    cast(Callable[[Observation], object], Observation._joins)(value)  # pylint: disable=protected-access


def _validate_execution(value: Execution) -> None:
    """Run unchanged mark/settlement invariants, including actual input digests."""
    cast(Callable[[Valuation], object], Valuation._values)(value.valuation)  # pylint: disable=protected-access
    cast(Callable[[Execution], object], Execution._settlement)(value)  # pylint: disable=protected-access


def validate_body(state: ExperimentBodyV3) -> None:
    """Perform the complete native mathematical/causal schema3 semantic audit.

    Parameters
    ----------
    state : ExperimentBodyV3
        Body whose actual Pydantic operation has validated every declared child
        and every complete native table entry. No caller flag is accepted.

    Raises
    ------
    ValueError, TypeError
        Invalid links, original producers, signed losses, exact settlement,
        path/state frontier, controller law or continuation statistics.

    Notes
    -----
    Does not invoke old root readers or obsolete projected-interior bounded
    serialization. Native catalog fingerprint checks retain their actual
    bounded behavior. The unchanged exact kernels compute input/content checks;
    all native scale/controller entries have run their real mathematical reader.
    """
    view = state_view(state)
    if view.pending is not None:
        cast(Callable[[Pending], object], Pending._original)(view.pending)  # pylint: disable=protected-access
    _validate_observation(view.ready_observation)
    for period in view.periods:
        cast(Callable[[Pending], object], Pending._original)(period.pending)  # pylint: disable=protected-access
        _validate_observation(period.observation)
        for receipt in period.recipes:
            _validate_execution(receipt)
        for candidate in period.candidates:
            _validate_execution(candidate.settlement)
            cast(Callable[[CandidateStep], object], CandidateStep._objective)(candidate)  # pylint: disable=protected-access
        cast(Callable[[Period], object], Period._identities)(period)  # pylint: disable=protected-access
    cast(Callable[[ExperimentStateV2], object], ExperimentStateV2._complete_view)(view)  # pylint: disable=protected-access


def from_normalized[T: ExperimentBodyV3](selected: type[T], state: ExperimentStateV2) -> T:
    """Audit old input fully before an explicit lossless schema3 read conversion.

    Parameters
    ----------
    selected : type of ExperimentBodyV3
        Selected body or standalone representation.
    state : ExperimentStateV2
        Exact old state, audited through its unchanged actual lossless codec.

    Returns
    -------
    ExperimentBodyV3
        Fully admitted separately versioned representation, never a resumed ACK.

    Raises
    ------
    ValueError, TypeError
        Invalid, nonportable, unsupported or lossily projected old evidence.
    """
    if type(state) is not ExperimentStateV2:  # pylint: disable=unidiomatic-typecheck
        raise TypeError("Compact conversion requires the exact schema2 state type")
    _admit_original_conversion(state, 2)
    result = selected.model_validate(capture_candidate(selected, state))
    if _state_signature(state) != _state_signature(result.view()):
        raise ValueError("Compact conversion cannot change complete original typed state")
    return result


def to_normalized(state: ExperimentBodyV3) -> ExperimentStateV2:
    """Explicitly expand through both actual new and old complete readers.

    Parameters
    ----------
    state : ExperimentBodyV3
        Complete body or standalone value; unchecked construction is reaudited.

    Returns
    -------
    ExperimentStateV2
        Fully admitted portable old evidence, without image/store migration.

    Raises
    ------
    ValueError, TypeError
        Invalid source, old capacity or changed/nonportable typed representation.
    """
    checked = ExperimentStateV3.model_validate(model_storage(state))
    view = checked.view()
    normalized = ExperimentStateV2.model_validate(view)
    if _state_signature(view) != _state_signature(normalized):
        raise ValueError("Expanded conversion cannot change complete typed state")
    _admit_original_conversion(normalized, 2)
    return normalized
