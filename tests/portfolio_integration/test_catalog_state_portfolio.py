"""Native schema3 admission retains complete mathematics and original evidence."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from coleman.core.base import VersionedContract
from coleman.core.identity import Reference
from coleman.core.primitives import canonical_json
from coleman.state.components import ComponentCodec, ComponentValue, _state_signature
from coleman.state.contracts import StateBinding
from examples.synthetic_portfolio import model
from examples.synthetic_portfolio.compact_state import ExperimentBodyV3, ExperimentStateV3
from examples.synthetic_portfolio.experiment import Experiment
from examples.synthetic_portfolio.flow_contracts import ExperimentStateV2, Period

FIXTURES = Path(__file__).parent / "fixtures" / "normalized-state-v2"


@pytest.fixture(scope="module", name="originals")
def _originals():
    """Read immutable independent existing emitted/feedback-ready v2 evidence."""
    return {
        phase: ExperimentStateV2.from_json((FIXTURES / (phase + "-state-v2.json")).read_bytes())
        for phase in ("emitted-two", "ready-two")
    }


@pytest.fixture(scope="module", name="compact")
def _compact(originals):
    """Admit both real nonempty fixtures through the actual standalone3 reader."""
    return {
        phase: ExperimentStateV3.model_validate(ExperimentStateV3.capture_candidate(state))
        for phase, state in originals.items()
    }


def _replace(value: Any, path: tuple[str | int, ...], update: dict[str, Any]):
    """Copy one deliberately poisoned field without mutating the shared fixture."""
    if not path:
        return value.model_copy(update=update)
    head, *tail = path
    if isinstance(head, int):
        result = list(value)
        result[head] = _replace(value[head], tuple(tail), update)
        return tuple(result)
    return value.model_copy(update={head: _replace(getattr(value, head), tuple(tail), update)})


def _codec(state: ExperimentStateV3) -> ComponentCodec[ExperimentStateV3]:
    """Bind the real selected standalone3 lossless reader outside any store."""
    return ComponentCodec(
        StateBinding(
            owner=model.ref("catalog-test-owner"),
            implementation=state.implementation,
            state_codec=Reference(id="catalog-test-state", version="3"),
            configuration_fingerprint=state.tape_fingerprint,
        ),
        ExperimentStateV3,
    )


@pytest.mark.parametrize("state_type", [ExperimentBodyV3, ExperimentStateV3])
def test_schema3_profiles_keep_the_complete_effective_immutable_configuration(state_type, compact):
    """Prevent a future base configuration from relaxing either schema3 profile."""
    assert state_type.model_config == {"extra": "forbid", "frozen": True, "revalidate_instances": "always"}
    assert state_type.model_fields["schema_version"].is_required()
    supplied = compact["emitted-two"].model_dump(mode="python")
    state = state_type.model_validate(supplied)
    original_wire = state.to_json()
    original_index = state.next_index
    with pytest.raises(ValidationError, match="frozen_instance"):
        state.next_index = original_index
    copied = state.model_copy(update={"schema_version": True})
    with pytest.raises(ValidationError):
        state_type.model_validate(copied)
    unknown = supplied | {"unknown_owned_field": 0}
    with pytest.raises(ValidationError, match="extra_forbidden"):
        state_type.model_validate(unknown)
    assert state.to_json() == original_wire


def test_refactored_control_profiles_keep_existing_independent_golden_bytes(originals):
    """Retain every full control law from the versioned pre-refactor artifact."""
    records = originals["emitted-two"].controlled
    assert {record.name for record in records} == {
        "plain",
        "anchored",
        "bounded",
        "movement",
        "cadence",
        "penalized",
        "anchored-bounded-interval-l1",
        "composed-online",
    }
    for record in records:
        actual = model.controlled_config(record.name, strength=0.05)
        assert actual.to_json() == record.state.payload.config.to_json()


@pytest.mark.parametrize("mode", ["plain", "anchored", "bounded", "movement", "cadence"])
def test_projection_profiles_do_not_read_an_unused_penalty_strength(originals, mode):
    """An inactive L1 branch must not instantiate or validate its dormant input."""
    expected = next(
        record.state.payload.config for record in originals["emitted-two"].controlled if record.name == mode
    )
    actual = model.controlled_config(mode, strength=float("nan"))
    assert actual.to_json() == expected.to_json()


@pytest.mark.parametrize("phase", ["emitted-two", "ready-two"])
def test_actual_schema3_roundtrip_preserves_every_independent_v2_field(originals, compact, phase):
    """Compare actual root/codec round trips with independent complete v2 bytes."""
    state = compact[phase]
    old_wire = (FIXTURES / (phase + "-state-v2.json")).read_bytes()
    # Expected data is the independent existing golden, never regenerated from
    # the compact implementation's view or conversion helpers.
    expected = json.loads(old_wire)
    assert state.view().model_dump(mode="json") == expected
    assert _state_signature(state.view()) == _state_signature(originals[phase])
    wire = state.to_json()
    assert ExperimentStateV3.from_json(wire).to_json() == wire
    assert state.fingerprint == "sha256:" + hashlib.sha256(wire.encode()).hexdigest()
    admitted = ComponentValue(_codec(state), state)
    assert admitted.codec.decode(admitted.codec.encode(state).content).to_json() == wire


def test_body_and_standalone_are_explicit_equal_data_profiles(originals):
    """Keep separate bounded publication and interior types with identical data."""
    source = originals["ready-two"]
    body = ExperimentBodyV3.model_validate(ExperimentBodyV3.capture_candidate(source))
    standalone = ExperimentStateV3.model_validate(ExperimentStateV3.capture_candidate(source))
    assert type(body) is ExperimentBodyV3  # pylint: disable=unidiomatic-typecheck
    assert type(standalone) is ExperimentStateV3  # pylint: disable=unidiomatic-typecheck
    assert body.model_dump(mode="json") == standalone.model_dump(mode="json")
    assert body.ready_observation is not None
    assert body.ready_observation.index == 2
    assert body.periods[-1].index == 1
    assert tuple(row.index for row in body.observations) == (1, 2)


def test_original_selection_and_price_joins_share_complete_native_records(compact):
    """Share only the exact original source/selection records across occurrences."""
    state = compact["ready-two"]
    assert len(state.catalogues.prices) == 3
    assert len(state.catalogues.selections) == 6
    assert state.pending.selections == state.periods[-1].pending.selections
    assert state.periods[0].pending.selections == tuple(
        item.selection for item in state.periods[1].observation.applications
    )
    for period in state.periods:
        assert all(row.valuation.prices == period.recipes[0].valuation.prices for row in period.recipes)
    actual = state.view()
    assert actual.pending.selections[0] is state.catalogues.selections[state.pending.selections[0]]


def test_signed_raw_values_observed_zero_and_unavailable_remain_distinct(compact):
    """Preserve negative observations, actual zero turnover and unavailable loss."""
    state = compact["ready-two"]
    assert any(item.value < 0 for observation in state.observations for item in observation.raw)
    assert state.ready_observation.applications[0].output.status == "unavailable"
    assert state.ready_observation.applications[0].output.value is None
    hold = next(row for row in state.periods[1].candidates if row.name == "buy-and-hold")
    assert hold.settlement.turnover.numerator == 0
    assert hold.coefficient_movement is None
    assert hold.settlement.recurring_paid.numerator > 0


@pytest.mark.parametrize("bad", [0, 1, 2, 4, 99, True, "3", 3.0, None])
def test_standalone_schema3_rejects_other_or_coerced_versions(compact, bad):
    """Keep future/old/coerced versions outside the explicit schema3 reader."""
    value = compact["emitted-two"].model_dump(mode="json")
    value["schema_version"] = bad
    with pytest.raises((ValueError, TypeError)):
        ExperimentStateV3.from_json(json.dumps(value))


@pytest.mark.parametrize("phase", ["emitted-two", "ready-two"])
def test_explicit_read_conversion_keeps_old_reader_and_complete_bytes(originals, compact, phase):
    """Read-convert complete evidence while leaving the old reader independent."""
    converted = ExperimentStateV3.from_normalized(originals[phase])
    expected = (FIXTURES / (phase + "-state-v2.json")).read_bytes()
    assert converted.to_json() == compact[phase].to_json()
    assert converted.to_normalized().to_json().encode() == expected
    assert converted.to_legacy().to_json().encode() == (FIXTURES / (phase + "-state-v1.json")).read_bytes()
    converted_wire = converted.to_json()
    with pytest.raises(ValueError):
        ExperimentStateV2.from_json(converted_wire)


def test_schema3_cold_reader_does_not_call_legacy_root_or_interior_readers(compact, monkeypatch):
    """Require native cold reading instead of repeated expanded legacy admission."""
    wire = compact["ready-two"].to_json()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Schema3 must not repeatedly admit the expanded old archive")

    monkeypatch.setattr(ExperimentStateV2, "model_validate", classmethod(forbidden))
    monkeypatch.setattr(ExperimentStateV2, "from_json", classmethod(forbidden))
    monkeypatch.setattr(Period, "model_validate", classmethod(forbidden))
    monkeypatch.setattr(Period, "to_json", forbidden)
    restored = ExperimentStateV3.from_json(wire)
    assert restored.next_index == 2
    assert restored.ready_observation is not None
    assert restored.ready_observation.index == 2


PROJECTED = [
    ("periods", 0),
    ("periods", 0, "pending"),
    ("ready_observation",),
    ("periods", 0, "candidates", 0),
    ("periods", 0, "candidates", 0, "settlement"),
    ("periods", 0, "candidates", 0, "settlement", "valuation"),
    ("ready_observation", "applications", 0),
    ("ready_observation", "controls", 0),
]


@pytest.mark.parametrize("path", PROJECTED)
@pytest.mark.parametrize("version", [3, 99, True])
def test_capture_never_repairs_bad_projected_original_headers(originals, path, version):
    """Refuse each poisoned constant old header before catalog projection."""
    poisoned = _replace(originals["ready-two"], path, {"schema_version": version})
    with pytest.raises((ValueError, TypeError), match="source version"):
        ExperimentBodyV3.capture_candidate(poisoned)


@pytest.mark.parametrize("path", PROJECTED)
def test_capture_never_drops_unknown_stored_projected_fields(originals, path):
    """Keep unknown owned fields from disappearing during any local projection."""
    poisoned = _replace(originals["ready-two"], path, {"undeclared_owned_value": 7})
    with pytest.raises((ValueError, TypeError), match="stored model fields"):
        ExperimentBodyV3.capture_candidate(poisoned)


def test_capture_refuses_declared_subclass_fields_before_projection(originals):
    """Refuse an extended owned record instead of truncating its new field."""

    class ExtendedPeriod(Period):
        """Supply an additional owned field that the compact grammar cannot drop."""

        additional_owned_value: int

    original = originals["emitted-two"]
    extra = ExtendedPeriod.model_construct(**original.periods[0].__dict__, additional_owned_value=7)
    poisoned = original.model_copy(update={"periods": (extra, *original.periods[1:])})
    with pytest.raises(TypeError, match="exact declared record type"):
        ExperimentBodyV3.capture_candidate(poisoned)


@pytest.mark.parametrize("path", [("periods", 0, "candidates", 0), ("pending", "prediction", "value")])
def test_capture_refuses_nonfinite_raw_owned_fields(originals, path):
    """Reject nonfinite raw owned values before interning or accepting state."""
    field = "coefficient_movement" if path[-1] == 0 else "value"
    poisoned = _replace(originals["emitted-two"], path, {field: float("nan")})
    with pytest.raises(ValueError, match="finite"):
        ExperimentBodyV3.capture_candidate(poisoned)


@pytest.mark.parametrize("index", [-1, 4096, True, 1.0, "0", None, 4095])
def test_schema3_refuses_invalid_or_absent_foreign_keys(compact, index):
    """Reject bool/coerced/out-of-range keys before resolving a native table."""
    poisoned = _replace(compact["ready-two"], ("periods", 0, "recipes", 0), {"before": index})
    with pytest.raises((ValueError, TypeError)):
        ExperimentStateV3.model_validate(poisoned)


def test_duplicate_and_unused_catalogues_refuse_without_mutating_input(compact):
    """Reject redundant/hidden records while retaining the original immutable value."""
    source = compact["ready-two"]
    before = source.to_json()
    duplicate = source.catalogues.model_copy(
        update={"prices": (*source.catalogues.prices, source.catalogues.prices[0])}
    )
    duplicate_state = source.model_copy(update={"catalogues": duplicate})
    with pytest.raises(ValueError, match="duplicate"):
        ExperimentStateV3.model_validate(duplicate_state)
    unused = source.catalogues.model_copy(update={"prices": (*source.catalogues.prices, model.prices(7))})
    unused_state = source.model_copy(update={"catalogues": unused})
    with pytest.raises(ValueError, match="unused"):
        ExperimentStateV3.model_validate(unused_state)
    assert source.to_json() == before


def test_constructed_or_copied_extra_compact_fields_are_never_silently_erased(compact):
    """Reject copied unknown fields with the exact original error path."""
    source = compact["ready-two"]
    with pytest.raises(ValueError, match="undeclared"):
        ExperimentStateV3.model_construct(**source.__dict__, observations=())
    poisoned = _replace(source, ("periods", 0, "recipes", 0), {"extra_owned_value": 7})
    with pytest.raises(ValidationError) as error:
        ExperimentStateV3.model_validate(poisoned)
    assert error.value.errors()[0]["type"] == "extra_forbidden"
    assert error.value.errors()[0]["loc"] == ("periods", 0, "recipes", 0, "extra_owned_value")


@pytest.mark.parametrize("field", ["net_value", "turnover", "proportional_paid", "recurring_paid"])
def test_complete_exact_settlement_checks_reject_changed_retained_quantities(compact, field):
    """Independently perturb exact retained charges/value and require rejection."""
    source = compact["emitted-two"]
    amount = getattr(source.periods[0].candidates[0].settlement, field)
    poisoned = _replace(
        source,
        ("periods", 0, "candidates", 0, "settlement"),
        {field: amount.model_copy(update={"numerator": amount.numerator + amount.denominator})},
    )
    with pytest.raises(ValueError):
        ExperimentStateV3.model_validate(poisoned)


def test_complete_native_scale_reader_rejects_future_fit_at_the_original_producer(compact):
    """Keep the actual native selection reader's original causal boundary."""
    source = compact["ready-two"]
    selected = source.catalogues.selections[0]
    timing = selected.timing.model_copy(update={"information_cutoff": selected.scale.frozen_at - timedelta(days=1)})
    bad = selected.model_copy(update={"timing": timing})
    catalogue = source.catalogues.model_copy(update={"selections": (bad, *source.catalogues.selections[1:])})
    future_state = source.model_copy(update={"catalogues": catalogue})
    with pytest.raises(ValueError):
        ExperimentStateV3.model_validate(future_state)


@pytest.mark.parametrize("phase", ["virgin", "emitted", "ready"])
def test_fresh_context_and_thread_capture_admit_actual_complete_components(phase):
    """Exercise actual owners and codec admission in fresh context/thread scopes."""

    def work():
        owner = Experiment()
        if phase != "virgin":
            owner.step(0)
            owner.step(1)
        if phase == "ready":
            owner.apply_feedback(2)
        raw = owner._capture_normalized_state()  # pylint: disable=protected-access
        candidate = ExperimentStateV3.capture_candidate(raw)
        admitted = ComponentValue(_codec(candidate), candidate)
        decoded = admitted.codec.decode(admitted.codec.encode(candidate).content)
        assert decoded.next_index == (0 if phase == "virgin" else 2)
        assert (decoded.ready_observation is not None) == (phase == "ready")
        assert decoded.to_json() == ExperimentStateV3.model_validate(candidate).to_json()
        return decoded.model_dump(mode="json")

    plain = Context().run(work)
    with ThreadPoolExecutor(max_workers=1) as executor:
        threaded = executor.submit(Context().run, work).result()
    assert plain == threaded


@pytest.mark.parametrize(
    "clock", [datetime(2026, 1, 1, tzinfo=UTC, fold=1), datetime(2026, 1, 1, tzinfo=ZoneInfo("UTC"))]
)
def test_actual_selected_codec_refuses_lossy_fold_or_zone_owned_representation(originals, clock):
    """Refuse actual typed timestamp information that JSON cannot restore."""
    source = originals["emitted-two"]
    # Keep the temporal instant unchanged while changing a typed representation
    # that a JSON timestamp cannot reconstruct. The source projection must not
    # erase it; the actual codec owns portable round-trip admission.
    original = source.observed_prices[0].at
    replacement = clock.replace(
        year=original.year,
        month=original.month,
        day=original.day,
        hour=original.hour,
        minute=original.minute,
        second=original.second,
    )
    quotes = tuple(
        quote.model_copy(update={"event_at": replacement, "available_at": replacement})
        for quote in source.observed_prices[0].quotes
    )
    changed = source.observed_prices[0].model_copy(update={"at": replacement, "quotes": quotes})
    poisoned = source.model_copy(update={"observed_prices": (changed, *source.observed_prices[1:])})
    candidate = ExperimentStateV3.capture_candidate(poisoned)
    codec = _codec(candidate)
    with pytest.raises(ValueError):
        ComponentValue(codec, candidate)


def test_serialization_is_repeatable_and_catalog_keys_do_not_invent_identity(originals, compact):
    """Keep repeated captures/digests deterministic and preserve complete old data."""
    source = originals["emitted-two"]
    first = ExperimentStateV3.model_validate(ExperimentStateV3.capture_candidate(source))
    second = ExperimentStateV3.model_validate(ExperimentStateV3.capture_candidate(source))
    assert first.to_json() == second.to_json() == compact["emitted-two"].to_json()
    assert first.fingerprint == second.fingerprint
    assert (
        canonical_json(first.view().model_dump(mode="json")).encode()
        == (FIXTURES / "emitted-two-state-v2.json").read_bytes()
    )


def test_body_writer_and_fingerprint_use_the_actual_bounded_standalone_contract(originals):
    """Publish body data only through real schema3 admission and the stock writer."""
    body = ExperimentBodyV3.capture_candidate(originals["ready-two"])
    standalone = ExperimentStateV3.model_validate(body.__dict__)
    expected = json.dumps(
        body.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    assert ExperimentStateV3.to_json is not ExperimentBodyV3.to_json
    assert ExperimentStateV3.fingerprint is VersionedContract.fingerprint
    assert body.to_json() == standalone.to_json() == expected
    assert body.fingerprint == standalone.fingerprint == "sha256:" + hashlib.sha256(expected.encode()).hexdigest()


def test_body_accessors_keep_the_actual_selected_standalone_writer(originals, monkeypatch):
    """Retain a real selected writer call instead of hashing a private raw dump."""
    body = ExperimentBodyV3.capture_candidate(originals["ready-two"])
    original = ExperimentStateV3.to_json
    calls = []

    def observed(value):
        calls.append(value.schema_version)
        return original(value)

    monkeypatch.setattr(ExperimentStateV3, "to_json", observed)
    wire = body.to_json()
    assert body.fingerprint == "sha256:" + hashlib.sha256(wire.encode()).hexdigest()
    assert calls == [3, 3]


@pytest.mark.parametrize(
    "update",
    [{"schema_version": 4}, {"strength": float("nan")}, {"unknown_owned_value": True}],
)
def test_body_writer_and_fingerprint_reject_unchecked_copied_poison(originals, update):
    """A body accessor cannot turn unchecked fields into an admitted fingerprint."""
    body = ExperimentBodyV3.capture_candidate(originals["ready-two"]).model_copy(update=update)
    with pytest.raises((ValueError, TypeError)):
        body.to_json()
    with pytest.raises((ValueError, TypeError)):
        _ = body.fingerprint


def test_body_accessors_enforce_the_actual_standalone_byte_bound(originals, monkeypatch):
    """Keep the bounded-root guard active even for a plain interior body."""
    body = ExperimentBodyV3.capture_candidate(originals["ready-two"])
    monkeypatch.setattr(ExperimentStateV3, "_maximum_bytes", 32)
    with pytest.raises(ValueError, match="byte budget"):
        body.to_json()
    with pytest.raises(ValueError, match="byte budget"):
        _ = body.fingerprint


@pytest.mark.parametrize("name", ["books", "selections", "outcomes"])
def test_actual_schema3_reader_and_codec_reject_copied_native_extra_fields(compact, name):
    """Retain native extra-forbidden refusal through actual reader and encoder."""
    state = compact["ready-two"]
    table = getattr(state.catalogues, name)
    poisoned = table[0].model_copy(update={"unknown_owned_value": True})
    catalogue = state.catalogues.model_copy(update={name: (poisoned, *table[1:])})
    candidate = state.model_copy(update={"catalogues": catalogue})
    for admission in (ExperimentStateV3.model_validate, _codec(state).encode):
        with pytest.raises(ValidationError) as error:
            admission(candidate)
        assert error.value.errors()[0]["type"] == "extra_forbidden"
        assert error.value.errors()[0]["loc"] == ("catalogues", name, 0, "unknown_owned_value")
