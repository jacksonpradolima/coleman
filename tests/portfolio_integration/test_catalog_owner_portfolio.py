"""Real schema3 owner admission retains typed headers and selected readers."""

import json
from dataclasses import replace
from types import FunctionType

import pytest

from coleman.state.components import ComponentValue
from examples.synthetic_portfolio._owner import CatalogPortfolioOwner
from examples.synthetic_portfolio._state import Layout
from examples.synthetic_portfolio.recipe import STATE_V2, STATE_V3, recipe
from examples.synthetic_portfolio.task_contracts import PortfolioCheckpointV2, PortfolioCheckpointV3
from tests.portfolio_integration.test_task_state_portfolio import make_layout


def test_current_default_selects_catalog_reader_and_legacy_profile_stays_explicit(tmp_path):
    layout, store = make_layout(tmp_path, checkpoint_profile="catalog-v3")
    assert Layout.__dataclass_fields__["checkpoint_profile"].default == "catalog-v3"
    assert recipe().reference.version == "4"
    assert layout.state_codec is STATE_V3
    assert layout._identity.schema_version == 3
    assert layout.binding.codec.binding.state_codec.version == "3"
    current = layout.checkpoint(store)
    assert type(current) is PortfolioCheckpointV3
    assert current.experiment.schema_version == 3
    assert STATE_V3.decode(STATE_V3.encode(current)).to_json() == current.to_json()
    legacy = replace(layout, checkpoint_profile="normalized-v2")
    assert legacy.state_codec is STATE_V2
    assert type(legacy.initial) is PortfolioCheckpointV2
    assert legacy.definition.fingerprint != layout.definition.fingerprint
    with pytest.raises(ValueError):
        legacy.checkpoint(store)


def test_staged_catalog_export_passes_complete_actual_component_admission(tmp_path):
    layout, store = make_layout(tmp_path, checkpoint_profile="catalog-v3")
    selected = layout.binding
    owner = selected.new_owner()
    owner.restore_state(layout.checkpoint(store))
    owner.experiment.step(0)
    candidate = owner.export_state()
    assert candidate.binding is owner._initial.binding
    assert candidate.source is owner._initial.source
    assert candidate.rows is owner._initial.rows
    actual = ComponentValue(selected.codec, candidate)
    restored = selected.codec.decode(selected.codec.encode(actual.value).content)
    assert restored.experiment.next_index == 1
    assert restored.binding == candidate.binding
    assert restored.source == candidate.source
    assert restored.experiment.to_legacy().to_json() == owner.experiment.export_state().to_json()


@pytest.mark.parametrize("field", ["binding", "source", "plan_fingerprint", "schema_version"])
def test_catalog_staging_preserves_poisoned_headers_for_actual_reader_refusal(tmp_path, field):
    layout, _store = make_layout(tmp_path, checkpoint_profile="catalog-v3")
    selected = layout.binding
    owner = selected.new_owner()
    initial = owner._initial
    original = getattr(initial, field)
    poisoned = original.model_dump(mode="python") if field in {"binding", "source"} else None
    owner._initial = initial.model_copy(update={field: poisoned})
    candidate = owner.export_state()
    assert getattr(candidate, field) is poisoned
    with pytest.raises((TypeError, ValueError)):
        ComponentValue(selected.codec, candidate)


def test_custom_catalog_owner_export_retains_its_real_dispatch(tmp_path, monkeypatch):
    layout, _store = make_layout(tmp_path, checkpoint_profile="catalog-v3")
    owner = layout.binding.new_owner()
    original = CatalogPortfolioOwner.export_state
    calls = []

    def observed(current):
        calls.append(current)
        return original(current)

    monkeypatch.setattr(CatalogPortfolioOwner, "export_state", observed)
    result = owner.export_state()
    assert calls == [owner]
    assert json.loads(result.to_json())["schema_version"] == 3


def test_in_place_catalog_writer_instrumentation_retains_actual_export_callback(tmp_path, monkeypatch):
    layout, _store = make_layout(tmp_path, checkpoint_profile="catalog-v3")
    owner = layout.binding.new_owner()
    original = CatalogPortfolioOwner.export_state
    unchanged = FunctionType(original.__code__, original.__globals__, argdefs=original.__defaults__)
    calls = []
    monkeypatch.setitem(original.__dict__, "_review_original", unchanged)
    monkeypatch.setitem(original.__dict__, "_review_events", calls)

    def observed(current):
        writer = CatalogPortfolioOwner.export_state
        writer.__dict__["_review_events"].append(current)
        return writer.__dict__["_review_original"](current)

    monkeypatch.setattr(original, "__code__", observed.__code__)
    assert CatalogPortfolioOwner.export_state is original
    result = owner.export_state()
    assert calls == [owner]
    assert layout.binding.codec.decode(layout.binding.codec.encode(result).content).to_json() == result.to_json()
