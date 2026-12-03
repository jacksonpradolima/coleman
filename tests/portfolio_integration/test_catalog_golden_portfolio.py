"""Independent frozen virgin-state mapping and explicit known-version readers."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from coleman.replay.codec import read_continuation
from examples.synthetic_portfolio.compact_state import ExperimentStateV3
from examples.synthetic_portfolio.flow_contracts import ExperimentState, ExperimentStateV2
from examples.synthetic_portfolio.replay import PortfolioReplayHost, PortfolioReplayState

FIXTURES = Path(__file__).with_name("fixtures")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _wire():
    return (FIXTURES / "catalog-state-v3/catalog-virgin-state-v3.json").read_bytes()


def test_independent_catalog_golden_retains_every_original_field_and_binding():
    original_wire = (FIXTURES / "normalized-state-v2/legacy-virgin-state-v1.json").read_bytes()
    source = json.loads(original_wire)
    raw = _wire()
    expected = json.loads(raw)
    assert expected["schema_version"] == 3
    assert "observations" not in expected
    assert expected["catalogues"]["books"] == [row["state"] for row in source["books"]]
    assert expected["books"] == [{"name": row["name"], "book": index} for index, row in enumerate(source["books"])]
    for key in source.keys() - {"schema_version", "observations", "books"}:
        assert expected[key] == source[key]
    provenance = json.loads((FIXTURES / "catalog-state-v3/provenance.json").read_bytes())
    assert provenance["source_sha256"] == sha256(original_wire).hexdigest()
    assert provenance["artifact_sha256"] == sha256(raw).hexdigest()
    actual = ExperimentStateV3.from_json(raw)
    assert actual.to_json().encode() == raw
    assert actual.fingerprint == "sha256:" + sha256(raw).hexdigest()
    assert actual.to_legacy().to_json().encode() == original_wire
    assert ExperimentStateV3.from_legacy(ExperimentState.from_json(original_wire)).to_json().encode() == raw


@pytest.mark.parametrize("version", [0, 1, 2, 4, 99, True, False, "3", 3.0, None])
def test_catalog_reader_rejects_old_future_and_noninteger_versions(version):
    data = json.loads(_wire())
    data["schema_version"] = version
    wire = _json(data)
    with pytest.raises((ValueError, TypeError)):
        ExperimentStateV3.from_json(wire)


@pytest.mark.parametrize("reader", [ExperimentState, ExperimentStateV2])
def test_existing_readers_reject_catalog_state_without_reinterpretation(reader):
    wire = _wire()
    with pytest.raises((ValueError, TypeError)):
        reader.from_json(wire)


def test_catalog_wire_is_independent_of_input_object_key_order():
    def reverse(value):
        if isinstance(value, dict):
            return {key: reverse(item) for key, item in reversed(tuple(value.items()))}
        if isinstance(value, list):
            return [reverse(item) for item in value]
        return value

    restored = ExperimentStateV3.from_json(_json(reverse(json.loads(_wire()))))
    assert restored.to_json().encode() == _wire()


def test_actual_previous_installed_replay_artifact_is_readable_without_current_image_resume():
    raw = (FIXTURES / "catalog-state-v3/legacy-pending-replay-v1.json").read_bytes()
    provenance = json.loads((FIXTURES / "catalog-state-v3/legacy-replay-provenance.json").read_bytes())
    assert sha256(raw).hexdigest() == provenance["artifact_sha256"]
    assert provenance["source_candidate"] == "47b24bbaf1796efcde3a41be60f2dca07ef8b6ac"
    actual = read_continuation(raw, state_type=PortfolioReplayState)
    assert actual.to_json().encode() == raw
    assert actual.host_state.schema_version == 1
    assert type(actual.host_state.experiment) is ExperimentState
    assert actual.host_state.experiment.next_index == 1
    assert actual.host_state.experiment.pending is not None
    assert actual.host_state.experiment.pending.index == 0
    assert actual.host_state.applied == ()
    assert actual.state.state_codec.version == "1"
    fresh = PortfolioReplayHost(source_fingerprint=actual.host_state.experiment.tape_fingerprint)
    previous = fresh.export_state().to_json()
    with pytest.raises((ValueError, TypeError)):
        fresh.resume(actual)
    assert fresh.export_state().to_json() == previous
