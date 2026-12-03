"""Isolated-runtime full-state interchange parity and measured transfer-overhead qualification (Refs #381)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import pytest

from coleman.core.actions import Weight
from coleman.core.feedback import FeedbackRow, FullPanel, OutcomeValue
from coleman.core.identity import Reference
from coleman.core.numeric import ScalarSpec
from coleman.core.primitives import fingerprint
from coleman.core.quantities import Quantity
from coleman.core.units import UnitSemantics
from coleman.interchange.codec import decode_request, wire_fingerprint
from coleman.interchange.contracts import (
    CoverageCall,
    CoverageReply,
    InterchangeRequest,
    InterchangeResponse,
    accept_response,
)
from coleman.learning.contracts import ReferenceConfig, ReferencePayload
from coleman.learning.reference import FixedShare
from coleman.objectives.bindings import DefinitionBinding, DefinitionLineage
from coleman.objectives.preferences import COEFFICIENT_SEMANTICS, InitialPrior
from coleman.selection import (
    CoverageCandidate,
    CoverageConstraints,
    CoverageOutcome,
    CoverageProblem,
    SearchLimits,
    solve_coverage,
)
from coleman.state.codec import read_algorithm_state

ROOT = Path(__file__).parents[2]


def _coverage_problem() -> CoverageProblem:
    seconds = UnitSemantics(unit="s", meaning="modeled-serial-suite-duration-v1")
    credit = UnitSemantics(unit="1", meaning="synthetic-covered-fault-credit-v1")
    return CoverageProblem(
        schema_version=1,
        data_fingerprint=fingerprint({"fixture": "interchange-overhead-v1"}),
        objective_semantics=credit,
        candidates=tuple(
            CoverageCandidate(candidate_id=name, cost=Quantity(value=Decimal(cost), semantics=seconds), covers=covers)
            for name, cost, covers in (("A", "2", ("x", "y")), ("B", "2", ("y", "z")), ("C", "1", ("z",)))
        ),
        outcomes=tuple(
            CoverageOutcome(outcome_id=name, weight=Quantity(value=Decimal(weight), semantics=credit))
            for name, weight in (("x", "0.5"), ("y", "0.3"), ("z", "0.2"))
        ),
        constraints=CoverageConstraints(budget=Quantity(value=Decimal("3"), semantics=seconds)),
    )


def _fixed_share_config() -> ReferenceConfig:
    lineage = DefinitionLineage(source=None, source_fingerprint=None, declared_at=None, supersedes=None)
    members = (Reference(id="e0", version="1"), Reference(id="e1", version="1"), Reference(id="e2", version="1"))
    prior = InitialPrior(
        schema_version=1,
        reference=Reference(id="interchange-prior", version="1"),
        lineage=lineage,
        weights=tuple(Weight(member=m, value=v) for m, v in zip(members, (0.5, 0.25, 0.25), strict=True)),
        profile="binary64-simplex-v1",
        semantics=COEFFICIENT_SEMANTICS,
    )
    loss = ScalarSpec(
        dimension=Reference(id="interchange-loss", version="1"),
        semantics=UnitSemantics(unit="1", meaning="interchange-loss-v1"),
        role="loss",
        minimum=0.0,
        maximum=1.0,
    )
    transform = DefinitionBinding(
        reference=Reference(id="interchange-id", version="1"),
        definition_fingerprint=fingerprint({"op": "interchange-id-v1"}),
    )
    return ReferenceConfig(
        schema_version=1,
        reference=Reference(id="interchange-fs", version="1"),
        lineage=lineage,
        profile="fixed-share-excluding-origin",
        prior=prior,
        loss_spec=loss,
        transform=transform,
        eta=math.log(2.0),
        alpha=0.1,
    )


def test_isolated_runtime_full_state_parity_and_measured_transfer_overhead(tmp_path: Path):
    """Measure direct vs isolated-host full-state transfer overhead and verify exact parity."""
    # 1. Direct in-process reference (full state + coverage solve)
    cfg = _fixed_share_config()
    owner = Reference(id="interchange-owner", version="1")
    direct_learner = FixedShare(cfg, owner=owner)
    panel = FullPanel(
        rows=tuple(
            FeedbackRow(
                member=w.member,
                values=(
                    OutcomeValue(
                        spec=cfg.loss_spec,
                        value=val,
                        status="observed",
                        origin="synthetic",
                        transform=cfg.transform.reference,
                    ),
                ),
            )
            for w, val in zip(cfg.prior.weights, (0.0, 1.0, 1.0), strict=True)
        )
    )
    t_body_start = time.perf_counter()
    c_body_start = time.process_time()
    direct_learner.observe(panel)
    direct_state_json = direct_learner.export_state().to_json()
    problem = _coverage_problem()
    direct_cov = solve_coverage(problem, method="branch_bound_v1", limits=SearchLimits(deadline_seconds=None))
    direct_body_wall = time.perf_counter() - t_body_start
    direct_body_cpu = time.process_time() - c_body_start

    # 2. Isolated SDK-free foreign host process validating bounded full-state JSON & wire pin
    state_file = tmp_path / "full-state.json"
    state_file.write_text(direct_state_json, encoding="utf-8")
    expected_wire = wire_fingerprint(direct_state_json.encode("utf-8"))

    foreign_script = """
import hashlib, json, sys, time
t0 = time.perf_counter()
assert 'coleman' not in sys.modules
raw = open(sys.argv[1], 'rb').read(65537)
assert len(raw) <= 65536
wire = 'sha256:' + hashlib.sha256(raw).hexdigest()
assert wire == sys.argv[2], (wire, sys.argv[2])
parsed = json.loads(raw.decode('utf-8'))
assert parsed['schema_version'] == 1
assert len(parsed['payload']['weights']) == 3
elapsed = time.perf_counter() - t0
print(json.dumps({'wire': wire, 'bytes': len(raw), 'host_parse_seconds': elapsed}, sort_keys=True))
"""
    t_ipc_start = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", foreign_script, str(state_file), expected_wire],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    ipc_total_wall = time.perf_counter() - t_ipc_start
    host_obs = json.loads(completed.stdout)
    assert host_obs["wire"] == expected_wire
    assert host_obs["bytes"] == len(direct_state_json.encode("utf-8"))

    # 3. Restore validated full state in a fresh learner and verify exact continuation parity
    checked_state = read_algorithm_state(
        state_file.read_text(encoding="utf-8"),
        payload_type=ReferencePayload,
        expected=direct_learner.binding,
        maximum_bytes=cfg.limits.maximum_bytes,
    )
    restored = FixedShare(cfg, owner=owner)
    restored.restore_state(checked_state)
    assert restored.export_state().to_json() == direct_state_json

    # 4. Finite frozen measurement report (startup, body CPU/wall, IPC, bytes)
    report = {
        "schema_version": 1,
        "protocol": "isolated-runtime-transfer-overhead-v1",
        "direct_body_wall_seconds": direct_body_wall,
        "direct_body_cpu_seconds": direct_body_cpu,
        "isolated_ipc_total_wall_seconds": ipc_total_wall,
        "isolated_host_parse_seconds": host_obs["host_parse_seconds"],
        "estimated_startup_and_ipc_seconds": max(0.0, ipc_total_wall - host_obs["host_parse_seconds"]),
        "wire_bytes": host_obs["bytes"],
        "wire_fingerprint": expected_wire,
        "coverage_selected": list(direct_cov.selected_ids or ()),
    }
    assert report["wire_bytes"] > 0
    assert report["isolated_ipc_total_wall_seconds"] > 0.0
    assert report["coverage_selected"] == ["A", "C"]


def test_interchange_rejects_future_version_mismatched_reply_and_duplicate_keys():
    """Retain strict fail-closed rejection on unknown versions, mismatched replies and duplicate keys."""
    problem = _coverage_problem()
    call = CoverageCall(problem=problem, method="branch_bound_v1", limits=SearchLimits(deadline_seconds=None))
    req = InterchangeRequest(
        schema_version=1,
        task=Reference(id="cov-task", version="1"),
        exchange_id="ex-1",
        attempt_id="att-1",
        implementation=Reference(id="branch_bound_v1", version="coverage-v1"),
        state=None,
        created_at=None,
        expires_at=None,
        input=call,
    )
    res = solve_coverage(problem, method="branch_bound_v1", limits=SearchLimits(deadline_seconds=None))
    cov_reply = CoverageReply(result=res)
    reply = InterchangeResponse(
        schema_version=1,
        request=req,
        request_fingerprint=req.fingerprint,
        input_fingerprint=req.input_fingerprint,
        produced_at=None,
        reply=cov_reply,
        reply_fingerprint=fingerprint(cov_reply.model_dump(mode="json")),
        implementation=req.implementation,
        state=None,
    )
    accept_response(req, reply, received_at=None)

    # Future schema version rejected
    bad_ver = json.loads(req.to_json())
    bad_ver["schema_version"] = 99
    with pytest.raises(ValueError):
        decode_request(json.dumps(bad_ver))

    # Duplicate keys rejected
    with pytest.raises(ValueError, match="Duplicate"):
        decode_request('{"schema_version": 1, "schema_version": 1}')

    # Mismatched request/reply rejected
    other_req = req.model_copy(update={"exchange_id": "ex-other"})
    with pytest.raises(ValueError):
        accept_response(other_req, reply, received_at=None)
