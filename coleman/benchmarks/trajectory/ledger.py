"""Authoritative 18-family continuing v5.x expansion ledger snapshot.

All 18 families (4 initial pilots and 14 subsequent families) belong to the
continuing v5.x program tracked under issue #382 and gate #387. None is promoted
into mandatory v5.0.0 release delivery by this snapshot, and upstream literature
results are never treated as COLEMAN efficacy claims.
"""

from __future__ import annotations

from coleman.benchmarks.trajectory.contracts import ExpansionFamilyRecord, ExpansionLedger

_FAMILIES: tuple[ExpansionFamilyRecord, ...] = (
    ExpansionFamilyRecord(
        family_id="E01",
        issue_number=383,
        name="Forecast combination",
        batch="1_initial_pilots",
        source_status="identified_not_admitted",
        next_gate="source_admission_and_pilot_qualification",
    ),
    ExpansionFamilyRecord(
        family_id="E02",
        issue_number=384,
        name="Per-instance solver selection (ASlib)",
        batch="1_initial_pilots",
        source_status="identified_not_admitted",
        next_gate="source_admission_and_pilot_qualification",
    ),
    ExpansionFamilyRecord(
        family_id="E03",
        issue_number=385,
        name="Budgeted hyperparameter tuning (HPOBench)",
        batch="1_initial_pilots",
        source_status="identified_not_admitted",
        next_gate="source_admission_and_pilot_qualification",
    ),
    ExpansionFamilyRecord(
        family_id="E04",
        issue_number=386,
        name="Model routing (RouterBench)",
        batch="1_initial_pilots",
        source_status="identified_not_admitted",
        next_gate="source_admission_and_pilot_qualification",
    ),
    ExpansionFamilyRecord(
        family_id="E05",
        issue_number=388,
        name="E-commerce recommendation",
        batch="3_logged_contextual_constrained",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_contextual_ope_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E06",
        issue_number=389,
        name="Single-slot ad and slate selection",
        batch="3_logged_contextual_constrained",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_logged_propensity_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E07",
        issue_number=390,
        name="Resource-constrained decisions",
        batch="3_logged_contextual_constrained",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_budgeted_bandit_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E08",
        issue_number=391,
        name="Search-technique effort allocation",
        batch="4_systems",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_stateful_execution_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E09",
        issue_number=392,
        name="Database query plan selection",
        batch="4_systems",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_contextual_systems_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E10",
        issue_number=393,
        name="Cloud resource configuration",
        batch="4_systems",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_cost_aware_bo_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E11",
        issue_number=394,
        name="Materials discovery acquisition",
        batch="2_scientific_acquisition",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_terminal_acquisition_source_terms",
    ),
    ExpansionFamilyRecord(
        family_id="E12",
        issue_number=395,
        name="Reaction-condition batch acquisition",
        batch="2_scientific_acquisition",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_batch_acquisition_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E13",
        issue_number=396,
        name="Inventory-aware scientific acquisition",
        batch="2_scientific_acquisition",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_inventory_accounting_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E14",
        issue_number=397,
        name="Active labeling and retraining",
        batch="2_scientific_acquisition",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_label_pool_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E15",
        issue_number=398,
        name="Sensor placement and experimental design",
        batch="2_scientific_acquisition",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_submodular_gp_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E16",
        issue_number=399,
        name="Cache policy selection",
        batch="4_systems",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_simulator_state_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E17",
        issue_number=400,
        name="Fuzzing seed and campaign allocation",
        batch="4_systems",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_dynamic_corpus_prerequisites",
    ),
    ExpansionFamilyRecord(
        family_id="E18",
        issue_number=401,
        name="Adaptive product and research experiments",
        batch="3_logged_contextual_constrained",
        source_status="identified_not_admitted",
        next_gate="first_four_gate_and_adaptive_inference_prerequisites",
    ),
)


def default_expansion_ledger() -> ExpansionLedger:
    """Return the validated 18-family continuing v5.x status ledger snapshot.

    Returns
    -------
    ExpansionLedger
        Immutable snapshot of all 18 families (4 initial pilots and 14
        subsequent families), separate from historical finance tasks #402-#404.
    """
    return ExpansionLedger(
        schema_version=1,
        owner_issue=382,
        first_four_gate_issue=387,
        separate_historical_issues=(402, 403, 404),
        families=_FAMILIES,
    )
