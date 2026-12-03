"""Contract-checked boundary for optional external off-policy evaluation packages."""

from __future__ import annotations

import math
from typing import Annotated, Protocol, Self

from pydantic import Field, model_validator

from coleman.core.base import CoreContract, CoreImmutable
from coleman.core.identity import Reference
from coleman.core.numeric import Binary64
from coleman.core.primitives import Fingerprint, Identifier
from coleman.core.temporal import Timestamp
from coleman.evaluation.off_policy.contracts import (
    EstimatorKind,
    InspectionRegime,
    LoggingRegime,
    OffPolicyDataset,
    OffPolicyEstimate,
    OffPolicyProtocol,
    OffPolicyStatus,
    PropensityScope,
    TemporalDependence,
)
from coleman.evaluation.off_policy.estimators import evaluate_off_policy


class AdapterCapability(CoreImmutable):
    """Declare exact supported estimators, regimes and version for an external OPE adapter.

    Attributes
    ----------
    adapter : Reference
        Versioned adapter identity.
    package_version : str
        Pinned external package version string.
    supported_estimators : tuple of EstimatorKind
        Estimators implemented by the external adapter.
    supported_logging_regimes : tuple of LoggingRegime
        Logging regimes valid for the adapter.
    supported_temporal_dependence : tuple of TemporalDependence
        Temporal dependence structures valid for the adapter.
    supported_inspection_regimes : tuple of InspectionRegime
        Inspection regimes valid for the adapter.
    supported_propensity_scopes : tuple of PropensityScope
        Propensity granularities handled by the adapter.
    supports_stateful_trajectories : bool, optional
        Whether the adapter implements a qualified sequential trajectory method;
        defaults to ``False``.
    """

    adapter: Reference
    package_version: Identifier
    supported_estimators: Annotated[tuple[EstimatorKind, ...], Field(min_length=1)]
    supported_logging_regimes: Annotated[tuple[LoggingRegime, ...], Field(min_length=1)]
    supported_temporal_dependence: Annotated[tuple[TemporalDependence, ...], Field(min_length=1)]
    supported_inspection_regimes: Annotated[tuple[InspectionRegime, ...], Field(min_length=1)]
    supported_propensity_scopes: Annotated[tuple[PropensityScope, ...], Field(min_length=1)]
    supports_stateful_trajectories: Annotated[bool, Field(strict=True)] = False


class ProtectedExposureAttestation(CoreImmutable):
    """Bind an external OPE adapter call to an existing protected evaluation access receipt.

    Attributes
    ----------
    holdout_id : str
        Protected holdout identifier matching ``OffPolicyProtocol.protected_holdout_id``.
    data_fingerprint : str
        Dataset fingerprint matching ``OffPolicyDataset.data_fingerprint``.
    frozen_evaluation_fingerprint : str
        Canonical fingerprint of the pre-outcome ``FrozenEvaluation`` contract.
    access_receipt_fingerprint : str
        Canonical fingerprint of the recorded ``AccessReceipt`` or ``SourceExposure``.
    attested_at : datetime
        Timezone-aware timestamp when protected access was recorded.
    """

    holdout_id: Identifier
    data_fingerprint: Fingerprint
    frozen_evaluation_fingerprint: Fingerprint
    access_receipt_fingerprint: Fingerprint
    attested_at: Timestamp


class ExternalOPEOutput(CoreImmutable):
    """Validated return payload from an optional external off-policy package adapter.

    Attributes
    ----------
    estimator : EstimatorKind
        Estimator executed by the adapter.
    point_estimate : float
        Finite policy value estimate in ``reward_unit``.
    reward_unit : str
        Explicit reward unit matched against the COLEMAN protocol.
    adapter_version : str
        Version token matched against ``AdapterCapability.adapter.version``.
    evaluated_at : datetime
        Timezone-aware execution timestamp checked against log and exposure clocks.
    uncertainty_lower, uncertainty_upper : float or None, optional
        Optional finite interval bounds reported by the external package.
    """

    estimator: EstimatorKind
    point_estimate: Binary64
    reward_unit: Identifier
    adapter_version: Identifier
    evaluated_at: Timestamp
    uncertainty_lower: Binary64 | None = None
    uncertainty_upper: Binary64 | None = None

    @model_validator(mode="after")
    def _validate_interval(self) -> Self:
        """Require paired finite interval endpoints with lower <= upper."""
        if (self.uncertainty_lower is None) != (self.uncertainty_upper is None):
            raise ValueError("ExternalOPEOutput uncertainty_lower and uncertainty_upper must both be set or both null")
        if (
            self.uncertainty_lower is not None
            and self.uncertainty_upper is not None
            and self.uncertainty_lower > self.uncertainty_upper
            and not math.isclose(self.uncertainty_lower, self.uncertainty_upper, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError("ExternalOPEOutput uncertainty_lower cannot exceed uncertainty_upper")
        return self


class ExternalOPEAdapter(Protocol):
    """Structural interface for optional external off-policy evaluation adapters."""

    @property
    def capability(self) -> AdapterCapability:
        """Return the immutable capability and version declaration of this adapter."""
        ...

    def estimate(
        self,
        protocol: OffPolicyProtocol,
        dataset: OffPolicyDataset,
        estimator: EstimatorKind,
    ) -> ExternalOPEOutput:
        """Run the external package estimator on a validated protocol and dataset."""
        ...


class ExternalAdapterResult(CoreContract):
    """Auditable outcome pairing COLEMAN native off-policy gates with an external adapter.

    Attributes
    ----------
    adapter : Reference
        Versioned external adapter identity.
    package_version : str
        Pinned external package version.
    protocol_fingerprint, data_fingerprint : str
        Canonical digests of the evaluated protocol and dataset.
    exposure_attestation : ProtectedExposureAttestation or None
        Retained protected exposure attestation when evaluating a protected holdout.
    native_estimate : OffPolicyEstimate
        COLEMAN's own support, regime and estimator audit on the same inputs.
    external_output : ExternalOPEOutput or None
        Validated external package output when supported; null when gated out.
    absolute_discrepancy : float or None
        Absolute difference between external and native point estimates when both exist.
    status : {'supported', 'unsupported'}
        Final qualification status; external adapters cannot override unsupported status.
    reasons : tuple of str
        Ordered reasons explaining capability or regime outcomes.
    """

    adapter: Reference
    package_version: Identifier
    protocol_fingerprint: Fingerprint
    data_fingerprint: Fingerprint
    exposure_attestation: ProtectedExposureAttestation | None
    native_estimate: OffPolicyEstimate
    external_output: ExternalOPEOutput | None
    absolute_discrepancy: Annotated[Binary64, Field(ge=0.0)] | None
    status: OffPolicyStatus
    reasons: tuple[str, ...]


def _check_exposure(
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    attestation: ProtectedExposureAttestation | None,
) -> None:
    """Block external adapters from bypassing protected holdout exposure accounting."""
    if protocol.protected_holdout_id is None:
        return
    if attestation is None:
        raise ValueError(
            "Protected holdout requires ProtectedExposureAttestation; "
            "external adapters cannot bypass protected exposure"
        )
    if attestation.holdout_id != protocol.protected_holdout_id:
        raise ValueError("ProtectedExposureAttestation holdout_id differs from protocol.protected_holdout_id")
    if attestation.data_fingerprint != dataset.data_fingerprint:
        raise ValueError("ProtectedExposureAttestation data_fingerprint differs from dataset.data_fingerprint")


def _check_capabilities(
    capability: AdapterCapability,
    protocol: OffPolicyProtocol,
    estimator: EstimatorKind,
) -> list[str]:
    """Verify that the adapter explicitly declares support for the requested contract."""
    reasons: list[str] = []
    if estimator not in capability.supported_estimators:
        reasons.append("adapter_estimator_unsupported")
    if protocol.logging_regime not in capability.supported_logging_regimes:
        reasons.append("adapter_logging_regime_unsupported")
    if protocol.temporal_dependence not in capability.supported_temporal_dependence:
        reasons.append("adapter_temporal_dependence_unsupported")
    if protocol.inspection_regime not in capability.supported_inspection_regimes:
        reasons.append("adapter_inspection_regime_unsupported")
    if protocol.lineage.propensity_scope not in capability.supported_propensity_scopes:
        reasons.append("adapter_propensity_scope_unsupported")
    if protocol.trajectory_coupling == "stateful_feedback_coupled" and not capability.supports_stateful_trajectories:
        reasons.append("adapter_stateful_trajectory_unsupported")
    return reasons


def execute_external_ope_adapter(
    adapter: ExternalOPEAdapter,
    protocol: OffPolicyProtocol,
    dataset: OffPolicyDataset,
    estimator: EstimatorKind,
    *,
    exposure_attestation: ProtectedExposureAttestation | None = None,
) -> ExternalAdapterResult:
    """Run an optional external OPE adapter behind COLEMAN's contracts and exposure gates.

    Parameters
    ----------
    adapter : ExternalOPEAdapter
        Optional external package adapter implementing ``capability`` and ``estimate``.
    protocol : OffPolicyProtocol
        Frozen off-policy protocol.
    dataset : OffPolicyDataset
        Logged dataset to evaluate.
    estimator : {'ipw', 'snips', 'dr', 'dm'}
        Requested estimator.
    exposure_attestation : ProtectedExposureAttestation or None, optional
        Required whenever ``protocol.protected_holdout_id`` is set.

    Returns
    -------
    ExternalAdapterResult
        Audited result pairing COLEMAN's native gate with validated external output.

    Raises
    ------
    ValueError
        If protected exposure is missing/mismatched or if the external adapter
        violates COLEMAN timing, unit, estimator or version contracts.
    """
    _check_exposure(protocol, dataset, exposure_attestation)
    capability = AdapterCapability.model_validate(adapter.capability)
    native = evaluate_off_policy(protocol, dataset, estimator=estimator)
    cap_reasons = _check_capabilities(capability, protocol, estimator)

    if native.status == "unsupported" or cap_reasons:
        combined = tuple(dict.fromkeys((*native.reasons, *cap_reasons)))
        return ExternalAdapterResult(
            schema_version=1,
            adapter=capability.adapter,
            package_version=capability.package_version,
            protocol_fingerprint=protocol.fingerprint,
            data_fingerprint=dataset.data_fingerprint,
            exposure_attestation=exposure_attestation,
            native_estimate=native,
            external_output=None,
            absolute_discrepancy=None,
            status="unsupported",
            reasons=combined,
        )

    raw_output = adapter.estimate(protocol, dataset, estimator)
    output = ExternalOPEOutput.model_validate(raw_output)
    if output.estimator != estimator:
        raise ValueError(f"External adapter returned estimator {output.estimator!r}, expected {estimator!r}")
    expected_unit = protocol.reward_spec.semantics.unit
    if output.reward_unit != expected_unit:
        raise ValueError(f"External adapter reward_unit {output.reward_unit!r} differs from {expected_unit!r}")
    if output.adapter_version != capability.adapter.version:
        raise ValueError(
            f"External adapter output version {output.adapter_version!r} "
            f"differs from declared {capability.adapter.version!r}"
        )
    latest_record_ts = max(record.timestamp for record in dataset.records)
    if output.evaluated_at < latest_record_ts:
        raise ValueError("External adapter evaluated_at cannot precede the latest logged record timestamp")
    if exposure_attestation is not None and output.evaluated_at < exposure_attestation.attested_at:
        raise ValueError("External adapter evaluated_at cannot precede protected exposure attestation")

    discrepancy = abs(output.point_estimate - native.point_estimate) if native.point_estimate is not None else None
    return ExternalAdapterResult(
        schema_version=1,
        adapter=capability.adapter,
        package_version=capability.package_version,
        protocol_fingerprint=protocol.fingerprint,
        data_fingerprint=dataset.data_fingerprint,
        exposure_attestation=exposure_attestation,
        native_estimate=native,
        external_output=output,
        absolute_discrepancy=discrepancy,
        status="supported",
        reasons=native.reasons,
    )
