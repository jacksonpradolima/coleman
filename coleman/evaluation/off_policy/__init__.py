"""Optional off-policy estimators with explicit support, regime and sequential limits.

Pure contracts and estimators remain independent of transports, storage and
optional third-party OPE packages. External package adapters must pass timing,
unit, version, capability and protected exposure checks.
"""

from typing import TYPE_CHECKING, Any

from coleman._exports import resolve_export

if TYPE_CHECKING:
    from .adapter import (
        AdapterCapability,
        ExternalAdapterResult,
        ExternalOPEAdapter,
        ExternalOPEOutput,
        ProtectedExposureAttestation,
        execute_external_ope_adapter,
    )
    from .contracts import (
        DirectModelProvenance,
        EstimatorKind,
        IdentificationBasis,
        InspectionRegime,
        LoggedActionRecord,
        LoggingRegime,
        ObjectiveKind,
        ObservationMechanism,
        OffPolicyComparisonReport,
        OffPolicyDataset,
        OffPolicyDisposition,
        OffPolicyEstimate,
        OffPolicyProtocol,
        OffPolicyStatus,
        PropensityLineage,
        PropensityScope,
        PropensitySource,
        SupportDiagnostics,
        TemporalDependence,
        TrajectoryCoupling,
        UncertaintyInterval,
        UncertaintyMethod,
    )
    from .estimators import compare_off_policy_estimators, evaluate_off_policy

_ADAPTER_MOD = "coleman.evaluation.off_policy.adapter"
_CONTRACTS_MOD = "coleman.evaluation.off_policy.contracts"
_ESTIMATORS_MOD = "coleman.evaluation.off_policy.estimators"

_EXPORTS = {
    "AdapterCapability": (_ADAPTER_MOD, "AdapterCapability"),
    "ExternalAdapterResult": (_ADAPTER_MOD, "ExternalAdapterResult"),
    "ExternalOPEAdapter": (_ADAPTER_MOD, "ExternalOPEAdapter"),
    "ExternalOPEOutput": (_ADAPTER_MOD, "ExternalOPEOutput"),
    "ProtectedExposureAttestation": (_ADAPTER_MOD, "ProtectedExposureAttestation"),
    "execute_external_ope_adapter": (_ADAPTER_MOD, "execute_external_ope_adapter"),
    "DirectModelProvenance": (_CONTRACTS_MOD, "DirectModelProvenance"),
    "EstimatorKind": (_CONTRACTS_MOD, "EstimatorKind"),
    "IdentificationBasis": (_CONTRACTS_MOD, "IdentificationBasis"),
    "InspectionRegime": (_CONTRACTS_MOD, "InspectionRegime"),
    "LoggedActionRecord": (_CONTRACTS_MOD, "LoggedActionRecord"),
    "LoggingRegime": (_CONTRACTS_MOD, "LoggingRegime"),
    "ObjectiveKind": (_CONTRACTS_MOD, "ObjectiveKind"),
    "ObservationMechanism": (_CONTRACTS_MOD, "ObservationMechanism"),
    "OffPolicyComparisonReport": (_CONTRACTS_MOD, "OffPolicyComparisonReport"),
    "OffPolicyDataset": (_CONTRACTS_MOD, "OffPolicyDataset"),
    "OffPolicyDisposition": (_CONTRACTS_MOD, "OffPolicyDisposition"),
    "OffPolicyEstimate": (_CONTRACTS_MOD, "OffPolicyEstimate"),
    "OffPolicyProtocol": (_CONTRACTS_MOD, "OffPolicyProtocol"),
    "OffPolicyStatus": (_CONTRACTS_MOD, "OffPolicyStatus"),
    "PropensityLineage": (_CONTRACTS_MOD, "PropensityLineage"),
    "PropensityScope": (_CONTRACTS_MOD, "PropensityScope"),
    "PropensitySource": (_CONTRACTS_MOD, "PropensitySource"),
    "SupportDiagnostics": (_CONTRACTS_MOD, "SupportDiagnostics"),
    "TemporalDependence": (_CONTRACTS_MOD, "TemporalDependence"),
    "TrajectoryCoupling": (_CONTRACTS_MOD, "TrajectoryCoupling"),
    "UncertaintyInterval": (_CONTRACTS_MOD, "UncertaintyInterval"),
    "UncertaintyMethod": (_CONTRACTS_MOD, "UncertaintyMethod"),
    "compare_off_policy_estimators": (_ESTIMATORS_MOD, "compare_off_policy_estimators"),
    "evaluate_off_policy": (_ESTIMATORS_MOD, "evaluate_off_policy"),
}

__all__ = [
    "AdapterCapability",
    "DirectModelProvenance",
    "EstimatorKind",
    "ExternalAdapterResult",
    "ExternalOPEAdapter",
    "ExternalOPEOutput",
    "IdentificationBasis",
    "InspectionRegime",
    "LoggedActionRecord",
    "LoggingRegime",
    "ObjectiveKind",
    "ObservationMechanism",
    "OffPolicyComparisonReport",
    "OffPolicyDataset",
    "OffPolicyDisposition",
    "OffPolicyEstimate",
    "OffPolicyProtocol",
    "OffPolicyStatus",
    "PropensityLineage",
    "PropensityScope",
    "PropensitySource",
    "ProtectedExposureAttestation",
    "SupportDiagnostics",
    "TemporalDependence",
    "TrajectoryCoupling",
    "UncertaintyInterval",
    "UncertaintyMethod",
    "compare_off_policy_estimators",
    "evaluate_off_policy",
    "execute_external_ope_adapter",
]


def __getattr__(name: str) -> Any:
    """Load only the selected off-policy contract, estimator or adapter boundary."""
    value = resolve_export(name, _EXPORTS, __name__)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List declared off-policy symbols without importing optional backends."""
    return sorted(set(globals()) | set(__all__))
