"""Point-in-time observations and versioned signals, demonstrated by offline CI/TCPCI adapters.

Public aliases load only their selected implementation. Importing this namespace
performs no plugin discovery, configuration, I/O or optional backend import.
"""

from typing import TYPE_CHECKING, Any

from coleman._exports import resolve_export

if TYPE_CHECKING:
    from coleman.observations.artifacts import publish_model, publish_signal
    from coleman.observations.contracts import (
        MAXIMUM_REVISIONS,
        DecisionSignal,
        ObservationHistory,
        ObservationRevision,
        ObservationSnapshot,
        SignalProvenance,
        SignalRequest,
    )
    from coleman.observations.mean import (
        EVENT_AGE_SECONDS,
        MeanEstimate,
        QuantityMeanModel,
        TrainingSet,
        fit_quantity_mean,
        prepare_training,
    )
    from coleman.observations.providers import ObservationProvider, OfflineObservationProvider

_CONTRACTS_MOD = "coleman.observations.contracts"
_MEAN_MOD = "coleman.observations.mean"

_EXPORTS = {
    "EVENT_AGE_SECONDS": (_MEAN_MOD, "EVENT_AGE_SECONDS"),
    "MAXIMUM_REVISIONS": (_CONTRACTS_MOD, "MAXIMUM_REVISIONS"),
    "DecisionSignal": (_CONTRACTS_MOD, "DecisionSignal"),
    "MeanEstimate": (_MEAN_MOD, "MeanEstimate"),
    "ObservationHistory": (_CONTRACTS_MOD, "ObservationHistory"),
    "ObservationProvider": ("coleman.observations.providers", "ObservationProvider"),
    "ObservationRevision": (_CONTRACTS_MOD, "ObservationRevision"),
    "ObservationSnapshot": (_CONTRACTS_MOD, "ObservationSnapshot"),
    "OfflineObservationProvider": ("coleman.observations.providers", "OfflineObservationProvider"),
    "QuantityMeanModel": (_MEAN_MOD, "QuantityMeanModel"),
    "SignalProvenance": (_CONTRACTS_MOD, "SignalProvenance"),
    "SignalRequest": (_CONTRACTS_MOD, "SignalRequest"),
    "TrainingSet": (_MEAN_MOD, "TrainingSet"),
    "fit_quantity_mean": (_MEAN_MOD, "fit_quantity_mean"),
    "prepare_training": (_MEAN_MOD, "prepare_training"),
    "publish_model": ("coleman.observations.artifacts", "publish_model"),
    "publish_signal": ("coleman.observations.artifacts", "publish_signal"),
}

__all__ = [
    "EVENT_AGE_SECONDS",
    "MAXIMUM_REVISIONS",
    "DecisionSignal",
    "MeanEstimate",
    "ObservationHistory",
    "ObservationProvider",
    "ObservationRevision",
    "ObservationSnapshot",
    "OfflineObservationProvider",
    "QuantityMeanModel",
    "SignalProvenance",
    "SignalRequest",
    "TrainingSet",
    "fit_quantity_mean",
    "prepare_training",
    "publish_model",
    "publish_signal",
]


def __getattr__(name: str) -> Any:
    """Load a declared compatibility alias; unsupported names and import errors propagate."""
    value = resolve_export(name, _EXPORTS, __name__)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the unchanged public API without importing its implementations."""
    return sorted(set(globals()) | set(__all__))
