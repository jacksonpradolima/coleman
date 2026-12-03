"""Finite joint-scenario resource allocation with signed payoffs and conservative evidence handling.

Public aliases load only their selected implementation. Importing this namespace
performs no plugin discovery, configuration, I/O or optional backend import.
"""

from typing import TYPE_CHECKING, Any

from coleman._exports import resolve_export

if TYPE_CHECKING:
    from coleman.allocation.artifacts import allocation_record, publish_allocation_result
    from coleman.allocation.contracts import (
        AllocationProblem,
        CurrentAllocation,
        DiscreteAllocation,
        HoldingDefinition,
        JointScenario,
        NamedAmount,
        ProbabilityEvidence,
        ResourceCapacity,
        RiskConstraints,
        ScenarioPayoff,
        UtilitySpec,
    )
    from coleman.allocation.forecasts import ActionEvaluation, ActionForecast, evaluate_allocation_action
    from coleman.allocation.quantities import (
        ExactPayoff,
        NonnegativeMoment,
        SignedPayoff,
        penalty_semantics,
        variance_semantics,
    )
    from coleman.allocation.resources import AllocationLimits
    from coleman.allocation.results import AllocationCheckpoint, AllocationResult
    from coleman.allocation.solver import select_allocation

_CONTRACTS_MOD = "coleman.allocation.contracts"
_FORECASTS_MOD = "coleman.allocation.forecasts"
_QUANTITIES_MOD = "coleman.allocation.quantities"

_EXPORTS = {
    "ActionEvaluation": (_FORECASTS_MOD, "ActionEvaluation"),
    "ActionForecast": (_FORECASTS_MOD, "ActionForecast"),
    "AllocationCheckpoint": ("coleman.allocation.results", "AllocationCheckpoint"),
    "AllocationLimits": ("coleman.allocation.resources", "AllocationLimits"),
    "AllocationProblem": (_CONTRACTS_MOD, "AllocationProblem"),
    "AllocationResult": ("coleman.allocation.results", "AllocationResult"),
    "CurrentAllocation": (_CONTRACTS_MOD, "CurrentAllocation"),
    "DiscreteAllocation": (_CONTRACTS_MOD, "DiscreteAllocation"),
    "ExactPayoff": (_QUANTITIES_MOD, "ExactPayoff"),
    "HoldingDefinition": (_CONTRACTS_MOD, "HoldingDefinition"),
    "JointScenario": (_CONTRACTS_MOD, "JointScenario"),
    "NamedAmount": (_CONTRACTS_MOD, "NamedAmount"),
    "NonnegativeMoment": (_QUANTITIES_MOD, "NonnegativeMoment"),
    "ProbabilityEvidence": (_CONTRACTS_MOD, "ProbabilityEvidence"),
    "ResourceCapacity": (_CONTRACTS_MOD, "ResourceCapacity"),
    "RiskConstraints": (_CONTRACTS_MOD, "RiskConstraints"),
    "ScenarioPayoff": (_CONTRACTS_MOD, "ScenarioPayoff"),
    "SignedPayoff": (_QUANTITIES_MOD, "SignedPayoff"),
    "UtilitySpec": (_CONTRACTS_MOD, "UtilitySpec"),
    "allocation_record": ("coleman.allocation.artifacts", "allocation_record"),
    "evaluate_allocation_action": (_FORECASTS_MOD, "evaluate_allocation_action"),
    "penalty_semantics": (_QUANTITIES_MOD, "penalty_semantics"),
    "publish_allocation_result": ("coleman.allocation.artifacts", "publish_allocation_result"),
    "select_allocation": ("coleman.allocation.solver", "select_allocation"),
    "variance_semantics": (_QUANTITIES_MOD, "variance_semantics"),
}

__all__ = [
    "ActionEvaluation",
    "ActionForecast",
    "AllocationCheckpoint",
    "AllocationLimits",
    "AllocationProblem",
    "AllocationResult",
    "CurrentAllocation",
    "DiscreteAllocation",
    "ExactPayoff",
    "HoldingDefinition",
    "JointScenario",
    "NamedAmount",
    "NonnegativeMoment",
    "ProbabilityEvidence",
    "ResourceCapacity",
    "RiskConstraints",
    "ScenarioPayoff",
    "SignedPayoff",
    "UtilitySpec",
    "allocation_record",
    "evaluate_allocation_action",
    "penalty_semantics",
    "publish_allocation_result",
    "select_allocation",
    "variance_semantics",
]


def __getattr__(name: str) -> Any:
    """Load a declared compatibility alias; unsupported names and import errors propagate."""
    value = resolve_export(name, _EXPORTS, __name__)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the unchanged public API without importing its implementations."""
    return sorted(set(globals()) | set(__all__))
