"""Typed reproducible CI planning, independent of command and model transports.

Public aliases load only their selected implementation. Importing this namespace
performs no plugin discovery, configuration, I/O or optional backend import.
"""

from typing import TYPE_CHECKING, Any

from coleman._exports import resolve_export

if TYPE_CHECKING:
    from coleman.workflows.contracts import (
        DatasetManifest,
        ExperimentPlan,
        PlanningRequest,
        ScheduleBudget,
        WorkflowLimits,
    )
    from coleman.workflows.planning import make_plan

_CONTRACTS_MOD = "coleman.workflows.contracts"

_EXPORTS = {
    "DatasetManifest": (_CONTRACTS_MOD, "DatasetManifest"),
    "ExperimentPlan": (_CONTRACTS_MOD, "ExperimentPlan"),
    "PlanningRequest": (_CONTRACTS_MOD, "PlanningRequest"),
    "ScheduleBudget": (_CONTRACTS_MOD, "ScheduleBudget"),
    "WorkflowLimits": (_CONTRACTS_MOD, "WorkflowLimits"),
    "make_plan": ("coleman.workflows.planning", "make_plan"),
}

__all__ = ["DatasetManifest", "ExperimentPlan", "PlanningRequest", "ScheduleBudget", "WorkflowLimits", "make_plan"]


def __getattr__(name: str) -> Any:
    """Load a declared compatibility alias; unsupported names and import errors propagate."""
    value = resolve_export(name, _EXPORTS, __name__)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the unchanged public API without importing its implementations."""
    return sorted(set(globals()) | set(__all__))
