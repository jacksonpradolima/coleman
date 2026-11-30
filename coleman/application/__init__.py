"""Bounded transport-neutral application commands over native COLEMAN services.

Public aliases load only their selected implementation. Importing this namespace
performs no plugin discovery, configuration, I/O or optional backend import.
"""

from typing import TYPE_CHECKING, Any

from coleman._exports import resolve_export

if TYPE_CHECKING:
    from coleman.application.contracts import (
        ApplicationError,
        Caller,
        Handle,
        JobView,
        Limits,
        Parameters,
        PortableNativeProvenance,
        ResultBundle,
        ServerPolicy,
        Submit,
    )
    from coleman.application.registry import Configuration, default_registry, register_experiment
    from coleman.application.service import ApplicationService

_CONTRACTS_MOD = "coleman.application.contracts"
_REGISTRY_MOD = "coleman.application.registry"

_EXPORTS = {
    "ApplicationError": (_CONTRACTS_MOD, "ApplicationError"),
    "ApplicationService": ("coleman.application.service", "ApplicationService"),
    "Caller": (_CONTRACTS_MOD, "Caller"),
    "Configuration": (_REGISTRY_MOD, "Configuration"),
    "Handle": (_CONTRACTS_MOD, "Handle"),
    "JobView": (_CONTRACTS_MOD, "JobView"),
    "Limits": (_CONTRACTS_MOD, "Limits"),
    "Parameters": (_CONTRACTS_MOD, "Parameters"),
    "PortableNativeProvenance": (_CONTRACTS_MOD, "PortableNativeProvenance"),
    "ResultBundle": (_CONTRACTS_MOD, "ResultBundle"),
    "ServerPolicy": (_CONTRACTS_MOD, "ServerPolicy"),
    "Submit": (_CONTRACTS_MOD, "Submit"),
    "default_registry": (_REGISTRY_MOD, "default_registry"),
    "register_experiment": (_REGISTRY_MOD, "register_experiment"),
}

__all__ = [
    "ApplicationError",
    "ApplicationService",
    "Caller",
    "Configuration",
    "Handle",
    "JobView",
    "Limits",
    "Parameters",
    "PortableNativeProvenance",
    "ResultBundle",
    "ServerPolicy",
    "Submit",
    "default_registry",
    "register_experiment",
]


def __getattr__(name: str) -> Any:
    """Load a declared compatibility alias; unsupported names and import errors propagate."""
    value = resolve_export(name, _EXPORTS, __name__)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the unchanged public API without importing its implementations."""
    return sorted(set(globals()) | set(__all__))
