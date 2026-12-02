"""Optional stateful control and external-effect adapter contracts (#371)."""

from coleman.control.adapter import (
    InventoryControlEnv,
    check_replay_admissibility,
    commit_state_atomically,
    load_latest_committed_state,
)
from coleman.control.contracts import (
    ActionIntervention,
    ControlAdapterState,
    ControlObservation,
    ControlTransition,
    EffectReconciliationStatus,
    InventoryEnvConfig,
    ProblemRegime,
    ReplayAdmissibilityResult,
    TransitionSource,
    UnsupportedReplayReason,
)

__all__ = [
    "ActionIntervention",
    "ControlAdapterState",
    "ControlObservation",
    "ControlTransition",
    "EffectReconciliationStatus",
    "InventoryControlEnv",
    "InventoryEnvConfig",
    "ProblemRegime",
    "ReplayAdmissibilityResult",
    "TransitionSource",
    "UnsupportedReplayReason",
    "check_replay_admissibility",
    "commit_state_atomically",
    "load_latest_committed_state",
]
