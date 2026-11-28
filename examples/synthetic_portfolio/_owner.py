"""Complete portfolio owner exports and private selected-codec staging candidates."""

from __future__ import annotations

from .experiment import Experiment
from .recipe import STATE_V2 as STATE
from .task_contracts import PortfolioCheckpointV2 as PortfolioCheckpoint


class PortfolioOwner:
    """Stage one real learner; construction occurs only inside accepted staging.

    Parameters
    ----------
    initial : PortfolioCheckpoint
        Exact complete immutable starting envelope and selected binding.

    Notes
    -----
    The actual composed experiment owner is serial and has immutable typed state.
    This wrapper adds no RNG, cache, hidden mutable vector or external effect.
    """

    def __init__(self, initial: PortfolioCheckpoint) -> None:
        """Create the actual configured learner inside its trusted factory."""
        self._initial = initial
        self.experiment = Experiment(strength=initial.experiment.strength, rows=initial.rows)

    def export_state(self) -> PortfolioCheckpoint:
        """Export complete real math with the exact fixed surrounding bindings.

        Returns
        -------
        PortfolioCheckpoint
            Full current experiment state, without runtime fields inside its math.
        """
        return PortfolioCheckpoint(
            **self._initial.model_dump(exclude={"experiment"}),
            # The normal outer constructor traverses every ExperimentState
            # field, including unchecked nested input. Retain complete audited
            # mathematical exports, without validating the full archive twice.
            experiment=self.experiment._capture_normalized_state(),  # pylint: disable=protected-access
        )

    def restore_state(self, snapshot: PortfolioCheckpoint) -> None:
        """Restore a complete context-matched snapshot before any update.

        Parameters
        ----------
        snapshot : PortfolioCheckpoint
            Exact concrete state with the same plan, source, owner and codec.

        Raises
        ------
        ValueError
            Any surrounding or inner mathematical binding differs. Existing
            live composition state remains unchanged on refusal.
        """
        current = STATE.validate(snapshot)
        if current.model_dump(exclude={"experiment"}) != self._initial.model_dump(exclude={"experiment"}):
            raise ValueError("Portfolio restore requires its exact complete execution bindings")
        # STATE.validate has just traversed the complete ExperimentState under
        # revalidate_instances=always. Keep the same strict staged restores,
        # without immediately repeating that identical inner model audit.
        self.experiment._restore_checked(current.experiment)  # pylint: disable=protected-access


# Dispatch metadata only: preserve customized public owner-export hooks.
_AUDITED_OWNER_EXPORT = PortfolioOwner.export_state


class _StagedPortfolioOwner(PortfolioOwner):
    """Assemble private staging candidates; actual selected codecs admit them.

    Notes
    -----
    Selected only by the adjacent private registered factory. Inherited restore
    still performs its complete audit. Direct PortfolioOwner and Experiment
    exports retain their original independently validated contracts.
    """

    def export_state(self) -> PortfolioCheckpoint:
        """Assemble every typed field for immediate selected-codec admission.

        Returns
        -------
        PortfolioCheckpoint
            Unchecked complete candidate, never a validation witness or ACK.
            StagedCollection immediately applies its real ComponentValue/codec
            admission before comparing, publishing or acknowledging this state.

        Raises
        ------
        ValueError, TypeError
            The existing inner capture detects inconsistent original evidence
            or cannot preserve its complete typed observation joins.

        Notes
        -----
        No field, reader, bound or signature check is removed from actual codec
        admission. Nothing is cached or published here. A customized base export
        retains its ordinary call instead of using this private assembly.
        """
        if PortfolioOwner.export_state is not _AUDITED_OWNER_EXPORT:
            return super().export_state()
        return PortfolioCheckpoint.model_construct(
            schema_version=self._initial.schema_version,
            binding=self._initial.binding,
            plan_fingerprint=self._initial.plan_fingerprint,
            coordinate_fingerprint=self._initial.coordinate_fingerprint,
            source=self._initial.source,
            rows=self._initial.rows,
            experiment=self.experiment._capture_normalized_state(),  # pylint: disable=protected-access
        )
