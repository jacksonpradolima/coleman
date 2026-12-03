"""Complete portfolio owner exports and private selected-codec staging candidates."""

from __future__ import annotations

from typing import cast

from pydantic.fields import FieldInfo

from coleman.core._wire import model_storage
from coleman.prediction import RidgePayload
from coleman.state.contracts import AlgorithmState

from .compact_state import ExperimentBodyV3
from .experiment import Experiment
from .flow_contracts import ExperimentStateV2
from .recipe import STATE_V2 as STATE
from .recipe import STATE_V3
from .task_contracts import PortfolioCheckpointV2 as PortfolioCheckpoint
from .task_contracts import PortfolioCheckpointV3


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


def _ridge_representation(
    value: AlgorithmState[RidgePayload],
    state_type: type[ExperimentStateV2] | type[ExperimentBodyV3] = ExperimentStateV2,
) -> AlgorithmState[RidgePayload]:
    """Rebox only an equivalent generic wrapper without validating its fields.

    Parameters
    ----------
    value : AlgorithmState of RidgePayload
        Original owned capture; every declared field remains unchecked here.
    state_type : type of ExperimentStateV2 or type of ExperimentBodyV3, optional
        Trusted selected concrete field layout, never selected from wire data.

    Returns
    -------
    AlgorithmState of RidgePayload
        Original value, or the schema-declared equivalent wrapper preserving
        the exact schema_version, binding and payload objects verbatim.

    Notes
    -----
    This changes only the representation of context-local duplicate generic
    classes. It grants no validation, source or continuation authority. Other
    profiles and extra fields stay raw for actual complete codec admission.
    Only the current three-field v1 wrapper is projected; new layouts are not
    truncated. Inspection is constant-size before actual bounded validation.
    """
    schema_fields = cast(dict[str, FieldInfo], state_type.model_fields)
    # Pylint retains Pydantic's class descriptor instead of its FieldInfo dict.
    declared = cast(
        type[AlgorithmState[RidgePayload]],
        schema_fields["ridge"].annotation,  # pylint: disable=unsubscriptable-object
    )
    actual = type(value)
    if actual is declared or not isinstance(value, AlgorithmState):
        return value
    original = actual.__pydantic_generic_metadata__
    expected = declared.__pydantic_generic_metadata__
    if original["origin"] is not expected["origin"] or len(original["args"]) != len(expected["args"]):
        return value
    if any(left is not right for left, right in zip(original["args"], expected["args"], strict=True)):
        return value
    fields = ("schema_version", "binding", "payload")
    if tuple(actual.model_fields) != fields or tuple(declared.model_fields) != fields:
        return value
    content = model_storage(value)
    if len(content) != len(fields) or any(field not in content for field in fields):
        return value
    return declared.model_construct(**content)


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
        Equivalent context-local ridge wrappers are reboxed without validating
        or changing any field. All other captured values remain raw for Core.
        """
        if PortfolioOwner.export_state is not _AUDITED_OWNER_EXPORT:
            return super().export_state()
        captured = self.experiment._capture_normalized_state()  # pylint: disable=protected-access
        ridge = _ridge_representation(captured.ridge)
        if ridge is not captured.ridge:
            captured = captured.model_copy(update={"ridge": ridge})
        return PortfolioCheckpoint.model_construct(
            schema_version=self._initial.schema_version,
            binding=self._initial.binding,
            plan_fingerprint=self._initial.plan_fingerprint,
            coordinate_fingerprint=self._initial.coordinate_fingerprint,
            source=self._initial.source,
            rows=self._initial.rows,
            experiment=captured,
        )


class CatalogPortfolioOwner:
    """Own the same experiment under a separate complete schema3 envelope.

    Parameters
    ----------
    initial : PortfolioCheckpointV3
        Complete virgin state with the selected source, owner and codec bindings.

    Notes
    -----
    Construction occurs inside existing accepted staging. No additional RNG,
    pending label, mutable cache or external effect belongs to this adapter.
    """

    def __init__(self, initial: PortfolioCheckpointV3) -> None:
        """Construct actual kernels without accepting a mathematical observation."""
        self._initial = initial
        self.experiment = Experiment(strength=initial.experiment.strength, rows=initial.rows)

    def export_state(self) -> PortfolioCheckpointV3:
        """Export every owned value through the complete schema3 reader.

        Returns
        -------
        PortfolioCheckpointV3
            Fully validated snapshot, without a durable acknowledgement.

        Raises
        ------
        ValueError, TypeError
            Malformed live state, inconsistent evidence or capacity failure.
        """
        return PortfolioCheckpointV3(
            **self._initial.model_dump(exclude={"experiment"}),
            experiment=self.experiment._capture_catalog_body(),  # pylint: disable=protected-access
        )

    def restore_state(self, snapshot: PortfolioCheckpointV3, /) -> None:
        """Audit the complete selected state before restoring actual kernels.

        Parameters
        ----------
        snapshot : PortfolioCheckpointV3
            Exact source, plan, coordinate and concrete codec bindings.

        Raises
        ------
        ValueError, TypeError
            Invalid complete state or changed bindings. Live owners remain
            unchanged on refusal; reading does not grant image compatibility.
        """
        current = STATE_V3.validate(snapshot)
        if current.model_dump(exclude={"experiment"}) != self._initial.model_dump(exclude={"experiment"}):
            raise ValueError("Portfolio restore requires its exact complete execution bindings")
        self.experiment._restore_checked(current.experiment.view())  # pylint: disable=protected-access


_AUDITED_CATALOG_EXPORT = CatalogPortfolioOwner.export_state
_AUDITED_CATALOG_EXPORT_CODE = _AUDITED_CATALOG_EXPORT.__code__


class _StagedCatalogPortfolioOwner(CatalogPortfolioOwner):
    """Assemble unchecked complete candidates for immediate selected admission."""

    def export_state(self) -> PortfolioCheckpointV3:
        """Capture every field without claiming validation or publication.

        Returns
        -------
        PortfolioCheckpointV3
            Unchecked candidate; the real ComponentCodec immediately audits
            all fields, typed references and mathematical invariants.

        Raises
        ------
        ValueError, TypeError
            Original live observation joins cannot be represented losslessly.

        Notes
        -----
        Customized public exports retain their ordinary call. No authority
        token, cross-operation cache or prevalidated-input flag is accepted.
        """
        writer = CatalogPortfolioOwner.export_state
        if (
            writer is not _AUDITED_CATALOG_EXPORT
            or writer.__code__ is not _AUDITED_CATALOG_EXPORT_CODE
            or writer.__defaults__ is not None
            or writer.__kwdefaults__ is not None
        ):
            return super().export_state()
        captured = self.experiment._capture_catalog_body()  # pylint: disable=protected-access
        ridge = _ridge_representation(captured.ridge, ExperimentBodyV3)
        if ridge is not captured.ridge:
            captured = captured.model_copy(update={"ridge": ridge})
        return PortfolioCheckpointV3.model_construct(
            schema_version=self._initial.schema_version,
            binding=self._initial.binding,
            plan_fingerprint=self._initial.plan_fingerprint,
            coordinate_fingerprint=self._initial.coordinate_fingerprint,
            source=self._initial.source,
            rows=self._initial.rows,
            experiment=captured,
        )
