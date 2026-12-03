"""Versioned CI corpus metadata and bounded synthetic correctness validation.

Phase-one source registration is not the complete diversified benchmark program.
Source admission, licensing and generalization remain separate evidence claims.

Public aliases load only their selected implementation. Importing this namespace
performs no plugin discovery, configuration, I/O or optional backend import.
"""

from typing import TYPE_CHECKING, Any

from coleman._exports import resolve_export

if TYPE_CHECKING:
    from coleman.corpus.contracts import (
        AdapterReference,
        ConversionSummary,
        CorpusManifest,
        CorpusResources,
        DataCard,
        EvaluationDeclaration,
        ExclusionCount,
        LicenseReview,
        ObservationIdentity,
        OutcomeSemantics,
        SourceArtifact,
        TimeSemantics,
        VerdictMapping,
    )
    from coleman.corpus.fixtures import (
        CIReferenceFixture,
        ParallelFixtureCase,
        ParallelReference,
        SerialFixtureCase,
        fixture_bytes,
        parallel_reference,
    )
    from coleman.corpus.materialization import (
        SourceCache,
        materialize_source,
        publish_materialization,
        validate_cache_separation,
        validate_materialization,
        validate_source_storage,
    )
    from coleman.corpus.materialization_contracts import (
        MaterializationLimits,
        MaterializationReceipt,
        MaterializationSpec,
        PackageMember,
    )
    from coleman.corpus.profiles import (
        ColumnMissingness,
        CorpusProfileInventory,
        NativeSourceProfile,
        NumericProfile,
        profile_native_source,
        publish_profile_inventory,
        publish_source_profile,
    )
    from coleman.corpus.reference import RatioReference, TinyCIReference, tiny_ci_reference
    from coleman.corpus.registry import (
        REQUIRED_REGIMES,
        CorpusRegistry,
        FixtureReadiness,
        bundled_fixture_bytes,
        fixture_readiness,
        load_registry,
        publish_fixture_readiness,
        validate_bundled_source,
    )
    from coleman.corpus.validation import CorpusFixtureReport, publish_fixture_report, validate_fixture_source

_CONTRACTS_MOD = "coleman.corpus.contracts"
_FIXTURES_MOD = "coleman.corpus.fixtures"
_MATERIALIZATION_MOD = "coleman.corpus.materialization"
_MATERIALIZATION_CONTRACTS_MOD = "coleman.corpus.materialization_contracts"
_PROFILES_MOD = "coleman.corpus.profiles"
_REFERENCE_MOD = "coleman.corpus.reference"
_REGISTRY_MOD = "coleman.corpus.registry"
_VALIDATION_MOD = "coleman.corpus.validation"

_EXPORTS = {
    "AdapterReference": (_CONTRACTS_MOD, "AdapterReference"),
    "CIReferenceFixture": (_FIXTURES_MOD, "CIReferenceFixture"),
    "ColumnMissingness": (_PROFILES_MOD, "ColumnMissingness"),
    "ConversionSummary": (_CONTRACTS_MOD, "ConversionSummary"),
    "CorpusFixtureReport": (_VALIDATION_MOD, "CorpusFixtureReport"),
    "CorpusManifest": (_CONTRACTS_MOD, "CorpusManifest"),
    "CorpusProfileInventory": (_PROFILES_MOD, "CorpusProfileInventory"),
    "CorpusRegistry": (_REGISTRY_MOD, "CorpusRegistry"),
    "CorpusResources": (_CONTRACTS_MOD, "CorpusResources"),
    "DataCard": (_CONTRACTS_MOD, "DataCard"),
    "EvaluationDeclaration": (_CONTRACTS_MOD, "EvaluationDeclaration"),
    "ExclusionCount": (_CONTRACTS_MOD, "ExclusionCount"),
    "FixtureReadiness": (_REGISTRY_MOD, "FixtureReadiness"),
    "LicenseReview": (_CONTRACTS_MOD, "LicenseReview"),
    "MaterializationLimits": (_MATERIALIZATION_CONTRACTS_MOD, "MaterializationLimits"),
    "MaterializationReceipt": (_MATERIALIZATION_CONTRACTS_MOD, "MaterializationReceipt"),
    "MaterializationSpec": (_MATERIALIZATION_CONTRACTS_MOD, "MaterializationSpec"),
    "NativeSourceProfile": (_PROFILES_MOD, "NativeSourceProfile"),
    "NumericProfile": (_PROFILES_MOD, "NumericProfile"),
    "ObservationIdentity": (_CONTRACTS_MOD, "ObservationIdentity"),
    "OutcomeSemantics": (_CONTRACTS_MOD, "OutcomeSemantics"),
    "PackageMember": (_MATERIALIZATION_CONTRACTS_MOD, "PackageMember"),
    "ParallelFixtureCase": (_FIXTURES_MOD, "ParallelFixtureCase"),
    "ParallelReference": (_FIXTURES_MOD, "ParallelReference"),
    "REQUIRED_REGIMES": (_REGISTRY_MOD, "REQUIRED_REGIMES"),
    "RatioReference": (_REFERENCE_MOD, "RatioReference"),
    "SerialFixtureCase": (_FIXTURES_MOD, "SerialFixtureCase"),
    "SourceArtifact": (_CONTRACTS_MOD, "SourceArtifact"),
    "SourceCache": (_MATERIALIZATION_MOD, "SourceCache"),
    "TimeSemantics": (_CONTRACTS_MOD, "TimeSemantics"),
    "TinyCIReference": (_REFERENCE_MOD, "TinyCIReference"),
    "VerdictMapping": (_CONTRACTS_MOD, "VerdictMapping"),
    "bundled_fixture_bytes": (_REGISTRY_MOD, "bundled_fixture_bytes"),
    "fixture_bytes": (_FIXTURES_MOD, "fixture_bytes"),
    "fixture_readiness": (_REGISTRY_MOD, "fixture_readiness"),
    "load_registry": (_REGISTRY_MOD, "load_registry"),
    "materialize_source": (_MATERIALIZATION_MOD, "materialize_source"),
    "parallel_reference": (_FIXTURES_MOD, "parallel_reference"),
    "profile_native_source": (_PROFILES_MOD, "profile_native_source"),
    "publish_fixture_readiness": (_REGISTRY_MOD, "publish_fixture_readiness"),
    "publish_fixture_report": (_VALIDATION_MOD, "publish_fixture_report"),
    "publish_materialization": (_MATERIALIZATION_MOD, "publish_materialization"),
    "publish_profile_inventory": (_PROFILES_MOD, "publish_profile_inventory"),
    "publish_source_profile": (_PROFILES_MOD, "publish_source_profile"),
    "tiny_ci_reference": (_REFERENCE_MOD, "tiny_ci_reference"),
    "validate_bundled_source": (_REGISTRY_MOD, "validate_bundled_source"),
    "validate_fixture_source": (_VALIDATION_MOD, "validate_fixture_source"),
    "validate_cache_separation": (_MATERIALIZATION_MOD, "validate_cache_separation"),
    "validate_materialization": (_MATERIALIZATION_MOD, "validate_materialization"),
    "validate_source_storage": (_MATERIALIZATION_MOD, "validate_source_storage"),
}

__all__ = [
    "AdapterReference",
    "CIReferenceFixture",
    "ColumnMissingness",
    "ConversionSummary",
    "CorpusFixtureReport",
    "CorpusManifest",
    "CorpusProfileInventory",
    "CorpusRegistry",
    "CorpusResources",
    "DataCard",
    "EvaluationDeclaration",
    "ExclusionCount",
    "FixtureReadiness",
    "LicenseReview",
    "MaterializationLimits",
    "MaterializationReceipt",
    "MaterializationSpec",
    "NativeSourceProfile",
    "NumericProfile",
    "ObservationIdentity",
    "OutcomeSemantics",
    "PackageMember",
    "ParallelFixtureCase",
    "ParallelReference",
    "REQUIRED_REGIMES",
    "RatioReference",
    "SerialFixtureCase",
    "SourceArtifact",
    "SourceCache",
    "TimeSemantics",
    "TinyCIReference",
    "VerdictMapping",
    "bundled_fixture_bytes",
    "fixture_bytes",
    "fixture_readiness",
    "load_registry",
    "materialize_source",
    "parallel_reference",
    "profile_native_source",
    "publish_fixture_readiness",
    "publish_fixture_report",
    "publish_materialization",
    "publish_profile_inventory",
    "publish_source_profile",
    "tiny_ci_reference",
    "validate_bundled_source",
    "validate_fixture_source",
    "validate_cache_separation",
    "validate_materialization",
    "validate_source_storage",
]


def __getattr__(name: str) -> Any:
    """Load a declared compatibility alias; unsupported names and import errors propagate."""
    value = resolve_export(name, _EXPORTS, __name__)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the unchanged public API without importing its implementations."""
    return sorted(set(globals()) | set(__all__))
