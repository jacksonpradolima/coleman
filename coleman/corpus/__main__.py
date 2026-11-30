"""Installed-package local transport for corpus descriptions and fixture checks."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from coleman.artifacts import ArtifactWriter
from coleman.corpus import (
    CorpusManifest,
    CorpusRegistry,
    MaterializationReceipt,
    MaterializationSpec,
    SourceCache,
    fixture_readiness,
    load_registry,
    materialize_source,
    profile_native_source,
    publish_fixture_report,
    publish_materialization,
    publish_source_profile,
    validate_bundled_source,
    validate_cache_separation,
    validate_materialization,
)


def _dispatch(args: SimpleNamespace) -> int:
    """Execute one parsed corpus command and emit canonical JSON."""
    try:
        registry = load_registry()
        if args.command in {"fetch", "validate-cache"}:
            payload = _materialization(args)
        elif args.command == "materialization-schema":
            payload = MaterializationSpec.model_json_schema()
        elif args.command == "schema":
            payload = CorpusManifest.model_json_schema()
        elif args.command == "list":
            payload = json.loads(fixture_readiness(registry).to_json())
        elif args.command == "show":
            payload = json.loads(registry.card(args.benchmark_id).to_json())
        else:
            payload = _publish(args, registry)
    except (KeyError, ValueError, OSError) as exc:
        print(f"Corpus input/validation/publication error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


def _build_corpus_cli(click: Any) -> Any:
    """Build the Click group for ``python -m coleman.corpus``."""
    from coleman._click_support import HELP_OPTIONS, path_type

    path_param = path_type(click)
    default_cache = Path.home() / ".cache" / "coleman" / "corpus"

    @click.group(
        name="coleman.corpus",
        help="Inspect CI corpus registrations and exact tiny correctness fixtures.",
        context_settings=HELP_OPTIONS,
    )
    def cli() -> None:
        """Root corpus command group."""

    @cli.command(name="list", context_settings=HELP_OPTIONS)
    def list_cmd() -> int:
        """List registered corpus fixtures."""
        return _dispatch(SimpleNamespace(command="list"))

    @cli.command(name="schema", context_settings=HELP_OPTIONS)
    def schema_cmd() -> int:
        """Emit the corpus manifest JSON schema."""
        return _dispatch(SimpleNamespace(command="schema"))

    @cli.command(name="show", context_settings=HELP_OPTIONS)
    @click.argument("benchmark_id")
    def show_cmd(benchmark_id: str) -> int:
        """Show one registered corpus card."""
        return _dispatch(SimpleNamespace(command="show", benchmark_id=benchmark_id))

    @cli.command(name="validate", context_settings=HELP_OPTIONS)
    @click.argument("benchmark_id")
    @click.option("--output", default="corpus-artifacts")
    def validate_cmd(benchmark_id: str, output: str) -> int:
        """Validate a bundled correctness source."""
        return _dispatch(SimpleNamespace(command="validate", benchmark_id=benchmark_id, output=output))

    @cli.command(name="profile", context_settings=HELP_OPTIONS)
    @click.argument("benchmark_id")
    @click.argument("source", type=path_param)
    @click.option("--output", default="corpus-artifacts")
    def profile_cmd(benchmark_id: str, source: Path, output: str) -> int:
        """Profile local native source bytes."""
        return _dispatch(SimpleNamespace(command="profile", benchmark_id=benchmark_id, source=source, output=output))

    @cli.command(name="materialization-schema", context_settings=HELP_OPTIONS)
    def materialization_schema_cmd() -> int:
        """Emit the materialization specification JSON schema."""
        return _dispatch(SimpleNamespace(command="materialization-schema"))

    @cli.command(name="fetch", context_settings=HELP_OPTIONS)
    @click.argument("spec", type=path_param)
    @click.option("--cache", type=path_param, default=default_cache)
    @click.option("--output", default="corpus-artifacts")
    @click.option("--source", type=path_param, default=None)
    @click.option("--public-https", default=None)
    def fetch_cmd(spec: Path, cache: Path, output: str, source: Path | None, public_https: str | None) -> int:
        """Materialize a declared corpus source."""
        if source is not None and public_https is not None:
            raise click.UsageError("--source cannot be combined with --public-https")
        return _dispatch(
            SimpleNamespace(
                command="fetch",
                spec=spec,
                cache=cache,
                output=output,
                source=source,
                public_https=public_https,
            )
        )

    @cli.command(name="validate-cache", context_settings=HELP_OPTIONS)
    @click.argument("receipt", type=path_param)
    @click.option("--cache", type=path_param, default=default_cache)
    def validate_cache_cmd(receipt: Path, cache: Path) -> int:
        """Validate a cached materialization receipt."""
        return _dispatch(SimpleNamespace(command="validate-cache", receipt=receipt, cache=cache))

    return cli


def main(argv: list[str] | None = None) -> int:
    """Inspect metadata, profile local native bytes or validate curated tiny correctness sources.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Explicit argument vector, or ``None`` to read ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit ``0`` for a successful metadata/fixture operation, ``2`` for
        invalid/blocked input or publication failure.

    Notes
    -----
    Output paths must remain within the caller's workspace. Exit 0 never implies
    completed corpus diversity or policy efficacy. Source integrity is separate
    from conversion and confirmatory evaluation. Public HTTPS is explicit and
    restricted; no source URI/import is executed implicitly.
    """
    from coleman._click_support import load_click, run_click_command

    click = load_click()
    return cast(int, run_click_command(_build_corpus_cli(click), argv=argv, prog_name="coleman.corpus"))


def _publish(args: Any, registry: CorpusRegistry) -> dict:
    """Confine complete output to the workspace; input paths are explicit read-only local files."""
    family = "corpus-profiles" if args.command == "profile" else "corpus-validations"
    writer = _workspace_writer(args.output, family)
    if args.command == "profile":
        profile = profile_native_source(registry.card(args.benchmark_id), args.source)
        path = publish_source_profile(profile, writer)
        return {
            "profile_status": "descriptive_only",
            "artifact": str(path),
            "rows": profile.rows,
            "generalization": profile.generalization,
        }
    report = validate_bundled_source(args.benchmark_id, registry)
    path = publish_fixture_report(report, writer)
    return {
        "fixture_status": "verified",
        "artifact": str(path),
        "source_sha256": report.manifest.source.sha256,
        "evidence_scope": report.evidence_scope,
        "generalization": report.generalization,
    }


def _contract_bytes(path: Path) -> bytes:
    """Read bounded metadata only; source/archive data uses the streaming materialization core."""
    workspace = Path.cwd().resolve()
    resolved = (workspace / path).resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError("Source package metadata must remain within the current workspace")
    with resolved.open("rb") as stream:
        payload = stream.read(256 * 1024 + 1)
    if len(payload) > 256 * 1024:
        raise ValueError("Source package metadata exceeds 256 KiB")
    return payload


def _materialization(args: Any) -> dict:
    """Use explicit licensed metadata, external cache and optional local/public source without eval admission."""
    if args.command == "validate-cache":
        receipt = MaterializationReceipt.from_json(_contract_bytes(args.receipt))
        cache = SourceCache(args.cache)
        validate_materialization(receipt, cache)
        return {"integrity": "verified", "admission": receipt.admission, "fingerprint": receipt.fingerprint}
    spec = MaterializationSpec.from_json(_contract_bytes(args.spec))
    writer = _workspace_writer(args.output, "corpus-materializations")
    validate_cache_separation(args.cache, writer.run_root)
    cache = SourceCache(args.cache)
    factory = None
    if args.source is not None:
        factory = partial(args.source.open, "rb")
    elif args.public_https is not None:
        from coleman.transports.corpus_http import public_https_source

        factory = partial(public_https_source, args.public_https, cast(int, spec.source.size_bytes))
    receipt = materialize_source(spec, cache, factory, refresh_source=args.source is not None)
    path = publish_materialization(receipt, cache, writer)
    return {
        "integrity": "verified",
        "admission": receipt.admission,
        "artifact": str(path),
        "fingerprint": receipt.fingerprint,
    }


def _workspace_writer(output_name: str, family: str) -> ArtifactWriter:
    """Check trusted workspace output/family parents before acquisition/publication side effects."""
    workspace = Path.cwd().resolve()
    output = (workspace / output_name).resolve()
    if not output.is_relative_to(workspace) or not (output / family).resolve().is_relative_to(workspace):
        raise ValueError("Corpus output must remain within the current workspace")
    return ArtifactWriter(output)


if __name__ == "__main__":
    raise SystemExit(main())
