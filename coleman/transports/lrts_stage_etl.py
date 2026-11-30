"""Explicit local LRTS archive acquisition, stage-preserving Parquet and optional native replay."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import cast

from coleman.application.corpus import run_lrts_stage_replay
from coleman.artifacts import ArtifactWriter
from coleman.corpus.archive_selection import materialize_selected_packages
from coleman.corpus.lrts_stage_contracts import LRTSStageReceipt, LRTSStageRecipe
from coleman.corpus.lrts_stage_etl import export_lrts_stage_parquet, preflight_lrts_stage_etl, validate_lrts_stage_etl
from coleman.corpus.materialization import (
    SourceCache,
    materialize_source,
    validate_cache_separation,
    validate_source_storage,
)
from coleman.transports.corpus_http import public_https_source

_PRESETS = ("activemq", "log4j-ubuntu", "log4j-windows")


def load_lrts_stage_recipe(path: Path | None = None, *, preset: str = "activemq") -> LRTSStageRecipe:
    """Read at most 2 MiB of typed metadata; default to four pinned ActiveMQ source builds.

    Bundled presets contain public source pins/bindings only. No acquisition,
    extraction or execution occurs. Unknown preset/schema or oversized/invalid
    metadata raises ValueError. Existing single-stage recipes use their old API.
    """
    if preset not in _PRESETS:
        raise ValueError("Unknown LRTS stage preset")
    resource = path or files("coleman.corpus.resources").joinpath(f"lrts-{preset}-first-four-stage-v1.json")
    with resource.open("rb") as stream:
        payload = stream.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2:
        raise ValueError("LRTS stage recipe exceeds 2 MiB")
    return LRTSStageRecipe.from_json(payload)


def _metadata_reader(source, metadata: Path | None, fetch_metadata: bool):
    """Build the explicit local or bounded-HTTPS metadata reader when requested."""
    if metadata is not None:
        selected_metadata = metadata

        def _read_metadata():
            """Open the explicitly supplied metadata file in binary mode."""
            return selected_metadata.open("rb")

        return _read_metadata
    if not fetch_metadata:
        return None
    size = source.metadata.source.size_bytes
    if size is None:
        raise ValueError("LRTS stage metadata requires a frozen byte count")
    return partial(public_https_source, source.metadata.source.uri, size, elapsed_budget=300)


def _execute_lrts_stage_etl(
    recipe: Path | None,
    preset: str | None,
    archive: Path | None,
    metadata: Path | None,
    fetch_metadata: bool,
    cache: Path,
    output: Path,
    run_native: bool,
) -> int:
    """Materialize explicit local/HTTPS LRTS stage bytes, export Parquet and optionally run replay."""
    loaded_recipe = load_lrts_stage_recipe(recipe, preset="activemq" if preset is None else preset)
    cache_root, resolved_output = cache.resolve(), output.resolve()
    etl_root = preflight_lrts_stage_etl(loaded_recipe, cache_root, resolved_output)
    if run_native:
        native = resolved_output / "native"
        if native.is_symlink() or not native.resolve().is_relative_to(resolved_output):
            raise ValueError("Native LRTS stage output escapes its trusted root")
        validate_source_storage(native)
        validate_cache_separation(cache_root, native)
        validate_cache_separation(etl_root, native)
    source_cache = SourceCache(cache_root)
    source = loaded_recipe.source
    materialize_source(
        source.metadata,
        source_cache,
        _metadata_reader(source, metadata, fetch_metadata),
        refresh_source=metadata is not None,
    )
    if archive is not None:
        materialize_source(
            source.reports.source,
            source_cache,
            lambda current=archive: current.open("rb"),
            refresh_source=True,
        )
    materialize_selected_packages(source.reports, source_cache)
    path = export_lrts_stage_parquet(loaded_recipe, source_cache, ArtifactWriter(resolved_output))
    receipt = LRTSStageReceipt.from_json(path.read_bytes())
    validate_lrts_stage_etl(receipt, source_cache, path.parent)
    summary = {
        "completion": str(path),
        "observations": str(path.parent / "observations.parquet"),
        "datasets_dir": str(path.parent / "datasets"),
        "dataset_id": loaded_recipe.dataset_id,
        "native_stage_id": loaded_recipe.native_stage_id,
        "observed_cases": receipt.observed_cases,
        "replay_cases": receipt.replay_cases,
        "excluded_outside_stage": receipt.excluded_outside_stage,
        "excluded_not_run": receipt.excluded_not_run,
        "excluded_unknown_outcome": receipt.excluded_unknown_outcome,
        "excluded_unavailable_duration": receipt.excluded_unavailable_duration,
        "modeled_rounds": receipt.native_builds,
        "source_stages": receipt.source_stages,
        "temporal": receipt.temporal.model_dump(mode="json"),
        "evidence": receipt.evidence,
        "admission": receipt.admission,
    }
    if run_native:
        with redirect_stdout(sys.stderr):
            result = run_lrts_stage_replay(path, source_cache, resolved_output / "native")
        summary.update(native_run_id=result.run_id, native_artifacts=str(result.artifacts_dir))
    print(json.dumps(summary, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Acquire explicitly supplied local bytes and print verified completion/counts; optional native logs use stderr.

    Offline by default. --fetch-metadata downloads only the pinned public metadata
    CSV through the existing bounded HTTPS adapter. Large archives require an
    explicit local path and complete source verification; no download limit is
    widened. --metadata may supply the exact CSV locally. Cache/output/concrete
    native paths are preflighted before acquisition. Invalid/missing source or
    unsafe paths fail nonzero; partial files never mean a completed export.
    Native --run reuses existing API/checkpoints; no scientific admission occurs.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(name="coleman-lrts-stage-etl", help=__doc__, context_settings=HELP_OPTIONS)
    @click.option("--recipe", type=path_param, default=None)
    @click.option("--preset", type=click.Choice(_PRESETS), default=None)
    @click.option("--archive", type=path_param, default=None)
    @click.option("--metadata", type=path_param, default=None)
    @click.option("--fetch-metadata", is_flag=True, default=False)
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    @click.option("--run", "run_native", is_flag=True, default=False)
    def _command(
        recipe: Path | None,
        preset: str | None,
        archive: Path | None,
        metadata: Path | None,
        fetch_metadata: bool,
        cache: Path,
        output: Path,
        run_native: bool,
    ) -> int:
        """Run LRTS stage-preserving ETL and optional native replay."""
        if recipe is not None and preset is not None:
            raise click.UsageError("--recipe cannot be combined with --preset")
        if metadata is not None and fetch_metadata:
            raise click.UsageError("--metadata cannot be combined with --fetch-metadata")
        return _execute_lrts_stage_etl(recipe, preset, archive, metadata, fetch_metadata, cache, output, run_native)

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.transports.lrts_stage_etl"))


if __name__ == "__main__":
    raise SystemExit(main())
