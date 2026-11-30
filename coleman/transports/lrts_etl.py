"""Download a pinned real LRTS slice, export Parquet and optionally execute native TCPCI replay."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from functools import partial
from importlib.resources import files
from pathlib import Path
from typing import cast

from coleman.application.corpus import run_lrts_replay
from coleman.artifacts import ArtifactWriter
from coleman.corpus.archive_selection import materialize_selected_packages
from coleman.corpus.lrts_etl import export_lrts_parquet, validate_lrts_etl
from coleman.corpus.lrts_etl_contracts import LRTSETLReceipt, LRTSETLRecipe
from coleman.corpus.materialization import (
    SourceCache,
    materialize_source,
    validate_cache_separation,
    validate_source_storage,
)
from coleman.corpus.materialization_contracts import MaterializationSpec
from coleman.transports.corpus_http import public_https_source


def load_lrts_etl_recipe(path: Path | None = None) -> LRTSETLRecipe:
    """Read at most 2 MiB of v1 recipe metadata, defaulting to eight pinned real Karaf reports.

    No network, source extraction or native run starts. Unknown/missing/future
    schemas, unsafe/contradictory members and oversized inputs raise ValueError.
    The bundled resource contains only public provenance/pins, never data rows.
    """
    resource = path or files("coleman.corpus.resources").joinpath("lrts-karaf-first-eight-v1.json")
    with resource.open("rb") as stream:
        payload = stream.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2:
        raise ValueError("LRTS ETL recipe exceeds 2 MiB")
    return LRTSETLRecipe.from_json(payload)


def _reader(package: MaterializationSpec):
    """Construct a lazy pinned public reader with a bounded budget; cache hits never open it."""
    size = package.source.size_bytes
    if size is None:
        raise ValueError("LRTS acquisition requires a frozen source byte count")
    return partial(public_https_source, package.source.uri, size, elapsed_budget=300)


def main(argv: list[str] | None = None) -> int:
    """Print completion/data paths and conserved counts; explicit fetch/run options perform their named I/O.

    Offline conversion is default. Fetch accesses only pinned public raw GitHub
    metadata and Zenodo bytes, without authentication/redirects/proxies. Cache,
    Parquet and native output must be separate and outside Git, checked before
    acquisition. Native execution uses the existing API/checkpoint with the
    manifest's explicit serial-simulation assumptions. Errors propagate nonzero;
    no partial ETL is reported as complete and no benchmark admission is granted.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(name="coleman-lrts-etl", help=__doc__, context_settings=HELP_OPTIONS)
    @click.option("--recipe", type=path_param, default=None)
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    @click.option("--fetch", is_flag=True, default=False)
    @click.option(
        "--run",
        "run_native",
        is_flag=True,
        default=False,
        help="Run/resume the declared post-hoc serial simulation",
    )
    def _command(recipe: Path | None, cache: Path, output: Path, fetch: bool, run_native: bool) -> int:
        """Run LRTS ETL and optional native replay."""
        loaded_recipe = load_lrts_etl_recipe(recipe)
        loaded_recipe.require_native_feedback()
        cache_root, resolved_output = cache.resolve(), output.resolve()
        validate_source_storage(cache_root)
        validate_source_storage(resolved_output)
        validate_cache_separation(cache_root, resolved_output)
        source_cache = SourceCache(cache_root)
        materialize_source(
            loaded_recipe.metadata,
            source_cache,
            _reader(loaded_recipe.metadata) if fetch else None,
        )
        materialize_selected_packages(
            loaded_recipe.reports,
            source_cache,
            _reader(loaded_recipe.reports.source) if fetch else None,
        )
        path = export_lrts_parquet(loaded_recipe, source_cache, ArtifactWriter(resolved_output))
        receipt = LRTSETLReceipt.from_json(path.read_bytes())
        validate_lrts_etl(receipt, source_cache, path.parent)
        summary = {
            "completion": str(path),
            "observations": str(path.parent / "observations.parquet"),
            "datasets_dir": str(path.parent / "datasets"),
            "observed_cases": receipt.observed_cases,
            "replay_cases": receipt.replay_cases,
            "excluded_not_run": receipt.excluded_not_run,
            "excluded_unknown_outcome": receipt.excluded_unknown_outcome,
            "excluded_unavailable_duration": receipt.excluded_unavailable_duration,
            "modeled_rounds": receipt.native_builds,
            "evidence": receipt.evidence,
            "admission": receipt.admission,
        }
        if run_native:
            # The native runner owns its logging; a fresh CLI process directs it to
            # stderr so stdout remains a usable machine-readable summary.
            with redirect_stdout(sys.stderr):
                result = run_lrts_replay(path, source_cache, resolved_output / "native")
            summary.update(native_run_id=result.run_id, native_artifacts=str(result.artifacts_dir))
        print(json.dumps(summary, sort_keys=True))
        return 0

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.transports.lrts_etl"))


if __name__ == "__main__":
    raise SystemExit(main())
