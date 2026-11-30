"""Explicit local-archive/offline RTPTorrent conversion to Parquet and optional native TCPCI replay."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from importlib.resources import files
from pathlib import Path
from typing import cast

from coleman.application.corpus import run_rtptorrent_replay
from coleman.artifacts import ArtifactWriter
from coleman.corpus.materialization import (
    SourceCache,
    materialize_source,
    validate_cache_separation,
    validate_source_storage,
)
from coleman.corpus.rtptorrent_etl import export_rtptorrent_parquet, preflight_rtptorrent_etl, validate_rtptorrent_etl
from coleman.corpus.rtptorrent_etl_contracts import RTPTorrentETLReceipt, RTPTorrentETLRecipe
from coleman.corpus.zip64_selection import materialize_zip64_files


def load_rtptorrent_etl_recipe(path: Path | None = None) -> RTPTorrentETLRecipe:
    """Read at most 2 MiB of explicit v1 metadata; default to eight frozen multi-execution HikariCP job labels.

    The preset retains the complete raw history analytically. Job selection uses
    ascending numeric labels with at least two raw class executions, never an
    outcome filter or an observed chronology claim. No source acquisition or
    execution occurs here. Missing/future versions and oversized metadata reject.
    """
    resource = path or files("coleman.corpus.resources").joinpath("rtptorrent-hikaricp-first-eight-v1.json")
    with resource.open("rb") as stream:
        payload = stream.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2:
        raise ValueError("RTPTorrent ETL recipe exceeds 2 MiB")
    return RTPTorrentETLRecipe.from_json(payload)


def main(argv: list[str] | None = None) -> int:
    """Print complete Parquet/count/provenance paths and optionally run/resume the declared serial simulation.

    No network is opened. Operators may explicitly download/resume the frozen
    public archive separately; --archive verifies the supplied file even on cache
    hits. Offline cached conversion is default. Small-source HTTP adapter budgets
    remain unchanged. All enclosing/member bytes are verified before export.
    Cache/output roots must be separate and outside Git before acquisition.
    Native execution uses existing RunSpec/API/checkpoints and budget-censored
    RNFail assumptions. Format/source/I/O/native errors propagate nonzero; no
    partial ETL is reported complete and no temporal admission is inferred.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(name="coleman-rtptorrent-etl", help=__doc__, context_settings=HELP_OPTIONS)
    @click.option("--recipe", type=path_param, default=None)
    @click.option(
        "--archive",
        type=path_param,
        default=None,
        help="Explicit complete local archive; full source SHA-256 is verified",
    )
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    @click.option(
        "--run",
        "run_native",
        is_flag=True,
        default=False,
        help="Run/resume the explicitly modeled source-job serial replay",
    )
    def _command(
        recipe: Path | None,
        archive: Path | None,
        cache: Path,
        output: Path,
        run_native: bool,
    ) -> int:
        """Run RTPTorrent ETL and optional native replay."""
        loaded_recipe = load_rtptorrent_etl_recipe(recipe)
        cache_root, resolved_output = cache.resolve(), output.resolve()
        validate_source_storage(cache_root)
        validate_source_storage(resolved_output)
        validate_cache_separation(cache_root, resolved_output)
        etl_root = preflight_rtptorrent_etl(loaded_recipe, cache_root, resolved_output)
        if run_native:
            native = resolved_output / "native"
            if native.is_symlink() or not native.resolve().is_relative_to(resolved_output):
                raise ValueError("Native RTPTorrent output escapes its trusted root")
            validate_source_storage(native)
            validate_cache_separation(etl_root, native)
        source_cache = SourceCache(cache_root)
        if archive is not None:
            materialize_source(
                loaded_recipe.source.source, source_cache, lambda: archive.open("rb"), refresh_source=True
            )
        materialize_zip64_files(loaded_recipe.source, source_cache)
        path = export_rtptorrent_parquet(loaded_recipe, source_cache, ArtifactWriter(resolved_output))
        receipt = RTPTorrentETLReceipt.from_json(path.read_bytes())
        validate_rtptorrent_etl(receipt, source_cache, path.parent)
        summary = {
            "completion": str(path),
            "observations": str(path.parent / "observations.parquet"),
            "jobs": str(path.parent / "jobs.parquet"),
            "datasets_dir": str(path.parent / "datasets"),
            "input_rows": receipt.input_rows,
            "duplicate_rows_excluded": receipt.duplicate_rows_excluded,
            "observed_executions": receipt.observed_executions,
            "source_jobs": receipt.source_jobs,
            "replay_executions": receipt.replay_executions,
            "excluded_outside_jobs": receipt.excluded_outside_jobs,
            "excluded_not_run": receipt.excluded_not_run,
            "excluded_unknown_outcome": receipt.excluded_unknown_outcome,
            "excluded_unavailable_duration": receipt.excluded_unavailable_duration,
            "modeled_rounds": receipt.native_rounds,
            "evidence": receipt.evidence,
            "admission": receipt.admission,
            "generalization": receipt.generalization,
        }
        if run_native:
            with redirect_stdout(sys.stderr):
                result = run_rtptorrent_replay(path, source_cache, resolved_output / "native")
            summary.update(native_run_id=result.run_id, native_artifacts=str(result.artifacts_dir))
        print(json.dumps(summary, sort_keys=True))
        return 0

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.transports.rtptorrent_etl"))


if __name__ == "__main__":
    raise SystemExit(main())
