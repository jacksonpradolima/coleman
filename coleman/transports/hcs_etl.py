"""Explicit local-original-file HCS ETL and optional native WTS/VTS replay; offline by default."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from importlib.resources import files
from pathlib import Path
from typing import Literal, cast

from coleman.application.hcs import run_hcs_replay
from coleman.artifacts import ArtifactWriter
from coleman.corpus.hcs_contracts import HCSReceipt, HCSRecipe
from coleman.corpus.hcs_etl import export_hcs_parquet, preflight_hcs_etl, validate_hcs_etl
from coleman.corpus.materialization import (
    SourceCache,
    materialize_source,
    validate_cache_separation,
    validate_source_storage,
)


def load_hcs_recipe(path: Path | None = None) -> HCSRecipe:
    """Read at most 2 MiB of metadata; default to the pinned first-sixteen-pipeline LibSSH data recipe.

    No source bytes, network or subject processes are accessed. The bundled
    preset contains only public source pins/terms and the frozen pipeline IDs.
    Missing/future schemas, unknown fields and oversized metadata raise ValueError.
    """
    resource = path or files("coleman.corpus.resources").joinpath("libssh-first16-pipelines-v1.json")
    with resource.open("rb") as stream:
        payload = stream.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2:
        raise ValueError("HCS recipe exceeds 2 MiB")
    return HCSRecipe.from_json(payload)


def _preflight_native_outputs(
    strategies: tuple[Literal["wts", "vts"], ...],
    output: Path,
    cache_root: Path,
    etl_root: Path,
) -> None:
    """Validate native WTS/VTS output directories before materializing or exporting."""
    for selected in strategies:
        native = output / "native" / selected
        if native.is_symlink() or not native.resolve().is_relative_to(output):
            raise ValueError("HCS native output escapes its trusted tree")
        validate_source_storage(native)
        validate_cache_separation(cache_root, native)
        validate_cache_separation(etl_root, native)


def _execute_hcs_etl(
    recipe: Path | None,
    executions: Path | None,
    jobs: Path | None,
    cache: Path,
    output: Path,
    run_native: bool,
    strategy: str,
) -> int:
    """Run verified HCS Parquet export and optional native WTS/VTS replay."""
    loaded_recipe = load_hcs_recipe(recipe)
    cache_root, resolved_output = cache.resolve(), output.resolve()
    etl_root = preflight_hcs_etl(loaded_recipe, cache_root, resolved_output)
    strategies: tuple[Literal["wts", "vts"], ...] = (
        ("wts", "vts") if strategy == "both" else (cast(Literal["wts", "vts"], strategy),)
    )
    if run_native:
        _preflight_native_outputs(strategies, resolved_output, cache_root, etl_root)
    source_cache = SourceCache(cache_root)
    for package, local in ((loaded_recipe.executions, executions), (loaded_recipe.jobs, jobs)):
        reader = None if local is None else (lambda current=local: current.open("rb"))
        materialize_source(package, source_cache, reader, refresh_source=local is not None)
    path = export_hcs_parquet(loaded_recipe, source_cache, ArtifactWriter(resolved_output))
    receipt = HCSReceipt.from_json(path.read_bytes())
    validate_hcs_etl(receipt, source_cache, path.parent)
    summary = {
        "completion": str(path),
        "recipe": loaded_recipe.fingerprint,
        "accounting": receipt.accounting.model_dump(mode="json"),
        "variants": [v.model_dump() for v in receipt.variants],
        "scope": receipt.scope,
        "evidence": receipt.evidence.model_dump(mode="json"),
        "admission": receipt.admission,
    }
    runs = []
    if run_native:
        with redirect_stdout(sys.stderr):
            for selected in strategies:
                result = run_hcs_replay(path, source_cache, resolved_output / "native" / selected, strategy=selected)
                runs.append({"strategy": selected, "run_id": result.run_id, "artifacts_dir": result.artifacts_dir})
    summary["native_runs"] = runs
    print(json.dumps(summary, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Verify explicit original CSV/JSON inputs, export Parquet and optionally execute both native strategies.

    There is no implicit fetch or authenticated transport. Download the documented
    public originals separately; an ingested TAB, modified CSV, partial download
    or mismatched file fails its frozen digest. Verified cache hits permit an
    offline retry without input paths. Paths are preflighted before cache writes;
    native stdout is redirected to stderr so one final JSON summary remains
    machine-readable. Native failures propagate without claiming a completed
    native experiment; ETL completion remains independently verifiable.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(name="coleman-hcs-etl", help=__doc__, context_settings=HELP_OPTIONS)
    @click.option("--recipe", type=path_param, default=None)
    @click.option("--executions", type=path_param, default=None)
    @click.option("--jobs", type=path_param, default=None)
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    @click.option("--run", "run_native", is_flag=True, default=False)
    @click.option("--strategy", type=click.Choice(("both", "wts", "vts")), default="both")
    def _command(
        recipe: Path | None,
        executions: Path | None,
        jobs: Path | None,
        cache: Path,
        output: Path,
        run_native: bool,
        strategy: str,
    ) -> int:
        """Run HCS ETL and optional native replay."""
        return _execute_hcs_etl(recipe, executions, jobs, cache, output, run_native, strategy)

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.transports.hcs_etl"))


if __name__ == "__main__":
    raise SystemExit(main())
