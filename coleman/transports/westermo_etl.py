"""Explicit public original-source acquisition and offline Westermo Parquet conversion."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from typing import cast

from coleman.artifacts import ArtifactWriter
from coleman.corpus.materialization import SourceCache, materialize_source
from coleman.corpus.westermo_contracts import WestermoReceipt, WestermoRecipe
from coleman.corpus.westermo_etl import (
    export_westermo_parquet,
    load_westermo_recipe,
    preflight_westermo_etl,
    validate_westermo_etl,
)
from coleman.transports.corpus_http import public_https_source


def _recipe(from_stdin: bool) -> WestermoRecipe:
    """Read at most 1 MiB of stdin recipe bytes or the packaged pin, without accepting a metadata path.

    Caller-provided bytes are validated as versioned metadata, never interpreted
    as a filename. Unknown versions, malformed or oversized input raise ValueError.
    No source acquisition or policy execution occurs.
    """
    if not from_stdin:
        return load_westermo_recipe()
    payload = sys.stdin.buffer.read(1024**2 + 1)
    if len(payload) > 1024**2:
        raise ValueError("Westermo recipe exceeds 1 MiB")
    return WestermoRecipe.from_json(payload)


def main(argv: list[str] | None = None) -> int:
    """Fetch only on explicit --fetch, or verify local/archive cache bytes and publish analytical tables.

    Paths/metadata are preflighted before cache writes. Existing cache retry is
    offline by default; local input forces re-verification even on a cache hit.
    HTTP is the existing public bounded unauthenticated allowlist transport.
    No source code is executed and no test-duration seconds, historical feature
    availability, policy result or admission is invented. Errors propagate.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(name="coleman-westermo-etl", help=__doc__, context_settings=HELP_OPTIONS)
    @click.option("--recipe-stdin", is_flag=True, default=False, help="Read a bounded versioned recipe from stdin")
    @click.option("--source", type=path_param, default=None)
    @click.option("--fetch", is_flag=True, default=False)
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    def _command(
        recipe_stdin: bool,
        source: Path | None,
        fetch: bool,
        cache: Path,
        output: Path,
    ) -> int:
        """Run Westermo ETL."""
        if source is not None and fetch:
            raise click.UsageError("--source cannot be combined with --fetch")
        recipe = _recipe(recipe_stdin)
        cache_root, resolved_output = cache.resolve(), output.resolve()
        preflight_westermo_etl(recipe, cache_root, resolved_output)
        reader = None
        if source is not None:
            selected_source = source

            def _read_source():
                """Open the explicitly supplied local source file in binary mode."""
                return selected_source.open("rb")

            reader = _read_source
        elif fetch:
            size = cast(int, recipe.source.source.size_bytes)
            reader = partial(public_https_source, recipe.source.source.uri, size)
        source_cache = SourceCache(cache_root)
        materialize_source(recipe.source, source_cache, reader, refresh_source=source is not None)
        path = export_westermo_parquet(recipe, source_cache, ArtifactWriter(resolved_output))
        receipt = WestermoReceipt.from_json(path.read_bytes())
        validate_westermo_etl(receipt, source_cache, path.parent)
        print(
            json.dumps(
                {
                    "completion": str(path),
                    "receipt": receipt.fingerprint,
                    "logical_rows": receipt.logical_rows_sha256,
                    "counts": receipt.counts.model_dump(mode="json"),
                    "admission": receipt.admission,
                    "blockers": receipt.blockers,
                },
                sort_keys=True,
            )
        )
        return 0

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.transports.westermo_etl"))


if __name__ == "__main__":
    raise SystemExit(main())
