"""Optional local entry point for pinned JUnit3 source collection, separate from native TCPCI execution."""

from __future__ import annotations

import json
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import cast

from coleman.artifacts import ArtifactWriter
from coleman.corpus import SourceCache
from coleman.transports.junit_capture import capture_junit_source
from coleman.transports.junit_contracts import JunitCaptureRecipe


def load_junit_recipe(path: Path | None = None) -> JunitCaptureRecipe:
    """Read a bounded versioned recipe or the bundled arm64 CLI-13 preset; never acquire/execute inputs.

    Missing files, unsupported versions, unsafe declarations and files over
    2 MiB reject. The preset contains public integrity metadata, not subject code.
    Runtime preparation and optional acquisition remain explicit caller actions.
    """
    resource = path or files("coleman.corpus.resources").joinpath("apache-cli13-junit3-arm64-v1.json")
    with resource.open("rb") as stream:
        payload = stream.read(2 * 1024**2 + 1)
    if len(payload) > 2 * 1024**2:
        raise ValueError("JUnit recipe exceeds 2 MiB")
    return JunitCaptureRecipe.from_json(payload)


def main(argv: list[str] | None = None) -> int:
    """Collect a local source trial and print paths/counts; source failures stay outcomes rather than successes.

    Requires a preinstalled pinned Docker image; fetch is opt-in and only for
    declared public source/dependency packages. Errors propagate with a nonzero
    process exit. Incomplete role collection returns 2 after evidence publication.
    No learning experiment, historical evaluation or image pull is performed.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(name="coleman-junit", help=__doc__, context_settings=HELP_OPTIONS)
    @click.option("--recipe", type=path_param, default=None)
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    @click.option("--trial", required=True)
    @click.option("--fetch", is_flag=True, default=False)
    def _command(recipe: Path | None, cache: Path, output: Path, trial: str, fetch: bool) -> int:
        """Execute JUnit source capture."""
        result = capture_junit_source(
            load_junit_recipe(recipe),
            SourceCache(cache),
            ArtifactWriter(output),
            trial,
            fetch=fetch,
        )
        print(
            json.dumps(
                {
                    "dataset": str(result.dataset_path),
                    "state": str(result.state_directory),
                    "role_statuses": {capture.role: capture.status for capture in result.captures},
                    "pairs": dict(sorted(Counter(pair.classification for pair in result.dataset.pairs).items())),
                    "admission": result.dataset.admission,
                    "generalization": result.dataset.generalization,
                },
                sort_keys=True,
            )
        )
        return 0 if all(capture.status == "collected" for capture in result.captures) else 2

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.transports.junit"))


if __name__ == "__main__":
    raise SystemExit(main())
