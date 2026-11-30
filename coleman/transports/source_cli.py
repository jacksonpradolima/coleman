"""Shared presentation for optional source producers; controlled domain code never imports this module."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from coleman.corpus.controlled_contracts import ControlledDataset


def source_arguments(description: str | None, presets: tuple[str, ...], argv: list[str] | None) -> SimpleNamespace:
    """Parse the common source CLI without acquiring inputs, loading recipes or starting a runtime.

    Parameters
    ----------
    description : str | None
        Help text shown for the producer command.
    presets : tuple[str, ...]
        Non-empty tuple of supported built-in preset identifiers.
    argv : list[str] | None
        Explicit argument vector, or ``None`` to read ``sys.argv[1:]``.

    Returns
    -------
    types.SimpleNamespace
        Parsed ``preset``, ``recipe_stdin``, ``cache``, ``output``, ``trial``
        and ``fetch`` attributes.

    Raises
    ------
    ValueError
        If ``presets`` is empty.
    SystemExit
        Click reports invalid, mutually exclusive or missing arguments with exit code 2.
    """
    if not presets:
        raise ValueError("Source CLI requires at least one declared preset")

    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(help=description, context_settings=HELP_OPTIONS)
    @click.option("--preset", type=click.Choice(presets), default=None)
    @click.option("--recipe-stdin", is_flag=True, default=False)
    @click.option("--cache", type=path_param, required=True)
    @click.option("--output", type=path_param, required=True)
    @click.option("--trial", required=True)
    @click.option("--fetch", is_flag=True, default=False)
    def _parse(
        preset: str | None,
        recipe_stdin: bool,
        cache: Path,
        output: Path,
        trial: str,
        fetch: bool,
    ) -> SimpleNamespace:
        """Validate mutually exclusive options and return parsed source arguments."""
        if preset is not None and recipe_stdin:
            raise click.UsageError("--preset cannot be combined with --recipe-stdin")
        return SimpleNamespace(
            preset=presets[0] if preset is None else preset,
            recipe_stdin=recipe_stdin,
            cache=cache,
            output=output,
            trial=trial,
            fetch=fetch,
        )

    return cast(SimpleNamespace, run_click_command(_parse, argv=argv, prog_name=Path(sys.argv[0]).name))


def source_summary(
    dataset: ControlledDataset,
    dataset_path: Path,
    state: Path,
    status: str,
    role_statuses: Mapping[str, str],
    planned_pairs: int,
) -> str:
    """Render deterministic CLI JSON from already validated evidence, without writing artifacts.

    Parameters
    ----------
    dataset : ControlledDataset
        Validated controlled dataset artifact.
    dataset_path : pathlib.Path
        Published dataset output path.
    state : pathlib.Path
        Trial state directory path.
    status : str
        Collection receipt status.
    role_statuses : Mapping[str, str]
        Per-role capture status mapping.
    planned_pairs : int
        Total planned test pairs in the recipe.

    Returns
    -------
    str
        Canonical JSON summary string.

    Notes
    -----
    Pair counts describe the finite trial; absent pairs stay unobserved. This
    presentation preserves constructed-history and admission labels verbatim and
    never turns process timing into CI cost or asserts statistical independence.
    """
    return json.dumps(
        {
            "dataset": str(dataset_path),
            "state": str(state),
            "receipt": str(state / "receipt.json"),
            "status": status,
            "role_statuses": dict(role_statuses),
            "planned_pairs": planned_pairs,
            "unobserved_pairs": planned_pairs - len(dataset.pairs),
            "pairs": dict(sorted(Counter(pair.classification for pair in dataset.pairs).items())),
            "history": dataset.history,
            "admission": dataset.admission,
            "generalization": dataset.generalization,
        },
        sort_keys=True,
    )
