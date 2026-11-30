"""
coleman.cli - Thin optional-Click CLI wrapper over the library API.

Console-script entry-point ``coleman`` providing sub-commands:

* ``coleman run   --config run.yaml``
* ``coleman sweep --config base.yaml --grid key=v1,v2``
    (also reads optional top-level ``sweep:`` from YAML)
* ``coleman validate --config base.yaml``
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _parse_kv(raw: str) -> tuple[str, list[Any]]:
    """Parse ``key=v1,v2,v3`` or ``key=range(start,stop)`` into (key, values).

    Parameters
    ----------
    raw : str
        A CLI key=value expression.

    Returns
    -------
    tuple[str, list[Any]]
        The parameter path and expanded values.

    Raises
    ------
    ValueError
        If the format is invalid.
    """
    if "=" not in raw:
        msg = f"Expected key=values format, got: {raw!r}"
        raise ValueError(msg)
    key, val_str = raw.split("=", 1)

    # range(start,stop[,step])
    if val_str.startswith("range(") and val_str.endswith(")"):
        inner = val_str[6:-1]
        parts = [int(p.strip()) for p in inner.split(",")]
        values: list[Any] = list(range(*parts))
    else:
        # Comma-separated values — try numeric first
        tokens = [t.strip() for t in val_str.split(",")]
        values = []
        for tok in tokens:
            try:
                values.append(int(tok))
            except ValueError:
                try:
                    values.append(float(tok))
                except ValueError:
                    values.append(tok)
    return key, values


def _cmd_run(args: Any) -> None:
    """Handle ``coleman run``."""
    from coleman.api import load_spec, run

    spec = load_spec(args.config, packs_dir=args.packs_dir)
    result = run(spec)
    print(f"run_id: {result.run_id}")  # noqa: T201
    if result.artifacts_dir:
        print(f"artifacts: {result.artifacts_dir}")  # noqa: T201


def _collect_grid_params(grid: Any) -> dict[str, list[Any]]:
    """Expand CLI ``--grid`` entries into a parameter-value mapping."""
    params: dict[str, list[Any]] = {}
    for entry in grid or []:
        expressions = [entry] if isinstance(entry, str) else list(entry)
        for expr in expressions:
            key, vals = _parse_kv(expr)
            params[key] = vals
    return params


def _cmd_sweep(args: Any) -> None:
    """Handle ``coleman sweep``."""
    from coleman.api import load_spec, run_many, sweep
    from coleman.spec.io import load_sweep_spec
    from coleman.spec.run_id import compute_run_id
    from coleman.spec.sweep import SweepAxis, SweepSpec

    base = load_spec(args.config, packs_dir=args.packs_dir)
    yaml_sweep = load_sweep_spec(args.config, packs_dir=args.packs_dir)
    params = _collect_grid_params(args.grid)

    yaml_keys = {key for axis in yaml_sweep.axes for key in axis.params} if yaml_sweep is not None else set()
    overlapping_keys = sorted(yaml_keys.intersection(params))
    if overlapping_keys:
        msg = (
            "Overlapping sweep keys are not allowed between YAML sweep.axes "
            f"and CLI --grid: {', '.join(overlapping_keys)}"
        )
        raise ValueError(msg)

    axes: list[SweepAxis] = []
    if yaml_sweep is not None:
        axes.extend(ax.model_copy(deep=True) for ax in yaml_sweep.axes)
    if params:
        axes.append(SweepAxis(mode="grid", params=params))

    sweep_spec = SweepSpec(
        axes=axes,
        seeds=None if yaml_sweep is None else yaml_sweep.seeds,
    )
    specs = sweep(base, sweep_spec)
    print(f"Generated {len(specs)} specs")  # noqa: T201

    if args.dry_run:
        for s in specs:
            print(f"  run_id={compute_run_id(s)}")  # noqa: T201
        return

    workers = args.workers or base.execution.parallel_pool_size
    results = run_many(specs, max_workers=workers)
    for r in results:
        print(f"  run_id={r.run_id}")  # noqa: T201


def _cmd_validate(args: Any) -> None:
    """Handle ``coleman validate``."""
    from coleman.api import load_spec, save_resolved
    from coleman.spec.run_id import compute_run_id

    try:
        spec = load_spec(args.config, packs_dir=args.packs_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"INVALID: {exc}", file=sys.stderr)  # noqa: T201
        sys.exit(1)
    rid = compute_run_id(spec)
    print(f"VALID  run_id={rid}")  # noqa: T201
    if args.resolve:
        out = save_resolved(spec, args.resolve)
        print(f"Resolved spec written to {out}")  # noqa: T201


def _cmd_analyze(args: Any) -> None:
    """Handle ``coleman analyze <report>``."""
    from coleman.analysis import format_rows, run_report

    columns, rows = run_report(args.report, args.input)
    rendered = format_rows(columns, rows, args.format)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"analysis written to {out_path}")  # noqa: T201
        return

    print(rendered, end="")  # noqa: T201


def _cmd_application(args: Any) -> None:
    """Execute one approved bounded command through the shared local application service."""
    import json
    import tempfile

    from coleman.application import ApplicationService, Caller, default_registry
    from coleman.application.commands import ApplicationCommands
    from coleman.results.domain import canonical_json

    caller = Caller(subject="local-cli")
    with (
        tempfile.TemporaryDirectory(prefix="coleman-cli-") as directory,
        ApplicationService(default_registry(), root=Path(directory)) as service,
    ):
        commands = ApplicationCommands(service, caller=caller)
        submitted = commands.invoke("submit", args.request)
        reply = json.loads(submitted)
        if not reply["ok"]:
            print(submitted)
            raise SystemExit(2)
        view = service.wait(reply["data"]["job_id"], caller=caller)
        if view.handle is None:
            print(
                canonical_json(
                    {
                        "schema_version": 1,
                        "ok": False,
                        "error": view.error or "unavailable_result",
                        "message": "Job terminated without a completed result",
                        "data": view.model_dump(mode="json"),
                    }
                )
            )
            raise SystemExit(2)
        print(commands.invoke("result", view.handle.to_json()))


def _build_cli(click: Any) -> Any:
    """Construct the ``coleman`` Click command group with lazy capability checks."""
    from coleman._click_support import HELP_OPTIONS
    from coleman.application.workflow_cli import build_workflow_command
    from coleman.capabilities import require_capability

    @click.group(name="coleman", help="Coleman experiment runner.", context_settings=HELP_OPTIONS)
    @click.option(
        "--packs-dir",
        default=None,
        help="Root directory for config packs (default: <config_dir>/packs)",
    )
    @click.pass_context
    def cli(ctx: Any, packs_dir: str | None) -> None:
        """Store top-level CLI options in Click context."""
        ctx.obj = {"packs_dir": packs_dir}

    @cli.command(name="application", help="Execute one approved bounded CI decision.", context_settings=HELP_OPTIONS)
    @click.option("--request", required=True, help="Versioned submit JSON; no paths or plugin imports")
    def application_cmd(request: str) -> None:
        """Dispatch ``coleman application``."""
        require_capability("ci")
        _cmd_application(SimpleNamespace(request=request))

    cli.add_command(build_workflow_command(click, before_run=lambda: require_capability("ci")))

    @cli.command(name="run", help="Execute a single run.", context_settings=HELP_OPTIONS)
    @click.option("--config", required=True, help="Path to YAML config")
    @click.pass_context
    def run_cmd(ctx: Any, config: str) -> None:
        """Dispatch ``coleman run``."""
        require_capability("ci")
        _cmd_run(SimpleNamespace(config=config, packs_dir=ctx.obj["packs_dir"]))

    @cli.command(name="sweep", help="Execute a parameter sweep.", context_settings=HELP_OPTIONS)
    @click.option("--config", required=True, help="Path to base YAML config")
    @click.option(
        "--grid",
        multiple=True,
        help="Grid parameter expression: key=v1,v2 or key=range(0,10); repeat --grid for multiple keys",
    )
    @click.option("--dry-run", is_flag=True, default=False, help="Print specs without executing")
    @click.option("--workers", type=int, default=None, help="Max parallel workers")
    @click.pass_context
    def sweep_cmd(
        ctx: Any,
        config: str,
        grid: tuple[str, ...],
        dry_run: bool,
        workers: int | None,
    ) -> None:
        """Dispatch ``coleman sweep``."""
        require_capability("ci")
        _cmd_sweep(
            SimpleNamespace(
                config=config,
                packs_dir=ctx.obj["packs_dir"],
                grid=[[expr] for expr in grid],
                dry_run=dry_run,
                workers=workers,
            )
        )

    @cli.command(name="validate", help="Validate a config file.", context_settings=HELP_OPTIONS)
    @click.option("--config", required=True, help="Path to YAML config")
    @click.option("--resolve", default=None, help="Write resolved spec to this path")
    @click.pass_context
    def validate_cmd(ctx: Any, config: str, resolve: str | None) -> None:
        """Dispatch ``coleman validate``."""
        require_capability("ci")
        _cmd_validate(SimpleNamespace(config=config, packs_dir=ctx.obj["packs_dir"], resolve=resolve))

    @cli.command(name="analyze", help="Generate post-run analysis reports.", context_settings=HELP_OPTIONS)
    @click.argument("report", type=click.Choice(["quality", "cost", "stability", "pareto", "sensitivity", "resources"]))
    @click.option("--input", "input_path", required=True, help="Run output root path (duckdb/parquet)")
    @click.option(
        "--format",
        "output_format",
        default="table",
        type=click.Choice(["table", "csv", "markdown"]),
        help="Output format",
    )
    @click.option("--out", default=None, help="Optional output file path")
    def analyze_cmd(report: str, input_path: str, output_format: str, out: str | None) -> None:
        """Dispatch ``coleman analyze``."""
        require_capability("analytics")
        _cmd_analyze(SimpleNamespace(report=report, input=input_path, format=output_format, out=out))

    return cli


def main(argv: list[str] | None = None) -> None:
    """CLI entry-point.

    Parameters
    ----------
    argv : list[str] | None
        Command-line arguments (defaults to ``sys.argv[1:]``).
    """
    from coleman._click_support import load_click, run_click_command

    click = load_click()
    run_click_command(_build_cli(click), argv=argv, prog_name="coleman")


if __name__ == "__main__":
    main()
