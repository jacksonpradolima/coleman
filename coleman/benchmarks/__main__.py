"""Local installed-package benchmark transport; all decision logic remains in library services."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal, cast

from coleman.artifacts import ArtifactWriter
from coleman.benchmarks import (
    BenchmarkExecution,
    BenchmarkRunError,
    collect_environment,
    load_suite,
    publish_benchmark_report,
    run_benchmarks,
)


def main(argv: list[str] | None = None) -> int:
    """Run a bundled bounded profile and publish success/interruption/failure with explicit exit status.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Explicit argument vector, or ``None`` to read ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit ``0`` for a complete mathematically checked suite, ``1`` for a
        failed/interrupted attempt with a published report, and ``2`` for
        invalid input or publication failure.

    Notes
    -----
    Output is restricted to the current workspace and immutable artifact names.
    Profiles contain no imports, provider URLs or arbitrary filesystem inputs.
    Source metadata is caller supplied, never silently inferred from a checkout.
    No timing threshold or model/credentials/network connection is required.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, run_click_command

    click = load_click()

    @click.command(
        name="coleman-benchmarks",
        help="Run independent finite-model COLEMAN decision benchmarks.",
        context_settings=HELP_OPTIONS,
    )
    @click.option("--profile", type=click.Choice(("correctness", "performance")), default="correctness")
    @click.option("--output", default="artifacts")
    @click.option("--source-commit", default=None)
    @click.option("--source-dirty", type=click.Choice(("true", "false", "unknown")), default="unknown")
    def _command(profile: str, output: str, source_commit: str | None, source_dirty: str) -> int:
        """Execute one bundled finite-model benchmark profile."""
        workspace = Path.cwd().resolve()
        resolved_output = (workspace / output).resolve()
        if not resolved_output.is_relative_to(workspace):
            raise click.UsageError("Benchmark output must remain within the current workspace")
        try:
            environment = collect_environment(
                source_commit=source_commit,
                source_dirty=None if source_dirty == "unknown" else source_dirty == "true",
            )
            suite = load_suite(cast(Literal["correctness", "performance"], profile))
            try:
                report = run_benchmarks(suite, execution=BenchmarkExecution(environment=environment))
            except BenchmarkRunError as exc:
                report = exc.report
            path = publish_benchmark_report(report, ArtifactWriter(resolved_output))
        except (ValueError, OSError) as exc:
            print(f"Benchmark input/publication error: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "status": report.status,
                    "reproducibility": report.reproducibility,
                    "mathematical_identity": report.mathematical_identity,
                    "artifact": str(path),
                    "observations": len(report.observations),
                    "failed_attempts": len(report.prior_failures) + int(report.failure is not None),
                },
                sort_keys=True,
            )
        )
        return 0 if report.status == "complete" else 1

    return cast(int, run_click_command(_command, argv=argv, prog_name="coleman.benchmarks"))


if __name__ == "__main__":
    raise SystemExit(main())
