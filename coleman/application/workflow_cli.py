"""Thin host setup and durable workflow CLI; native execution stays in shared services."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

WORKFLOW_OPERATIONS: tuple[str, ...] = (
    "init-fixture",
    "register",
    "register-karaf",
    "discover",
    "plan",
    "execute",
    "status",
    "cancel",
    "resume",
    "inspect",
    "evaluate",
    "report",
    "export",
    "import",
    "cleanup",
)


def build_workflow_command(
    click: Any,
    *,
    before_run: Callable[[], None] | None = None,
) -> Any:
    """Build the ``coleman workflow`` Click command using trusted host setup options.

    Parameters
    ----------
    click : Any
        Lazily imported ``click`` module.
    before_run : Callable[[], None] | None, default=None
        Optional callback executed after argument parsing and before workflow
        service dispatch (for example, capability verification).

    Returns
    -------
    Any
        Configured Click ``Command`` for ``coleman workflow``.
    """
    from coleman._click_support import HELP_OPTIONS, path_type

    path_param = path_type(click)

    @click.command(
        name="workflow",
        help="Plan and recover durable local CI experiments.",
        context_settings=HELP_OPTIONS,
    )
    @click.option("--workspace", type=path_param, required=True, help="Trusted persistent local workspace")
    @click.argument("operation", type=click.Choice(WORKFLOW_OPERATIONS))
    @click.option("--request", default=None, help="Versioned planning/execution JSON")
    @click.option("--job", default=None, help="Host-issued durable job ID")
    @click.option(
        "--input",
        "input_path",
        type=path_param,
        default=None,
        help="Trusted host Parquet/portable-evidence file, never a tool argument",
    )
    @click.option(
        "--manifest",
        type=path_param,
        default=None,
        help="Reviewed dataset manifest declaring source/projection/clocks/units",
    )
    @click.option("--offset", type=int, default=0, help="Inspection page offset")
    @click.option("--limit", type=int, default=4, help="Inspection page size, one to eight")
    @click.option("--cache", type=path_param, default=None, help="Trusted pre-populated original-source cache")
    @click.option(
        "--source-output",
        type=path_param,
        default=None,
        help="Trusted bounded original-source ETL output",
    )
    def _workflow(
        workspace: Path,
        operation: str,
        request: str | None,
        job: str | None,
        input_path: Path | None,
        manifest: Path | None,
        offset: int,
        limit: int,
        cache: Path | None,
        source_output: Path | None,
    ) -> None:
        """Dispatch one ``coleman workflow`` command."""
        if before_run is not None:
            before_run()
        args = SimpleNamespace(
            workspace=workspace,
            operation=operation,
            request=request,
            job=job,
            input=input_path,
            manifest=manifest,
            offset=offset,
            limit=limit,
            cache=cache,
            source_output=source_output,
        )
        run_command(args)

    return _workflow


def run_command(args: Any) -> None:
    """Invoke shared typed workflows and print one canonical JSON response.

    Parameters
    ----------
    args : Any
        Namespace-like object carrying ``workspace``, ``operation``, ``request``,
        ``job``, ``input``, ``manifest``, ``offset``, ``limit``, ``cache`` and
        ``source_output`` attributes. Registration checks the reviewed manifest
        against actual exact bytes/dimensions rather than trusting a name.

    Raises
    ------
    ValueError, OSError
        Missing required setup fields, malformed/oversized JSON, invalid registration,
        incompatible versions/caps or unavailable owned evidence. Work is never guessed.
    """
    from coleman.application.workflow_registry import owned_fixture
    from coleman.application.workflows import WorkflowService
    from coleman.results.domain import canonical_json

    service = WorkflowService(args.workspace)
    operation = args.operation
    if operation == "init-fixture":
        with TemporaryDirectory(prefix="coleman-workflow-registration-") as temporary:
            staging = Path(temporary)
            value = service.register(owned_fixture(staging), snapshot_root=staging)
    elif operation in ("register", "register-karaf"):
        value = _register(args, service)
    elif operation == "discover":
        value = service.discover()
    elif operation in ("plan", "execute"):
        value = _request_command(args, service)
    elif operation == "cleanup":
        print(canonical_json({"schema_version": 1, "expired_jobs": list(service.cleanup())}))
        return
    elif operation == "import":
        if args.input is None:
            raise ValueError("import requires --input portable evidence")
        with args.input.open("rb") as stream:
            payload = stream.read(2097153)
        if len(payload) > 2097152:
            raise ValueError("Portable evidence exceeds 2 MiB")
        value = service.import_evidence(payload.decode("utf-8"))
    else:
        value = _job_command(args, service)
    print(value.to_json())


def _request_command(args: Any, service: Any) -> Any:
    """Validate bounded JSON before invoking the matching typed planning/admission operation."""
    from coleman.workflows.contracts import PlanningRequest
    from coleman.workflows.lifecycle import ExecutePlan

    if args.request is None or len(args.request.encode()) > 65536:
        raise ValueError("A bounded versioned --request is required")
    if args.operation == "plan":
        return service.plan(PlanningRequest.from_json(args.request))
    return service.execute(ExecutePlan.from_json(args.request))


def _job_command(args: Any, service: Any) -> Any:
    """Dispatch only a parsed known job operation, preserving caller-owned service checks."""
    if args.job is None:
        raise ValueError("A host-issued --job is required")
    if args.operation == "inspect":
        return service.inspect(args.job, offset=args.offset, limit=args.limit)
    functions = {
        "status": service.status,
        "cancel": service.cancel,
        "resume": service.resume,
        "evaluate": service.evaluate,
        "report": service.report,
        "export": service.export,
    }
    return functions[args.operation](args.job)


def _register(args: Any, service: Any) -> Any:
    """Prepare trusted source data and validate reviewed manifests before registry admission."""
    from coleman.application.baseline_storage import read_baseline_artifact
    from coleman.application.workflow_registry import snapshot_history
    from coleman.workflows.contracts import DatasetManifest

    if args.operation == "register-karaf":
        from coleman.application.workflow_presets import register_karaf
        from coleman.corpus.materialization import SourceCache

        if args.cache is None or args.source_output is None:
            raise ValueError("register-karaf requires --cache and --source-output; acquisition stays separate")
        value = register_karaf(service, SourceCache(args.cache), args.source_output)
    else:
        if args.input is None or args.manifest is None:
            raise ValueError("register requires --input and --manifest from trusted host setup")
        reviewed = read_baseline_artifact(args.manifest, DatasetManifest)
        with TemporaryDirectory(prefix="coleman-workflow-registration-") as temporary:
            staging = Path(temporary)
            actual = snapshot_history(
                staging,
                args.input,
                dataset_id=reviewed.dataset_id,
                source_fingerprint=reviewed.source_fingerprint,
                projection_fingerprint=reviewed.projection_fingerprint,
                evidence=reviewed.evidence,
                assumptions=reviewed.assumptions,
                metadata=reviewed.metadata,
                temporal_plan=reviewed.temporal_plan,
            )
            if reviewed != actual:
                raise ValueError("Reviewed dataset manifest differs from actual snapshot bytes/dimensions")
            value = service.register(actual, snapshot_root=staging)
    return value
