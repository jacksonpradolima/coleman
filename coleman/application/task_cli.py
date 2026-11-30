"""Opt-in generic task console host; native command grammars are unchanged."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

from coleman.application.task_commands import MAXIMUM_REQUEST_BYTES, OPERATIONS, TaskCommands, TaskOperation
from coleman.application.tasks import TaskService
from coleman.tasks.identity import HostBootstrapProfile


def _startup_path(value: Path, *, directory: Path) -> Path:
    """Resolve a startup path inside the independently inherited host directory.

    Parameters
    ----------
    value : pathlib.Path
        Absolute or relative host argument; existing symlinks are resolved.
    directory : pathlib.Path
        Canonical inherited current directory, never another command argument.

    Returns
    -------
    pathlib.Path
        Canonical path at or below the host directory, including missing leaves.

    Raises
    ------
    ValueError
        The canonical path escapes the inherited directory namespace.
    OSError
        The path cannot be resolved in the trusted local filesystem.

    Notes
    -----
    This namespace guard assumes the documented trusted filesystem. It does not
    provide race-free confinement against concurrent hostile filesystem changes.
    """
    selected = value.resolve()
    if not selected.is_relative_to(directory):
        raise ValueError("Task host startup paths must remain within the inherited current directory")
    return selected


def open_task_service(workspace: Path, *, bootstrap: Path | None, owner: str) -> TaskService:
    """Open explicit operator setup before accepting task command JSON.

    Parameters
    ----------
    workspace : pathlib.Path
        Host workspace within the inherited current directory after canonical
        resolution, never selected by tool JSON.
    bootstrap : pathlib.Path or None
        Reviewed small approval file within that same startup namespace, or
        provider-free inspection mode. Contents are bounded at 16 KiB before
        decoding, never loaded from workspace settings or command JSON.
    owner : str
        Host-supplied local security principal, independent of per-request fields.

    Returns
    -------
    TaskService
        Explicit common facade. No package installation, source acquisition,
        learner construction, preparation or mathematical update occurs.

    Raises
    ------
    ValueError, OSError
        Invalid/conflicting current approval, unsafe storage or unavailable file.

    Notes
    -----
    Sets the host process's no-bytecode mode before capture and provider loading.
    The operator still selects a trusted immutable directory installation with
    optimization zero and standard import context, as the capture profile checks.
    Start with Python -B or PYTHONDONTWRITEBYTECODE=1: setting this flag here
    cannot undo caches already created by earlier console startup imports.
    Existing native console commands do not change their interpreter settings.
    Both paths resolve against the independently inherited current directory;
    absolute outsiders and symlinks escaping it refuse before reading approval
    contents or creating the workspace. Library TaskService roots retain their
    existing trusted-operator contract.
    """
    sys.dont_write_bytecode = True

    directory = Path.cwd().resolve()
    workspace = _startup_path(workspace, directory=directory)
    bootstrap = None if bootstrap is None else _startup_path(bootstrap, directory=directory)
    profile = None
    if bootstrap is not None:
        with bootstrap.open("rb") as stream:
            profile = HostBootstrapProfile.from_json(stream.read(16 * 1024 + 1))
    return TaskService(workspace, owner=owner, bootstrap_profile=profile)


def main(argv: list[str] | None = None) -> None:
    """Run one bounded task command; generic execution stays in shared services.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Explicit argument vector, or ``None`` to read ``sys.argv[1:]``.
    """
    from coleman._click_support import HELP_OPTIONS, load_click, path_type, run_click_command

    click = load_click()
    path_param = path_type(click)

    @click.command(
        name="coleman-task",
        help="COLEMAN opt-in trusted generic task host.",
        context_settings=HELP_OPTIONS,
    )
    @click.option("--workspace", required=True, type=path_param, help="Trusted persistent local workspace")
    @click.option(
        "--bootstrap",
        type=path_param,
        default=None,
        help="Trusted operator approval file; never a tool argument",
    )
    @click.option("--owner", default="local-workspace", help="Trusted local process principal")
    @click.argument("operation", type=click.Choice(OPERATIONS))
    @click.option(
        "--request",
        default=None,
        help="Complete versioned JSON, or '-' to read at most 1 MiB from stdin",
    )
    def _command(
        workspace: Path,
        bootstrap: Path | None,
        owner: str,
        operation: str,
        request: str | None,
    ) -> None:
        """Dispatch one bounded generic task command."""
        service = open_task_service(workspace, bootstrap=bootstrap, owner=owner)
        payload = request
        if payload == "-":
            payload = sys.stdin.buffer.read(MAXIMUM_REQUEST_BYTES + 1).decode("utf-8")
        print(TaskCommands(service).invoke(cast(TaskOperation, operation), payload))

    run_click_command(_command, argv=argv, prog_name="coleman-task")


if __name__ == "__main__":
    main()
