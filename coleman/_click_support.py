"""Lazy optional Click support for COLEMAN command-line entrypoints.

This module never imports ``click`` at import time so base-only mathematical and
library usage stays free of CLI dependencies. Entrypoints load Click only when
invoked after verifying the closed ``cli`` installation capability.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coleman.capabilities import CapabilityUnavailableError, require_capability

HELP_OPTIONS: dict[str, list[str]] = {"help_option_names": ["-h", "--help"]}


def load_click() -> Any:
    """Lazily import ``click``, raising actionable ``[cli]`` guidance when absent.

    Returns
    -------
    Any
        Imported ``click`` module.

    Raises
    ------
    CapabilityUnavailableError
        The ``click`` distribution is not available in the active environment.
    """
    try:
        return importlib.import_module("click")
    except ModuleNotFoundError as exc:
        if exc.name != "click":
            raise
        require_capability("cli")
        raise CapabilityUnavailableError(
            "COLEMAN capability 'cli' requires missing distributions: click. "
            "Install the reviewed GitHub/local COLEMAN wheel with its [cli] extra, "
            "for example uv pip install './coleman-VERSION-py3-none-any.whl[cli]'. "
            "The bare PyPI project named coleman has a different owner; see docs/core-installation.md."
        ) from exc


def path_type(click: Any) -> Any:
    """Return a Click parameter type that converts CLI paths to ``pathlib.Path``.

    Parameters
    ----------
    click : Any
        Lazily imported ``click`` module.

    Returns
    -------
    Any
        Configured ``click.Path(path_type=Path)`` parameter type.
    """
    return click.Path(path_type=Path)


def run_click_command(
    command: Any,
    *,
    argv: Sequence[str] | None = None,
    prog_name: str | None = None,
) -> Any:
    """Execute a Click command while preserving programmatic ``main(argv)`` semantics.

    Parameters
    ----------
    command : Any
        Click ``Command`` or ``Group`` instance to execute.
    argv : Sequence[str] | None, default=None
        Explicit argument vector, or ``None`` to read ``sys.argv[1:]``.
    prog_name : str | None, default=None
        Optional program name displayed in help and usage messages.

    Returns
    -------
    Any
        Return value produced by the executed Click command callback.

    Raises
    ------
    SystemExit
        Raised with exit code ``0`` on ``--help``, ``2`` on Click usage errors,
        or the Click exception's declared exit code. Normal command completion
        returns the command callback result without raising ``SystemExit(0)``.
    """
    click = load_click()
    args = list(sys.argv[1:]) if argv is None else list(argv)
    resolved_prog = prog_name or command.name or Path(sys.argv[0]).name
    try:
        with command.make_context(resolved_prog, args) as ctx:
            return command.invoke(ctx)
    except click.exceptions.Exit as exc:
        raise SystemExit(exc.exit_code) from None
    except click.exceptions.ClickException as exc:
        exc.show()
        raise SystemExit(exc.exit_code) from None
    except click.exceptions.Abort:
        raise SystemExit(1) from None
