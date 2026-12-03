"""Mark portfolio integration tests as slow integration tests for release/v5 -> main."""

from pathlib import Path

import pytest

_ROOT = Path(__file__).parent.resolve()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply the integration marker only to tests under tests/portfolio_integration."""
    marker = pytest.mark.integration
    for item in items:
        if Path(item.path).resolve().is_relative_to(_ROOT):
            item.add_marker(marker)
