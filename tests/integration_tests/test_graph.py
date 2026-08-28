import pytest

pytestmark = pytest.mark.skip(
    reason="Live graph integration requires an explicitly configured Qwen API.",
)


def test_live_graph_requires_configuration() -> None:
    """Document the intentionally opt-in live integration boundary."""
