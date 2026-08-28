import importlib
import sys


def test_agent_package_does_not_eagerly_build_graph() -> None:
    sys.modules.pop("agent.graph", None)
    import agent

    importlib.reload(agent)
    assert "agent.graph" not in sys.modules
