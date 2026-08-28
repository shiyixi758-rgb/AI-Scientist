"""AgentForPaper package.

The compiled graph is loaded lazily so utility modules can be imported without
requiring an LLM API key.
"""

from typing import Any

__all__ = ["graph"]


def __getattr__(name: str) -> Any:
    if name == "graph":
        from agent.graph import graph

        return graph
    raise AttributeError(name)
