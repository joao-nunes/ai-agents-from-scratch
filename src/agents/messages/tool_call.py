from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """A request from the assistant to execute a tool."""

    id: str
    name: str
    kwargs: dict[str, Any]