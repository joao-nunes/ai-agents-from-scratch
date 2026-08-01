from dataclasses import dataclass
from agents.actions.base import AgentAction
from typing import Any


@dataclass(frozen=True)
class ToolCall(AgentAction):
    tool_name: str
    arguments: dict[str, Any]
