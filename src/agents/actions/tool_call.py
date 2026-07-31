from dataclasses import dataclass
from agents.actions.base import AgentAction


@dataclass(frozen=True)
class ToolCall(AgentAction):
    tool_name: str
    tool_input: str
