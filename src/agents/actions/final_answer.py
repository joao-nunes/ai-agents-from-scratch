
from dataclasses import dataclass
from agents.messages import AssistantMessage
from agents.actions.base import AgentAction


@dataclass(frozen=True)
class FinalAnswer(AgentAction):
    message: AssistantMessage