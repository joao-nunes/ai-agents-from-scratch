from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum

from agents.messages.tool_call import ToolCall

class Role(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

@dataclass(frozen=True)
class Message(ABC):
    content: str

    @property
    @abstractmethod
    def role(self) -> Role:
        ...

@dataclass(frozen=True)
class SystemMessage(Message):
    @property
    def role(self) -> Role:
        return Role.SYSTEM


@dataclass(frozen=True)
class UserMessage(Message):
    @property
    def role(self) -> Role:
        return Role.USER


@dataclass(frozen=True)
class AssistantMessage(Message):
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)

    @property
    def role(self) -> Role:
        return Role.ASSISTANT
    
    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@dataclass(frozen=True)
class ToolMessage(Message):
    tool_call_id: str
    content: str
    is_error: bool = False

    @property
    def role(self) -> Role:
        return Role.TOOL