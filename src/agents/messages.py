from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum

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
    @property
    def role(self) -> Role:
        return Role.ASSISTANT
    
@dataclass(frozen=True)
class ToolMessage(Message):
    tool_name: str

    @property
    def role(self) -> Role:
        return Role.TOOL