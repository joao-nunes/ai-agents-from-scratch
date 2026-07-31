from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum

class Role(Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"

@dataclass
class Message(ABC):
    content: str

    @property
    @abstractmethod
    def role(self) -> Role:
        ...

@dataclass
class SystemMessage(Message):
    @property
    def role(self) -> Role:
        return Role.SYSTEM


@dataclass
class UserMessage(Message):
    @property
    def role(self) -> Role:
        return Role.USER


@dataclass
class AssistantMessage(Message):
    @property
    def role(self) -> Role:
        return Role.ASSISTANT