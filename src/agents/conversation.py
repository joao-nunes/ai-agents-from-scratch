from .messages.messages import (
    Message,
    SystemMessage,
    UserMessage,
    AssistantMessage,
)


class Conversation:
    def __init__(self, messages: list[Message] | None = None):
        self._messages = list(messages) if messages is not None else []

    def add_system_message(self, content: str) -> None:
        self.add_message(SystemMessage(content))

    def add_user_message(self, content: str) -> None:
        self.add_message(UserMessage(content))

    def add_assistant_message(self, content: str) -> None:
        self.add_message(AssistantMessage(content))

    def clear(self) -> None:
        self._messages.clear()
    
    def __iter__(self):
        return iter(self.messages)

    def __len__(self) -> int:
        return len(self.messages)
    
    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)
    
    def add_message(self, message: Message) -> None:
        self._messages.append(message)
    
    def __repr__(self) -> str:
        return f"Conversation(num_messages={len(self)})"
