from agents.conversation import Conversation
from agents.messages.messages import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)


def test_empty_conversation():
    conversation = Conversation()

    assert len(conversation) == 0
    assert list(conversation) == []


def test_add_system_message():
    conversation = Conversation()

    conversation.add_system_message(
        "You are a helpful assistant."
    )

    assert len(conversation) == 1

    message = conversation.messages[0]

    assert isinstance(message, SystemMessage)
    assert message.content == "You are a helpful assistant."


def test_add_user_message():
    conversation = Conversation()

    conversation.add_user_message(
        "Hello!"
    )

    assert len(conversation) == 1

    message = conversation.messages[0]

    assert isinstance(message, UserMessage)
    assert message.content == "Hello!"


def test_add_message():
    conversation = Conversation()

    assistant = AssistantMessage(
        content="Hi!"
    )

    conversation.add_message(
        assistant
    )

    assert len(conversation) == 1
    assert conversation.messages[0] is assistant


def test_add_tool_message():
    conversation = Conversation()

    tool_message = ToolMessage(
        tool_call_id="call_123",
        content="42",
    )

    conversation.add_message(
        tool_message
    )

    assert len(conversation) == 1

    message = conversation.messages[0]

    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call_123"
    assert message.content == "42"
    assert message.is_error is False


def test_clear():
    conversation = Conversation()

    conversation.add_system_message("System")
    conversation.add_user_message("User")
    conversation.add_message(
        AssistantMessage(content="Assistant")
    )

    assert len(conversation) == 3

    conversation.clear()

    assert len(conversation) == 0
    assert list(conversation) == []


def test_iteration_preserves_order():
    conversation = Conversation()

    conversation.add_system_message("System")
    conversation.add_user_message("User")

    assistant = AssistantMessage(
        content="Assistant"
    )

    conversation.add_message(
        assistant
    )

    messages = list(conversation)

    assert len(messages) == 3

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], UserMessage)
    assert isinstance(messages[2], AssistantMessage)


def test_messages_property_returns_messages():
    conversation = Conversation()

    conversation.add_user_message("Hello")

    messages = conversation.messages

    assert len(messages) == 1
    assert isinstance(messages[0], UserMessage)