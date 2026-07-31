from agents.conversation import Conversation
from agents.messages import (
    UserMessage,
    AssistantMessage,
    SystemMessage,
)


def test_new_conversation_is_empty():
    conversation = Conversation()

    assert len(conversation) == 0
    assert conversation.messages == ()


def test_add_user_message():
    conversation = Conversation()

    conversation.add_user_message("Hello!")

    assert len(conversation) == 1
    assert isinstance(conversation.messages[0], UserMessage)
    assert conversation.messages[0].content == "Hello!"


def test_add_assistant_message():
    conversation = Conversation()

    conversation.add_assistant_message("Hi!")

    assert len(conversation) == 1
    assert isinstance(conversation.messages[0], AssistantMessage)
    assert conversation.messages[0].content == "Hi!"


def test_add_system_message():
    conversation = Conversation()

    conversation.add_system_message("You are a helpful assistant.")

    assert len(conversation) == 1
    assert isinstance(conversation.messages[0], SystemMessage)
    assert conversation.messages[0].content == "You are a helpful assistant."


def test_messages_are_added_in_order():
    conversation = Conversation()

    conversation.add_system_message("System")
    conversation.add_user_message("Hello")
    conversation.add_assistant_message("Hi!")

    assert len(conversation) == 3

    assert isinstance(conversation.messages[0], SystemMessage)
    assert isinstance(conversation.messages[1], UserMessage)
    assert isinstance(conversation.messages[2], AssistantMessage)


def test_clear_removes_all_messages():
    conversation = Conversation()

    conversation.add_user_message("Hello")
    conversation.add_assistant_message("Hi!")

    conversation.clear()

    assert len(conversation) == 0
    assert conversation.messages == ()


def test_can_iterate_over_conversation():
    conversation = Conversation()

    conversation.add_user_message("One")
    conversation.add_assistant_message("Two")

    messages = list(conversation)

    assert len(messages) == 2
    assert messages[0].content == "One"
    assert messages[1].content == "Two"


def test_add_message_accepts_existing_message():
    conversation = Conversation()

    message = UserMessage("Hello")

    conversation.add_message(message)

    assert len(conversation) == 1
    assert conversation.messages[0] is message

def test_constructor_copies_messages():
    messages = [UserMessage("Hello")]

    conversation = Conversation(messages)

    messages.append(UserMessage("Oops"))

    assert len(conversation) == 1