from dataclasses import FrozenInstanceError

import pytest

from agents.messages import Message, ToolMessage
from agents.messages import Role


def test_tool_message_is_a_message():
    message = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    assert isinstance(message, Message)


def test_tool_message_has_tool_role():
    message = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    assert message.role == Role.TOOL


def test_tool_message_stores_content():
    message = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    assert message.content == "4"


def test_tool_message_stores_tool_name():
    message = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    assert message.tool_name == "calculator"


def test_tool_message_is_immutable():
    message = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    with pytest.raises(FrozenInstanceError):
        message.content = "5"

    with pytest.raises(FrozenInstanceError):
        message.tool_name = "search"


def test_tool_messages_with_same_data_are_equal():
    message1 = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    message2 = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    assert message1 == message2


def test_tool_messages_with_different_data_are_not_equal():
    message1 = ToolMessage(
        content="4",
        tool_name="calculator",
    )

    message2 = ToolMessage(
        content="5",
        tool_name="calculator",
    )

    assert message1 != message2