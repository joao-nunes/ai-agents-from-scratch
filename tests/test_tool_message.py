from dataclasses import FrozenInstanceError

import pytest

from agents.messages.messages import Role, ToolMessage


def test_tool_message_role():
    message = ToolMessage(
        tool_call_id="call_123",
        content="42",
    )

    assert message.role == Role.TOOL


def test_tool_message_content():
    message = ToolMessage(
        tool_call_id="call_123",
        content="Result",
    )

    assert message.tool_call_id == "call_123"
    assert message.content == "Result"
    assert message.is_error is False


def test_tool_message_error():
    message = ToolMessage(
        tool_call_id="call_123",
        content="Division by zero.",
        is_error=True,
    )

    assert message.tool_call_id == "call_123"
    assert message.content == "Division by zero."
    assert message.is_error is True


def test_tool_message_is_frozen():
    message = ToolMessage(
        tool_call_id="call_123",
        content="42",
    )

    with pytest.raises(FrozenInstanceError):
        message.content = "43"