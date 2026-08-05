import pytest

from agents.agent import Agent
from agents.conversation import Conversation
from agents.llm import BaseLLM
from agents.messages.messages import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
)
from agents.tools import (
    BaseTool,
    ToolDefinition,
    ToolRegistry,
)


class FakeLLM(BaseLLM):
    def __init__(self, responses):
        self._responses = list(responses)
        self.messages_received = None
        self.tools_received = None

    def chat(self, messages, tools):
        self.messages_received = messages
        self.tools_received = tools
        return self._responses.pop(0)


class FakeTool(BaseTool):

    @property
    def name(self):
        return "fake"

    @property
    def description(self):
        return "Fake tool"

    @property
    def definition(self):
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Fake input",
                    }
                },
                "required": ["query"],
            },
        )

    def invoke(self, kwargs):
        return f"Result: {kwargs['query']}"


class FailingTool(BaseTool):

    @property
    def name(self):
        return "fail"

    @property
    def description(self):
        return "Always fails"

    @property
    def definition(self):
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        )

    def invoke(self, kwargs):
        raise RuntimeError("Boom!")


def test_run_adds_user_and_assistant_messages():

    conversation = Conversation()

    llm = FakeLLM([
        AssistantMessage(content="Hello!")
    ])

    agent = Agent(
        llm,
        ToolRegistry(),
    )

    response = agent.run(
        conversation,
        "Hi",
    )

    assert response.content == "Hello!"
    assert len(conversation) == 2
    assert conversation.messages[0].content == "Hi"
    assert conversation.messages[1].content == "Hello!"


def test_agent_passes_messages_and_tools_to_llm():

    conversation = Conversation()

    registry = ToolRegistry(
        FakeTool(),
    )

    llm = FakeLLM([
        AssistantMessage(content="Done")
    ])

    agent = Agent(
        llm,
        registry,
    )

    agent.run(
        conversation,
        "Hello",
    )

    assert llm.messages_received == tuple(conversation.messages[:-1])
    assert llm.tools_received == registry.tool_definitions()


def test_single_tool_call():

    conversation = Conversation()

    llm = FakeLLM([
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="1",
                    name="fake",
                    kwargs={
                        "query": "abc",
                    },
                ),
            ),
        ),
        AssistantMessage(
            content="Finished",
        ),
    ])

    registry = ToolRegistry(
        FakeTool(),
    )

    agent = Agent(
        llm,
        registry,
    )

    response = agent.run(
        conversation,
        "Run",
    )

    assert response.content == "Finished"

    tool_messages = [
        m
        for m in conversation
        if isinstance(m, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].content == "Result: abc"
    assert not tool_messages[0].is_error


def test_multiple_tool_calls():

    conversation = Conversation()

    llm = FakeLLM([
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="1",
                    name="fake",
                    kwargs={"query": "one"},
                ),
                ToolCall(
                    id="2",
                    name="fake",
                    kwargs={"query": "two"},
                ),
            ),
        ),
        AssistantMessage(
            content="Done",
        ),
    ])

    agent = Agent(
        llm,
        ToolRegistry(
            FakeTool(),
        ),
    )

    agent.run(
        conversation,
        "Go",
    )

    tool_messages = [
        m
        for m in conversation
        if isinstance(m, ToolMessage)
    ]

    assert len(tool_messages) == 2
    assert tool_messages[0].content == "Result: one"
    assert tool_messages[1].content == "Result: two"


def test_tool_error_becomes_tool_message():

    conversation = Conversation()

    llm = FakeLLM([
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="1",
                    name="fail",
                    kwargs={},
                ),
            ),
        ),
        AssistantMessage(
            content="Recovered",
        ),
    ])

    agent = Agent(
        llm,
        ToolRegistry(
            FailingTool(),
        ),
    )

    response = agent.run(
        conversation,
        "Run",
    )

    assert response.content == "Recovered"

    tool_message = next(
        m
        for m in conversation
        if isinstance(m, ToolMessage)
    )

    assert tool_message.is_error
    assert tool_message.content == "Boom!"


def test_unknown_tool_becomes_error_message():

    conversation = Conversation()

    llm = FakeLLM([
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="1",
                    name="missing",
                    kwargs={},
                ),
            ),
        ),
        AssistantMessage(
            content="Recovered",
        ),
    ])

    agent = Agent(
        llm,
        ToolRegistry(),
    )

    agent.run(
        conversation,
        "Run",
    )

    tool_message = next(
        m
        for m in conversation
        if isinstance(m, ToolMessage)
    )

    assert tool_message.is_error


def test_max_iterations():

    conversation = Conversation()

    llm = FakeLLM([
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="1",
                    name="fake",
                    kwargs={"query": "a"},
                ),
            ),
        ),
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="2",
                    name="fake",
                    kwargs={"query": "b"},
                ),
            ),
        ),
        AssistantMessage(
            tool_calls=(
                ToolCall(
                    id="3",
                    name="fake",
                    kwargs={"query": "c"},
                ),
            ),
        ),
    ])

    agent = Agent(
        llm,
        ToolRegistry(
            FakeTool(),
        ),
    )

    with pytest.raises(RuntimeError):
        agent.run(
            conversation,
            "Loop",
            max_iterations=3,
        )