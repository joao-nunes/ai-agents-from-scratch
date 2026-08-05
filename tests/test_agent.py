from agents.agent import Agent
from agents.conversation import Conversation
from agents.messages import (
    UserMessage,
    AssistantMessage,
    ToolMessage
)
from agents.llm import BaseLLM
from agents.tools import ToolRegistry, BaseTool
from agents.messages.final_answer import FinalAnswer
from agents.messages.tool_call import ToolCall

from agents.tools.base import ToolDefinition
import pytest


class FakeLLM(BaseLLM):
    def __init__(self, actions):
        self.actions = list(actions)
        self.messages_received = None
        self.tools_received = None

    def chat(self, messages, tools):
        self.messages_received = messages
        self.tools_received = tools
        return self.actions.pop(0)
    

class FakeTool(BaseTool):

    @property
    def name(self) -> str:
        return "fake"

    @property
    def description(self) -> str:
        return "Fake tool"

    @property
    def definition(self) -> ToolDefinition:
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

    def invoke(self, kwargs: dict) -> str:
        return f"Result: {kwargs['query']}"

def test_run_adds_user_message():
    conversation = Conversation()

    llm = FakeLLM([
        FinalAnswer(
            AssistantMessage("Hello!")
        )
    ])

    registry = ToolRegistry()

    agent = Agent(llm, registry)

    agent.run(conversation, "Hi")

    assert len(conversation) == 2
    assert isinstance(conversation.messages[0], UserMessage)
    assert conversation.messages[0].content == "Hi"


def test_run_returns_final_answer():
    conversation = Conversation()

    answer = AssistantMessage("Hello!")

    llm = FakeLLM([
        FinalAnswer(answer)
    ])

    agent = Agent(
        llm,
        ToolRegistry(),
    )

    result = agent.run(
        conversation,
        "Hi",
    )

    assert result == answer
    assert conversation.messages[-1] == answer


def test_step_passes_messages_and_tools_to_llm():
    conversation = Conversation()

    conversation.add_user_message("Hello")

    registry = ToolRegistry()

    llm = FakeLLM([
        FinalAnswer(
            AssistantMessage("Done")
        )
    ])

    agent = Agent(
        llm,
        registry,
    )

    agent._step(conversation)

    assert llm.messages_received == conversation.messages
    assert llm.tools_received == registry.tool_definitions()


def test_tool_call_executes_tool():
    conversation = Conversation()

    registry = ToolRegistry(FakeTool())

    llm = FakeLLM([
        ToolCall(
            tool_name="fake",
            kwargs={"query": "abc"},
        ),
        FinalAnswer(
            AssistantMessage("Finished")
        ),
    ])

    agent = Agent(
        llm,
        registry,
    )

    result = agent.run(
        conversation,
        "Run tool",
    )

    assert result.content == "Finished"

    tool_messages = [
        m
        for m in conversation.messages
        if isinstance(m, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].content == "Result: abc"


def test_multiple_tool_calls_before_final_answer():
    conversation = Conversation()

    registry = ToolRegistry(
        FakeTool(),
    )

    llm = FakeLLM([
        ToolCall(
            tool_name="fake",
            kwargs={"query": "one"},
        ),
        ToolCall(
            tool_name="fake",
            kwargs={"query": "two"},
        ),
        FinalAnswer(
            AssistantMessage("Done")
        ),
    ])

    agent = Agent(
        llm,
        registry,
    )

    agent.run(
        conversation,
        "Go",
    )

    tool_messages = [
        m
        for m in conversation.messages
        if isinstance(m, ToolMessage)
    ]

    assert len(tool_messages) == 2
    assert tool_messages[0].content == "Result: one"
    assert tool_messages[1].content == "Result: two"


def test_run_raises_after_max_iterations():
    conversation = Conversation()

    registry = ToolRegistry(
        FakeTool(),
    )

    llm = FakeLLM([
        ToolCall(
            tool_name="fake",
            kwargs={"query": "a"},
        ),
        ToolCall(
            tool_name="fake",
            kwargs={"query": "b"},
        ),
        ToolCall(
            tool_name="fake",
            kwargs={"query": "c"},
        ),
    ])

    agent = Agent(
        llm,
        registry,
    )

    with pytest.raises(RuntimeError):
        agent.run(
            conversation,
            "Loop",
            max_iterations=3,
        )