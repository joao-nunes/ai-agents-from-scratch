from src.agents.agent import Agent
from src.agents.conversation import Conversation
from src.agents.messages import (
    UserMessage,
    AssistantMessage,
)
from agents.llm import BaseLLM


class FakeLLM(BaseLLM):
    def chat(self, messages):
        return AssistantMessage("Hello, human!")
    

def test_agent_returns_assistant_message():
    llm = FakeLLM()
    agent = Agent(llm)
    conversation = Conversation()

    response = agent.step(
        conversation,
        UserMessage("Hello!")
    )

    assert isinstance(response, AssistantMessage)
    assert response.content == "Hello, human!"


def test_agent_adds_user_message():
    llm = FakeLLM()
    agent = Agent(llm)
    conversation = Conversation()

    agent.step(
        conversation,
        UserMessage("Hello!")
    )

    assert len(conversation) == 2
    assert isinstance(conversation.messages[0], UserMessage)
    assert conversation.messages[0].content == "Hello!"


def test_agent_adds_assistant_message():
    llm = FakeLLM()
    agent = Agent(llm)
    conversation = Conversation()

    agent.step(
        conversation,
        UserMessage("Hello!")
    )

    assert isinstance(
        conversation.messages[1],
        AssistantMessage,
    )

    assert conversation.messages[1].content == "Hello, human!"


def test_agent_preserves_conversation_order():
    llm = FakeLLM()
    agent = Agent(llm)
    conversation = Conversation()

    agent.step(
        conversation,
        UserMessage("Hello!")
    )

    assert [
        type(message).__name__
        for message in conversation
    ] == [
        "UserMessage",
        "AssistantMessage",
    ]


class SpyLLM(BaseLLM):
    def __init__(self):
        self.received_messages = None

    def chat(self, messages):
        self.received_messages = messages
        return AssistantMessage("Hi!")
    
def test_agent_passes_conversation_to_llm():
    llm = SpyLLM()
    agent = Agent(llm)
    conversation = Conversation()

    conversation.add_system_message(
        "You are a helpful assistant."
    )

    agent.step(
        conversation,
        UserMessage("Hello!")
    )

    assert len(llm.received_messages) == 2

    assert llm.received_messages[0].content == (
        "You are a helpful assistant."
    )

    assert llm.received_messages[1].content == "Hello!"