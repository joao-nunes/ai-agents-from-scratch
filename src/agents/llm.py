from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from abc import ABC, abstractmethod
from langchain_core.messages import (
    HumanMessage as LCHumanMessage,
    AIMessage as LCAIMessage,
    SystemMessage as LCSystemMessage,
)
from agents.messages import Message, UserMessage, AssistantMessage, SystemMessage
from agents.actions.base import AgentAction
from agents.tools import ToolDefinition
from agents.actions.final_answer import FinalAnswer

class BaseLLM(ABC):

    @abstractmethod
    def chat(
        self,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AgentAction:
        ...


class OpenAILLM(BaseLLM):
    ...

    def chat(
        self,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AgentAction:

        langchain_messages = [
            self._convert_message(message)
            for message in messages
        ]

        response = self.llm.invoke(langchain_messages)

        return FinalAnswer(
            AssistantMessage(content=response.content)
        )
    
    def _convert_message(self, message: Message,) -> BaseMessage:
        if isinstance(message, UserMessage):
            return LCHumanMessage(content=message.content)

        if isinstance(message, AssistantMessage):
            return LCAIMessage(content=message.content)

        if isinstance(message, SystemMessage):
            return LCSystemMessage(content=message.content)

        raise ValueError(...)
        
    