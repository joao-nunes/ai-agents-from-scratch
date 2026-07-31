from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from abc import ABC, abstractmethod
from langchain_core.messages import (
    HumanMessage as LCHumanMessage,
    AIMessage as LCAIMessage,
    SystemMessage as LCSystemMessage,
)
from agents.messages import UserMessage, AssistantMessage, SystemMessage


class BaseLLM(ABC):
    @abstractmethod
    def chat(messages):
        ...

class OpenAILLM():
    def __init__(self, model="gpt-5-nano"):
        self.llm = ChatOpenAI(
            model=model,
            temperature=0,
        )

    def chat(self, messages: list[BaseMessage]):

        langchain_messages = [
        self._convert_message(m)
        for m in messages
    ]
        response = self.llm.invoke(langchain_messages)
        
        return SystemMessage(response.content)
    
    def _convert_message(self, message):
        if isinstance(message, UserMessage):
            return LCHumanMessage(content=message.content)

        if isinstance(message, AssistantMessage):
            return LCAIMessage(content=message.content)

        if isinstance(message, SystemMessage):
            return LCSystemMessage(content=message.content)

        raise ValueError(...)
        
    