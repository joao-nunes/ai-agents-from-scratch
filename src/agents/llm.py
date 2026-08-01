from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from abc import ABC, abstractmethod
from langchain_core.messages import (
    HumanMessage as LCHumanMessage,
    AIMessage as LCAIMessage,
    SystemMessage as LCSystemMessage,
    ToolMessage as LCToolMessage
)
from agents.messages import (Message, 
                             UserMessage, 
                             AssistantMessage, 
                             SystemMessage,
                             ToolMessage)
from agents.actions.base import AgentAction
from agents.tools import ToolDefinition
from agents.actions.final_answer import FinalAnswer
from agents.actions.tool_call import ToolCall


class BaseLLM(ABC):

    @abstractmethod
    def chat(
        self,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AgentAction:
        ...


class OpenAILLM(BaseLLM):
    
    def __init__(self, llm):

        self.llm = llm

    def chat(
        self,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AgentAction:

        langchain_messages = [
            self._convert_message(message)
            for message in messages
        ]


        bound_llm = self.llm.bind_tools(
        [
            self._convert_tool(tool)
            for tool in tools
        ]
        )
        response = bound_llm.invoke(langchain_messages)


        if response.tool_calls:
            return self._convert_tool_call(
                response.tool_calls[0]
                )
        else:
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
        
        if isinstance(message, ToolMessage):
            return LCToolMessage(
                content=message.content,
                tool_call_id=message.tool_name,
            )

        raise TypeError(
            f"Unsupported message type: {type(message)}"
        )
    
    def _convert_tool(
        self,
        tool: ToolDefinition,
    )->dict:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
    
    def _convert_tool_call(
        self,
        tool_call: dict,
    ) -> ToolCall:

        arguments = tool_call["args"]

        if len(arguments) != 1:
            raise ValueError(
                "Exactly one tool argument is currently supported."
            )

        tool_input = next(iter(arguments.values()))

        return ToolCall(
            tool_name=tool_call["name"],
            tool_input=str(tool_input),
        ) 
    