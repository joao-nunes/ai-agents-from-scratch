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
from agents.tools import ToolDefinition

from agents.messages.tool_call import ToolCall


from abc import ABC, abstractmethod

from agents.messages import (
    AssistantMessage,
    Message,
)
from agents.tools import ToolDefinition


class BaseLLM(ABC):

    @abstractmethod
    def chat(
        self,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AssistantMessage:
        """
        Generate the next assistant message given the current conversation.

        The returned AssistantMessage may:
        - contain plain text,
        - request one or more tool calls,
        - or both.
        """
        ...



class OpenAILLM(BaseLLM):

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def chat(
        self,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> AssistantMessage:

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

        return AssistantMessage(
            content=response.content or "",
            tool_calls=tuple(
                self._convert_tool_call(tool_call)
                for tool_call in response.tool_calls
            ),
        )

    def _convert_message(
        self,
        message: Message,
    ) -> BaseMessage:

        if isinstance(message, UserMessage):
            return LCHumanMessage(
                content=message.content
            )

        if isinstance(message, AssistantMessage):
            return LCAIMessage(
                content=message.content,
                tool_calls=[
                    {
                        "id": tool_call.id,
                        "name": tool_call.name,
                        "args": tool_call.kwargs,
                    }
                    for tool_call in message.tool_calls
                ],
            )

        if isinstance(message, SystemMessage):
            return LCSystemMessage(
                content=message.content
            )

        if isinstance(message, ToolMessage):
            return LCToolMessage(
                content=message.content,
                tool_call_id=message.tool_call_id,
            )

        raise TypeError(
            f"Unsupported message type: {type(message)}"
        )

    def _convert_tool(
        self,
        tool: ToolDefinition,
    ) -> dict:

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

        return ToolCall(
            id=tool_call["id"],
            name=tool_call["name"],
            kwargs=tool_call["args"],
        )
    