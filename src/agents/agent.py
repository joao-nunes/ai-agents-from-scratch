from agents.llm import BaseLLM
from agents.conversation import Conversation

from agents.llm import BaseLLM
from agents.conversation import Conversation
from agents.messages.messages import AssistantMessage, ToolMessage
from agents.tools import ToolRegistry
from agents.messages.tool_call import ToolCall


class Agent:
    def __init__(
        self,
        llm: BaseLLM,
        tool_registry: ToolRegistry,
    ):
        self.llm = llm
        self.tool_registry = tool_registry

    def run(
        self,
        conversation: Conversation,
        user_input: str,
        max_iterations: int = 10,
    ) -> AssistantMessage:
        conversation.add_user_message(user_input)

        for _ in range(max_iterations):

            assistant = self.llm.chat(
                messages=tuple(conversation),
                tools=self.tool_registry.tool_definitions(),
            )

            conversation.add_message(assistant)

            if not assistant.tool_calls:
                return assistant

            for tool_call in assistant.tool_calls:
                conversation.add_message(
                    self._execute_tool(tool_call)
                )

        raise RuntimeError(
            f"Maximum number of agent iterations ({max_iterations}) exceeded."
        )

    def _execute_tool(
        self,
        tool_call: ToolCall,
    ) -> ToolMessage:

        try:
            tool = self.tool_registry.get(tool_call.name)

            content = tool.invoke(tool_call.kwargs)
            is_error = False

        except Exception as e:
            content = str(e)
            is_error = True

        return ToolMessage(
            tool_call_id=tool_call.id,
            content=content,
            is_error=is_error,
        )