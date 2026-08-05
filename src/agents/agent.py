from agents.llm import BaseLLM
from agents.conversation import Conversation

from agents.llm import BaseLLM
from agents.conversation import Conversation
from agents.messages import AssistantMessage, ToolMessage
from agents.tools import ToolRegistry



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

                try:
                    tool = self.tool_registry.get(tool_call.name)

                    result = tool.invoke(tool_call.kwargs)

                except Exception as e:
                    result = f"Error: {type(e).__name__}: {e}"

                conversation.add_message(
                    ToolMessage(
                        tool_call_id=tool_call.id,
                        content=result,
                    )
                )

        raise RuntimeError(
            f"Maximum number of agent iterations ({max_iterations}) exceeded."
        )