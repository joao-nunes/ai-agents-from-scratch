from agents.llm import BaseLLM
from agents.conversation import Conversation
from agents.messages import Message, AssistantMessage


from agents.llm import BaseLLM
from agents.conversation import Conversation
from agents.messages import AssistantMessage, UserMessage
from agents.messages.base import AgentAction
from agents.messages.final_answer import FinalAnswer
from agents.messages.tool_call import ToolCall
from agents.tools import ToolRegistry
from agents.messages import ToolMessage

class Agent:

    def __init__(self,llm: BaseLLM, tool_registry: ToolRegistry):
        self.llm = llm
        self.tool_registry = tool_registry

    def run(
        self,
        conversation: Conversation,
        user_input: str,
        max_iterations: int = 10,
    ) -> AssistantMessage:
        
        conversation.add_message(UserMessage(user_input))

        for _ in range(max_iterations):

            action = self._step(conversation)

            if isinstance(action, FinalAnswer):
                conversation.add_message(action.message)
                return action.message

            elif isinstance(action, ToolCall):
                tool = self.tool_registry.get(action.tool_name)
                result = tool.invoke(action.kwargs,)

                conversation.add_message(
                    ToolMessage(
                        tool_call_id=action.tool_call_id,
                        content=result,
                    )
                )
            else:
                raise RuntimeError(
                    f"Unknown AgentAction: {type(action).__name__}")
            
        raise RuntimeError("Agent exceeded maximum iterations.")
    
    def _step(
        self,
        conversation: Conversation,
    ) -> AgentAction:
        return self.llm.chat(
            messages=conversation.messages,
            tools=self.tool_registry.tool_definitions(),
)