from agents.llm import BaseLLM
from agents.conversation import Conversation
from agents.messages import Message, AssistantMessage


class Agent:
    def __init__(self,llm: BaseLLM):
        self.llm = llm
    
    def step(self, conversation: Conversation, incoming_message: Message)-> AssistantMessage: 
        conversation.add_message(incoming_message)
        response = self.llm.chat(conversation.messages)
        conversation.add_message(response)
        return response