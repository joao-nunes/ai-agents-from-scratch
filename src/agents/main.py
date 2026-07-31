from agents.llm import OpenAILLM
from agents.messages import UserMessage
from dotenv import load_dotenv

load_dotenv()

def main():
    llm = OpenAILLM(model="gpt-5-nano")
    messages = [
        UserMessage(content="Hello!")
    ]
    max_iterations = 10
    for _ in range(max_iterations):
        action = llm.chat(
            conversation.messages,
            registry.tool_definitions(),
        )

        if isinstance(action, FinalAnswer):
            ...

        elif isinstance(action, ToolCall):
            ...


if __name__ == "__main__":
    main()
