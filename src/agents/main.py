import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agents.agent import Agent
from agents.conversation import Conversation
from agents.llm import OpenAILLM
from agents.tools import CalculatorTool, ToolRegistry


def main() -> None:
    load_dotenv()

    llm = OpenAILLM(
        ChatOpenAI(
            model="gpt-4.1-mini",
            temperature=0,
            api_key=os.environ["OPENAI_API_KEY"],
        )
    )

    registry = ToolRegistry(
        CalculatorTool(),
    )

    agent = Agent(
        llm=llm,
        tool_registry=registry,
    )

    conversation = Conversation()

    conversation.add_system_message(
        (
            "You are a helpful assistant. "
            "When a calculation is required, always use the calculator tool "
            "instead of doing the math yourself."
        )
    )

    print("=== Agents from Scratch ===")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            response = agent.run(
                conversation=conversation,
                user_input=user_input,
            )

            print(f"\nAssistant: {response.content}\n")

        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()