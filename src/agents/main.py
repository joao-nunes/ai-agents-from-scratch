from agents.llm import OpenAILLM
from agents.messages import UserMessage
from dotenv import load_dotenv

load_dotenv()

def main():
    llm = OpenAILLM(model="gpt-5-nano")
    messages = [
        UserMessage(content="Hello!")
    ]
    response = llm.chat(messages)
    print(response.content)


if __name__ == "__main__":
    main()
