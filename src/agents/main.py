from src.agents.llm import LLM
from dotenv import load_dotenv

load_dotenv()

def main():
    llm = LLM(model="gpt-5-nano")
    messages = "Hello!"
    print(llm.invoke(messages))


if __name__ == "__main__":
    main()
