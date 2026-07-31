from langchain_openai import ChatOpenAI

class LLM():
    def __init__(self, model="gpt-5-nano"):
        self.llm = ChatOpenAI(
    model=model,
    # stream_usage=True,
    temperature=0,
    # max_tokens=None,
    # timeout=None,
    # reasoning_effort="low",
    # max_retries=2,
    # api_key="...",  # If you prefer to pass api key in directly
    # base_url="...",
    # organization="...",
    # other params...
)
    def invoke(self, messages):
        return self.llm.invoke(messages)
    