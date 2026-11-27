from agentic_code_wizard.config import config
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI


def get_chat_llm():
    provider = config["llm_provider"]

    if provider == "google":
        return get_google_llm()
    elif provider == "openai":
        return get_openai_llm()

def get_openai_llm():
    model = config["openai_llm"]["model"]
    return ChatOpenAI(model=model)


def get_google_llm():
    model = config["google_gemini_llm"]["model"]
    return ChatGoogleGenerativeAI(model=model)
