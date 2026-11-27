from functools import lru_cache

from agentic_code_wizard.config import config
from langchain_huggingface import HuggingFaceEmbeddings

@lru_cache(maxsize=None)
def get_embedder() -> HuggingFaceEmbeddings:
    # Cached: loading the model from disk is expensive and the instance is stateless
    # provider = config["embeddings"]["provider"]
    model = config["embeddings"]["model"]

    embeddings = HuggingFaceEmbeddings(model_name=model)
    return embeddings