from langchain.tools import tool

from agentic_code_wizard.indexers.factory import IndexerFactory
from agentic_code_wizard.observability.logger import get_logger

logger = get_logger(__name__)


@tool
def search_codebase(query: str) -> str:
    """
    Search the codebase for relevant classes, functions or logic.
    Use this tool whenever you need to find code related to a question.
    """
    # logger.info(f"Tool called: search_codebase with query: {query}")
    chunks = IndexerFactory().indexer().retrieve(query, k=20)

    if not chunks:
        return "No relevant code found."

    # Format chunks into a readable string for the LLM
    results = []
    for chunk in chunks:
        results.append(
            f"File: {chunk['source']} (lines {chunk['start_line']}-{chunk['end_line']})\n"
            f"Type: {chunk['type']} — {chunk['name']}\n"
            f"Code:\n{chunk['content']}\n"
        )
    return "\n---\n".join(results)
