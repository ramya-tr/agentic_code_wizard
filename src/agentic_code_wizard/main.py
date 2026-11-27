from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.prompt import Prompt
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import asyncio
from agentic_code_wizard.agent.factory import build_agent
from agentic_code_wizard.memory.session import get_current_session
from agentic_code_wizard.memory.short_term import get_checkpointer_db_path
from agentic_code_wizard.indexers.get_indexer import show_semantic_index
from agentic_code_wizard.llm.embedder import get_embedder
from agentic_code_wizard.llm.chat_llm import get_chat_llm
from agentic_code_wizard.observability.logger import get_logger
from agentic_code_wizard.agent.orchestrator import handle_query
from agentic_code_wizard.indexers.factory import IndexerFactory

# Load .env before anything else
load_dotenv()
console = Console()
logger = get_logger(__name__)
indexer = IndexerFactory().indexer()

APPROVE_INPUTS = {"approve", "a", "yes", "y"}
REJECT_INPUTS = {"reject", "r", "no", "n"}


def ask_approval(action: dict) -> str:
    """Show a pending write/edit/delete tool call and ask the user to approve or reject it."""
    console.print("\n[bold yellow]Approval required[/bold yellow]")
    console.print(f"  Tool: [bold]{action['name']}[/bold]")
    for arg, value in action["args"].items():
        text = str(value)
        if len(text) > 300:
            text = text[:300] + "..."
        console.print(f"  {arg}: {text}")

    return Prompt.ask("Approve this action?", choices=["approve", "reject"], default="reject")

    # cleaned = human_response.strip().lower()
    #
    # if cleaned in APPROVE_INPUTS:
    #     return "approve"
    # elif cleaned in REJECT_INPUTS:
    #     return "reject"
    # else:
    #     return cleaned


async def initialize(checkpointer):
    """Bootstrap LLM, embedder, index, MCP tools, and session before the REPL starts."""
    llm = get_chat_llm()
    embedder = get_embedder()
    session_id = get_current_session()
    # console.print(f"[dim]LLM: {config['llm']['provider']} / {config['llm']['model']}[/dim]")
    # console.print(f"[dim]Embedder: {config['embeddings']['provider']} / {config['embeddings']['model']}[/dim]")

    repo_path = str(Path.cwd())
    index = indexer.get_indexer(repo_path)
    console.print(f"[green]✓ Ready — {index.count()} chunks indexed[/green]\n")

    agent = await build_agent(checkpointer)
    return llm, embedder, index, agent, session_id


async def _run_async():
    logger.info("Starting Agentic Code Wizard")
    console.print("\n[bold blue]Agentic Code Wizard[/bold blue] — RAG-powered code assistant")

    async with AsyncSqliteSaver.from_conn_string(get_checkpointer_db_path()) as checkpointer:
        llm, embedder, index, agent, session_id = await initialize(checkpointer)
        console.print("Type [bold]'/exit'[/bold] to quit")
        console.print("Type [bold]'/ask'[/bold] /ask What is orchestrator.py used for ?\n")

        while True:
            user_input = Prompt.ask("[bold green]>[/bold green]")

            if not user_input.strip():
                continue

            if user_input.lower() in ("/exit", "/quit"):
                logger.info("Shutting down")
                console.print("[dim]Goodbye![/dim]")
                break

            elif user_input.startswith("/ask "):
                question = user_input.removeprefix("/ask ").strip()
                logger.info(f"Ask command received: {question}")
                console.print(f"[dim]Searching for: {question}...[/dim]")
                response = await handle_query(agent, question, session_id, ask_approval)

                console.print(response)

            elif user_input == "/show_semantic_index":
                logger.info("Showing semantic index")
                show_semantic_index(index)

            else:
                # logger.warning(f"Unknown command received: {user_input}")
                # logger.warning("Unknown command. Try:[/ask]")
                console.print(f"Unknown command received: {user_input}")
                # console.print("  [bold]show_semantic_index[/bold]  — show all chunks in the semantic index")


def run():
    asyncio.run(_run_async())


if __name__ == "__main__":
    run()
