import chromadb
from rich.console import Console
from dotenv import load_dotenv

from agentic_code_wizard.observability.logger import get_logger

load_dotenv()
console = Console()
logger = get_logger(__name__)


def show_semantic_index(collection: chromadb.Collection) -> None:
    """Display all documents stored in the ChromaDB collection."""
    results = collection.get(include=["documents", "metadatas", "embeddings"])
    console.print(f"\n[bold]Semantic Index — {collection.count()} chunks[/bold]\n")

    for i, (doc, meta, emb) in enumerate(zip(
            results["documents"],
            results["metadatas"],
            results["embeddings"]
    )):
        console.print(f"[bold cyan]── Chunk {i + 1} ──────────────────────────[/bold cyan]")
        console.print(f"  File     : {meta['source']}")
        console.print(f"  Name     : {meta['name']} ({meta['type']})")
        console.print(f"  Lines    : {meta['start_line']} - {meta['end_line']}")
        console.print(f"  Embedding: [{', '.join(f'{v:.4f}' for v in emb[:5])}...] ({len(emb)} dims)")
        console.print(f"  Code     :\n[dim]{doc[:300]}[/dim]\n")
