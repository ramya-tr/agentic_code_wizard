from agentic_code_wizard.indexers.abstract_indexer import Indexer
import chromadb

from agentic_code_wizard.config import config
from agentic_code_wizard.indexers.parser import parse_file, get_all_files_in_path
from agentic_code_wizard.llm.embedder import get_embedder
from agentic_code_wizard.observability.logger import get_logger

logger = get_logger(__name__)

# Chunks embedded and upserted per call; keeps each Chroma write well under its batch limit
EMBED_BATCH_SIZE = 100


class Chroma(Indexer):
    def __init__(self):
        chroma_client = chromadb.PersistentClient(path=config["chromadb"]["persist_dir"])
        self.collection = chroma_client.get_or_create_collection(name=config["chromadb"]["collection_name"])
        self.embedder = get_embedder()

    def get_indexer(self, repo_path: str):
        """
         Parse all Python files in repo_path, embed each chunk and store in ChromaDB.
         Returns the ChromaDB collection for use by the retriever.
         """
        # logger.info(f"get_indexer in Chroma {self.collection}")

        # Re-embedding the whole repo on every startup is slow; reuse the existing index.
        # Like the Qdrant indexer, this does not detect code changes after the first index.
        existing = self.collection.count()
        if existing > 0:
            return self.collection

        # logger.info(f"Starting semantic indexing of {repo_path}")

        chunks = []
        for filepath in get_all_files_in_path(repo_path):
            try:
                chunks.extend(parse_file(filepath))
            except (SyntaxError, ValueError) as e:
                logger.error(f"Skipping {filepath}: {e}")

        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[start:start + EMBED_BATCH_SIZE]
            embeddings = self.embedder.embed_documents([chunk.content for chunk in batch])

            self.collection.upsert(
                # Unique ID for each chunk — source + name + line prevents duplicates on re-index
                ids=[f"{chunk.source}::{chunk.name}::{chunk.start_line}" for chunk in batch],
                embeddings=embeddings,
                documents=[chunk.content for chunk in batch],
                metadatas=[{
                    "source": chunk.source,
                    "name": chunk.name,
                    "type": chunk.type,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                } for chunk in batch]
            )
            # logger.info(f"Indexed {start + len(batch)}/{len(chunks)} chunks")

        # print(f"Semantic indexing complete. Total chunks: {self.collection.count()}")
        return self.collection

    def show_index(self):
        pass

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """
        Embed the query and find the k most similar chunks in ChromaDB.
        Returns a list of results with content and metadata.
        """
        # logger.info(f"Retrieving top {k} chunks for query: {query}")

        # Use the same embedder as the indexer — model must match or results will be wrong
        query_embedding = self.embedder.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        chunks = []
        for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
        ):
            chunks.append({
                "content": doc,
                "source": meta["source"],
                "name": meta["name"],
                "type": meta["type"],
                "start_line": meta["start_line"],
                "end_line": meta["end_line"],
                "distance": dist,  # lower = more similar
            })
            # logger.debug(f"  Retrieved {meta['type']} '{meta['name']}' from {meta['source']} (distance: {dist:.4f})")

        # logger.info(f"Retrieved {len(chunks)} chunks")
        return chunks
