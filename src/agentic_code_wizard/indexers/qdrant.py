import os

from agentic_code_wizard.config import config
from agentic_code_wizard.indexers.abstract_indexer import Indexer
from agentic_code_wizard.indexers.parser import parse_file, get_all_files_in_path
from agentic_code_wizard.llm.embedder import get_embedder
from agentic_code_wizard.observability.logger import get_logger
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from langchain_core.documents import Document
from qdrant_client import QdrantClient

logger = get_logger(__name__)

RETRIEVAL_MODE_MAP = {
   "dense": RetrievalMode.DENSE,
   "sparse": RetrievalMode.SPARSE,
   "hybrid": RetrievalMode.HYBRID,
}

class Qdrant(Indexer):
    def __init__(self):
        self.embedder = get_embedder()
        self.collection_name = config["qdrant"]["collection_name"]
        self.url = os.getenv("QDRANT_URL")
        self.api_key = os.getenv("QDRANT_API_KEY")

        self.mode = config["vector_store"].get("retrieval_mode", "hybrid")
        self.retrieval_mode = RETRIEVAL_MODE_MAP.get(self.mode, RetrievalMode.HYBRID)

    def get_existing_collection(self, client):
        # logger.info(f"Getting exiting collection by name {self.collection_name}")

        info = client.get_collection(self.collection_name)
        if info.points_count > 0:
            # logger.info(f"Getting info count as  {info.points_count}")
            return QdrantVectorStore.from_existing_collection(
                sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
                embedding=self.embedder,
                url=self.url,
                api_key=self.api_key,
                collection_name=self.collection_name,
                retrieval_mode=self.retrieval_mode,
            )
        # else:
        #     logger.info(f"Getting info count as  {info.points_count}")

    def chunk_file_and_add_to_db(self, repo_path):
        # logger.info(f"Starting semantic indexing of {repo_path}")
        # logger.info(f"Starting new collection by name {self.collection_name}")

        files = get_all_files_in_path(repo_path)
        docs = []

        for filepath in files:
            try:
                chunks = parse_file(filepath)
            except (SyntaxError, ValueError) as e:
                logger.error(f"Skipping {filepath}: {e}")
                continue

            for chunk in chunks:
                docs.append(Document(
                    page_content=chunk.content,
                    metadata={
                        "source": chunk.source,
                        "name": chunk.name,
                        "type": chunk.type,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                    }
                ))
                # logger.debug(f"  Indexed {chunk.type} '{chunk.name}' from {filepath}")

        vector_store = QdrantVectorStore.from_documents(
            docs,
            embedding=self.embedder,
            url=self.url,
            api_key=self.api_key,
            collection_name=self.collection_name,
            batch_size=50,
            retrieval_mode=self.retrieval_mode,
            sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        )

        # logger.info(f"Semantic indexing complete. Total chunks: {len(docs)}")
        return vector_store

    def get_indexer(self, repo_path: str):
        # logger.info(f"get_indexer in qdrant {self.collection_name}")
        client = QdrantClient(url=self.url, api_key=self.api_key)
        existing = [c.name for c in client.get_collections().collections]

        # Check if collection already has data
        if self.collection_name in existing:
            return self.get_existing_collection(client)

        return self.chunk_file_and_add_to_db(repo_path)

    def show_index(self):
        pass

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        # logger.info(f"Retrieving collection by name {self.collection_name}")
        client = QdrantClient(url=self.url, api_key=self.api_key)
        exiting_collection = self.get_existing_collection(client)

        # logger.info(f"Retrieving top {k} chunks — mode: {self.mode} — query: {query}")
        results = exiting_collection.similarity_search_with_score(query, k=k)

        chunks = []
        for doc, score in results:
            meta = doc.metadata
            chunks.append({
                "content": doc.page_content,
                "source": meta["source"],
                "name": meta["name"],
                "type": meta["type"],
                "start_line": meta["start_line"],
                "end_line": meta["end_line"],
                "distance": score,
            })
            # logger.debug(f"  Retrieved {meta['type']} '{meta['name']}' from {meta['source']} (score: {score:.4f})")

        # logger.info(f"Retrieved {len(chunks)} chunks")
        return chunks
