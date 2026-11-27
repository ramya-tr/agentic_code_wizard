from agentic_code_wizard.indexers.abstract_indexer import Indexer
import chromadb
import os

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

    def _get_indexed_mtimes(self, collection: chromadb.Collection) -> dict[str, float]:
        """
        Read all chunk metadata from ChromaDB and return {filepath: mtime}.


        A file has many chunks — we take the highest mtime seen across all of
        them (they should all be equal, but max() is safe if they ever drift).
        """
        results = collection.get(include=["metadatas"])
        mtimes: dict[str, float] = {}
        for meta in results["metadatas"]:
            source: str = meta.get("source", "")
            mtime = meta.get("mtime", 0.0)
            # Keep the highest mtime seen for each source file
            if source and mtime > mtimes.get(source, 0.0):
                mtimes[source] = mtime
        return mtimes

    def _delete_file_chunks(self, collection: chromadb.Collection, filepath: str) -> None:
        """
        Remove every chunk belonging to filepath from the collection.


        Called before re-embedding a changed file so old chunks (e.g. from a
        renamed function) don't accumulate alongside the new ones.
        """
        results = collection.get(where={"source": filepath}, include=[])
        if results["ids"]:
            collection.delete(ids=results["ids"])
            logger.debug(f"Deleted {len(results['ids'])} chunks for {filepath}")

    def _embed_file(self, collection: chromadb.Collection, filepath: str, mtime: float) -> int:
        """
        Parse, embed, and upsert all chunks of a single file.


        mtime is stored in each chunk's metadata so future calls can detect
        whether the file has changed without re-reading or re-embedding it.


        Returns the number of chunks successfully indexed (0 on parse error).
        Shared by index_codebase() and index_single_file() so embedding
        logic is not duplicated.
        """
        embedder = get_embedder()
        try:
            chunks = parse_file(filepath)
        except (SyntaxError, ValueError) as e:
            logger.error(f"Skipping {filepath}: {e}")
            return 0

        for chunk in chunks:
            # doc_id is stable across re-runs for the same chunk — upsert is safe
            doc_id = f"{chunk.source}::{chunk.name}::{chunk.start_line}"
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedder.embed_query(chunk.content)],
                documents=[chunk.content],
                metadatas=[{
                    "source": chunk.source,
                    "name": chunk.name,
                    "type": chunk.type,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "mtime": mtime,  # stored so next run can skip this file if unchanged
                }]
            )
        return len(chunks)

    # ------------------------------------------------------------------
    # Public API used by watcher.py (per-file, real-time)
    # ------------------------------------------------------------------

    def index_single_file(self, filepath: str) -> None:
        """
        Reindex one file immediately — called by the watchdog handler when
        a file is created or modified.


        Always deletes existing chunks first so stale chunks (e.g. from a
        function that was renamed or deleted) don't linger alongside new ones.
        """
        if not os.path.exists(filepath):
            # File may have been deleted between the event firing and this call
            return
        collection = self.collection
        mtime = os.path.getmtime(filepath)
        self._delete_file_chunks(collection, filepath)
        n = self._embed_file(collection, filepath, mtime)
        logger.info(f"Watchdog indexed {filepath} → {n} chunks")

    def remove_file_from_index(self, filepath: str) -> None:
        """
        Remove all chunks for a deleted file — called by the watchdog handler
        on file delete so stale chunks don't pollute RAG results.
        """
        collection = self.collection
        self._delete_file_chunks(collection, filepath)
        logger.info(f"Watchdog removed {filepath} from index")

    def get_indexer_old(self, repo_path: str):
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

    def get_indexer(self, repo_path: str) -> chromadb.Collection:
        """
        Incrementally index all source files in repo_path into ChromaDB.


          New files       → parsed and embedded
          Changed files   → old chunks deleted, re-parsed and re-embedded
          Deleted files   → all chunks removed
          Unchanged files → skipped entirely (mtime matches stored value)


        Safe to call repeatedly — startup, after /plan completes, or via
        /reindex. Fast after the first run because unchanged files are skipped.
        """
        collection = self.collection
        # {filepath: current mtime on disk}
        current_files = {f: os.path.getmtime(f) for f in get_all_files_in_path(repo_path)}
        # {filepath: mtime when last indexed into ChromaDB}
        indexed_mtimes = self._get_indexed_mtimes(collection)

        # ── Step 1: remove chunks for files no longer on disk ────────────
        deleted = set(indexed_mtimes) - set(current_files)
        for filepath in deleted:
            logger.info(f"Removing deleted file from index: {filepath}")
            self._delete_file_chunks(collection, filepath)

        # ── Step 2: index new or changed files, skip unchanged ───────────
        added = changed = skipped = 0
        for filepath, mtime in current_files.items():
            if indexed_mtimes.get(filepath) == mtime:
                # mtime unchanged → file content hasn't changed → skip entirely
                skipped += 1
                continue

            if filepath in indexed_mtimes:
                # File was indexed before but mtime changed → delete old chunks first
                self._delete_file_chunks(collection, filepath)
                changed += 1
            else:
                # File has never been indexed → fresh add
                added += 1

            self._embed_file(collection, filepath, mtime)

        logger.info(
            f"Index updated — added: {added}, changed: {changed}, "
            f"deleted: {len(deleted)}, skipped: {skipped} | total: {collection.count()}"
        )
        return collection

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
