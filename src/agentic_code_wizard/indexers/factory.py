
from abc import ABC
from functools import lru_cache

from agentic_code_wizard.config import config
from .abstract_indexer import Indexer
from ..indexers.chroma import Chroma
from ..indexers.qdrant import Qdrant


class IndexerFactory(ABC):
    # A registry mapping string identifiers to concrete classes
    _registry = {
        "qdrant": Qdrant,
        "chroma": Chroma,
    }

    @staticmethod
    def indexer() -> Indexer:
        return _shared_indexer()


@lru_cache(maxsize=None)
def _shared_indexer() -> Indexer:
    # Built once per process: constructing an indexer loads the embedding model
    indexer_class = IndexerFactory._registry.get(config["vector_store"]["provider"])
    return indexer_class()

