from abc import ABC, abstractmethod


class Indexer(ABC):
    @abstractmethod
    def get_indexer(self, repo_path):
        """Return the right index_codebase function based on vector_store in config."""
        pass

    @abstractmethod
    def show_index(self):
        """Return the right show_index function based on vector_store in config."""
        pass

    @abstractmethod
    def retrieve(self, query: str, k: int = 5):
        """Return the right index_codebase function based on vector_store in config."""
        pass