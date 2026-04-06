"""
Abstract base class for vector store implementations.
Provides a unified interface for ChromaDB and FAISS backends.
"""

from abc import ABC, abstractmethod


class VectorStoreInterface(ABC):
    """
    Abstract interface that all vector store backends must implement.
    Ensures both ChromaDB and FAISS can be swapped transparently.
    """
    
    @abstractmethod
    def add_documents(self, texts: list, embeddings, metadatas: list = None):
        """
        Add documents with their embeddings to the store.
        
        Args:
            texts: List of text strings (the chunk content)
            embeddings: numpy array of embeddings, shape (n, dim)
            metadatas: Optional list of metadata dicts for each doc
        """
        pass
    
    @abstractmethod
    def search(self, query_embedding, top_k: int = 5) -> list:
        """
        Search for the most similar documents to the query embedding.
        
        Args:
            query_embedding: numpy array of shape (dim,)
            top_k: Number of results to return
            
        Returns:
            List of dicts with keys: 'text', 'score', 'metadata'
            Sorted by descending similarity score
        """
        pass
    
    @abstractmethod
    def clear(self):
        """Remove all documents from the store."""
        pass
    
    @abstractmethod
    def get_stats(self) -> dict:
        """
        Get statistics about the store.
        
        Returns:
            Dict with 'count', 'store_type', and any backend-specific info
        """
        pass
