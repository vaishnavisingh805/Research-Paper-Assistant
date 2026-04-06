"""
ChromaDB vector store backend.
Persistent storage with cosine similarity search.
"""

import chromadb
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from vectorstores.store_interface import VectorStoreInterface


class ChromaStore(VectorStoreInterface):
    """
    ChromaDB-based vector store with persistent local storage.
    Uses cosine similarity for retrieval.
    """
    
    def __init__(self, collection_name: str = "research_papers", 
                 persist_dir: str = None):
        """
        Args:
            collection_name: Name of the ChromaDB collection
            persist_dir: Directory for persistent storage
        """
        if persist_dir is None:
            persist_dir = config.CHROMA_PERSIST_DIR
        
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        
        # Initialize persistent ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_dir)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        print(f"  ✓ ChromaDB initialized (collection: {collection_name}, "
              f"docs: {self.collection.count()})")
    
    def add_documents(self, texts: list, embeddings, metadatas: list = None):
        """Add documents with embeddings to ChromaDB."""
        if len(texts) == 0:
            return
        
        # Generate unique IDs
        existing_count = self.collection.count()
        ids = [f"doc_{existing_count + i}" for i in range(len(texts))]
        
        # Ensure embeddings is a list of lists
        if isinstance(embeddings, np.ndarray):
            embeddings = embeddings.tolist()
        
        # Default metadata if not provided
        if metadatas is None:
            metadatas = [{"index": i} for i in range(len(texts))]
        
        # Ensure all metadata values are strings (ChromaDB requirement)
        clean_metadatas = []
        for meta in metadatas:
            clean_meta = {}
            for k, v in meta.items():
                clean_meta[k] = str(v) if v is not None else ""
            clean_metadatas.append(clean_meta)
        
        # Add in batches (ChromaDB has a max batch size)
        batch_size = 500
        for i in range(0, len(texts), batch_size):
            batch_end = min(i + batch_size, len(texts))
            self.collection.add(
                ids=ids[i:batch_end],
                embeddings=embeddings[i:batch_end],
                documents=texts[i:batch_end],
                metadatas=clean_metadatas[i:batch_end]
            )
        
        print(f"  ✓ Added {len(texts)} documents to ChromaDB "
              f"(total: {self.collection.count()})")
    
    def search(self, query_embedding, top_k: int = 5) -> list:
        """Search ChromaDB for most similar documents."""
        if self.collection.count() == 0:
            return []
        
        # Ensure query_embedding is a list
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count())
        )
        
        # Format results
        formatted = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                score = 1.0  # Default
                if results["distances"] and results["distances"][0]:
                    # ChromaDB returns distances; convert to similarity
                    # For cosine distance: similarity = 1 - distance
                    score = 1.0 - results["distances"][0][i]
                
                metadata = {}
                if results["metadatas"] and results["metadatas"][0]:
                    metadata = results["metadatas"][0][i]
                
                formatted.append({
                    "text": results["documents"][0][i],
                    "score": round(score, 4),
                    "metadata": metadata
                })
        
        return formatted
    
    def clear(self):
        """Delete the collection and recreate it."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("  ✓ ChromaDB collection cleared")
    
    def get_stats(self) -> dict:
        """Get ChromaDB store statistics."""
        return {
            "store_type": "ChromaDB",
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "persist_dir": self.persist_dir
        }
