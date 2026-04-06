"""
FAISS vector store backend.
Uses inner product on L2-normalized vectors (equivalent to cosine similarity).
"""

import faiss
import numpy as np
import pickle
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from vectorstores.store_interface import VectorStoreInterface


class FAISSStore(VectorStoreInterface):
    """
    FAISS-based vector store with local file persistence.
    Stores the FAISS index + metadata in pickle files.
    """
    
    def __init__(self, dimension: int = 384, persist_dir: str = None):
        """
        Args:
            dimension: Embedding dimension (must match the embedding model)
            persist_dir: Directory to save/load the index
        """
        if persist_dir is None:
            persist_dir = config.FAISS_PERSIST_DIR
        
        self.dimension = dimension
        self.persist_dir = persist_dir
        self.index_path = os.path.join(persist_dir, "faiss_index.bin")
        self.metadata_path = os.path.join(persist_dir, "faiss_metadata.pkl")
        
        os.makedirs(persist_dir, exist_ok=True)
        
        # Storage for texts and metadata alongside the FAISS index
        self.texts = []
        self.metadatas = []
        
        # Try to load existing index
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            self._load()
        else:
            # Create new FAISS index (Inner Product on normalized vectors = cosine sim)
            self.index = faiss.IndexFlatIP(dimension)
        
        print(f"  ✓ FAISS initialized (dim: {dimension}, docs: {self.index.ntotal})")
    
    def add_documents(self, texts: list, embeddings, metadatas: list = None):
        """Add documents with embeddings to FAISS."""
        if len(texts) == 0:
            return
        
        # Ensure embeddings is a numpy array of float32
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)
        embeddings = embeddings.astype(np.float32)
        
        # L2 normalize if not already (for cosine similarity via inner product)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        embeddings = embeddings / norms
        
        # Check dimension mismatch
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: got {embeddings.shape[1]}, "
                f"expected {self.dimension}"
            )
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store texts and metadata
        self.texts.extend(texts)
        
        if metadatas is None:
            metadatas = [{"index": i} for i in range(len(texts))]
        self.metadatas.extend(metadatas)
        
        # Save to disk
        self._save()
        
        print(f"  ✓ Added {len(texts)} documents to FAISS "
              f"(total: {self.index.ntotal})")
    
    def search(self, query_embedding, top_k: int = 5) -> list:
        """Search FAISS for most similar documents."""
        if self.index.ntotal == 0:
            return []
        
        # Ensure query is numpy float32
        if not isinstance(query_embedding, np.ndarray):
            query_embedding = np.array(query_embedding)
        query_embedding = query_embedding.astype(np.float32)
        
        # L2 normalize query
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        
        # Reshape for FAISS (needs 2D array)
        query_embedding = query_embedding.reshape(1, -1)
        
        # Search
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_embedding, k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(self.texts):
                continue
            
            results.append({
                "text": self.texts[idx],
                "score": round(float(score), 4),
                "metadata": self.metadatas[idx] if idx < len(self.metadatas) else {}
            })
        
        return results
    
    def clear(self):
        """Clear the FAISS index and metadata."""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.texts = []
        self.metadatas = []
        
        # Remove persisted files
        for path in [self.index_path, self.metadata_path]:
            if os.path.exists(path):
                os.remove(path)
        
        print("  ✓ FAISS index cleared")
    
    def get_stats(self) -> dict:
        """Get FAISS store statistics."""
        return {
            "store_type": "FAISS",
            "dimension": self.dimension,
            "document_count": self.index.ntotal,
            "persist_dir": self.persist_dir
        }
    
    def _save(self):
        """Save FAISS index and metadata to disk."""
        faiss.write_index(self.index, self.index_path)
        
        with open(self.metadata_path, "wb") as f:
            pickle.dump({
                "texts": self.texts,
                "metadatas": self.metadatas,
                "dimension": self.dimension
            }, f)
    
    def _load(self):
        """Load FAISS index and metadata from disk."""
        try:
            self.index = faiss.read_index(self.index_path)
            
            with open(self.metadata_path, "rb") as f:
                data = pickle.load(f)
                self.texts = data["texts"]
                self.metadatas = data["metadatas"]
                self.dimension = data.get("dimension", self.dimension)
            
            print(f"  ✓ Loaded existing FAISS index ({self.index.ntotal} docs)")
        except Exception as e:
            print(f"  ⚠ Could not load FAISS index: {e}")
            self.index = faiss.IndexFlatIP(self.dimension)
            self.texts = []
            self.metadatas = []
