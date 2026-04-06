"""
Embedding manager for generating text embeddings using HuggingFace models.
Supports multiple models with different dimensions.
"""

import os
import sys
import numpy as np

# CRITICAL: Set offline mode BEFORE importing sentence_transformers
# This prevents the httpx "client has been closed" error in Streamlit
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from sentence_transformers import SentenceTransformer

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# Module-level cache for loaded models (survives Streamlit reruns)
_model_cache = {}


class EmbeddingManager:
    """
    Manages HuggingFace sentence-transformer models for embedding generation.
    Supports switching between models with different dimensions.
    """
    
    def __init__(self, model_key: str = None):
        """
        Initialize with a specific embedding model.
        
        Args:
            model_key: Key from config.EMBEDDING_MODELS (e.g., 'MiniLM', 'MPNet')
                       If None, uses DEFAULT_EMBEDDING_MODEL
        """
        if model_key is None:
            model_key = config.DEFAULT_EMBEDDING_MODEL
        
        if model_key not in config.EMBEDDING_MODELS:
            raise ValueError(
                f"Unknown embedding model: {model_key}. "
                f"Available: {list(config.EMBEDDING_MODELS.keys())}"
            )
        
        self.model_key = model_key
        self.model_info = config.EMBEDDING_MODELS[model_key]
        self.model_name = self.model_info["name"]
        self.dimension = self.model_info["dimension"]
        
        # Use module-level cache to avoid reloading
        if model_key in _model_cache:
            self.model = _model_cache[model_key]
            print(f"  ✓ Embedding model loaded from cache: {self.model_name}")
        else:
            print(f"Loading embedding model: {self.model_name} ({self.dimension}d)...")
            self.model = SentenceTransformer(self.model_name)
            _model_cache[model_key] = self.model
            print(f"  ✓ Model loaded successfully!")
    
    def embed_texts(self, texts: list) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of shape (len(texts), dimension)
        """
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(
            texts, 
            show_progress_bar=len(texts) > 10,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        
        return np.array(embeddings)
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query text.
        
        Args:
            query: Query string
            
        Returns:
            numpy array of shape (dimension,)
        """
        embedding = self.model.encode(
            [query], 
            normalize_embeddings=True
        )
        return np.array(embedding[0])
    
    def get_info(self) -> dict:
        """Return information about the current embedding model."""
        return {
            "model_key": self.model_key,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "description": self.model_info["description"]
        }


def get_embedding_manager(model_key: str = None) -> EmbeddingManager:
    """
    Factory function to create an EmbeddingManager instance.
    
    Args:
        model_key: Key from config.EMBEDDING_MODELS
        
    Returns:
        EmbeddingManager instance
    """
    return EmbeddingManager(model_key)
