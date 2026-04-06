"""
Central configuration for the RAG Research Paper Assistant.
All tunable parameters in one place.
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "sample_papers")
VECTOR_DATA_DIR = os.path.join(BASE_DIR, "vector_data")
CHROMA_PERSIST_DIR = os.path.join(VECTOR_DATA_DIR, "chroma")
FAISS_PERSIST_DIR = os.path.join(VECTOR_DATA_DIR, "faiss")

# ──────────────────────────────────────────────
# Chunking
# ──────────────────────────────────────────────
CHUNK_SIZES = [256, 512, 1024]
CHUNK_OVERLAP = 50  # character overlap between consecutive chunks
CHUNKING_STRATEGIES = ["fixed", "recursive", "semantic"]
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_STRATEGY = "recursive"

# ──────────────────────────────────────────────
# Embedding Models (HuggingFace sentence-transformers)
# ──────────────────────────────────────────────
EMBEDDING_MODELS = {
    "MiniLM": {
        "name": "all-MiniLM-L6-v2",
        "dimension": 384,
        "description": "Fast, lightweight (384 dimensions)"
    },
    "MPNet": {
        "name": "all-mpnet-base-v2",
        "dimension": 768,
        "description": "More accurate, larger (768 dimensions)"
    }
}
DEFAULT_EMBEDDING_MODEL = "MiniLM"

# ──────────────────────────────────────────────
# Vector Databases
# ──────────────────────────────────────────────
VECTOR_STORES = ["chroma", "faiss"]
DEFAULT_VECTOR_STORE = "chroma"

# ──────────────────────────────────────────────
# LLM Models (via Ollama – local inference)
# ──────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"

LLM_MODELS = {
    "tinyllama": {
        "name": "tinyllama",
        "description": "TinyLlama 1.1B – Fast, lightweight (~637 MB)"
    },
    "phi3:mini": {
        "name": "phi3:mini",
        "description": "Phi-3 Mini 3.8B – Smarter, Microsoft (~2.3 GB)"
    },
    "gemma:2b": {
        "name": "gemma:2b",
        "description": "Gemma 2B – Google's compact model (~1.4 GB)"
    }
}
DEFAULT_LLM_MODEL = "tinyllama"

# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────
TOP_K_VALUES = [3, 5, 10]
DEFAULT_TOP_K = 5

# ──────────────────────────────────────────────
# Ensure directories exist
# ──────────────────────────────────────────────
for _dir in [DATA_DIR, CHROMA_PERSIST_DIR, FAISS_PERSIST_DIR]:
    os.makedirs(_dir, exist_ok=True)
