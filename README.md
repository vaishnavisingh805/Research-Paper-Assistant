# 📚 RAG Research Paper Assistant

A modular **Retrieval-Augmented Generation (RAG)** system for answering questions about research papers. Fully local — **no API keys needed**.

## 🏗️ Architecture

```
User Query → Embedding → Vector Search → Context Retrieval → LLM Generation → Answer
```

### Components

| Component | Implementation |
|-----------|---------------|
| **Document Ingestion** | PyMuPDF (PDF), plain text loader |
| **Chunking** | Fixed-size, Recursive, Semantic (3 strategies × 3 sizes) |
| **Embeddings** | `all-MiniLM-L6-v2` (384d), `all-mpnet-base-v2` (768d) |
| **Vector Databases** | ChromaDB, FAISS |
| **LLMs** | TinyLlama 1.1B, Phi-3 Mini 3.8B, Gemma 2B (via Ollama) |
| **Frontend** | Streamlit with dark theme |

## 🚀 Setup

### 1. Install Ollama (Local LLM Runtime)

Download from [ollama.com](https://ollama.com) and install.

```bash
# Pull models (run these after installing Ollama)
ollama pull tinyllama
ollama pull phi3:mini
ollama pull gemma:2b
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run app.py
```

## 📂 Project Structure

```
ResearchPaperAssistant/
├── config.py                    # Central configuration
├── app.py                       # Streamlit frontend
├── requirements.txt
│
├── ingestion/                   # Document loading & preprocessing
│   ├── loader.py
│   └── preprocessor.py
│
├── chunking/                    # Text chunking strategies
│   └── chunker.py
│
├── embeddings/                  # HuggingFace embedding models
│   └── embedding_manager.py
│
├── vectorstores/                # Vector database backends
│   ├── store_interface.py       # Abstract interface
│   ├── chroma_store.py          # ChromaDB
│   └── faiss_store.py           # FAISS
│
├── llm/                         # Local LLM via Ollama
│   ├── ollama_llm.py
│   └── llm_manager.py
│
├── rag/                         # RAG pipeline
│   ├── pipeline.py              # End-to-end orchestration
│   └── prompt_templates.py      # Prompt engineering
│
├── evaluation/                  # Comparative evaluation
│   └── evaluator.py
│
└── data/sample_papers/          # Sample research papers
```

## 🔧 Configuration Options

| Parameter | Options |
|-----------|---------|
| Chunk Size | 256, 512, 1024 characters |
| Chunk Strategy | fixed, recursive, semantic |
| Embedding Model | MiniLM (384d), MPNet (768d) |
| Vector Store | ChromaDB, FAISS |
| LLM Model | tinyllama, phi3:mini, gemma:2b |
| Top-K Results | 3, 5, 10 |

## 📊 Evaluation

The system includes a comparative evaluation module that measures:
- **Retrieval Quality**: Cosine similarity scores
- **Answer Quality**: Response length, citation presence
- **Performance**: Embedding, retrieval, and generation latency

Results are saved as CSV and Markdown reports in `evaluation_results/`.

## 💻 Tech Stack

- **Python 3.12** — Core language
- **PyMuPDF** — PDF text extraction
- **sentence-transformers** — HuggingFace embeddings
- **ChromaDB** — Vector database #1
- **FAISS** — Vector database #2
- **Ollama** — Local LLM inference
- **Streamlit** — Web frontend
