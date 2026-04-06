# RAG Research Paper Assistant – Implementation Plan

A modular RAG system that ingests research papers (PDF/text), chunks them, embeds with configurable models, stores in two vector databases (ChromaDB + FAISS), retrieves relevant context via semantic search, and generates answers using multiple LLMs (Gemini + Groq).

## User Review Required

> [!IMPORTANT]
> **API Keys needed** – You will need free API keys from:
> 1. **Google Gemini** – Get from [aistudio.google.com](https://aistudio.google.com) (free tier, no credit card)
> 2. **Groq** – Get from [console.groq.com](https://console.groq.com) (free tier, no credit card)
>
> These will be stored in a `.env` file (git-ignored). The system will still work if only one key is available.

> [!WARNING]
> **Sample Data** – I will include 2–3 sample research paper PDFs (open-access ArXiv papers) so you can test immediately. You can also upload your own.

---

## Project Structure

```
research-paper-rag/
├── config.py               # All configuration constants
├── .env                    # API keys (git-ignored)
├── requirements.txt
├── README.md
│
├── data/                   # Sample research papers
│   └── sample_papers/
│
├── ingestion/
│   ├── __init__.py
│   ├── loader.py           # PDF and text document loading
│   └── preprocessor.py     # Text cleaning
│
├── chunking/
│   ├── __init__.py
│   └── chunker.py          # Multiple chunking strategies
│
├── embeddings/
│   ├── __init__.py
│   └── embedding_manager.py # Multiple embedding models
│
├── vectorstores/
│   ├── __init__.py
│   ├── chroma_store.py     # ChromaDB backend
│   ├── faiss_store.py      # FAISS backend
│   └── store_interface.py  # Unified interface
│
├── llm/
│   ├── __init__.py
│   ├── gemini_llm.py       # Google Gemini integration
│   ├── groq_llm.py         # Groq (LLaMA-3 / Gemma) integration
│   └── llm_manager.py      # LLM switching
│
├── rag/
│   ├── __init__.py
│   ├── pipeline.py         # End-to-end RAG pipeline
│   └── prompt_templates.py # Prompt engineering
│
├── evaluation/
│   ├── __init__.py
│   └── evaluator.py        # Comparative evaluation
│
└── app.py                  # Streamlit demo application
```

---

## Proposed Changes

### Configuration

#### [NEW] [config.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/config.py)

Central config with all tunable parameters:
- Chunk sizes: `[256, 512, 1024]`
- Embedding models: `all-MiniLM-L6-v2` (384d), `all-mpnet-base-v2` (768d)
- Vector DBs: `chroma`, `faiss`
- LLM providers: `gemini`, `groq`
- Top-K retrieval: `3`, `5`, `10`
- Prompt templates

---

### Document Ingestion

#### [NEW] [loader.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/ingestion/loader.py)

- `load_pdf(path)` → Extract text from PDF using `PyMuPDF` (fast, no Java)
- `load_text(path)` → Plain text loading
- `load_directory(dir_path)` → Batch load all PDFs/text files

#### [NEW] [preprocessor.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/ingestion/preprocessor.py)

- Remove headers/footers, fix encoding, normalize whitespace
- Strip references section (optional), clean special characters

---

### Text Chunking

#### [NEW] [chunker.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/chunking/chunker.py)

Three strategies, all configurable:
1. **Fixed-size chunking** – Split by character count with overlap
2. **Recursive chunking** – Split by paragraph → sentence → word hierarchy
3. **Semantic chunking** – Split at topic boundaries using sentence embeddings

Each returns `List[Document]` with metadata (source file, chunk index, strategy used).

---

### Embedding Generation

#### [NEW] [embedding_manager.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/embeddings/embedding_manager.py)

- Uses `sentence-transformers` from HuggingFace
- Model 1: `all-MiniLM-L6-v2` (384 dimensions, fast)
- Model 2: `all-mpnet-base-v2` (768 dimensions, more accurate)
- Factory pattern: `get_embedding_model(name)` → returns model
- `embed_texts(texts)` → `List[List[float]]`

---

### Vector Database Storage & Retrieval

#### [NEW] [store_interface.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/vectorstores/store_interface.py)

Abstract base class with: `add_documents()`, `search(query, top_k)`, `clear()`, `get_stats()`

#### [NEW] [chroma_store.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/vectorstores/chroma_store.py)

- ChromaDB with persistent storage
- Metadata filtering support
- Cosine similarity search

#### [NEW] [faiss_store.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/vectorstores/faiss_store.py)

- FAISS `IndexFlatIP` (inner product on normalized vectors = cosine sim)
- Local pickle-based metadata storage alongside the index
- Save/load index to disk

---

### LLM-Based Answer Generation

#### [NEW] [gemini_llm.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/llm/gemini_llm.py)

- Uses `google-generativeai` SDK
- Model: `gemini-2.0-flash` (free tier)
- Structured output with citations

#### [NEW] [groq_llm.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/llm/groq_llm.py)

- Uses `groq` Python SDK
- Models: `llama-3.3-70b-versatile`, `gemma2-9b-it`
- Ultra-fast inference

#### [NEW] [llm_manager.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/llm/llm_manager.py)

- Factory: `get_llm(provider, model)` → returns LLM instance
- Common interface: `generate(prompt, context)` → answer string

#### [NEW] [prompt_templates.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/rag/prompt_templates.py)

- RAG prompt with context injection, citation instructions
- Separate templates for: Q&A, summarization, comparison

---

### RAG Pipeline

#### [NEW] [pipeline.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/rag/pipeline.py)

Orchestrates the full flow:
1. Accept query string
2. Embed query using selected model
3. Retrieve top-K chunks from selected vector store
4. Build prompt with retrieved context
5. Generate answer using selected LLM
6. Return `{answer, sources, retrieval_scores}`

Configurable via a `PipelineConfig` dataclass.

---

### Evaluation

#### [NEW] [evaluator.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/evaluation/evaluator.py)

Compare configurations on:
- **Retrieval quality**: Context relevance score (LLM-judged)
- **Answer quality**: Faithfulness, completeness (LLM-judged)
- **Performance**: Latency, chunk count, embedding time
- Outputs a comparison table (Markdown / DataFrame)

---

### Demo App

#### [NEW] [app.py](file:///C:/Users/Vaishnavi/.gemini/antigravity/scratch/research-paper-rag/app.py)

Streamlit application with:
- File upload (PDF/text)
- Sidebar config selectors (chunk size, embedding model, vector DB, LLM)
- Query input box
- Display: retrieved chunks with scores + generated answer
- Comparison mode: run same query with two configs side-by-side

---

## Verification Plan

### Automated Tests

1. **Unit test – Chunking**: Run `python -m pytest tests/test_chunking.py` to verify all 3 strategies produce valid chunks of correct sizes
2. **Unit test – Embeddings**: Run `python -m pytest tests/test_embeddings.py` to verify both models produce vectors of correct dimensions
3. **Unit test – Vector stores**: Run `python -m pytest tests/test_vectorstores.py` to verify add + search on both ChromaDB and FAISS
4. **Integration test – Pipeline**: Run `python -m pytest tests/test_pipeline.py` to verify end-to-end flow with a small test document

### Manual Verification

1. **Run `streamlit run app.py`** → Upload a sample PDF → Ask a question → Verify the answer cites the paper
2. **Switch configurations** in the sidebar (e.g., ChromaDB → FAISS, MiniLM → MPNet) → Verify different results are returned
3. **Check comparison mode** → Run same query with two configs → Verify side-by-side output
