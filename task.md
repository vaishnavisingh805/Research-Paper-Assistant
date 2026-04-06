# RAG Research Paper Assistant – Task Tracker

## Planning
- [x] Create implementation plan
- [x] Revise plan for local-only models (no API keys)
- [x] Get user approval on revised plan

## Project Setup
- [x] Create project directory structure (all modules)
- [x] Set up `requirements.txt` and install dependencies
- [x] Create `config.py` with all tunable parameters
- [ ] Install Ollama and pull local LLM models (user action)

## Document Ingestion & Preprocessing
- [x] Build PDF/text document loader (`ingestion/loader.py`)
- [x] Implement text cleaning (`ingestion/preprocessor.py`)
- [x] Implement 3 chunking strategies (`chunking/chunker.py`)

## Embedding Generation
- [x] Build embedding manager with 2 HuggingFace models (`embeddings/embedding_manager.py`)

## Vector Database Storage & Retrieval
- [x] Build abstract vector store interface (`vectorstores/store_interface.py`)
- [x] Implement ChromaDB backend (`vectorstores/chroma_store.py`)
- [x] Implement FAISS backend (`vectorstores/faiss_store.py`)

## LLM Answer Generation (Local)
- [x] Build Ollama LLM wrapper (`llm/ollama_llm.py`)
- [x] Build LLM manager (`llm/llm_manager.py`)
- [x] Create prompt templates (`rag/prompt_templates.py`)

## RAG Pipeline
- [x] Build end-to-end pipeline class (`rag/pipeline.py`)

## Demo Application
- [x] Build Streamlit UI (`app.py`)

## Evaluation
- [x] Build evaluator with comparison tables (`evaluation/evaluator.py`)

## Documentation & Data
- [x] Write README.md
- [x] Add 3 sample research paper texts
- [ ] Test full end-to-end flow (needs Ollama)
