"""
End-to-end RAG Pipeline.
Orchestrates: Ingestion → Chunking → Embedding → Retrieval → Generation.
"""

import time
import sys
import os
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from ingestion.loader import load_document, load_directory
from ingestion.preprocessor import preprocess_document
from chunking.chunker import Chunker
from embeddings.embedding_manager import EmbeddingManager
from vectorstores.chroma_store import ChromaStore
from vectorstores.faiss_store import FAISSStore
from llm.ollama_llm import OllamaLLM
from rag.prompt_templates import get_qa_prompt, get_summary_prompt, get_comparison_prompt


@dataclass
class PipelineConfig:
    """Configuration for a specific RAG pipeline run."""
    embedding_model: str = "MiniLM"
    vector_store: str = "chroma"
    llm_model: str = "tinyllama"
    chunk_strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    prompt_type: str = "qa"  # 'qa', 'summary', 'comparison'
    
    def to_dict(self) -> dict:
        return {
            "embedding_model": self.embedding_model,
            "vector_store": self.vector_store,
            "llm_model": self.llm_model,
            "chunk_strategy": self.chunk_strategy,
            "chunk_size": self.chunk_size,
            "top_k": self.top_k,
            "prompt_type": self.prompt_type,
        }
    
    def get_label(self) -> str:
        """Human-readable label for this config."""
        return (f"{self.embedding_model} | {self.vector_store} | "
                f"{self.llm_model} | {self.chunk_strategy}({self.chunk_size})")


class RAGPipeline:
    """
    Full RAG pipeline that can be configured with different components.
    Supports ingesting documents, building the vector index, and answering queries.
    """
    
    def __init__(self, pipeline_config: PipelineConfig = None):
        """
        Args:
            pipeline_config: Configuration for this pipeline instance
        """
        self.config = pipeline_config or PipelineConfig()
        
        # These are initialized lazily (on first use)
        self._embedding_manager = None
        self._vector_store = None
        self._llm = None
        self._chunker = None
    
    @property
    def embedding_manager(self) -> EmbeddingManager:
        if self._embedding_manager is None:
            self._embedding_manager = EmbeddingManager(self.config.embedding_model)
        return self._embedding_manager
    
    @property
    def vector_store(self):
        if self._vector_store is None:
            dim = config.EMBEDDING_MODELS[self.config.embedding_model]["dimension"]
            
            if self.config.vector_store == "chroma":
                collection_name = (f"papers_{self.config.embedding_model}_"
                                   f"{self.config.chunk_strategy}_{self.config.chunk_size}")
                self._vector_store = ChromaStore(collection_name=collection_name)
            elif self.config.vector_store == "faiss":
                persist_dir = os.path.join(
                    config.FAISS_PERSIST_DIR,
                    f"{self.config.embedding_model}_{self.config.chunk_strategy}_{self.config.chunk_size}"
                )
                self._vector_store = FAISSStore(dimension=dim, persist_dir=persist_dir)
            else:
                raise ValueError(f"Unknown vector store: {self.config.vector_store}")
        
        return self._vector_store
    
    @property
    def llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM(model_name=self.config.llm_model)
        return self._llm
    
    @property
    def chunker(self) -> Chunker:
        if self._chunker is None:
            self._chunker = Chunker(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
        return self._chunker
    
    def ingest_document(self, file_path: str, remove_references: bool = True) -> int:
        """
        Ingest a single document: load → preprocess → chunk → embed → store.
        
        Args:
            file_path: Path to the document
            remove_references: Whether to remove references section
            
        Returns:
            Number of chunks created
        """
        print(f"\n📄 Ingesting: {os.path.basename(file_path)}")
        
        # Step 1: Load
        print("  1. Loading document...")
        doc = load_document(file_path)
        
        # Step 2: Preprocess
        print("  2. Preprocessing...")
        doc = preprocess_document(doc, remove_references=remove_references)
        
        if not doc["text"].strip():
            print("  ⚠ Document is empty after preprocessing, skipping.")
            return 0
        
        # Step 3: Chunk
        print(f"  3. Chunking (strategy={self.config.chunk_strategy}, "
              f"size={self.config.chunk_size})...")
        chunks = self.chunker.chunk_document(doc, strategy=self.config.chunk_strategy)
        print(f"     → {len(chunks)} chunks created")
        
        if not chunks:
            print("  ⚠ No chunks created, skipping.")
            return 0
        
        # Step 4: Embed
        print(f"  4. Embedding ({self.config.embedding_model})...")
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        t0 = time.time()
        embeddings = self.embedding_manager.embed_texts(texts)
        embed_time = time.time() - t0
        print(f"     → Embedded in {embed_time:.2f}s")
        
        # Step 5: Store
        print(f"  5. Storing in {self.config.vector_store}...")
        self.vector_store.add_documents(texts, embeddings, metadatas)
        
        print(f"  ✅ Done! {len(chunks)} chunks indexed.")
        return len(chunks)
    
    def ingest_directory(self, dir_path: str, remove_references: bool = True) -> int:
        """
        Ingest all documents from a directory.
        
        Args:
            dir_path: Path to directory with documents
            remove_references: Whether to remove references sections
            
        Returns:
            Total number of chunks created
        """
        print(f"\n📁 Ingesting directory: {dir_path}")
        
        total_chunks = 0
        supported = {".pdf", ".txt", ".md", ".rst"}
        
        for filename in sorted(os.listdir(dir_path)):
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported:
                file_path = os.path.join(dir_path, filename)
                total_chunks += self.ingest_document(file_path, remove_references)
        
        print(f"\n📊 Total: {total_chunks} chunks indexed from {dir_path}")
        return total_chunks
    
    def query(self, question: str) -> dict:
        """
        Answer a question using the RAG pipeline.
        
        Steps:
        1. Embed the question
        2. Retrieve top-K relevant chunks
        3. Build prompt with context
        4. Generate answer with LLM
        
        Args:
            question: User's question string
            
        Returns:
            Dict with 'answer', 'sources', 'retrieval_scores', 'timings', 'config'
        """
        timings = {}
        
        # Step 1: Embed query
        t0 = time.time()
        query_embedding = self.embedding_manager.embed_query(question)
        timings["embedding_time"] = round(time.time() - t0, 3)
        
        # Step 2: Retrieve relevant chunks
        t0 = time.time()
        results = self.vector_store.search(query_embedding, top_k=self.config.top_k)
        timings["retrieval_time"] = round(time.time() - t0, 3)
        
        if not results:
            return {
                "answer": "No documents found in the knowledge base. Please ingest some documents first.",
                "sources": [],
                "retrieval_scores": [],
                "timings": timings,
                "config": self.config.to_dict()
            }
        
        # Step 3: Build prompt
        if self.config.prompt_type == "summary":
            prompt = get_summary_prompt(results)
        elif self.config.prompt_type == "comparison":
            prompt = get_comparison_prompt(question, results)
        else:
            prompt = get_qa_prompt(question, results)
        
        # Step 4: Generate answer
        t0 = time.time()
        answer = self.llm.generate(prompt)
        timings["generation_time"] = round(time.time() - t0, 3)
        timings["total_time"] = round(
            timings["embedding_time"] + timings["retrieval_time"] + timings["generation_time"], 3
        )
        
        # Format sources for display
        sources = []
        for r in results:
            sources.append({
                "text": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
                "full_text": r["text"],
                "score": r["score"],
                "source": r.get("metadata", {}).get("source", "Unknown"),
                "chunk_index": r.get("metadata", {}).get("chunk_index", "?")
            })
        
        return {
            "answer": answer,
            "sources": sources,
            "retrieval_scores": [r["score"] for r in results],
            "timings": timings,
            "config": self.config.to_dict()
        }
    
    def query_stream(self, question: str):
        """
        Stream a response for the Streamlit UI.
        Yields chunks of the answer as they are generated.
        
        Args:
            question: User's question
            
        Yields:
            Dict updates with partial answer, and a final dict with full results
        """
        # Embed + Retrieve (non-streaming)
        query_embedding = self.embedding_manager.embed_query(question)
        results = self.vector_store.search(query_embedding, top_k=self.config.top_k)
        
        if not results:
            yield {"type": "answer_chunk", "text": "No documents found. Please ingest documents first."}
            yield {"type": "done", "sources": [], "retrieval_scores": []}
            return
        
        # Build prompt
        prompt = get_qa_prompt(question, results)
        
        # Stream generation
        for chunk in self.llm.generate_stream(prompt):
            yield {"type": "answer_chunk", "text": chunk}
        
        # Final metadata
        sources = []
        for r in results:
            sources.append({
                "text": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
                "full_text": r["text"],
                "score": r["score"],
                "source": r.get("metadata", {}).get("source", "Unknown"),
            })
        
        yield {
            "type": "done",
            "sources": sources,
            "retrieval_scores": [r["score"] for r in results]
        }
    
    def clear_index(self):
        """Clear the vector store index."""
        self.vector_store.clear()
        print("  ✓ Index cleared")
    
    def get_stats(self) -> dict:
        """Get pipeline statistics."""
        return {
            "config": self.config.to_dict(),
            "vector_store": self.vector_store.get_stats(),
            "embedding_model": self.embedding_manager.get_info(),
            "llm": self.llm.get_info()
        }
