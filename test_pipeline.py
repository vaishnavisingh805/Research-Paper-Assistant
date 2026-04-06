"""Quick end-to-end test of the RAG pipeline."""

from rag.pipeline import RAGPipeline, PipelineConfig

print("=" * 60)
print("TEST: Full RAG Pipeline (MiniLM + ChromaDB + TinyLlama)")
print("=" * 60)

cfg = PipelineConfig(
    embedding_model="MiniLM",
    vector_store="chroma",
    llm_model="tinyllama",
    chunk_strategy="recursive",
    chunk_size=512,
    top_k=3
)

pipeline = RAGPipeline(cfg)

# Step 1: Ingest sample papers
print("\n--- Ingesting sample papers ---")
total = pipeline.ingest_directory("data/sample_papers")

# Step 2: Query
print("\n--- Querying: 'What is the Transformer architecture?' ---")
result = pipeline.query("What is the Transformer architecture?")

print("\n" + "=" * 60)
print("ANSWER:")
print("=" * 60)
print(result["answer"][:800])

num_sources = len(result["sources"])
print(f"\nSources retrieved: {num_sources}")
print(f"Timings: {result['timings']}")

if result["answer"] and "Error" not in result["answer"]:
    print("\n✅ TEST PASSED!")
else:
    print("\n❌ TEST FAILED!")
    print("Answer:", result["answer"])
