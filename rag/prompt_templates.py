"""
Prompt templates for the RAG pipeline.
Designed for local LLMs – keep instructions clear and concise.
"""


def get_qa_prompt(query: str, context_chunks: list) -> str:
    """
    Build a Question-Answering prompt with retrieved context.
    
    Args:
        query: User's question
        context_chunks: List of dicts with 'text', 'score', 'metadata'
    
    Returns:
        Formatted prompt string
    """
    # Format context with source citations
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("metadata", {}).get("source", "Unknown")
        score = chunk.get("score", 0)
        context_parts.append(
            f"[Source {i}: {source} (relevance: {score:.2f})]\n{chunk['text']}"
        )
    
    context_str = "\n\n---\n\n".join(context_parts)
    
    prompt = f"""You are a helpful research paper assistant. Answer the question based ONLY on the provided context from research papers. If the context doesn't contain enough information, say so honestly.

### Context from Research Papers:
{context_str}

### Question:
{query}

### Instructions:
- Answer based ONLY on the provided context
- Cite the source numbers [Source 1], [Source 2], etc. when referencing information
- If the context is insufficient, say "The provided papers don't contain enough information to answer this question fully."
- Be concise but thorough

### Answer:
"""
    return prompt


def get_summary_prompt(context_chunks: list) -> str:
    """
    Build a summarization prompt for retrieved context.
    
    Args:
        context_chunks: List of dicts with 'text', 'metadata'
    
    Returns:
        Formatted prompt string
    """
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("metadata", {}).get("source", "Unknown")
        context_parts.append(f"[Source {i}: {source}]\n{chunk['text']}")
    
    context_str = "\n\n---\n\n".join(context_parts)
    
    prompt = f"""You are a research paper assistant. Summarize the following content from research papers.

### Content:
{context_str}

### Instructions:
- Provide a clear, structured summary
- Highlight key findings and contributions
- Cite sources using [Source 1], [Source 2], etc.

### Summary:
"""
    return prompt


def get_comparison_prompt(query: str, context_chunks: list) -> str:
    """
    Build a comparison/analysis prompt.
    
    Args:
        query: User's question about comparing concepts
        context_chunks: List of dicts with 'text', 'metadata'
    
    Returns:
        Formatted prompt string
    """
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("metadata", {}).get("source", "Unknown")
        context_parts.append(f"[Source {i}: {source}]\n{chunk['text']}")
    
    context_str = "\n\n---\n\n".join(context_parts)
    
    prompt = f"""You are a research paper assistant. Analyze and compare the following information from research papers.

### Context:
{context_str}

### Question:
{query}

### Instructions:
- Compare different approaches or viewpoints mentioned in the sources
- Highlight similarities and differences
- Cite sources using [Source 1], [Source 2], etc.
- Be analytical and objective

### Analysis:
"""
    return prompt
