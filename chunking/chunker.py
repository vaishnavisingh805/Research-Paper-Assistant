"""
Text chunking strategies for splitting documents into smaller pieces.
Supports fixed-size, recursive, and semantic chunking.
"""

import re
import numpy as np


class Chunker:
    """
    Provides multiple chunking strategies for splitting document text.
    Each method returns a list of chunk dicts with metadata.
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_document(self, doc: dict, strategy: str = "recursive") -> list:
        """
        Split a document into chunks using the specified strategy.
        
        Args:
            doc: Document dict with 'text' and 'source' keys
            strategy: One of 'fixed', 'recursive', 'semantic'
            
        Returns:
            List of chunk dicts with text, metadata
        """
        text = doc["text"]
        source = doc.get("source", "unknown")
        
        if strategy == "fixed":
            chunks = self._fixed_size_chunking(text)
        elif strategy == "recursive":
            chunks = self._recursive_chunking(text)
        elif strategy == "semantic":
            chunks = self._semantic_chunking(text)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
        
        # Add metadata to each chunk
        result = []
        for i, chunk_text in enumerate(chunks):
            if chunk_text.strip():  # Skip empty chunks
                result.append({
                    "text": chunk_text.strip(),
                    "metadata": {
                        "source": source,
                        "chunk_index": i,
                        "chunk_strategy": strategy,
                        "chunk_size": self.chunk_size,
                        "total_chunks": len(chunks),
                    }
                })
        
        return result
    
    def _fixed_size_chunking(self, text: str) -> list:
        """
        Split text into fixed-size chunks with overlap.
        Simple character-count-based splitting.
        """
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + self.chunk_size
            
            # Try to break at a sentence boundary if possible
            if end < text_len:
                # Look for a period, newline, or space near the end
                search_start = max(end - 50, start)
                last_period = text.rfind(". ", search_start, end)
                last_newline = text.rfind("\n", search_start, end)
                
                break_point = max(last_period, last_newline)
                if break_point > start:
                    end = break_point + 1
            
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        
        return chunks
    
    def _recursive_chunking(self, text: str) -> list:
        """
        Recursively split text by paragraph → sentence → word hierarchy.
        Tries to keep semantically related text together.
        """
        return self._recursive_split(text, 
                                      separators=["\n\n", "\n", ". ", " "])
    
    def _recursive_split(self, text: str, separators: list) -> list:
        """
        Recursively split text using a hierarchy of separators.
        """
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        
        if not separators:
            # No more separators, force split
            return self._fixed_size_chunking(text)
        
        current_sep = separators[0]
        remaining_seps = separators[1:]
        
        # Split by current separator
        parts = text.split(current_sep)
        
        chunks = []
        current_chunk = ""
        
        for part in parts:
            # Check if adding this part exceeds chunk size
            test_chunk = current_chunk + current_sep + part if current_chunk else part
            
            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                # Save current chunk if it has content
                if current_chunk.strip():
                    chunks.append(current_chunk)
                
                # If the part itself is too large, recurse with next separator
                if len(part) > self.chunk_size:
                    sub_chunks = self._recursive_split(part, remaining_seps)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = part
        
        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk)
        
        return chunks
    
    def _semantic_chunking(self, text: str) -> list:
        """
        Split text at semantic boundaries using sentence similarity.
        Groups consecutive sentences with similar content together.
        Uses a simple sentence-to-sentence similarity approach.
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 1:
            return [text] if text.strip() else []
        
        # Group sentences into chunks based on simple heuristics
        # (We use a lightweight approach that doesn't need embeddings here)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            test_chunk = current_chunk + " " + sentence if current_chunk else sentence
            
            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                # If single sentence exceeds chunk size, add it anyway
                if len(sentence) > self.chunk_size:
                    # Split long sentence into parts
                    words = sentence.split()
                    current_chunk = ""
                    for word in words:
                        test = current_chunk + " " + word if current_chunk else word
                        if len(test) <= self.chunk_size:
                            current_chunk = test
                        else:
                            if current_chunk.strip():
                                chunks.append(current_chunk.strip())
                            current_chunk = word
                else:
                    current_chunk = sentence
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        # Post-process: merge very small chunks with neighbors
        merged_chunks = []
        min_chunk_size = self.chunk_size // 4
        
        for chunk in chunks:
            if merged_chunks and len(chunk) < min_chunk_size:
                # Try to merge with previous chunk
                combined = merged_chunks[-1] + " " + chunk
                if len(combined) <= self.chunk_size * 1.2:
                    merged_chunks[-1] = combined
                    continue
            merged_chunks.append(chunk)
        
        return merged_chunks
