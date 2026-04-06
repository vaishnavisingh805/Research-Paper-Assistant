"""
Text preprocessor for cleaning extracted document text.
Removes noise, normalizes whitespace, and optionally strips references.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean and normalize text extracted from documents.
    
    Steps:
    1. Fix encoding artifacts
    2. Remove page numbers and headers/footers
    3. Normalize whitespace
    4. Remove excessive newlines
    5. Clean special characters
    
    Args:
        text: Raw text from document
        
    Returns:
        Cleaned text string
    """
    if not text or not text.strip():
        return ""
    
    # Fix common encoding artifacts
    text = text.replace("\ufb01", "fi")
    text = text.replace("\ufb02", "fl")
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2026", "...")
    
    # Remove page numbers (standalone numbers on a line)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    
    # Remove common header/footer patterns
    text = re.sub(r"^\s*(Page\s+\d+.*|Copyright.*|All rights reserved.*)$", 
                  "", text, flags=re.MULTILINE | re.IGNORECASE)
    
    # Normalize whitespace (but preserve paragraph breaks)
    text = re.sub(r"[ \t]+", " ", text)  # Multiple spaces/tabs → single space
    text = re.sub(r"\n{3,}", "\n\n", text)  # 3+ newlines → double newline
    
    # Clean up hyphenation at line breaks (e.g., "computa-\ntion" → "computation")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    
    # Remove very short lines (likely artifacts)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if len(stripped) > 2 or stripped == "":
            cleaned_lines.append(stripped)
    
    text = "\n".join(cleaned_lines)
    
    # Final whitespace cleanup
    text = text.strip()
    
    return text


def strip_references(text: str) -> str:
    """
    Remove the references/bibliography section from academic papers.
    
    Args:
        text: Full document text
        
    Returns:
        Text without references section
    """
    # Common patterns for reference sections
    patterns = [
        r"\n\s*References\s*\n",
        r"\n\s*REFERENCES\s*\n",
        r"\n\s*Bibliography\s*\n",
        r"\n\s*BIBLIOGRAPHY\s*\n",
        r"\n\s*Works Cited\s*\n",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            # Remove everything from "References" to the end
            text = text[:match.start()]
            break
    
    return text.strip()


def preprocess_document(doc: dict, remove_references: bool = True) -> dict:
    """
    Full preprocessing pipeline for a document.
    
    Args:
        doc: Document dict with 'text' key (from loader)
        remove_references: Whether to strip the references section
        
    Returns:
        Document dict with cleaned text
    """
    text = doc["text"]
    
    # Step 1: Clean text
    text = clean_text(text)
    
    # Step 2: Optionally remove references
    if remove_references:
        text = strip_references(text)
    
    # Update document
    doc = doc.copy()
    doc["text"] = text
    doc["preprocessed"] = True
    
    return doc
