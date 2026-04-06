"""
Document loader for research papers.
Supports PDF and plain text files.
"""

import os
import fitz  # PyMuPDF


def load_pdf(file_path: str) -> dict:
    """
    Extract text from a PDF file using PyMuPDF.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        dict with 'text', 'source', 'num_pages' keys
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")
    
    doc = fitz.open(file_path)
    text_parts = []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text_parts.append(page.get_text())
    
    doc.close()
    
    full_text = "\n".join(text_parts)
    
    return {
        "text": full_text,
        "source": os.path.basename(file_path),
        "file_path": file_path,
        "num_pages": len(text_parts),
        "file_type": "pdf"
    }


def load_text(file_path: str) -> dict:
    """
    Load a plain text file.
    
    Args:
        file_path: Path to the text file
        
    Returns:
        dict with 'text', 'source' keys
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Text file not found: {file_path}")
    
    # Try multiple encodings
    for encoding in ["utf-8", "latin-1", "cp1252"]:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                text = f.read()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Could not decode file: {file_path}")
    
    return {
        "text": text,
        "source": os.path.basename(file_path),
        "file_path": file_path,
        "num_pages": None,
        "file_type": "text"
    }


def load_document(file_path: str) -> dict:
    """
    Load a document based on its file extension.
    
    Args:
        file_path: Path to the document
        
    Returns:
        dict with document data
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext in [".txt", ".md", ".rst"]:
        return load_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def load_directory(dir_path: str) -> list:
    """
    Load all supported documents from a directory.
    
    Args:
        dir_path: Path to the directory
        
    Returns:
        List of document dicts
    """
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"Not a directory: {dir_path}")
    
    supported_extensions = {".pdf", ".txt", ".md", ".rst"}
    documents = []
    
    for filename in sorted(os.listdir(dir_path)):
        ext = os.path.splitext(filename)[1].lower()
        if ext in supported_extensions:
            file_path = os.path.join(dir_path, filename)
            try:
                doc = load_document(file_path)
                documents.append(doc)
                print(f"  ✓ Loaded: {filename}")
            except Exception as e:
                print(f"  ✗ Failed: {filename} – {e}")
    
    print(f"\nLoaded {len(documents)} document(s) from {dir_path}")
    return documents
