"""Pre-download embedding models so they work offline in Streamlit."""
import os
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from sentence_transformers import SentenceTransformer
import numpy as np

print("Downloading MiniLM model...")
m1 = SentenceTransformer("all-MiniLM-L6-v2")
test1 = m1.encode(["test sentence"])
print(f"  ✓ MiniLM loaded, dimension: {test1.shape[1]}")

print("Downloading MPNet model...")
m2 = SentenceTransformer("all-mpnet-base-v2")
test2 = m2.encode(["test sentence"])
print(f"  ✓ MPNet loaded, dimension: {test2.shape[1]}")

print("\n✅ Both models downloaded and cached locally!")
print("They will now work offline in Streamlit.")
