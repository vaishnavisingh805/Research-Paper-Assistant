"""
RAG Research Paper Assistant – Streamlit Application
Clean, guided step-by-step interface for uploading papers and asking questions.
"""

import streamlit as st
import os
import sys
import time
import tempfile
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from rag.pipeline import RAGPipeline, PipelineConfig
from llm.llm_manager import check_ollama_status

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Research Paper RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# Custom CSS – Clean, modern, readable
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global */
    .stApp { background-color: #0e1117; font-family: 'Inter', sans-serif; }
    [data-testid="stSidebar"] { background-color: #161b22; }

    /* Step cards */
    .step-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        margin: 12px 0;
    }
    .step-card h3 { margin-top: 0; color: #e6edf3; }

    /* Active step highlight */
    .step-active {
        border-color: #58a6ff;
        box-shadow: 0 0 0 1px #58a6ff;
    }

    /* Answer display */
    .answer-display {
        background: #0d1117;
        border: 1px solid #238636;
        border-left: 4px solid #238636;
        border-radius: 8px;
        padding: 20px;
        margin: 16px 0;
        color: #e6edf3;
        font-size: 1em;
        line-height: 1.7;
    }

    /* Source chunk card */
    .source-chunk {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 14px;
        margin: 6px 0;
        font-size: 0.9em;
    }

    /* Status pill */
    .pill-green {
        display: inline-block;
        background: #238636;
        color: white;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }
    .pill-red {
        display: inline-block;
        background: #da3633;
        color: white;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }
    .pill-blue {
        display: inline-block;
        background: #1f6feb;
        color: white;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }

    /* Config badge */
    .config-badge {
        display: inline-block;
        background: #21262d;
        border: 1px solid #30363d;
        color: #8b949e;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.75em;
        font-family: monospace;
        margin: 2px;
    }

    /* Comparison columns */
    .compare-col {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 20px;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Better button styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "ingested_count" not in st.session_state:
    st.session_state.ingested_count = 0
if "history" not in st.session_state:
    st.session_state.history = []


# ─────────────────────────────────────────────
# Helper: Create pipeline with given config
# ─────────────────────────────────────────────
def get_or_create_pipeline(embed="MiniLM", vs="chroma", llm="tinyllama",
                            strategy="recursive", chunk_size=512, top_k=5):
    cfg = PipelineConfig(
        embedding_model=embed,
        vector_store=vs,
        llm_model=llm,
        chunk_strategy=strategy,
        chunk_size=chunk_size,
        top_k=top_k,
    )
    return RAGPipeline(cfg)


def ensure_ingested(pipeline):
    """Make sure the pipeline has documents. Auto-ingest sample papers if empty."""
    try:
        stats = pipeline.vector_store.get_stats()
        count = stats.get("document_count", 0)
    except Exception:
        count = 0

    if count == 0 and os.path.isdir(config.DATA_DIR):
        pipeline.ingest_directory(config.DATA_DIR)
        count_after = pipeline.vector_store.get_stats().get("document_count", 0)
        return count_after
    return count


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 📚 Research Paper RAG Assistant")
st.caption("Upload research papers → Ask questions → Get AI-powered answers with citations. 100% local, no API keys.")

# Ollama status check (compact)
ollama_status = check_ollama_status()
if ollama_status["server_running"]:
    installed = [m for m, info in ollama_status["models"].items() if info["installed"]]
    st.markdown(
        f'<span class="pill-green">● Ollama Running</span> &nbsp; '
        f'Models: {", ".join(f"<code>{m}</code>" for m in installed)}',
        unsafe_allow_html=True,
    )
else:
    st.markdown('<span class="pill-red">● Ollama Offline</span> – Please start Ollama first', unsafe_allow_html=True)
    st.stop()

st.markdown("---")

# ─────────────────────────────────────────────
# PAGE NAVIGATION
# ─────────────────────────────────────────────
page = st.radio(
    "Navigate",
    ["🏠 Home – Ask Questions", "📄 Upload Papers", "📊 Compare Configurations"],
    horizontal=True,
    label_visibility="collapsed",
)


# ═══════════════════════════════════════════════
# PAGE 1: HOME – ASK QUESTIONS
# ═══════════════════════════════════════════════
if page == "🏠 Home – Ask Questions":

    # --- Sidebar: Quick Config ---
    with st.sidebar:
        st.markdown("### ⚙️ Pipeline Settings")
        st.caption("Change the RAG configuration below.")
        
        sb_embed = st.selectbox("Embedding Model", list(config.EMBEDDING_MODELS.keys()),
                                format_func=lambda x: f"{x} ({config.EMBEDDING_MODELS[x]['dimension']}d)")
        sb_vs = st.selectbox("Vector Database", config.VECTOR_STORES,
                             format_func=lambda x: "ChromaDB" if x == "chroma" else "FAISS")
        sb_llm = st.selectbox("LLM Model", list(config.LLM_MODELS.keys()),
                              format_func=lambda x: f"{x} – {config.LLM_MODELS[x]['description']}")
        sb_chunk = st.selectbox("Chunk Strategy", config.CHUNKING_STRATEGIES)
        sb_size = st.select_slider("Chunk Size", options=config.CHUNK_SIZES, value=512)
        sb_topk = st.select_slider("Top-K Results", options=config.TOP_K_VALUES, value=5)

        if st.button("🔄 Apply Settings", use_container_width=True):
            st.session_state.pipeline = get_or_create_pipeline(
                sb_embed, sb_vs, sb_llm, sb_chunk, sb_size, sb_topk
            )
            st.session_state.ingested = False
            st.success("Settings applied!")

    # Auto-init pipeline
    if st.session_state.pipeline is None:
        st.session_state.pipeline = get_or_create_pipeline()

    # Show current config
    cfg = st.session_state.pipeline.config
    badges = (
        f'<span class="config-badge">📐 {cfg.chunk_strategy} ({cfg.chunk_size})</span>'
        f'<span class="config-badge">🔢 {cfg.embedding_model}</span>'
        f'<span class="config-badge">🗄️ {cfg.vector_store}</span>'
        f'<span class="config-badge">🤖 {cfg.llm_model}</span>'
        f'<span class="config-badge">🎯 top-{cfg.top_k}</span>'
    )
    st.markdown(f"**Current config:** {badges}", unsafe_allow_html=True)

    # Auto-ingest on first use
    if not st.session_state.ingested:
        with st.spinner("📥 Preparing knowledge base (ingesting sample papers)..."):
            count = ensure_ingested(st.session_state.pipeline)
            st.session_state.ingested = True
            st.session_state.ingested_count = count

    st.markdown(f'<span class="pill-blue">📄 {st.session_state.ingested_count} chunks indexed</span>',
                unsafe_allow_html=True)

    # --- Main Query Interface ---
    st.markdown("### 💬 Ask a Question")

    query = st.text_area(
        "Type your question about the research papers:",
        placeholder="e.g., What is the Transformer architecture and how does it work?",
        height=80,
        label_visibility="collapsed",
    )

    if st.button("🚀 Get Answer", type="primary", use_container_width=True) and query:
        with st.spinner("🔍 Retrieving context and generating answer..."):
            result = st.session_state.pipeline.query(query)

        # Answer
        st.markdown("#### 💡 Answer")
        st.markdown(f'<div class="answer-display">{result["answer"]}</div>', unsafe_allow_html=True)

        # Timings
        t = result["timings"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("⚡ Embed", f"{t['embedding_time']}s")
        c2.metric("🔍 Retrieve", f"{t['retrieval_time']}s")
        c3.metric("🤖 Generate", f"{t['generation_time']}s")
        c4.metric("⏱️ Total", f"{t['total_time']}s")

        # Sources
        st.markdown("#### 📎 Retrieved Sources")
        for i, src in enumerate(result["sources"], 1):
            with st.expander(f"Source {i} — {src['source']} (score: {src['score']:.4f})"):
                st.text(src["full_text"])

        # Save to history
        st.session_state.history.append({"q": query, "a": result["answer"],
                                          "time": t["total_time"], "cfg": cfg.get_label()})

    # --- Chat History ---
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 📜 Recent Questions")
        for item in reversed(st.session_state.history[-5:]):
            with st.expander(f"❓ {item['q'][:90]}"):
                st.markdown(item["a"])
                st.caption(f"Config: {item['cfg']} | Time: {item['time']}s")


# ═══════════════════════════════════════════════
# PAGE 2: UPLOAD PAPERS
# ═══════════════════════════════════════════════
elif page == "📄 Upload Papers":

    st.markdown("### 📤 Upload Your Research Papers")
    st.markdown("Upload PDFs or text files to add them to the knowledge base.")

    if st.session_state.pipeline is None:
        st.session_state.pipeline = get_or_create_pipeline()

    uploaded = st.file_uploader(
        "Drag & drop your files here",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded and st.button("📥 Ingest Uploaded Files", type="primary", use_container_width=True):
        progress = st.progress(0)
        for i, f in enumerate(uploaded):
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(f.name)[1]) as tmp:
                tmp.write(f.getbuffer())
                tmp_path = tmp.name
            try:
                n = st.session_state.pipeline.ingest_document(tmp_path)
                st.success(f"✅ **{f.name}** → {n} chunks indexed")
                st.session_state.ingested_count += n
            except Exception as e:
                st.error(f"❌ **{f.name}**: {e}")
            finally:
                os.unlink(tmp_path)
            progress.progress((i + 1) / len(uploaded))
        st.session_state.ingested = True
        st.balloons()

    # Sample papers section
    st.markdown("---")
    st.markdown("### 📁 Sample Papers (Pre-loaded)")
    sample_dir = config.DATA_DIR
    if os.path.isdir(sample_dir):
        files = [f for f in os.listdir(sample_dir) if f.endswith((".pdf", ".txt", ".md"))]
        if files:
            for f in files:
                st.markdown(f"- 📄 `{f}`")
            if st.button("📥 Ingest All Sample Papers", use_container_width=True):
                with st.spinner("Ingesting..."):
                    total = st.session_state.pipeline.ingest_directory(sample_dir)
                    st.session_state.ingested = True
                    st.session_state.ingested_count = total
                st.success(f"✅ Done! {total} chunks from {len(files)} files.")

    # Stats
    st.markdown("---")
    st.markdown("### 📊 Current Index Stats")
    try:
        stats = st.session_state.pipeline.vector_store.get_stats()
        st.json(stats)
    except Exception:
        st.info("No index data yet. Ingest some documents first.")


# ═══════════════════════════════════════════════
# PAGE 3: COMPARE CONFIGURATIONS
# ═══════════════════════════════════════════════
elif page == "📊 Compare Configurations":

    st.markdown("### 📊 Side-by-Side Configuration Comparison")
    st.markdown("Run the **same question** with two different RAG setups and compare answers, speed, and retrieval quality.")
    st.info("💡 Documents are **auto-ingested** for each config from sample papers if needed.")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### ⚙️ Config A")
        a_embed = st.selectbox("Embedding", list(config.EMBEDDING_MODELS.keys()), key="a_e")
        a_vs = st.selectbox("Vector DB", config.VECTOR_STORES, key="a_v",
                            format_func=lambda x: "ChromaDB" if x == "chroma" else "FAISS")
        a_llm = st.selectbox("LLM", list(config.LLM_MODELS.keys()), key="a_l")
        a_chunk = st.selectbox("Chunk Size", config.CHUNK_SIZES, key="a_c", index=1)

    with col_right:
        st.markdown("#### ⚙️ Config B")
        b_embed = st.selectbox("Embedding", list(config.EMBEDDING_MODELS.keys()), key="b_e",
                               index=min(1, len(config.EMBEDDING_MODELS) - 1))
        b_vs = st.selectbox("Vector DB", config.VECTOR_STORES, key="b_v",
                            index=min(1, len(config.VECTOR_STORES) - 1),
                            format_func=lambda x: "ChromaDB" if x == "chroma" else "FAISS")
        b_llm = st.selectbox("LLM", list(config.LLM_MODELS.keys()), key="b_l",
                             index=min(1, len(config.LLM_MODELS) - 1))
        b_chunk = st.selectbox("Chunk Size", config.CHUNK_SIZES, key="b_c", index=2)

    st.markdown("---")
    cmp_query = st.text_input("🔍 Question to compare:", placeholder="e.g., What is BERT?")

    if st.button("🔬 Run Comparison", type="primary", use_container_width=True) and cmp_query:
        cfgA = PipelineConfig(embedding_model=a_embed, vector_store=a_vs,
                              llm_model=a_llm, chunk_size=a_chunk)
        cfgB = PipelineConfig(embedding_model=b_embed, vector_store=b_vs,
                              llm_model=b_llm, chunk_size=b_chunk)

        results = {}
        for label, cfg in [("A", cfgA), ("B", cfgB)]:
            with st.spinner(f"⏳ Running Config {label}..."):
                pipe = RAGPipeline(cfg)
                ensure_ingested(pipe)
                results[label] = pipe.query(cmp_query)

        rA, rB = results["A"], results["B"]

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown(f"**Config A:** `{cfgA.get_label()}`")
            st.markdown(f'<div class="answer-display">{rA["answer"]}</div>', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("⏱️ Total Time", f"{rA['timings']['total_time']}s")
            avg_a = sum(rA['retrieval_scores']) / len(rA['retrieval_scores']) if rA['retrieval_scores'] else 0
            m2.metric("📊 Avg Score", f"{avg_a:.4f}")

        with col_b:
            st.markdown(f"**Config B:** `{cfgB.get_label()}`")
            st.markdown(f'<div class="answer-display">{rB["answer"]}</div>', unsafe_allow_html=True)
            m3, m4 = st.columns(2)
            m3.metric("⏱️ Total Time", f"{rB['timings']['total_time']}s")
            avg_b = sum(rB['retrieval_scores']) / len(rB['retrieval_scores']) if rB['retrieval_scores'] else 0
            m4.metric("📊 Avg Score", f"{avg_b:.4f}")

        # Comparison table
        st.markdown("---")
        st.markdown("#### 📋 Comparison Summary")
        comp_df = pd.DataFrame({
            "Metric": ["Embedding Time", "Retrieval Time", "Generation Time", "Total Time", "Avg Retrieval Score"],
            "Config A": [f"{rA['timings']['embedding_time']}s", f"{rA['timings']['retrieval_time']}s",
                         f"{rA['timings']['generation_time']}s", f"{rA['timings']['total_time']}s", f"{avg_a:.4f}"],
            "Config B": [f"{rB['timings']['embedding_time']}s", f"{rB['timings']['retrieval_time']}s",
                         f"{rB['timings']['generation_time']}s", f"{rB['timings']['total_time']}s", f"{avg_b:.4f}"],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.caption("Research Paper RAG Assistant • Streamlit + Ollama + HuggingFace • No API Keys")
