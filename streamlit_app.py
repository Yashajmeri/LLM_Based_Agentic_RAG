"""Agentic RAG — simple, clean Streamlit UI"""

import shutil, sys, tempfile, time
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.graph_builder.graph_builder import GraphBuilder
from src.vectorstore.vectorstore import VectorStore

st.set_page_config(
    page_title="Agentic RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark theme ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Base */
.stApp, [data-testid="stAppViewContainer"] { background: #0d0d0d !important; }
[data-testid="stSidebar"] { background: #161616 !important; border-right: 1px solid #2a2a2a; }
[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stDeployButton"] { display: none !important; }

/* Text */
p, label, li, span, .stMarkdown, .stCaption { color: #d0d0d0 !important; }
h1, h2, h3 { color: #ffffff !important; }

/* Primary button  — purple, used for Load & Index */
[data-testid="stBaseButton-primary"] {
    background: #6c63ff !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
[data-testid="stBaseButton-primary"]:hover { background: #5a52d5 !important; }

/* Secondary buttons — muted outline, used for Add / Clear */
[data-testid="stBaseButton-secondary"] {
    background: transparent !important;
    border: 1px solid #3a3a3a !important;
    color: #aaa !important;
    border-radius: 8px !important;
}
[data-testid="stBaseButton-secondary"]:hover {
    border-color: #6c63ff !important;
    color: #6c63ff !important;
}

/* Inputs */
[data-testid="stTextInput"] input {
    background: #1e1e1e !important;
    border: 1px solid #2a2a2a !important;
    color: #f0f0f0 !important;
    border-radius: 8px !important;
}
[data-testid="stTextInput"] input:focus { border-color: #6c63ff !important; }

/* Chat input bar */
[data-testid="stChatInputContainer"] {
    background: #161616 !important;
    border-top: 1px solid #2a2a2a !important;
}
[data-testid="stChatInputTextArea"] { color: #f0f0f0 !important; }

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #1e1e1e !important;
    border: 1px dashed #3a3a3a !important;
    border-radius: 8px !important;
}

/* Metrics */
[data-testid="stMetric"] { background: #1e1e1e; border-radius: 8px; padding: 12px; }
[data-testid="stMetricValue"] { color: #ffffff !important; }
[data-testid="stMetricLabel"] { color: #888 !important; }

/* Expander */
[data-testid="stExpander"] {
    background: #1e1e1e !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #6c63ff; border-radius: 2px; }
::-webkit-scrollbar-track { background: transparent; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
def _init():
    for k, v in dict(
        messages=[], rag=None, ready=False,
        n_docs=0, n_chunks=0,
        urls=list(Config.DEFAULT_URLS),
        pending_q=None,
    ).items():
        if k not in st.session_state:
            st.session_state[k] = v

# ── Build RAG ─────────────────────────────────────────────────────────────────
def _build_rag(pdfs, urls):
    sources = list(urls)
    tmp = None
    if pdfs:
        tmp = tempfile.mkdtemp()
        for f in pdfs:
            (Path(tmp) / f.name).write_bytes(f.getvalue())
        sources.append(tmp)
    proc = DocumentProcessor(chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP)
    chunks = proc.process_urls(sources)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    if not chunks:
        return None, 0, 0
    vs = VectorStore()
    vs.create_vectorstore(chunks)
    gb = GraphBuilder(retriever=vs.get_retriever(), llm=Config.get_llm())
    gb.build()
    return gb, len(sources), len(chunks)

# ── App ───────────────────────────────────────────────────────────────────────
_init()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Agentic RAG")
    st.caption("LLaMA 3.3 · LangGraph · FAISS")
    st.divider()

    # Documents section
    st.subheader("📂 Load Documents")
    pdfs = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

    new_url = st.text_input("Add a URL", placeholder="https://example.com/article")
    if st.button("Add URL", use_container_width=True):
        u = new_url.strip()
        if u.startswith("http") and u not in st.session_state.urls:
            st.session_state.urls.append(u)
            st.rerun()
        elif u and not u.startswith("http"):
            st.warning("URL must start with http:// or https://")

    if st.session_state.urls:
        st.caption("Queued sources:")
        for i, url in enumerate(st.session_state.urls):
            c1, c2 = st.columns([6, 1])
            c1.caption(f"🔗 {url[8:48]}{'…' if len(url) > 56 else ''}")
            if c2.button("✕", key=f"del_{i}", help="Remove"):
                st.session_state.urls.pop(i)
                st.rerun()

    st.divider()
    if st.button("⚡ Load & Index Documents", type="primary", use_container_width=True,
                 disabled=not (st.session_state.urls or pdfs)):
        with st.spinner("Fetching and indexing…"):
            rag, nd, nc = _build_rag(pdfs, st.session_state.urls)
        if rag:
            st.session_state.update(rag=rag, ready=True, n_docs=nd, n_chunks=nc, messages=[])
            st.toast(f"✅ {nc} chunks indexed from {nd} source(s)")
            st.rerun()
        else:
            st.error("No content found. Check your sources.")

    # Stats section (only when ready)
    if st.session_state.ready:
        st.divider()
        st.subheader("📊 Status")
        c1, c2 = st.columns(2)
        c1.metric("Sources", st.session_state.n_docs)
        c2.metric("Chunks", st.session_state.n_chunks)
        st.success("🟢 System ready")
        st.divider()
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("💬 Chat")

if not st.session_state.ready:
    st.info("👈 Add URLs or upload PDFs in the sidebar, then click **Load & Index Documents** to get started.")
    st.markdown("---")
    st.markdown("**Example questions you can ask once loaded:**")
    examples = [
        "What are the key components of LLM agents?",
        "How do diffusion models generate video?",
        "What memory types do autonomous agents use?",
    ]
    for q in examples:
        if st.button(q, use_container_width=True):
            st.session_state.pending_q = q
            st.rerun()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📄 Sources"):
                for j, doc in enumerate(msg["sources"][:3], 1):
                    meta = getattr(doc, "metadata", {})
                    label = meta.get("source") or meta.get("title") or f"Doc {j}"
                    st.caption(f"**[{j}] {label}**")
                    st.caption(doc.page_content[:300] + "…")

# Chat input
prompt = st.chat_input("Ask a question about your documents…")

# Handle example button clicks
if not prompt and st.session_state.get("pending_q"):
    prompt = st.session_state.pending_q
    st.session_state.pending_q = None

if prompt:
    if not st.session_state.ready:
        st.warning("Load documents first.")
    else:
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                t0 = time.time()
                try:
                    result = st.session_state.rag.run(prompt)
                    answer  = result.get("answer") or "Could not generate an answer."
                    sources = result.get("retrieved_docs") or []
                except Exception as e:
                    answer, sources = f"Error: {e}", []
                elapsed = time.time() - t0

            st.write(answer)
            st.caption(f"⏱ {elapsed:.1f}s")

            if sources:
                with st.expander("📄 Sources"):
                    for j, doc in enumerate(sources[:3], 1):
                        meta = getattr(doc, "metadata", {})
                        label = meta.get("source") or meta.get("title") or f"Doc {j}"
                        st.caption(f"**[{j}] {label}**")
                        st.caption(doc.page_content[:300] + "…")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
