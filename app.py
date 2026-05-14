"""
app.py

Entry point for the AI Knowledge Assistant Streamlit frontend.
Run with:
    streamlit run streamlit_app/app.py
"""

import streamlit as st

from services.api_client import ask_question, check_backend_connection, upload_pdf

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🧠",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🧠 AI Knowledge Assistant")
st.markdown(
    "Upload documents and ask questions — powered by a RAG backend.",
    help="Retrieval-Augmented Generation (RAG) pipeline backed by FastAPI.",
)

st.divider()

# ---------------------------------------------------------------------------
# PDF Upload Section
# ---------------------------------------------------------------------------
st.subheader("📄 Upload Document")
st.markdown("Select a PDF to extract, chunk, embed, and index into the knowledge base.")

uploaded_file = st.file_uploader(
    label="Choose a PDF file",
    type=["pdf"],
    help="Only PDF files are supported.",
)

if uploaded_file is not None:
    st.caption(f"Selected: **{uploaded_file.name}** ({uploaded_file.size:,} bytes)")

upload_clicked = st.button("Upload & Index PDF", type="primary", disabled=uploaded_file is None)

if upload_clicked:
    if uploaded_file is None:
        st.warning("⚠️ Please select a PDF file before uploading.")
    else:
        with st.spinner("Processing PDF — extracting, chunking, and indexing…"):
            result = upload_pdf(uploaded_file)

        if result["success"]:
            st.success(f"✅ {result['message']}")
            st.markdown(
                f"""
                | Field | Value |
                |---|---|
                | **Filename** | `{result['filename']}` |
                | **Total Chunks** | {result['total_chunks']} |
                | **Indexed Chunks** | {result['indexed_chunks']} |
                """
            )
        else:
            st.error(f"❌ Upload failed — {result['message']}")

st.divider()

# ---------------------------------------------------------------------------
# Ask a Question Section
# ---------------------------------------------------------------------------
st.subheader("💬 Ask a Question")
st.markdown("Ask anything about your uploaded documents.")

question_input = st.text_area(
    label="Your question",
    placeholder="e.g. What is the refund policy?",
    height=100,
    help="Type a natural language question about the indexed documents.",
)

ask_clicked = st.button(
    "Ask",
    type="primary",
    disabled=not question_input or not question_input.strip(),
)

if ask_clicked:
    if not question_input or not question_input.strip():
        st.warning("⚠️ Please enter a question before submitting.")
    else:
        with st.spinner("Generating response…"):
            qa_result = ask_question(question_input)

        if qa_result["success"]:
            # ── AI Response ────────────────────────────────────────────
            st.subheader("🤖 AI Response")
            st.markdown(qa_result["answer"])
            st.caption(f"Context used: **{qa_result['retrieved_chunks']}** chunk(s)")

            # ── Retrieved Sources ──────────────────────────────────────
            sources = qa_result.get("sources", [])
            if sources:
                st.subheader("📚 Retrieved Sources")
                for src in sources:
                    filename = src.get("source_file_name", "Unknown")
                    chunk_idx = src.get("chunk_index", "?")
                    st.markdown(f"- `{filename}` — Chunk {chunk_idx}")
            else:
                st.caption("No source metadata available for this response.")
        else:
            st.error(f"❌ {qa_result['message']}")

st.divider()

# ---------------------------------------------------------------------------
# Backend connection check
# ---------------------------------------------------------------------------
st.subheader("🔌 Backend Status")

if st.button("Check Backend Connection"):
    with st.spinner("Contacting backend…"):
        result = check_backend_connection()

    if result["connected"]:
        st.success(f"✅ Connected — {result['message']}")
    else:
        st.error(f"❌ Connection failed — {result['message']}")