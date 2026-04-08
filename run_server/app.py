import streamlit as st
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from core.document_processor import DocumentProcessor
from core.vector_store import build_vector_store
from core.rag_engine import RAGEngine
from core.vector_store import VectorStore
from core.config import (
    STREAMLIT_PAGE_TITLE,
    STREAMLIT_PAGE_ICON,
    DOCUMENTS_DIR,
    OLLAMA_MODEL
)

st.markdown("""
<style>

/* 🌙 Dark Background */
.stApp {
    background-color: #0f172a;
}

/* 🌸 Main text FIX */
html, body, [class*="css"]  {
    color: #f9fafb !important;   /* WHITE TEXT */
}

/* 🌸 Headings */
h1, h2, h3 {
    color: #f472b6 !important;   /* pink accent */
    font-weight: 700;
}

/* 🌸 Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1e293b;
}

section[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}

/* 🌸 Chat messages */
[data-testid="stChatMessage"] {
    background-color: #1e293b;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 10px;
}

/* 🌸 Input box */
textarea {
    background-color: #1e293b !important;
    color: #ffffff !important;
    border: 1px solid #f472b6 !important;
}

/* 🌸 Placeholder */
textarea::placeholder {
    color: #9ca3af !important;
}

/* 🌸 Buttons */
.stButton>button {
    background-color: #ec4899;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton>button:hover {
    background-color: #db2777;
}

/* 🌸 File uploader */
[data-testid="stFileUploader"] {
    background-color: #1e293b;
    border: 1px dashed #f472b6;
    border-radius: 10px;
    padding: 10px;
}

/* 🌸 Footer */
footer {
    color: #9ca3af;
}

</style>
""", unsafe_allow_html=True)

# Page config
st.set_page_config(
    page_title=STREAMLIT_PAGE_TITLE,
    page_icon="💖",
    layout="wide"
)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "vector_store_ready" not in st.session_state:
    st.session_state.vector_store_ready = False


def initialize_rag():
    try:
        vector_store = VectorStore()
        vector_store.load_vector_store("tax_policy_index")
        st.session_state.rag_engine = RAGEngine(vector_store)
        st.session_state.vector_store_ready = True
        return True
    except:
        return False


def process_pdf(uploaded_file):
    with st.spinner("📄 Processing your document..."):
        pdf_path = DOCUMENTS_DIR / uploaded_file.name
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        processor = DocumentProcessor()
        chunks = processor.process_pdf(str(pdf_path))

        with st.spinner("💡 Creating smart knowledge base..."):
            build_vector_store(chunks, "tax_policy_index")

        st.success(f"✨ Processed {len(chunks)} sections successfully!")
        initialize_rag()


# 🌸 Sidebar
with st.sidebar:
    st.title("🌷 Settings")

    st.markdown("### 📁 Manage Documents")

    if not st.session_state.vector_store_ready:
        initialize_rag()

    if st.session_state.vector_store_ready:
        st.success("💖 Ready to assist you!")
        st.info(f"🤖 Model: {OLLAMA_MODEL}")
    else:
        st.warning("📄 Upload a document to begin")

    uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

    if uploaded_file and st.button("✨ Process Document"):
        process_pdf(uploaded_file)
        st.rerun()

    st.markdown("---")

    with st.expander("⚙️ Advanced Settings"):
        k = st.slider("Context depth", 1, 10, 4)
        st.session_state.k = k

    st.markdown("---")

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# 🌸 Main UI
st.title("💖 Smart Policy Assistant")
st.markdown("Ask questions and get insights from your documents in a friendly way.")

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if "sources" in msg and msg["sources"]:
            with st.expander("📚 View Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    page = src['metadata'].get('page', 'N/A')
                    st.markdown(f"**Source {i} (Page {page})**")
                    st.text(src["content"][:300] + "...")
                    st.markdown("---")

# Chat input
if prompt := st.chat_input("💬 Ask anything..."):
    if not st.session_state.vector_store_ready:
        st.error("⚠️ Please upload a document first")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("💭 Thinking..."):
            try:
                k = st.session_state.get("k", 4)
                response = st.session_state.rag_engine.query(
                    prompt,
                    return_sources=True,
                    k=k
                )

                answer = response["answer"]
                sources = response.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander("📚 Sources"):
                        for i, src in enumerate(sources, 1):
                            page = src['metadata'].get('page', 'N/A')
                            st.markdown(f"**Source {i} (Page {page})**")
                            st.text(src["content"][:300] + "...")
                            st.markdown("---")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"❌ Error: {e}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #c2185b;'>
    💕 Built with care | Secure & private AI
</div>
""", unsafe_allow_html=True)