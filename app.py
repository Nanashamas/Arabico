"""
ArabicDoc Intelligence — Intelligent Arabic PDF Document Search & Retrieval System
===================================================================================
Two-view luxury SaaS flow:
  Page 1: Authentication (Sign In / Sign Up with salted PBKDF2-SHA256 & persistent SQLite sessions)
  Page 2: ChatGPT/Claude-Style Document Assistant Workspace (Sidebar library, Drag & Drop PDFs,
          Direct Text + Arabic OCR, Pre-Storage Title Confirmation & Renaming,
          Exact / Semantic (MiniLM-L12) / Hybrid Search Grid, and Arabic BERT Extractive QA)
"""

import streamlit as st

# Page configuration (called exactly once at entry point)
st.set_page_config(
    page_title="Arabico — Arabic Document Assistant",
    page_icon="ع",
    layout="wide",
    initial_sidebar_state="expanded"
)

from config.settings import BASE_DIR
from database.db_manager import DatabaseManager
from backend.auth_service import AuthService
from frontend.auth_page import render_auth_page


def load_custom_css() -> None:
    """Inject workspace stylesheet via st.html (bypasses Markdown parser)."""
    css_path = BASE_DIR / "frontend" / "styles" / "custom.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.html(f"<style>{f.read()}</style>")


@st.cache_resource
def initialize_auth_services():
    """Instant lightweight singleton for DB + Auth so Page 1 (Sign In / Sign Up) renders immediately."""
    db = DatabaseManager()
    auth_service = AuthService(db_manager=db)
    return db, auth_service


@st.cache_resource(show_spinner="Loading Arabic OCR, MiniLM-L12, QA & RAG engines...")
def initialize_workspace_services(_db: DatabaseManager):
    """
    Lazy singleton NLP service factory cached ONCE in memory across all user sessions and reruns.
    Deferred imports keep Page 1 (Sign In / Sign Up) instantaneous with zero cold-start lag.
    """
    from backend.ocr_engine import ArabicOCREngine
    from backend.embedding_engine import EmbeddingEngine
    from backend.qa_engine import ArabicBERTQAEngine
    from backend.rag_engine import ArabicRAGEngine
    from backend.document_service import DocumentService
    from backend.search_engine import SearchEngine

    ocr = ArabicOCREngine()
    embedder = EmbeddingEngine()
    # Pre-warm MiniLM-L12 ONCE inside @st.cache_resource so every search takes < 100 ms
    embedder.load_model()
    qa_engine = ArabicBERTQAEngine(embedding_engine=embedder)
    rag_engine = ArabicRAGEngine(embedding_engine=embedder)
    doc_service = DocumentService(db_manager=_db, embedding_engine=embedder, ocr_engine=ocr)
    search_engine = SearchEngine(db_manager=_db, embedding_engine=embedder)
    return ocr, embedder, qa_engine, rag_engine, doc_service, search_engine


def _resolve_authenticated_user(auth_service: AuthService):
    """Restore authenticated user from session_state or persistent URL session token."""
    if st.session_state.get("auth_user") is not None:
        return st.session_state["auth_user"]

    token = st.query_params.get("session")
    if isinstance(token, list):
        token = token[0] if token else None

    if token:
        user = auth_service.restore_session(token)
        if user is not None:
            st.session_state["auth_user"] = user
            st.session_state["auth_token"] = token
            return user
        try:
            del st.query_params["session"]
        except Exception:
            pass

    return None


def main() -> None:
    load_custom_css()

    if "ui_lang" not in st.session_state:
        st.session_state["ui_lang"] = "en"

    db, auth_service = initialize_auth_services()

    # Page 1: Authentication Gate (instant load, zero heavy NLP imports)
    current_user = _resolve_authenticated_user(auth_service)
    if current_user is None:
        render_auth_page(auth_service)
        return

    # Page 2: Main ChatGPT/Claude-Style Document Workspace
    from frontend.chat_workspace import render_chat_workspace

    ocr, embedder, qa_engine, rag_engine, doc_service, search_engine = initialize_workspace_services(db)
    render_chat_workspace(
        user=current_user,
        auth_service=auth_service,
        db=db,
        ocr=ocr,
        embedder=embedder,
        doc_service=doc_service,
        search_engine=search_engine,
        qa_engine=qa_engine,
        rag_engine=rag_engine
    )


if __name__ == "__main__":
    main()
