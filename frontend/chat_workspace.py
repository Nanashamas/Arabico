"""
ArabicDoc Intelligence - Page 2: Main Workspace (ChatGPT/Claude-Style Document Assistant)
=========================================================================================
Sidebar provides one-click access to all 5 core project views (+ Academic Diagnostics):
  1. Dashboard / Home          (Quick KPI stats: Total, Direct Text, Arabic OCR, Hybrid + Recent docs)
  2. Upload Documents          (Prominent '+' button + Drag & Drop PDFs/Images + Title Confirmation)
  3. Search Documents          (Exact / Semantic / Hybrid + Arabic BERT QA + Paginated Grid/Table/Split)
  4. Document Library          (Manage, filter, inspect, download, and delete all uploaded documents)
  5. Document Details & Viewer (Full metadata + side-by-side PDF/Image Viewer & Extracted Arabic Text)
  +  Academic & Diagnostics    (5 Slide 58 Rules, KerasTuner summary, M9 Benchmark, Engine Health)
"""

import html
import math
import re
import time
import pandas as pd
import streamlit as st
from pathlib import Path
from typing import List, Optional, Dict, Any

from config.settings import DEFAULT_SIMILARITY_THRESHOLD
from database.db_manager import DatabaseManager
from database.models import Document, User
from backend.auth_service import AuthService
from backend.document_service import DocumentService
from backend.search_engine import SearchEngine, SearchResult
from backend.qa_engine import ArabicBERTQAEngine, QAAnswer
from backend.rag_engine import ArabicRAGEngine, RAGResponse
from backend.ocr_engine import ArabicOCREngine
from backend.embedding_engine import EmbeddingEngine
from frontend.components.pdf_viewer import render_pdf_page_image, get_pdf_page_count
from frontend.ai_assistant_page import render_ai_document_assistant_page
from frontend.settings_workspace import render_settings_workspace
from frontend.translations import get_ui_lang, set_ui_lang
from utils.arabic_utils import count_arabic_characters, normalize_arabic_letters, remove_diacritics
from utils.validators import is_image_file, get_file_mime_type


@st.cache_data(show_spinner=False)
def _load_cached_hero_banner(path_str: str) -> str:
    """Cache static hero banner base64 encoding across reruns (immutable static asset only)."""
    import base64
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _is_english_only_query(query: str) -> bool:
    """
    Return True when input contains English/Latin letters and zero Arabic characters.
    Allows Arabic queries with embedded English technical terms or numbers.
    """
    text = (query or "").strip()
    if not text:
        return False
    return bool(re.search(r"[A-Za-z]", text)) and count_arabic_characters(text) == 0


def _arabic_only_warning_text(is_ar: bool) -> str:
    """Return the localized validation message when an English-only query is submitted."""
    return (
        "يرجى كتابة السؤال أو عبارة البحث باللغة العربية."
        if is_ar
        else "Please enter your question or search query in Arabic."
    )


def _render_html(markup: str) -> None:
    """
    Render HTML directly via st.html(...) — bypasses Streamlit's Markdown parser
    completely so HTML tags can NEVER be turned into raw <pre><code> blocks.
    """
    st.html(markup)


def _method_badge_html(method: str) -> str:
    """Render extraction method badge: Direct Text, Arabic OCR, or Hybrid (Direct + OCR)."""
    m = (method or "direct").lower()
    if m == "ocr":
        return '<span class="badge-ocr">Arabic OCR</span>'
    if m == "mixed":
        return '<span class="badge-mixed">Hybrid (Direct + OCR)</span>'
    return '<span class="badge-direct">Direct Text</span>'


def _method_label_plain(method: str) -> str:
    m = (method or "direct").lower()
    if m == "ocr":
        return "Arabic OCR"
    if m == "mixed":
        return "Hybrid (Direct + OCR)"
    return "Direct Text"


def _match_category(match_type: str) -> str:
    mt = (match_type or "").lower()
    if "hybrid" in mt:
        return "Hybrid"
    if "semantic" in mt:
        return "Semantic"
    return "Exact"


def _init_workspace_state() -> None:
    """Initialize all workspace session keys cleanly in one place."""
    defaults = {
        "ws_section": "dashboard",          # Land on sleek Arabico Home hero ('dashboard', 'search', 'viewer', etc.)
        "show_upload_drawer": False,
        "selected_doc_id": None,
        "sidebar_scope_doc_id": 0,          # 0 = All Documents
        "active_viewer_page": 1,
        "ws_query": "",
        "ws_mode": "Hybrid",                # 'Exact', 'Semantic', 'Hybrid'
        "ws_enable_rag": False,             # Default OFF so keyword search stays < 100 ms (no LLM call)
        "ws_rag_fast_mode": True,           # Default ON: Fast Extractive Mode (Instant < 0.1 s); LLM only when explicitly enabled
        "ws_enable_qa": False,              # Arabic BERT Extractive QA
        "ws_search_results": None,
        "ws_rag_response": None,
        "ws_qa_answer": None,
        "ws_qa_notice": None,
        "ws_view_mode": "Grid / Cards",     # 'Grid / Cards', 'Table View', 'Split PDF View'
        "ws_sort_by": "Similarity (High to Low)",
        "ws_threshold": 30,
        "ws_filter_match_type": "All",
        "ws_filter_method": "All",
        "ws_within_filter": "",
        "ws_results_page": 1,
        "ws_results_per_page": 6,
        "ws_last_filter_sig": "",
        "lib_page": 1,
        "chat_threads": {},                 # Persistent conversation threads keyed by scope_id (0 or doc_id)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_search_filters() -> None:
    """Reset all result filters, sorting, and pagination controls to defaults."""
    st.session_state["ws_sort_by"] = "Similarity (High to Low)"
    st.session_state["ws_threshold"] = 30
    st.session_state["ws_filter_match_type"] = "All"
    st.session_state["ws_filter_method"] = "All"
    st.session_state["ws_within_filter"] = ""
    st.session_state["sidebar_scope_doc_id"] = 0
    st.session_state["ws_results_page"] = 1


def render_chat_workspace(
    user: User,
    auth_service: AuthService,
    db: DatabaseManager,
    ocr: ArabicOCREngine,
    embedder: EmbeddingEngine,
    doc_service: DocumentService,
    search_engine: SearchEngine,
    qa_engine: ArabicBERTQAEngine,
    rag_engine: Optional[ArabicRAGEngine] = None
) -> None:
    """Render the full ChatGPT/Claude-style Arabic Document Workspace."""
    _init_workspace_state()
    if rag_engine is None:
        rag_engine = ArabicRAGEngine(embedding_engine=embedder)
    documents = db.get_all_documents()

    if documents and (
        not st.session_state["selected_doc_id"]
        or not any(d.id == st.session_state["selected_doc_id"] for d in documents)
    ):
        st.session_state["selected_doc_id"] = documents[0].id

    # =========================================================================
    # SIDEBAR: Profile, + Upload, 5 Core Navigation Views, Document List
    # =========================================================================
    _render_sidebar(user, auth_service, db, doc_service, documents)

    # =========================================================================
    # VISIBLE ACTIVE-DOCUMENT CONFIRMATION BANNER (Across Main Workspace)
    # =========================================================================
    active_scope_id = st.session_state.get("sidebar_scope_doc_id", 0)
    active_scope_doc = next((d for d in documents if d.id == active_scope_id), None)
    if active_scope_doc is not None:
        b_info, b_view, b_clear = st.columns([7.6, 2.0, 2.4], vertical_alignment="center")
        with b_info:
            st.html(
                f'<div style="background:#FFF8F6; border:1px solid #E5D3AF; border-left:4px solid #790D16; '
                f'border-radius:10px; padding:9px 14px; display:flex; align-items:center; justify-content:space-between; '
                f'flex-wrap:wrap; gap:8px;">'
                f'<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">'
                f'<span style="background:#790D16; color:#FFFFFF; font-size:10.5px; font-weight:700; '
                f'padding:2px 8px; border-radius:999px; letter-spacing:0.03em;">ACTIVE DOCUMENT</span>'
                f'<span dir="rtl" style="font-family:Cairo, Inter, sans-serif; font-size:14px; font-weight:700; '
                f'color:#111827; unicode-bidi:plaintext;">{html.escape(active_scope_doc.display_title)}</span>'
                f'</div>'
                f'<div style="display:flex; align-items:center; gap:6px; font-size:11.5px; color:#6B7280;">'
                f'{_method_badge_html(active_scope_doc.extraction_method)}'
                f'<span>{active_scope_doc.page_count}p</span><span>•</span>'
                f'<span>{html.escape(active_scope_doc.file_size_display)}</span>'
                f'</div>'
                f'</div>'
            )
        with b_view:
            st.button(
                ":material/visibility: Open Viewer",
                key="btn_banner_open_viewer",
                type="secondary",
                width="stretch",
                on_click=_activate_document_scope,
                args=(active_scope_doc.id, "viewer"),
            )
        with b_clear:
            st.button(
                ":material/close: Clear / All Docs",
                key="btn_banner_clear_scope",
                type="secondary",
                width="stretch",
                on_click=_activate_document_scope,
                args=(0,),
            )

    # =========================================================================
    # MAIN AREA ROUTING (All 5 Core Views + Academic Diagnostics)
    # =========================================================================
    section = st.session_state.get("ws_section", "search")

    if section == "dashboard":
        _render_dashboard_view(db, doc_service, search_engine, qa_engine, rag_engine, documents)
    elif section == "upload":
        _render_upload_page_view(doc_service, documents)
    elif section == "assistant":
        render_ai_document_assistant_page(db, search_engine, rag_engine, documents)
    elif section == "library":
        _render_library_view(db, doc_service, documents)
    elif section == "viewer":
        _render_pdf_and_text_viewer(db, doc_service, documents)
    elif section == "diagnostics":
        render_settings_workspace(db, ocr, embedder, qa_engine=qa_engine, rag_engine=rag_engine)
    else:
        _render_assistant_main(db, doc_service, search_engine, qa_engine, rag_engine, documents)


# =============================================================================
# SIDEBAR IMPLEMENTATION
# =============================================================================

def _activate_document_scope(doc_id: int, target_section: Optional[str] = None) -> None:
    """
    Callback (`on_click`) that generically activates a specific document (or 0 for All Documents)
    BEFORE the Streamlit rerun renders any widget, syncing Search, AI Document Assistant, and Viewer
    and clearing stale results to prevent cross-document mixing.
    """
    prev_scope = st.session_state.get("sidebar_scope_doc_id", 0)
    st.session_state["sidebar_scope_doc_id"] = int(doc_id)
    st.session_state["ws_results_page"] = 1

    if int(doc_id) == 0:
        st.session_state["ai_selected_doc_ids"] = []
        st.session_state["ai_doc_multiselect"] = []
    else:
        st.session_state["selected_doc_id"] = int(doc_id)
        st.session_state["active_viewer_page"] = 1
        st.session_state["ai_selected_doc_ids"] = [int(doc_id)]
        st.session_state["ai_doc_multiselect"] = [int(doc_id)]
        st.session_state["ai_sum_doc_select"] = int(doc_id)

    # Clear stale search/RAG/QA state whenever switching active document scope
    if int(doc_id) != prev_scope or target_section in ("search", "viewer"):
        st.session_state["ws_query"] = ""
        st.session_state["assistant_query_box"] = ""
        st.session_state["ws_search_results"] = None
        st.session_state["ws_rag_response"] = None
        st.session_state["ws_qa_answer"] = None
        st.session_state["ws_qa_notice"] = None
        st.session_state["ws_last_chip"] = None

    if target_section:
        st.session_state["ws_section"] = target_section
    elif st.session_state.get("ws_section") not in ("search", "assistant", "viewer"):
        st.session_state["ws_section"] = "search"


def _render_sidebar(
    user: User,
    auth_service: AuthService,
    db: DatabaseManager,
    doc_service: DocumentService,
    documents: List[Document]
) -> None:
    lang = get_ui_lang()
    is_ar = (lang == "ar")
    curr_section = st.session_state.get("ws_section", "search")

    with st.sidebar:
        # 1. BRAND AREA
        brand_sub = "ذكاء المستندات العربية" if is_ar else "Arabic Document AI"
        st.html(
            '<div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">'
            '<div class="brand-emblem" style="width:36px; height:36px; font-size:18px; border-radius:10px;">ع</div>'
            '<div>'
            '<div style="font-size:17px; font-weight:800; color:#241C1E; line-height:1.15; letter-spacing:-0.015em;">Arabico</div>'
            f'<div style="font-size:11px; color:#5B1D2C; font-weight:600;">{brand_sub}</div>'
            '</div>'
            '</div>'
        )

        # 2. PRIMARY NAVIGATION
        if st.button(
            ":material/add: New Chat / Upload" if not is_ar else ":material/add: محادثة جديدة / رفع ملف",
            key="btn_sidebar_plus_upload",
            type="primary",
            width="stretch"
        ):
            _activate_document_scope(0, target_section="search")
            st.session_state.setdefault("chat_threads", {})[0] = []
            st.session_state["show_upload_drawer"] = True
            st.rerun()

        if st.button(
            ":material/home: Home" if not is_ar else ":material/home: الرئيسية",
            key="sb_nav_dashboard",
            type="primary" if curr_section == "dashboard" else "secondary",
            width="stretch"
        ):
            st.session_state["ws_section"] = "dashboard"
            st.rerun()

        st.divider()

        # 3. QUICK DOCUMENTS
        qd_label = f"المستندات السريعة ({len(documents)})" if is_ar else f"Quick Documents ({len(documents)})"
        st.html(
            f'<div style="font-size:11px; font-weight:700; color:#73686B; text-transform:uppercase; '
            f'letter-spacing:0.05em; margin-bottom:6px;">{qd_label}</div>'
        )

        sidebar_search = st.text_input(
            "Filter sidebar documents",
            placeholder="تصفية بالعنوان..." if is_ar else "Filter by title...",
            label_visibility="collapsed",
            key="sidebar_doc_filter"
        )

        is_all = (st.session_state["sidebar_scope_doc_id"] == 0)
        all_docs_lbl = f"جميع المستندات ({len(documents)})" if is_ar else f"All Documents ({len(documents)})"
        st.button(
            all_docs_lbl,
            key="btn_scope_all_docs",
            type="primary" if is_all else "secondary",
            width="stretch",
            on_click=_activate_document_scope,
            args=(0,),
        )

        visible_docs = documents
        if sidebar_search and sidebar_search.strip():
            kw = sidebar_search.strip().lower()
            visible_docs = [
                d for d in documents
                if kw in d.display_title.lower()
                or kw in (d.final_filename or "").lower()
                or kw in (d.extraction_method or "").lower()
            ]

        if not visible_docs:
            st.caption("No documents match this filter.")
            return

        with st.container(height=360, border=False):
            for doc in visible_docs:
                is_selected = (st.session_state["sidebar_scope_doc_id"] == doc.id)
                date_str = (doc.created_at or "")[:10]
                badge = _method_badge_html(doc.extraction_method)
                active_pill = (
                    '<span style="background:#5B1D2C; color:#FFFFFF; font-size:9.5px; font-weight:700; '
                    'padding:1px 6px; border-radius:999px;">Active</span>'
                    if is_selected else ""
                )

                with st.container(border=True):
                    # Clickable document title button — runs on_click BEFORE rerun so sidebar & main view update together
                    card_icon = ":material/check_circle:" if is_selected else ":material/description:"
                    st.button(
                        f"{card_icon} {doc.display_title[:48]}",
                        key=f"sb_card_select_{doc.id}",
                        type="primary" if is_selected else "secondary",
                        help=f"Select & resume '{doc.display_title}' for Search, Q&A, and Viewing",
                        width="stretch",
                        on_click=_activate_document_scope,
                        args=(doc.id,),
                    )

                    # Compact metadata bar underneath clickable title
                    st.html(
                        f'<div style="display:flex; flex-wrap:wrap; gap:5px; align-items:center; '
                        f'font-size:10.5px; color:#6B7280; margin:2px 0 4px 0;">'
                        f'{active_pill}{badge}'
                        f'<span>{doc.page_count}p</span><span>•</span>'
                        f'<span>{html.escape(doc.file_size_display)}</span><span>•</span>'
                        f'<span>{date_str}</span>'
                        f'</div>'
                    )

                    # 4 dynamically bound action icons (unique keys per doc.id)
                    act1, act2, act3, act4 = st.columns(4, gap="small")
                    with act1:
                        st.button(
                            ":material/filter_alt:",
                            key=f"sb_scope_{doc.id}",
                            type="primary" if is_selected else "secondary",
                            help="Scope Search & Q&A to this document",
                            width="stretch",
                            on_click=_activate_document_scope,
                            args=(doc.id, "search"),
                        )

                    with act2:
                        st.button(
                            ":material/visibility:",
                            key=f"sb_open_{doc.id}",
                            type="secondary",
                            help="Open Details & PDF/Image Viewer",
                            width="stretch",
                            on_click=_activate_document_scope,
                            args=(doc.id, "viewer"),
                        )

                    with act3:
                        pdf_p = Path(doc.file_path)
                        if pdf_p.exists():
                            with open(pdf_p, "rb") as f:
                                st.download_button(
                                    ":material/download:",
                                    data=f.read(),
                                    file_name=pdf_p.name,
                                    mime=get_file_mime_type(pdf_p.name),
                                    key=f"sb_dl_{doc.id}",
                                    help="Download renamed file",
                                    width="stretch"
                                )

                    with act4:
                        del_confirm_key = f"sb_del_confirm_{doc.id}"
                        if not st.session_state.get(del_confirm_key, False):
                            if st.button(":material/delete:", key=f"sb_del_{doc.id}", help="Delete document", width="stretch"):
                                st.session_state[del_confirm_key] = True
                                st.rerun()
                        else:
                            if st.button(":material/check:", key=f"sb_del_yes_{doc.id}", type="primary", help="Confirm delete", width="stretch"):
                                doc_service.delete_document(doc.id)
                                st.session_state[del_confirm_key] = False
                                st.session_state["ws_search_results"] = None
                                st.session_state["ws_rag_response"] = None
                                st.session_state["ws_qa_answer"] = None
                                if st.session_state.get("sidebar_scope_doc_id") == doc.id:
                                    st.session_state["sidebar_scope_doc_id"] = 0
                                if st.session_state.get("selected_doc_id") == doc.id:
                                    st.session_state["selected_doc_id"] = None
                                if doc.id in (st.session_state.get("ai_selected_doc_ids") or []):
                                    st.session_state["ai_selected_doc_ids"] = [
                                        did for did in st.session_state["ai_selected_doc_ids"] if did != doc.id
                                    ]
                                st.rerun()

        # 4. BOTTOM AREA: User Identity, Language Toggle, Logout & Collapsed Admin / Diagnostics
        st.divider()
        safe_name = html.escape(user.full_name or "User")
        st.html(
            f'<div style="font-size:12px; color:#73686B; margin-bottom:8px; overflow:hidden; '
            f'text-overflow:ellipsis; white-space:nowrap;">'
            f'{"الحساب:" if is_ar else "Account:"} <strong style="color:#241C1E;">{safe_name}</strong></div>'
        )
        u_col1, u_col2 = st.columns([2, 1], gap="small")
        with u_col1:
            if st.button(":material/logout: Logout" if not is_ar else ":material/logout: خروج", key="btn_sidebar_logout", type="secondary", width="stretch"):
                auth_service.sign_out(st.session_state.get("auth_token"))
                st.session_state.pop("auth_user", None)
                st.session_state.pop("auth_token", None)
                if "session" in st.query_params:
                    del st.query_params["session"]
                st.rerun()
        with u_col2:
            next_lang = "ar" if not is_ar else "en"
            if st.button("AR" if not is_ar else "EN", key="btn_sidebar_lang", type="secondary", help="Switch interface language", width="stretch"):
                set_ui_lang(next_lang)
                st.rerun()

        with st.expander("Admin / Diagnostics" if not is_ar else "الإدارة والتشخيص", expanded=False):
            admin_links = [
                ("diagnostics", ":material/tune:", "Academic & Diagnostics"),
                ("assistant", ":material/smart_toy:", "Multi-Doc AI Chat"),
                ("library", ":material/folder_open:", f"Document Library ({len(documents)})"),
                ("viewer", ":material/picture_as_pdf:", "Document Viewer"),
            ]
            for sec_key, icon_code, label in admin_links:
                if st.button(
                    f"{icon_code} {label}",
                    key=f"sb_admin_{sec_key}",
                    type="primary" if curr_section == sec_key else "secondary",
                    width="stretch",
                ):
                    st.session_state["ws_section"] = sec_key
                    st.rerun()


# =============================================================================
# VIEW 1: CLEAN HOME PAGE (Welcome Hero + 3 Feature Cards + Recent Docs)
# =============================================================================

def _render_dashboard_view(
    db: DatabaseManager,
    doc_service: DocumentService,
    search_engine: SearchEngine,
    qa_engine: ArabicBERTQAEngine,
    rag_engine: ArabicRAGEngine,
    documents: List[Document],
) -> None:
    """Render sleek, airy two-column Arabico Home landing view with inline ChatGPT-style pill composer."""
    import base64

    is_ar = (get_ui_lang() == "ar")
    dir_attr = "rtl" if is_ar else "ltr"
    align_css = "right" if is_ar else "left"
    font_css = "Cairo, Inter, sans-serif" if is_ar else "Inter, Cairo, sans-serif"

    if is_ar:
        eyebrow = "ما هو Arabico"
        headline = "اكتشف المعرفة الكامنة في مستنداتك العربية."
        description = (
            "ابحث في المستندات العربية وافهم محتواها وتفاعل معها باستخدام التعرّف الضوئي "
            "على الحروف والبحث الدلالي والإجابات المدعومة بالذكاء الاصطناعي."
        )
        cta_label = "ابدأ الآن — ارفع مستنداً"
        pill_label = "بحث ذكي في المستند"
        demo_badge = "مثال توضيحي • مستند → OCR → نص → إجابة"
        recent_heading = f"المستندات الأخيرة ({len(documents)})"
        open_btn_label = ":material/arrow_back: فتح وطرح سؤال"
        feature_specs = [
            ("upload", "رفع وتحويل ذكي", "قراءة ملفات PDF والصور العربية بدقة عالية وترتيب RTL سليم."),
            ("search", "بحث دقيق ودلالي", "ابحث بالكلمة المطابقة حرفياً أو بالمعنى والسياق عبر المستندات."),
            ("ai", "إجابات وتلخيص فوري", "اسأل المستند واحصل على إجابة عربية موثقة برقم الصفحة."),
        ]
    else:
        eyebrow = "What is Arabico"
        headline = "Unlock the intelligence within Arabic documents."
        description = (
            "Search, understand, and interact with Arabic documents through intelligent OCR, "
            "semantic search, and AI-powered answers."
        )
        cta_label = "Get Started — Upload a Document"
        pill_label = "Search Arabic Text"
        demo_badge = "Illustrative workflow • Document → OCR → Search → AI Answer"
        recent_heading = f"Recent Documents ({len(documents)})"
        open_btn_label = ":material/arrow_forward: Open & Ask"
        feature_specs = [
            ("upload", "Smart Upload & OCR", "Extract selectable text or run Arabic OCR on scanned PDFs and images."),
            ("search", "Exact & Semantic Search", "Search by exact whole-word match or by conceptual meaning and context."),
            ("ai", "AI-Powered Q&A & Summaries", "Ask questions and generate structured summaries grounded in your files."),
        ]

    assets_dir = Path(__file__).resolve().parent.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    hero_img = next(
        (p for p in (assets_dir / "hero_banner.png", assets_dir / "hero_banner.jpg", assets_dir / "hero_banner.webp") if p.exists()),
        None,
    )

    svg_search_icon = (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#5B1D2C" '
        'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>'
    )

    if hero_img is not None:
        ext = hero_img.suffix.lower().lstrip(".")
        mime = "jpeg" if ext == "jpg" else ext
        b64_img = _load_cached_hero_banner(str(hero_img))
        visual_bg = f"background-image:url('data:image/{mime};base64,{b64_img}'); background-size:cover; background-position:center;"
        visual_inner = ""
    else:
        visual_bg = (
            "background: radial-gradient(circle at 18% 18%, rgba(215,195,174,0.48) 0%, transparent 55%), "
            "radial-gradient(circle at 86% 84%, rgba(91,29,44,0.14) 0%, transparent 55%), "
            "linear-gradient(145deg, #F7F2EC 0%, #ECE2D7 100%);"
        )
        visual_inner = (
            f'<div style="position:absolute; top:14px; inset-inline:16px; display:flex; justify-content:space-between; align-items:center;">'
            f'<span style="font-size:10px; font-weight:700; color:#5B1D2C; background:rgba(255,255,255,0.85); '
            f'border:1px solid #E7DDD3; border-radius:999px; padding:3px 10px;">{demo_badge}</span>'
            f'</div>'
            '<div style="position:absolute; top:48px; right:22px; left:22px; background:rgba(255,255,255,0.92); '
            'border:1px solid #E7DDD3; border-radius:14px; padding:14px 16px; box-shadow:0 8px 22px rgba(91,29,44,0.08);">'
            '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">'
            '<span style="font-size:10px; font-weight:700; color:#73686B; background:#F4EFEA; padding:2px 8px; border-radius:999px;">OCR • Page 1</span>'
            '<span style="font-size:10.5px; font-weight:700; color:#5B1D2C;">مستند عربي</span>'
            '</div>'
            '<div dir="rtl" style="font-family:Cairo, sans-serif; font-size:12.5px; color:#241C1E; line-height:1.7; text-align:right;">'
            'تتيح تقنيات <span style="background:#FBE5A2; padding:0 4px; border-radius:3px; font-weight:700;">البحث الدلالي</span> '
            'الوصول الفوري إلى المعلومات الموثقة داخل الوثائق العربية.'
            '</div>'
            '<div style="height:2px; background:linear-gradient(90deg, transparent, #5B1D2C, transparent); opacity:0.45; margin-top:10px;"></div>'
            '</div>'
        )

    def _render_hero_visual() -> None:
        st.html(
            f'<div style="position:relative; min-height:275px; border-radius:20px; overflow:hidden; '
            f'display:flex; align-items:flex-end; justify-content:center; padding-bottom:20px; '
            f'border:1px solid #E7DDD3; {visual_bg}">'
            f'{visual_inner}'
            f'<div class="arabico-floating-pill" dir="{dir_attr}" style="position:relative; z-index:2;">'
            f'{svg_search_icon}<span>{pill_label}</span>'
            f'</div>'
            f'</div>'
        )

    def _render_hero_copy() -> None:
        st.html(
            f'<div dir="{dir_attr}" style="font-family:{font_css}; text-align:{align_css}; padding:8px 4px 14px 4px;">'
            f'<div style="display:inline-block; font-size:12px; font-weight:700; color:#5B1D2C; '
            f'background:rgba(91,29,44,0.07); border:1px solid rgba(91,29,44,0.18); border-radius:999px; '
            f'padding:4px 12px; margin-bottom:14px;">{eyebrow}</div>'
            f'<div style="font-size:36px; font-weight:800; color:#241C1E; line-height:1.22; '
            f'letter-spacing:-0.025em; margin-bottom:12px;">{headline}</div>'
            f'<div style="font-size:15px; color:#73686B; line-height:1.72; margin-bottom:6px;">{description}</div>'
            f'</div>'
        )
        if is_ar:
            _, cta_btn_col = st.columns([4.4, 7.6])
        else:
            cta_btn_col, _ = st.columns([7.6, 4.4])
        with cta_btn_col:
            if st.button(
                cta_label,
                key="home_hero_cta_upload",
                type="primary",
                width="stretch",
            ):
                st.session_state["ws_section"] = "search"
                st.session_state["show_upload_drawer"] = True
                st.rerun()

    # Sleek Two-Column Hero Card (flips column order cleanly between EN LTR and AR RTL)
    with st.container(border=True):
        if is_ar:
            col_vis, col_txt = st.columns([4.8, 7.2], gap="large", vertical_alignment="center")
        else:
            col_txt, col_vis = st.columns([7.2, 4.8], gap="large", vertical_alignment="center")
        with col_vis:
            _render_hero_visual()
        with col_txt:
            _render_hero_copy()

    st.html('<div style="margin:20px 0 8px 0;"></div>')

    # 3 Clean Evenly-Spaced Feature Cards with Outline SVG Icons
    feature_svgs = {
        "upload": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#5B1D2C" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
            '<polyline points="14 2 14 8 20 8"/><line x1="12" y1="18" x2="12" y2="12"/>'
            '<polyline points="9 15 12 12 15 15"/></svg>'
        ),
        "search": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#5B1D2C" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>'
        ),
        "ai": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#5B1D2C" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>'
        ),
    }

    cols = st.columns(3, gap="medium")
    for col, (icon_key, title, desc) in zip(cols, feature_specs):
        with col:
            st.html(
                f'<div class="arabico-feature-card" dir="{dir_attr}" style="font-family:{font_css}; text-align:{align_css};">'
                f'<div style="width:38px; height:38px; border-radius:10px; background:rgba(91,29,44,0.07); '
                f'border:1px solid rgba(91,29,44,0.14); display:inline-flex; align-items:center; justify-content:center; '
                f'margin-bottom:14px;">{feature_svgs[icon_key]}</div>'
                f'<div style="font-size:16px; font-weight:800; color:#241C1E; margin-bottom:6px;">{title}</div>'
                f'<div style="font-size:13.5px; color:#73686B; line-height:1.65;">{desc}</div>'
                f'</div>'
            )

    # =========================================================================
    # CHATGPT-STYLE INLINE PILL BAR & QUICK SUGGESTIONS (Lower Home Section)
    # =========================================================================
    st.html('<div style="margin:26px 0 8px 0;"></div>')

    mind_heading = "كيف يمكنني مساعدتك اليوم؟" if is_ar else "What’s on your mind today?"
    pill_placeholder = (
        "اسأل Arabico أو ابحث في ملفاتك..."
        if is_ar
        else "Ask Arabico or search your PDFs..."
    )
    plus_tooltip = "رفع ملف PDF أو صورة وبدء محادثة جديدة" if is_ar else "Upload a PDF or image and start a chat"
    send_tooltip = "إرسال / بحث" if is_ar else "Send / Search"

    st.html(
        f'<div dir="{dir_attr}" style="font-family:{font_css}; text-align:center; '
        f'font-size:23px; font-weight:700; color:#1A1615; margin-bottom:14px; letter-spacing:-0.015em;">'
        f'{mind_heading}</div>'
    )

    _, pill_center, _ = st.columns([0.8, 10.4, 0.8])
    with pill_center:
        with st.container(border=True):
            st.html('<div class="arabico-pill-bar-anchor" style="display:none;"></div>')
            p_plus, p_input, p_mode, p_send = st.columns([0.9, 7.6, 2.3, 1.2], gap="small", vertical_alignment="center")

            with p_plus:
                home_up_open = bool(st.session_state.get("home_inline_upload_open", False))
                if st.button(
                    "＋",
                    key="btn_home_pill_plus",
                    type="secondary",
                    help=plus_tooltip,
                    width="stretch",
                ):
                    st.session_state["home_inline_upload_open"] = not home_up_open
                    st.rerun()

            with p_input:
                home_query = st.text_input(
                    label="Home quick prompt",
                    placeholder=pill_placeholder,
                    label_visibility="collapsed",
                    key="home_pill_query_input",
                )

            with p_mode:
                mode_options = ["Hybrid", "Semantic", "Exact", "Ask AI"]
                mode_labels = (
                    {"Hybrid": "هجين", "Semantic": "دلالي", "Exact": "مطابق", "Ask AI": "اسأل AI"}
                    if is_ar
                    else {"Hybrid": "Hybrid", "Semantic": "Semantic", "Exact": "Exact", "Ask AI": "Ask AI"}
                )
                chosen_pill_mode = st.selectbox(
                    label="Mode",
                    options=mode_options,
                    index=mode_options.index(st.session_state.get("ws_mode", "Hybrid"))
                    if st.session_state.get("ws_mode", "Hybrid") in mode_options
                    else 0,
                    format_func=lambda m: mode_labels[m],
                    label_visibility="collapsed",
                    key="home_pill_mode_select",
                )

            with p_send:
                home_send_clicked = st.button(
                    "↑",
                    key="btn_home_pill_send",
                    type="primary",
                    help=send_tooltip,
                    width="stretch",
                )

        # Inline Drag & Drop Uploader opened by "+" button -> auto-indexes and opens scoped chat
        if st.session_state.get("home_inline_upload_open", False):
            with st.container(border=True):
                up_file = st.file_uploader(
                    label="Drop a PDF or Arabic image here" if not is_ar else "اسحب ملف PDF أو صورة عربية هنا",
                    type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"],
                    accept_multiple_files=False,
                    key="home_pill_file_uploader",
                )
                if up_file is not None:
                    with st.spinner("Processing & indexing document..." if not is_ar else "جارٍ استخراج النص وفهرسة المستند..."):
                        raw_bytes = up_file.read()
                        analysis = doc_service.stage_1_analyze(raw_bytes, filename=up_file.name)
                        saved_doc = doc_service.stage_2_confirm_and_save(
                            analysis,
                            confirmed_title=analysis["extracted_title"],
                        )
                    st.session_state["home_inline_upload_open"] = False
                    saved_doc_id = int(saved_doc["document_id"])
                    _activate_document_scope(saved_doc_id, target_section="search")
                    st.session_state.setdefault("chat_threads", {})[saved_doc_id] = []
                    st.rerun()

        # Handle Pill Send -> Seamless Transition into Full Conversational Thread
        if home_send_clicked:
            clean_hq = (home_query or "").strip()
            if not clean_hq:
                st.warning("Please type a question or keyword first." if not is_ar else "يرجى كتابة سؤال أو كلمة للبحث أولاً.")
            elif _is_english_only_query(clean_hq):
                st.warning(_arabic_only_warning_text(is_ar))
            elif not documents:
                st.info("Upload a document using '+' first." if not is_ar else "ارفع مستنداً أولاً عبر زر «+».")
            else:
                scope_id = int(st.session_state.get("sidebar_scope_doc_id", 0) or 0)
                st.session_state["ws_query"] = clean_hq
                st.session_state["ws_results_page"] = 1
                st.session_state["ws_section"] = "search"
                if chosen_pill_mode == "Ask AI":
                    _execute_search_and_qa(
                        search_engine,
                        qa_engine,
                        rag_engine,
                        clean_hq,
                        run_rag=True,
                        force_generative=True,
                        skip_keyword_search=True,
                    )
                    _record_chat_turn(
                        scope_id=scope_id,
                        query=clean_hq,
                        mode_badge="Ask AI",
                        kind="ask_ai",
                        rag_resp=st.session_state.get("ws_rag_response"),
                    )
                else:
                    st.session_state["ws_mode"] = chosen_pill_mode
                    _execute_search_and_qa(
                        search_engine,
                        qa_engine,
                        rag_engine,
                        clean_hq,
                        run_rag=False,
                        force_generative=False,
                        skip_keyword_search=False,
                    )
                    _record_chat_turn(
                        scope_id=scope_id,
                        query=clean_hq,
                        mode_badge=chosen_pill_mode,
                        kind="search",
                        search_res=st.session_state.get("ws_search_results"),
                    )
                st.rerun()

        # 2 Minimal Soft-Gray Clickable Suggestion Lines Underneath (localized EN / AR)
        st.html('<div style="margin:10px 0 4px 0;"></div>')
        home_suggestions = (
            [
                ("لخّص أهم النقاط المذكورة في النص", "لخّص أهم النقاط المذكورة في النص"),
                ("اشرح لي محتوى المستند بإيجاز", "اشرح لي محتوى المستند بإيجاز"),
            ]
            if is_ar
            else [
                ("Summarize the main points of my uploaded document", "لخّص أهم النقاط المذكورة في النص"),
                ("Explain the key idea in the document briefly", "اشرح لي محتوى المستند بإيجاز"),
            ]
        )
        s_col1, s_col2 = st.columns(2, gap="small")
        for s_idx, (s_col, (disp_txt, exec_prompt)) in enumerate(zip((s_col1, s_col2), home_suggestions)):
            with s_col:
                if st.button(
                    disp_txt,
                    key=f"home_pill_sug_{s_idx}",
                    type="tertiary",
                    width="stretch",
                ):
                    if not documents:
                        st.info("Upload a document using '+' first." if not is_ar else "ارفع مستنداً أولاً عبر زر «+».")
                    else:
                        scope_id = int(st.session_state.get("sidebar_scope_doc_id", 0) or 0)
                        st.session_state["ws_query"] = exec_prompt
                        st.session_state["ws_section"] = "search"
                        _execute_search_and_qa(
                            search_engine,
                            qa_engine,
                            rag_engine,
                            exec_prompt,
                            run_rag=True,
                            force_generative=True,
                            skip_keyword_search=True,
                        )
                        _record_chat_turn(
                            scope_id=scope_id,
                            query=disp_txt,
                            mode_badge="Ask AI",
                            kind="ask_ai",
                            rag_resp=st.session_state.get("ws_rag_response"),
                        )
                        st.rerun()

    # Keep Recent Documents tucked neatly in a compact expander so Home stays super clean
    if documents:
        st.html('<div style="margin:14px 0 4px 0;"></div>')
        with st.expander(recent_heading, expanded=False):
            for doc in documents[:5]:
                date_str = (doc.created_at or "")[:10]
                method_plain = _method_label_plain(doc.extraction_method)
                with st.container(border=True):
                    c_info, c_act = st.columns([8.5, 3.5], vertical_alignment="center")
                    with c_info:
                        st.html(
                            f'<div dir="auto" style="font-family:Cairo, Inter, sans-serif; font-size:14.5px; font-weight:700; '
                            f'color:#1A1615; text-align:{align_css}; unicode-bidi:plaintext;">{html.escape(doc.display_title)}</div>'
                            f'<div style="font-size:12px; color:#786F6A; margin-top:2px; text-align:{align_css};">'
                            f'{html.escape(method_plain)} • Page 1 / {doc.page_count} • {date_str}</div>'
                        )
                    with c_act:
                        st.button(
                            open_btn_label,
                            key=f"home_open_doc_{doc.id}",
                            type="secondary",
                            width="stretch",
                            on_click=_activate_document_scope,
                            args=(doc.id, "search"),
                        )


# =============================================================================
# VIEW 2: UPLOAD DOCUMENTS (Dedicated View + Reusable Drag & Drop Component)
# =============================================================================

def _render_upload_page_view(doc_service: DocumentService, documents: List[Document]) -> None:
    """Render View 2: Dedicated Upload Documents page (Drag & Drop + Title Confirmation)."""
    st.markdown(
        """
        <div style="margin-bottom: 14px;">
            <div class="workspace-title">Upload Documents (Arabic PDFs & Images)</div>
            <div class="workspace-subtitle">Drag and drop normal PDFs, scanned PDFs, or Arabic images (PNG, JPG, JPEG, WEBP, BMP, TIFF) for automatic OCR, title extraction, safe renaming, and indexing</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    _render_drag_drop_upload_zone(doc_service, always_expanded=True)


def _render_drag_drop_upload_zone(doc_service: DocumentService, always_expanded: bool = False) -> None:
    """
    Render clean, full-width drag-and-drop Arabic PDF & Image uploader (zero clipping)
    with step-by-step status feedback, OCR preview, and pre-storage title confirmation.
    """
    has_staged = any(k.startswith("staged_pdf_") for k in st.session_state.keys())
    show_zone = always_expanded or st.session_state.get("show_upload_drawer", False) or has_staged
    if not show_zone:
        return

    with st.container(border=True):
        u_hdr, u_close = st.columns([10, 2], vertical_alignment="center")
        with u_hdr:
            st.html(
                '<div style="font-size:14px; font-weight:700; color:#5B1D2C;">'
                'Upload Arabic PDF or Image (Drag &amp; Drop or Browse)</div>'
                '<div style="font-size:12px; color:#6B7280;">'
                'Supports PDF, PNG, JPG, JPEG, WEBP, BMP, TIFF — automatic Arabic OCR &amp; title detection</div>'
            )
        with u_close:
            if not always_expanded and not has_staged:
                if st.button("Hide", key="btn_hide_upload_zone", type="secondary", width="stretch"):
                    st.session_state["show_upload_drawer"] = False
                    st.rerun()

        uploaded_files = st.file_uploader(
            label="Drag and drop Arabic PDFs or Images here",
            type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="main_chat_pdf_uploader"
        )

        if not uploaded_files:
            return

        for uploaded_file in uploaded_files:
            staged_key = f"staged_pdf_{uploaded_file.name}_{uploaded_file.size}"
            saved_marker = f"saved_pdf_{uploaded_file.name}_{uploaded_file.size}"
            img_upload = is_image_file(uploaded_file.name)

            if st.session_state.get(saved_marker):
                continue

            # Stage 1: Exact step-by-step processing status messages
            if staged_key not in st.session_state:
                with st.status(f"Processing '{uploaded_file.name}'...", expanded=True) as status_box:
                    try:
                        file_bytes = uploaded_file.read()
                        if not file_bytes or len(file_bytes) < 50:
                            status_box.update(label="Processing failed", state="error")
                            st.error(f"Processing failed: '{uploaded_file.name}' appears to be empty or corrupted.")
                            continue

                        st.write("✓ **Upload successful**")
                        if img_upload:
                            st.write("⏳ Preprocessing image (grayscale, upscaling, denoising, contrast enhancement)...")
                            st.write("⏳ **Applying Arabic OCR** (Tesseract LSTM 'ara', RTL order preserved)...")
                        else:
                            st.write("⏳ **Extracting PDF text** (PyMuPDF per-page text vs. scanned detection)...")
                            st.write("⏳ **Applying Arabic OCR** automatically on any scanned pages...")

                        st.write("⏳ **Extracting document title** from internal structure...")
                        analysis = doc_service.stage_1_analyze(file_bytes, filename=uploaded_file.name)

                        method_label = _method_label_plain(analysis.get("extraction_method", "direct"))
                        st.write(f"✓ Extraction method: **{method_label}** ({analysis['page_count']} page(s))")
                        st.write(f"✓ Extracted document title: **{analysis['extracted_title']}**")
                        status_box.update(label=f"Upload successful — ready to confirm & index '{uploaded_file.name}'", state="complete")
                        st.session_state[staged_key] = analysis
                    except ValueError as ve:
                        status_box.update(label="Processing failed", state="error")
                        st.warning(f"Processing failed: {ve}")
                        continue
                    except Exception as e:
                        status_box.update(label="Processing failed", state="error")
                        st.error(f"Processing failed for '{uploaded_file.name}': {e}")
                        continue

            analysis = st.session_state.get(staged_key)
            if not analysis:
                continue

            is_img_doc = (analysis.get("file_type") == "image") or img_upload

            # Pre-storage Title Confirmation & OCR Text Verification Panel
            with st.container(border=True):
                method_badge = _method_badge_html(analysis.get("extraction_method", "direct"))
                type_badge = '<span class="badge-page">IMAGE</span>' if is_img_doc else '<span class="badge-page">PDF</span>'
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 6px;">
                        <div style="font-size: 15px; font-weight: 700; color: #790D16;">
                            Pre-Storage Title Confirmation & OCR Verification
                        </div>
                        <div style="display: flex; gap: 6px; align-items: center;">
                            {type_badge}
                            {method_badge}
                            <span class="badge-page">{analysis.get('page_count', 1)} page(s)</span>
                            <span class="badge-match">Confidence: {analysis.get('title_confidence', 0.8):.0%}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.text_input(
                        "Original Uploaded Filename",
                        value=analysis["original_filename"],
                        disabled=True,
                        key=f"orig_{staged_key}"
                    )
                with c2:
                    default_title = st.session_state.get(f"title_override_{staged_key}", analysis["extracted_title"])
                    confirmed_title = st.text_input(
                        "Detected Internal Title (stored file will be renamed to this exact title)",
                        value=default_title,
                        key=f"edit_title_{staged_key}"
                    )

                candidates = analysis.get("title_candidates", [])
                if len(candidates) > 1:
                    st.caption("Alternative title candidates detected inside the document:")
                    cand_cols = st.columns(min(len(candidates), 3))
                    for c_idx, cand in enumerate(candidates[:3]):
                        with cand_cols[c_idx]:
                            if st.button(
                                cand["title"][:44],
                                key=f"cand_{staged_key}_{c_idx}",
                                type="secondary",
                                width="stretch"
                            ):
                                st.session_state[f"title_override_{staged_key}"] = cand["title"]
                                st.session_state[f"edit_title_{staged_key}"] = cand["title"]
                                st.rerun()

                safe_preview = doc_service.file_mgr.preview_safe_filename(
                    confirmed_title or analysis["extracted_title"],
                    analysis["original_filename"]
                )
                st.caption(f"Renamed stored file (duplicate-safe `_2`, `_3` protected): `{safe_preview}`")

                # Super clear, unmissable primary Confirm & Index button RIGHT AT THE TOP before image/text previews
                st.info("Step 2 Required: Click **Confirm, Rename & Index Document** below to save extracted text, chunks & MiniLM embeddings to SQLite so this document becomes searchable.")
                top_b1, top_b2, _ = st.columns([4.2, 2.0, 5.8], gap="small")
                confirm_clicked = False
                cancel_clicked = False
                with top_b1:
                    if st.button("✓ Confirm, Rename & Index Document", key=f"confirm_top_{staged_key}", type="primary", width="stretch"):
                        confirm_clicked = True
                with top_b2:
                    if st.button("Cancel", key=f"cancel_top_{staged_key}", type="secondary", width="stretch"):
                        cancel_clicked = True

                preview_text = (analysis.get("full_text") or "").strip()
                if is_img_doc:
                    prev_img_col, prev_txt_col = st.columns([0.9, 1.1], gap="medium")
                    with prev_img_col:
                        st.markdown("**Uploaded Image Preview**")
                        st.image(
                            analysis["file_bytes"],
                            alt=f"Uploaded image {analysis['original_filename']}",
                            width="stretch"
                        )
                    with prev_txt_col:
                        st.markdown("**Extracted Arabic Text (RTL OCR Result)**")
                        if preview_text:
                            _render_html(
                                f'<div class="extracted-text-box arabic-rtl" dir="rtl">{html.escape(preview_text)}</div>'
                            )
                        else:
                            st.warning("No readable Arabic text was extracted.")
                else:
                    with st.expander("Preview Extracted Arabic Text (verify Direct / OCR output)", expanded=analysis.get("has_ocr", False)):
                        if preview_text:
                            _render_html(
                                f'<div class="extracted-text-box arabic-rtl" dir="rtl">{html.escape(preview_text[:2500])}</div>'
                            )
                        else:
                            st.warning("No readable text was extracted from this document.")

                b1, b2, _ = st.columns([4.2, 2.0, 5.8], gap="small")
                with b1:
                    if st.button("✓ Confirm, Rename & Index Document", key=f"confirm_{staged_key}", type="primary", width="stretch"):
                        confirm_clicked = True
                with b2:
                    if st.button("Cancel", key=f"cancel_{staged_key}", type="secondary", width="stretch"):
                        cancel_clicked = True

                if confirm_clicked:
                    with st.status("Generating embeddings & indexing document...", expanded=True) as save_status:
                        try:
                            st.write("⏳ Safely renaming and storing file to confirmed Arabic title...")
                            st.write("⏳ **Generating embeddings** (`paraphrase-multilingual-MiniLM-L12-v2`, 384-d)...")
                            save_res = doc_service.stage_2_confirm_and_save(
                                analysis,
                                confirmed_title=(confirmed_title or analysis["extracted_title"]).strip()
                            )
                            c_cnt = save_res.get("chunks_count", 0)
                            e_cnt = save_res.get("embeddings_count", 0)
                            st.write(f"✓ **Document successfully indexed** ({c_cnt} chunk(s) & {e_cnt} embedding(s) verified in SQLite)")
                            save_status.update(
                                label=f"Document successfully indexed as '{save_res['final_filename']}'",
                                state="complete"
                            )
                            st.session_state.pop(staged_key, None)
                            st.session_state.pop(f"title_override_{staged_key}", None)
                            st.session_state[saved_marker] = True
                            st.session_state["selected_doc_id"] = save_res["document_id"]
                            st.session_state["sidebar_scope_doc_id"] = 0  # Search across all docs including newly indexed
                            st.session_state["ws_search_results"] = None  # Clear stale search results
                            st.session_state["ws_rag_response"] = None
                            st.session_state["show_upload_drawer"] = False
                            st.success(
                                f"Document successfully indexed as '{save_res['final_filename']}' — "
                                f"{c_cnt} chunk(s) & {e_cnt} 384-d embedding(s) stored in SQLite and ready for search!"
                            )
                            time.sleep(0.5)
                            st.rerun()
                        except Exception as e:
                            save_status.update(label="Processing failed", state="error")
                            st.error(f"Processing failed: {e}")

                if cancel_clicked:
                    st.session_state.pop(staged_key, None)
                    st.session_state.pop(f"title_override_{staged_key}", None)
                    st.session_state[saved_marker] = True
                    st.rerun()


# =============================================================================
# VIEW 3: SEARCH DOCUMENTS (Exact / Semantic / Hybrid + RAG QA + BERT QA)
# =============================================================================

def _format_answer_html(text: str) -> str:
    """Safely escape LLM answer text while rendering light inline **bold** emphasis and line breaks."""
    escaped = html.escape(text or "")
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\r?\n", "<br>", escaped)
    return escaped


def _render_rag_answer_panel(
    rag_resp: RAGResponse,
    turn_idx: int = 0,
    scope_id: int = 0,
) -> None:
    """
    Render the grounded AI response in an open, editorial reading area with the
    Arabico burgundy ع avatar, compact metadata, source pills, and collapsed diagnostics.
    """
    if rag_resp.backend_used == "gemini":
        backend_badge = f'<span class="arabico-meta-pill">{html.escape(rag_resp.model_name)}</span>'
    elif rag_resp.backend_used == "ollama":
        backend_badge = f'<span class="arabico-meta-pill">{html.escape(rag_resp.model_name)}</span>'
    elif rag_resp.backend_used == "qwen2.5_hf":
        backend_badge = '<span class="arabico-meta-pill">Qwen2.5-0.5B-Instruct (CPU)</span>'
    else:
        backend_badge = '<span class="arabico-meta-pill">Grounded Extractive</span>'

    gen_sec = rag_resp.generation_time_ms / 1000.0
    timing_str = f"{rag_resp.retrieval_time_ms:.0f} ms • {gen_sec:.2f} s"
    ans_dir = "rtl" if count_arabic_characters(rag_resp.answer_text or "") >= 2 else "ltr"
    ans_align = "right" if ans_dir == "rtl" else "left"
    formatted_answer = _format_answer_html(rag_resp.answer_text or "")

    # Open AI response header (Arabico ع avatar + subtle metadata) + clean reading surface
    st.html(
        f'<div class="arabico-ai-turn">'
        f'<div class="arabico-ai-header">'
        f'<div class="arabico-ai-identity">'
        f'<span class="arabico-ai-avatar" aria-hidden="true">ع</span>'
        f'<span class="arabico-ai-name">Arabico</span>'
        f'</div>'
        f'<div class="arabico-ai-meta">{backend_badge}<span class="arabico-meta-time">{html.escape(timing_str)}</span></div>'
        f'</div>'
        f'<div class="arabico-ai-body" dir="{ans_dir}" style="text-align:{ans_align};">{formatted_answer}</div>'
        f'</div>'
    )

    # Graceful notice if local LLM fell back to deterministic synthesis
    if rag_resp.fallback_notice:
        st.caption(f"ℹ️ {rag_resp.fallback_notice}")

    # Compact source citation pills (exact same keys & navigation callbacks preserved)
    if rag_resp.sources:
        src_cols = st.columns(min(3, len(rag_resp.sources)), gap="small")
        for idx, src in enumerate(rag_resp.sources[:3]):
            with src_cols[idx]:
                sim_pct = src.similarity_score * 100.0
                short_title = src.title[:26] + ("..." if len(src.title) > 26 else "")
                score_suffix = f" • {sim_pct:.0f}%" if sim_pct > 0 else ""
                if st.button(
                    f":material/menu_book: {short_title} (p.{src.page_number}{score_suffix})",
                    key=f"btn_rag_src_s{scope_id}_t{turn_idx}_{src.document_id}_{src.page_number}_{idx}",
                    type="secondary",
                    help=f"Open '{src.title}' directly on Page {src.page_number}",
                    width="stretch"
                ):
                    st.session_state["selected_doc_id"] = src.document_id
                    st.session_state["active_viewer_page"] = src.page_number
                    st.session_state["ws_section"] = "viewer"
                    st.rerun()

    # Technical diagnostics kept accessible but collapsed by default
    if rag_resp.grounded_prompt:
        with st.expander("Technical details & grounded context", expanded=False):
            st.caption(
                f"Backend: {rag_resp.model_name} • Retrieval: {rag_resp.retrieval_time_ms:.0f} ms • Generation: {gen_sec:.2f} s"
            )
            st.html(
                f'<div dir="rtl" style="font-family: Cairo, Segoe UI, Tahoma, sans-serif; font-size: 12.5px; '
                f'line-height: 1.75; color: #374151; background: #F8FAFC; border: 1px solid #E2E8F0; '
                f'border-radius: 8px; padding: 10px 12px; text-align: right; white-space: pre-wrap; '
                f'unicode-bidi: plaintext;">{html.escape(rag_resp.grounded_prompt)}</div>'
            )


def _record_chat_turn(
    scope_id: int,
    query: str,
    mode_badge: str,
    kind: str,
    search_res: Optional[Dict[str, Any]] = None,
    rag_resp: Optional[RAGResponse] = None,
) -> None:
    """Append a user + assistant turn to the active document scope's persistent chat thread."""
    threads = st.session_state.setdefault("chat_threads", {})
    thread = threads.setdefault(int(scope_id), [])
    thread.append({
        "role": "user",
        "query": query,
        "mode_badge": mode_badge,
    })
    thread.append({
        "role": "assistant",
        "kind": kind,
        "search_res": search_res,
        "rag_resp": rag_resp,
    })


def _render_compact_history_results(
    db: DatabaseManager,
    search_res: Dict[str, Any],
    turn_idx: int,
    scope_id: int = 0,
) -> None:
    """Render compact search cards for earlier turns in the conversation thread."""
    hits: List[SearchResult] = search_res.get("results", []) or []
    elapsed = search_res.get("execution_time_ms", 0.0)
    mode_lbl = search_res.get("mode", "Hybrid")

    st.caption(f"{len(hits)} match(es) • {mode_lbl} • {elapsed:.1f} ms")
    if not hits:
        st.info("لم يتم العثور على مستندات ذات صلة بهذا الموضوع.")
        return

    for idx, r in enumerate(hits[:4]):
        date_str = (r.upload_date or "")[:10]
        method_plain = _method_label_plain(r.extraction_method)
        passage_html = re.sub(r"\r?\n+", "<br>", r.highlighted_sentence or r.highlighted_passage or "")
        with st.container(border=True):
            c_left, c_right = st.columns([8.5, 3.5], vertical_alignment="center")
            with c_left:
                st.html(
                    f'<div dir="rtl" style="font-family:Cairo, Inter, sans-serif; font-size:14.5px; '
                    f'font-weight:700; color:#1A1615; text-align:right;">{html.escape(r.title)}</div>'
                    f'<div style="font-size:11.5px; color:#786F6A;">'
                    f'{html.escape(method_plain)} • Page {r.best_page_number} • {date_str}</div>'
                )
            with c_right:
                st.html(
                    f'<div style="display:flex; justify-content:flex-end;">'
                    f'<span class="badge-score">{html.escape(r.similarity_display)}</span></div>'
                )
            st.html(
                f'<div dir="rtl" style="font-family:Cairo, Segoe UI, Tahoma, sans-serif; font-size:13.5px; '
                f'line-height:1.7; color:#1F2937; background:#FFFDF9; border-right:3px solid #D7C3AE; '
                f'border-radius:8px; padding:8px 12px; margin:6px 0; text-align:right; unicode-bidi:plaintext;">'
                f'{passage_html}</div>'
            )
            if st.button(
                f"Open Viewer (Page {r.best_page_number})",
                key=f"chat_hist_s{scope_id}_t{turn_idx}_open_{r.document_id}_{idx}",
                type="secondary",
            ):
                st.session_state["selected_doc_id"] = r.document_id
                st.session_state["active_viewer_page"] = r.best_page_number
                st.session_state["ws_section"] = "viewer"
                st.rerun()


def _render_assistant_main(
    db: DatabaseManager,
    doc_service: DocumentService,
    search_engine: SearchEngine,
    qa_engine: ArabicBERTQAEngine,
    rag_engine: ArabicRAGEngine,
    documents: List[Document]
) -> None:
    scope_id = int(st.session_state.get("sidebar_scope_doc_id", 0) or 0)
    scope_doc = next((d for d in documents if d.id == scope_id), None)
    scope_label = (
        f"Focused on: {scope_doc.display_title}"
        if scope_doc
        else f"Searching & asking across {len(documents)} Arabic document(s)"
    )

    threads = st.session_state.setdefault("chat_threads", {})
    chat_messages: List[Dict[str, Any]] = threads.setdefault(scope_id, [])

    # Handle 1-click "Did you mean...?" suggestion re-run before rendering thread
    pending_sug = st.session_state.pop("ws_pending_suggested_query", None)
    if pending_sug and documents:
        st.session_state["ws_query"] = pending_sug
        st.session_state["ws_results_page"] = 1
        _execute_search_and_qa(
            search_engine,
            qa_engine,
            rag_engine,
            pending_sug,
            run_rag=False,
        )
        _record_chat_turn(
            scope_id=scope_id,
            query=pending_sug,
            mode_badge=st.session_state.get("ws_mode", "Hybrid"),
            kind="search",
            search_res=st.session_state.get("ws_search_results"),
        )
        st.rerun()

    # Clean Minimal Top Header + Clear Chat button (Bilingual EN / AR)
    is_ar = (get_ui_lang() == "ar")
    ws_dir = "rtl" if is_ar else "ltr"
    ws_align = "right" if is_ar else "left"
    ws_heading = "مساعد المستندات العربية" if is_ar else "Arabic Document Assistant"
    scope_label_loc = (
        (f"التركيز على: {scope_doc.display_title}" if scope_doc else f"البحث والسؤال عبر {len(documents)} مستند عربي")
        if is_ar else scope_label
    )
    h_left, h_right = st.columns([9.5, 2.5], vertical_alignment="center")
    with h_left:
        _render_html(
            f'<div dir="{ws_dir}" style="margin-bottom:8px; text-align:{ws_align};">'
            f'<div class="workspace-title" style="color:#241C1E;">{ws_heading}</div>'
            f'<div class="workspace-subtitle">{html.escape(scope_label_loc)}</div>'
            f'</div>'
        )
    with h_right:
        if chat_messages:
            if st.button(
                ":material/delete_sweep: مسح المحادثة" if is_ar else ":material/delete_sweep: Clear Chat",
                key="btn_clear_chat_thread",
                type="secondary",
                width="stretch",
            ):
                threads[scope_id] = []
                st.session_state["ws_search_results"] = None
                st.session_state["ws_rag_response"] = None
                st.session_state["ws_last_chip"] = None
                st.rerun()

    # Prominent reminder if user uploaded file(s) waiting to be confirmed & indexed
    pending_keys = [k for k in list(st.session_state.keys()) if k.startswith("staged_pdf_")]
    if pending_keys:
        p_col1, p_col2 = st.columns([8, 4], vertical_alignment="center")
        with p_col1:
            st.warning(
                f"You have **{len(pending_keys)}** uploaded document(s) waiting to be confirmed & indexed."
            )
        with p_col2:
            if st.button("✓ Confirm & Index Pending Now", key="btn_confirm_all_pending", type="primary", width="stretch"):
                for pk in pending_keys:
                    an = st.session_state.get(pk)
                    if an:
                        title_to_use = (
                            st.session_state.get(f"edit_title_{pk}")
                            or st.session_state.get(f"title_override_{pk}")
                            or an["extracted_title"]
                        ).strip()
                        doc_service.stage_2_confirm_and_save(an, confirmed_title=title_to_use)
                        st.session_state.pop(pk, None)
                        st.session_state.pop(f"title_override_{pk}", None)
                        st.session_state.pop(f"edit_title_{pk}", None)
                        st.session_state[pk.replace("staged_pdf_", "saved_pdf_")] = True
                st.session_state["ws_search_results"] = None
                st.session_state["ws_rag_response"] = None
                st.session_state["sidebar_scope_doc_id"] = 0
                st.session_state["show_upload_drawer"] = False
                st.rerun()

    # =========================================================================
    # 1. CONVERSATION HISTORY ON TOP (Chronological Thread)
    # =========================================================================
    quick_prompts = [
        "ما هي الفكرة الأساسية في المستند؟",
        "اشرح لي محتوى المستند بإيجاز",
        "لخّص أهم النقاط المذكورة في النص",
    ]

    if not documents:
        _render_html(
            '<div style="background:#FFFFFF; border:1px solid #EAE2DA; border-radius:20px; '
            'padding:36px 24px; text-align:center; margin:16px 0;">'
            '<div class="brand-emblem" style="width:46px; height:46px; font-size:22px; margin-bottom:12px;">ع</div>'
            '<div style="font-size:19px; font-weight:800; color:#1A1615; margin-bottom:6px;">Upload your first Arabic document</div>'
            '<div style="font-size:13.5px; color:#524B47;">Drop a PDF or image below to start searching and asking questions.</div>'
            '</div>'
        )
        _render_drag_drop_upload_zone(doc_service, always_expanded=True)
        return

    if not chat_messages:
        # Clean centered ChatGPT / Gemini welcome state + 3 quick-prompt chips
        _render_html(
            '<div style="padding:36px 20px 18px 20px; text-align:center;">'
            '<div class="brand-emblem" style="width:48px; height:48px; font-size:23px; border-radius:14px; '
            'background:linear-gradient(135deg, #5B1D2C 0%, #3E121D 100%); margin-bottom:14px;">ع</div>'
            '<div dir="rtl" style="font-family:Cairo, Inter, sans-serif; font-size:22px; font-weight:800; '
            'color:#1A1615; margin-bottom:6px;">كيف يمكنني مساعدتك في مستنداتك العربية اليوم؟</div>'
            '<div style="font-size:13.5px; color:#786F6A; max-width:520px; margin:0 auto;">'
            'Type a keyword to search instantly or ask a question in Arabic for a grounded AI explanation.</div>'
            '</div>'
        )
        _, chip_center, _ = st.columns([1.2, 9.6, 1.2])
        with chip_center:
            selected_chip = st.pills(
                "Quick Arabic Prompts",
                options=quick_prompts,
                selection_mode="single",
                label_visibility="collapsed",
                key="rag_quick_prompt_pills",
            )
            if selected_chip and selected_chip != st.session_state.get("ws_last_chip"):
                st.session_state["ws_last_chip"] = selected_chip
                st.session_state["ws_query"] = selected_chip
                st.session_state["ws_results_page"] = 1
                _execute_search_and_qa(
                    search_engine,
                    qa_engine,
                    rag_engine,
                    selected_chip,
                    run_rag=True,
                    force_generative=True,
                    skip_keyword_search=True,
                )
                _record_chat_turn(
                    scope_id=scope_id,
                    query=selected_chip,
                    mode_badge="Ask AI",
                    kind="ask_ai",
                    rag_resp=st.session_state.get("ws_rag_response"),
                )
                st.rerun()
    else:
        # Find the index of the latest search turn so full collapsible filters attach cleanly to it
        last_search_idx = max(
            (i for i, m in enumerate(chat_messages) if m.get("role") == "assistant" and m.get("kind") == "search"),
            default=-1,
        )
        # Centered, clean conversational thread (no generic Streamlit robot/user icons)
        st.html('<div class="arabico-chat-shell-marker" style="display:none;"></div>')
        for t_idx, msg in enumerate(chat_messages):
            if msg["role"] == "user":
                q_txt = msg.get("query", "")
                m_badge = msg.get("mode_badge", "Hybrid")
                q_dir = "rtl" if count_arabic_characters(q_txt) >= 2 else "ltr"
                q_align = "right" if q_dir == "rtl" else "left"
                turn_top_cls = " arabico-user-row--spaced" if t_idx > 0 else ""
                st.html(
                    f'<div class="arabico-user-row{turn_top_cls}">'
                    f'<div class="arabico-user-bubble">'
                    f'<span class="arabico-user-text" dir="{q_dir}" style="text-align:{q_align};">{html.escape(q_txt)}</span>'
                    f'<span class="arabico-user-mode">{html.escape(m_badge)}</span>'
                    f'</div>'
                    f'</div>'
                )
            else:
                if msg.get("kind") == "ask_ai" and msg.get("rag_resp") is not None:
                    _render_rag_answer_panel(msg["rag_resp"], turn_idx=t_idx, scope_id=scope_id)
                elif msg.get("search_res") is not None:
                    st.html(
                        '<div class="arabico-ai-header" style="margin-bottom:6px;">'
                        '<div class="arabico-ai-identity">'
                        '<span class="arabico-ai-avatar" aria-hidden="true">ع</span>'
                        '<span class="arabico-ai-name">Arabico</span>'
                        '</div>'
                        '</div>'
                    )
                    if t_idx == last_search_idx:
                        _render_results_workspace(db, doc_service, documents, msg["search_res"])
                    else:
                        _render_compact_history_results(db, msg["search_res"], turn_idx=t_idx, scope_id=scope_id)

    # =========================================================================
    # 2. STICKY BOTTOM INPUT BAR (Pinned at Bottom of Viewport)
    # =========================================================================
    # Inline Drag & Drop uploader opens cleanly right above the sticky composer when toggled
    _render_drag_drop_upload_zone(doc_service, always_expanded=False)

    with st.container(border=True):
        st.html('<div class="arabico-sticky-composer-anchor" style="display:none;"></div>')

        bar_mode_col, bar_upload_col = st.columns([8.6, 3.4], vertical_alignment="center")
        mode_labels = (
            {"Exact": "مطابق", "Semantic": "دلالي", "Hybrid": "هجين"}
            if is_ar else
            {"Exact": "Exact", "Semantic": "Semantic", "Hybrid": "Hybrid"}
        )
        with bar_mode_col:
            chosen_mode = st.segmented_control(
                label="Search Mode",
                options=["Exact", "Semantic", "Hybrid"],
                format_func=lambda m: mode_labels[m],
                default=st.session_state["ws_mode"],
                label_visibility="collapsed",
                key="main_mode_segmented",
            )
            if chosen_mode and chosen_mode != st.session_state["ws_mode"]:
                st.session_state["ws_mode"] = chosen_mode
                st.session_state["ws_results_page"] = 1
        with bar_upload_col:
            upload_open = bool(st.session_state.get("show_upload_drawer", False))
            attach_lbl = (
                (":material/attach_file: إرفاق ملف" if not upload_open else ":material/close: إغلاق")
                if is_ar else
                (":material/attach_file: Attach PDF / Image" if not upload_open else ":material/close: Hide Uploader")
            )
            if st.button(
                attach_lbl,
                key="btn_toggle_inline_upload",
                type="secondary",
                width="stretch",
            ):
                st.session_state["show_upload_drawer"] = not upload_open
                st.rerun()

        with st.form(key="assistant_query_form", clear_on_submit=True):
            q_col, search_col, ask_col = st.columns([8.0, 2.0, 2.0], gap="small")
            with q_col:
                query_input = st.text_input(
                    label="Arabic Search Query or Question",
                    placeholder=(
                        "اسأل أي سؤال بالعربية أو ابحث في مستنداتك..."
                        if is_ar else
                        "Ask anything in Arabic or search your documents..."
                    ),
                    label_visibility="collapsed",
                    key="assistant_query_box",
                )
            with search_col:
                search_only_clicked = st.form_submit_button(
                    "بحث" if is_ar else "Search",
                    type="primary",
                    width="stretch",
                )
            with ask_col:
                ask_clicked = st.form_submit_button(
                    "اسأل AI" if is_ar else "Ask AI",
                    type="secondary",
                    width="stretch",
                )

        if search_only_clicked or ask_clicked:
            clean_q = (query_input or "").strip()
            if not clean_q:
                st.warning(
                    "يرجى إدخال كلمة أو عبارة أو سؤال باللغة العربية."
                    if is_ar else
                    "Please enter an Arabic keyword, phrase, or question."
                )
            elif _is_english_only_query(clean_q):
                st.warning(_arabic_only_warning_text(is_ar))
            else:
                st.session_state["ws_query"] = clean_q
                st.session_state["ws_results_page"] = 1
                if ask_clicked:
                    _execute_search_and_qa(
                        search_engine,
                        qa_engine,
                        rag_engine,
                        clean_q,
                        run_rag=True,
                        force_generative=True,
                        skip_keyword_search=True,
                    )
                    _record_chat_turn(
                        scope_id=scope_id,
                        query=clean_q,
                        mode_badge="Ask AI",
                        kind="ask_ai",
                        rag_resp=st.session_state.get("ws_rag_response"),
                    )
                else:
                    _execute_search_and_qa(
                        search_engine,
                        qa_engine,
                        rag_engine,
                        clean_q,
                        run_rag=False,
                        force_generative=False,
                        skip_keyword_search=False,
                    )
                    _record_chat_turn(
                        scope_id=scope_id,
                        query=clean_q,
                        mode_badge=st.session_state.get("ws_mode", "Hybrid"),
                        kind="search",
                        search_res=st.session_state.get("ws_search_results"),
                    )
                st.rerun()


def _execute_search_and_qa(
    search_engine: SearchEngine,
    qa_engine: ArabicBERTQAEngine,
    rag_engine: ArabicRAGEngine,
    query: str,
    run_rag: bool = True,
    force_generative: bool = False,
    skip_keyword_search: bool = False,
) -> None:
    """
    Execute Exact/Semantic/Hybrid search, optional Week 12 Grounded Arabic RAG explanation,
    and optional Arabic BERT Extractive QA with clean loading spinners.
    """
    mode = st.session_state.get("ws_mode", "Hybrid")
    scope_id = st.session_state.get("sidebar_scope_doc_id", 0)
    selected_id = st.session_state.get("selected_doc_id")
    # Never pass 0.0 (which would return 0.0-similarity unrelated documents); enforce a positive relevance floor
    ui_thresh = max(0.20, min(0.30, st.session_state.get("ws_threshold", 30) / 100.0))

    res: Dict[str, Any] = {"results": []}
    if skip_keyword_search:
        # Suggested meta-prompts (e.g. "لخص أهم النقاط...") target the active/scoped document directly;
        # avoid running a literal keyword search that would show a confusing "0 matching documents" banner.
        st.session_state["ws_search_results"] = None
    else:
        with st.spinner(f"Running {mode} search across indexed Arabic documents..."):
            res = search_engine.search(
                query=query,
                mode=mode,
                similarity_threshold=ui_thresh,
                hybrid_alpha=0.60,
                scope_doc_id=(scope_id if scope_id != 0 else None),
            )
            st.session_state["ws_search_results"] = res

            results: List[SearchResult] = res.get("results", [])
            if results:
                st.session_state["selected_doc_id"] = results[0].document_id
                st.session_state["active_viewer_page"] = results[0].best_page_number

    # Step 1 + 2: Grounded Arabic RAG Explanation / Document Summarization (only when explicitly requested)
    if run_rag:
        # Collect bounded recent conversation turns from the active document scope only
        # (prevents cross-document history contamination while enabling natural follow-ups)
        recent_history: List[Dict[str, str]] = []
        raw_thread = st.session_state.get("chat_threads", {}).get(int(scope_id or 0), [])
        for msg in raw_thread[-6:]:
            role = msg.get("role")
            if role == "user" and msg.get("query"):
                recent_history.append({"role": "user", "content": str(msg["query"])})
            elif role == "assistant" and msg.get("kind") == "ask_ai" and msg.get("rag_resp") is not None:
                ans_text = getattr(msg["rag_resp"], "answer_text", "") or ""
                if ans_text.strip():
                    recent_history.append({"role": "assistant", "content": ans_text})
        recent_history = recent_history[-4:]

        # Suggested quick-prompt chips & explicit "Ask & Explain" always use local Ollama qwen2.5:3b when ready
        gen_mode = (
            "auto"
            if force_generative
            else ("fast_extractive" if st.session_state.get("ws_rag_fast_mode", True) else "auto")
        )
        if gen_mode == "fast_extractive":
            rag_resp = rag_engine.answer_and_explain(
                question=query,
                search_engine=search_engine,
                top_k=3,
                scope_doc_id=scope_id,
                selected_doc_id=selected_id,
                allow_ollama=False,
                allow_hf_download=False,
                generation_mode="fast_extractive",
                chat_history=recent_history or None,
            )
            st.session_state["ws_rag_response"] = rag_resp
        else:
            with st.spinner("Generating explanation with local Qwen2.5-3B..."):
                rag_resp = rag_engine.answer_and_explain(
                    question=query,
                    search_engine=search_engine,
                    top_k=3,
                    scope_doc_id=scope_id,
                    selected_doc_id=selected_id,
                    allow_ollama=True,
                    allow_hf_download=False,
                    generation_mode="auto",
                    chat_history=recent_history or None,
                )
                st.session_state["ws_rag_response"] = rag_resp
    else:
        st.session_state["ws_rag_response"] = None

    # Optional Arabic BERT Extractive QA (works alongside RAG!)
    if st.session_state.get("ws_enable_qa"):
        passages_for_qa: List[Dict[str, Any]] = []
        for r in res.get("results", []):
            if r.similarity_score < DEFAULT_SIMILARITY_THRESHOLD and r.lexical_score < 0.45:
                continue
            passages_for_qa.append({
                "document_id": r.document_id,
                "title": r.title,
                "page_number": r.best_page_number,
                "text": r.best_passage,
                "similarity_score": r.similarity_score
            })

        if not passages_for_qa and mode == "Exact":
            sem_res = search_engine.search(
                query=query,
                mode="Semantic",
                similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD,
                scope_doc_id=(scope_id if scope_id != 0 else None),
            )
            for r in sem_res.get("results", [])[:3]:
                passages_for_qa.append({
                    "document_id": r.document_id,
                    "title": r.title,
                    "page_number": r.best_page_number,
                    "text": r.best_passage,
                    "similarity_score": r.similarity_score
                })

        if passages_for_qa:
            with st.spinner("Running Arabic BERT Extractive QA on top retrieved passages..."):
                qa_ans = qa_engine.answer_from_passages(query, passages_for_qa, top_k=3)
                st.session_state["ws_qa_answer"] = qa_ans
                st.session_state["ws_qa_notice"] = (
                    None if qa_ans is not None else "No sufficiently relevant passage found for extractive QA."
                )
        else:
            st.session_state["ws_qa_answer"] = None
            st.session_state["ws_qa_notice"] = "No sufficiently relevant passage found for extractive QA."
    else:
        st.session_state["ws_qa_answer"] = None
        st.session_state["ws_qa_notice"] = None


# =============================================================================
# RICH SEARCH RESULTS: FILTERS, SORTING, PAGINATION & GRID / TABLE / SPLIT VIEWS
# =============================================================================

def _render_results_workspace(
    db: DatabaseManager,
    doc_service: DocumentService,
    documents: List[Document],
    search_res: Dict[str, Any]
) -> None:
    raw_results: List[SearchResult] = search_res.get("results", [])
    scope_id = st.session_state.get("sidebar_scope_doc_id", 0)

    # Compact Collapsible Filters & View Options (hidden by default for clean results)
    filter_exp_lbl = "خيارات التصفية والعرض" if get_ui_lang() == "ar" else "Filters & View Options"
    with st.expander(filter_exp_lbl, expanded=False):
        r1c1, r1c2, r1c3, r1c4 = st.columns([3.4, 2.8, 3.0, 2.8], gap="small")

        with r1c1:
            view_mode = st.segmented_control(
                label="Display Layout",
                options=["Grid / Cards", "Table View", "Split PDF View"],
                default=st.session_state["ws_view_mode"],
                label_visibility="collapsed",
                key="res_view_layout_seg",
                width="stretch"
            )
            if view_mode:
                st.session_state["ws_view_mode"] = view_mode

        with r1c2:
            sort_opts = ["Similarity (High to Low)", "Title (A-Z)", "Upload Date (Newest)"]
            sort_val = st.selectbox(
                "Sort by",
                options=sort_opts,
                index=sort_opts.index(st.session_state["ws_sort_by"]) if st.session_state["ws_sort_by"] in sort_opts else 0,
                label_visibility="collapsed",
                key="res_sort_box"
            )
            st.session_state["ws_sort_by"] = sort_val

        with r1c3:
            within_kw = st.text_input(
                "Search within results",
                value=st.session_state["ws_within_filter"],
                placeholder="Search within results...",
                label_visibility="collapsed",
                key="res_within_input"
            )
            st.session_state["ws_within_filter"] = within_kw

        with r1c4:
            if st.button("Clear / Reset Filters", key="btn_reset_filters", type="secondary", width="stretch"):
                _reset_search_filters()
                st.rerun()

        r2c1, r2c2, r2c3, r2c4 = st.columns([3.5, 3.0, 3.3, 2.2], gap="medium")
        with r2c1:
            thresh_pct = st.slider(
                "Minimum Similarity Level (%)",
                min_value=0,
                max_value=100,
                value=int(st.session_state["ws_threshold"]),
                step=5,
                help="Cosine similarity threshold level (NOT a statistical probability).",
                key="res_thresh_slider"
            )
            st.session_state["ws_threshold"] = thresh_pct

        with r2c2:
            mt_opts = ["All", "Exact", "Semantic", "Hybrid"]
            mt_val = st.selectbox(
                "Match Type",
                options=mt_opts,
                index=mt_opts.index(st.session_state["ws_filter_match_type"]) if st.session_state["ws_filter_match_type"] in mt_opts else 0,
                key="res_match_type_filter"
            )
            st.session_state["ws_filter_match_type"] = mt_val

        with r2c3:
            ext_opts = ["All", "Direct Text", "Arabic OCR", "Hybrid (Direct + OCR)"]
            ext_val = st.selectbox(
                "Extraction Method",
                options=ext_opts,
                index=ext_opts.index(st.session_state["ws_filter_method"]) if st.session_state["ws_filter_method"] in ext_opts else 0,
                key="res_method_filter"
            )
            st.session_state["ws_filter_method"] = ext_val

        with r2c4:
            per_page_opts = [5, 6, 8, 10, 20]
            curr_pp = int(st.session_state.get("ws_results_per_page", 6))
            pp_val = st.selectbox(
                "Per Page",
                options=per_page_opts,
                index=per_page_opts.index(curr_pp) if curr_pp in per_page_opts else 1,
                key="res_per_page_box"
            )
            st.session_state["ws_results_per_page"] = int(pp_val)

    # Reset pagination to page 1 automatically if query or any filter changed
    filter_sig = (
        f"{search_res.get('query','')}|{search_res.get('mode','')}|{scope_id}|"
        f"{st.session_state['ws_threshold']}|{st.session_state['ws_filter_match_type']}|"
        f"{st.session_state['ws_filter_method']}|{st.session_state['ws_within_filter']}|"
        f"{st.session_state['ws_sort_by']}|{st.session_state['ws_results_per_page']}"
    )
    if filter_sig != st.session_state.get("ws_last_filter_sig", ""):
        st.session_state["ws_results_page"] = 1
        st.session_state["ws_last_filter_sig"] = filter_sig

    # Apply all filters
    threshold = st.session_state["ws_threshold"] / 100.0
    filtered: List[SearchResult] = []
    within_clean = (st.session_state["ws_within_filter"] or "").strip().lower()
    within_norm = normalize_arabic_letters(remove_diacritics(within_clean)) if within_clean else ""

    for r in raw_results:
        if scope_id != 0 and r.document_id != scope_id:
            continue
        # Never hide an exact/normalized Arabic keyword hit due to threshold slider
        if r.similarity_score < threshold and r.lexical_score <= 0.0:
            continue
        if st.session_state["ws_filter_match_type"] != "All" and _match_category(r.match_type) != st.session_state["ws_filter_match_type"]:
            continue
        if st.session_state["ws_filter_method"] != "All" and _method_label_plain(r.extraction_method) != st.session_state["ws_filter_method"]:
            continue
        if within_clean:
            haystack = f"{r.title} {r.final_filename} {r.best_passage} {r.matched_sentence}".lower()
            haystack_norm = normalize_arabic_letters(remove_diacritics(haystack))
            if within_clean not in haystack and within_norm not in haystack_norm:
                continue
        filtered.append(r)

    # Sort filtered results
    if st.session_state["ws_sort_by"] == "Title (A-Z)":
        filtered.sort(key=lambda x: x.title)
    elif st.session_state["ws_sort_by"] == "Upload Date (Newest)":
        filtered.sort(key=lambda x: x.upload_date or "", reverse=True)
    else:
        filtered.sort(key=lambda x: x.similarity_score, reverse=True)

    # Exact Status Message + Cosine Similarity Notice
    total_matched = len(filtered)
    status_prefix = "Search completed" if total_matched > 0 else "No matching documents found"
    _render_html(
        f"""
        <div class="cosine-notice-bar">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
        <div><strong>{status_prefix}</strong> — <strong>{total_matched}</strong> matching document(s) <span style="color: #64748B;">(Query: "{html.escape(search_res.get('query', ''))}" • Mode: {html.escape(search_res.get('mode', ''))} • {search_res.get('execution_time_ms', 0):.1f} ms)</span></div>
        <div title="Cosine similarity measures geometric closeness of 384-d vectors in [-1, 1], not a probability distribution.">ℹ️ <strong>Note:</strong> Similarity % is a <strong>cosine similarity level</strong>, NOT a statistical probability.</div>
        </div>
        </div>
        """
    )

    # Smart "Did you mean...?" banner when a partial/truncated query matched via Prefix/Fuzzy fallback
    suggested_q = search_res.get("suggested_query")
    if suggested_q:
        sug_left, sug_right = st.columns([8.5, 3.5], vertical_alignment="center")
        with sug_left:
            st.html(
                f'<div dir="rtl" style="background:#FFFBEB; border:1px solid #FDE68A; border-radius:10px; '
                f'padding:10px 14px; font-family:Cairo, Inter, sans-serif; font-size:13.5px; color:#92400E; '
                f'text-align:right; unicode-bidi:plaintext;">'
                f'لم يتم العثور على تطابق معنوي مباشر لـ «<strong>{html.escape(search_res.get("query", ""))}</strong>» '
                f'— هل تقصد: <strong>{html.escape(suggested_q)}</strong>؟ '
                f'<span style="font-size:12px; color:#B45309;">(Showing Partial / Prefix Match)</span>'
                f'</div>'
            )
        with sug_right:
            if st.button(
                f'Search "{suggested_q}"',
                key="btn_did_you_mean_rerun",
                type="primary",
                width="stretch",
            ):
                st.session_state["ws_pending_suggested_query"] = suggested_q
                st.rerun()

    if total_matched == 0:
        st.info(
            "لم يتم العثور على مستندات ذات صلة بهذا الموضوع — "
            "No relevant documents found for this topic. Try refining your Arabic query, lowering the similarity threshold, or uploading a document about this topic."
        )
        return

    # Compute Pagination Slice
    per_page = max(1, int(st.session_state.get("ws_results_per_page", 6)))
    total_pages = max(1, math.ceil(total_matched / per_page))
    curr_page = max(1, min(int(st.session_state.get("ws_results_page", 1)), total_pages))
    st.session_state["ws_results_page"] = curr_page

    start_idx = (curr_page - 1) * per_page
    end_idx = min(start_idx + per_page, total_matched)
    page_results = filtered[start_idx:end_idx]

    # Top Pagination Bar (when >1 page, or always shows clear range count)
    _render_pagination_bar(
        curr_page=curr_page,
        total_pages=total_pages,
        start_item=start_idx + 1,
        end_item=end_idx,
        total_items=total_matched,
        state_key="ws_results_page",
        key_prefix="res_pag_top"
    )

    layout = st.session_state["ws_view_mode"]

    # ---- TABLE VIEW ----
    if layout == "Table View":
        rows = []
        for idx, r in enumerate(page_results, start_idx + 1):
            rows.append({
                "#": idx,
                "Extracted Title": r.title,
                "Final Filename": r.final_filename,
                "Match Type": r.match_type,
                "Cosine Similarity Level": r.similarity_display,
                "Page": r.best_page_number,
                "Extraction Method": _method_label_plain(r.extraction_method),
                "Pages": r.page_count,
                "Upload Date": (r.upload_date or "")[:10],
                "Best Matching Passage": (r.matched_sentence or r.best_passage)[:180]
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        t_sel = st.selectbox(
            "Select a matched document from this page to open in the Viewer:",
            options=page_results,
            format_func=lambda r: f"{r.title} — Page {r.best_page_number} ({r.similarity_display})",
            key="table_quick_open_select"
        )
        if t_sel and st.button("Open Selected Document on Matching Page", type="primary", key="btn_table_open_pdf"):
            st.session_state["selected_doc_id"] = t_sel.document_id
            st.session_state["active_viewer_page"] = t_sel.best_page_number
            st.session_state["ws_section"] = "viewer"
            st.rerun()

    # ---- GRID / CARD VIEW ----
    elif layout == "Grid / Cards":
        grid_cols = st.columns(2, gap="medium")
        for idx, r in enumerate(page_results):
            with grid_cols[idx % 2]:
                _render_result_card(db, doc_service, r, start_idx + idx, context_prefix="grid")

    # ---- SPLIT PDF / IMAGE VIEW ----
    else:
        split_left, split_right = st.columns([1.05, 0.95], gap="medium")
        with split_left:
            with st.container(height=640, border=False):
                for idx, r in enumerate(page_results):
                    _render_result_card(db, doc_service, r, start_idx + idx, context_prefix="split", switch_to_viewer=False)

        with split_right:
            _render_inline_pdf_pane(db, documents)

    # Bottom Pagination Bar (convenient after scrolling results)
    if total_pages > 1:
        _render_pagination_bar(
            curr_page=curr_page,
            total_pages=total_pages,
            start_item=start_idx + 1,
            end_item=end_idx,
            total_items=total_matched,
            state_key="ws_results_page",
            key_prefix="res_pag_bottom"
        )


def _render_pagination_bar(
    curr_page: int,
    total_pages: int,
    start_item: int,
    end_item: int,
    total_items: int,
    state_key: str,
    key_prefix: str
) -> None:
    """Reusable Next/Previous pagination bar with page count and item range."""
    p_prev, p_info, p_next = st.columns([2.2, 7.6, 2.2], vertical_alignment="center")
    with p_prev:
        if st.button("◀ Previous", key=f"{key_prefix}_prev", disabled=(curr_page <= 1), type="secondary", width="stretch"):
            st.session_state[state_key] = max(1, curr_page - 1)
            st.rerun()
    with p_info:
        st.markdown(
            f"<div style='text-align: center; font-size: 12.5px; color: #4B5563;'>"
            f"Showing <strong>{start_item}–{end_item}</strong> of <strong>{total_items}</strong> • "
            f"Page <strong>{curr_page}</strong> of <strong>{total_pages}</strong></div>",
            unsafe_allow_html=True
        )
    with p_next:
        if st.button("Next ▶", key=f"{key_prefix}_next", disabled=(curr_page >= total_pages), type="secondary", width="stretch"):
            st.session_state[state_key] = min(total_pages, curr_page + 1)
            st.rerun()


def _render_result_card(
    db: DatabaseManager,
    doc_service: DocumentService,
    r: SearchResult,
    idx: int,
    context_prefix: str = "grid",
    switch_to_viewer: bool = True
) -> None:
    """
    Render one rich search result card using native Streamlit containers & columns
    plus st.html(...) for RTL Arabic passages and badges (zero Markdown HTML parsing).
    """
    is_active = (
        r.document_id == st.session_state.get("selected_doc_id")
        and r.best_page_number == st.session_state.get("active_viewer_page")
    )
    method_badge = _method_badge_html(r.extraction_method)
    date_str = (r.upload_date or "")[:10]
    passage_html = r.highlighted_sentence or r.highlighted_passage or ""
    passage_html = re.sub(r"\r?\n+", "<br>", passage_html)
    doc_record = db.get_document_by_id(r.document_id)
    pdf_path = Path(doc_record.file_path) if doc_record else None

    with st.container(border=True):
        # Row 1: Clean Title + Single-Line Metadata Caption (Left) & Compact Score Pill (Right)
        hdr_left, hdr_right = st.columns([8.2, 3.8], vertical_alignment="top")
        method_plain = _method_label_plain(r.extraction_method)
        with hdr_left:
            st.html(
                f'<div dir="rtl" style="font-family:Cairo, Inter, sans-serif; font-size:16px; '
                f'font-weight:700; color:#111827; line-height:1.45; text-align:right;">'
                f'{html.escape(r.title)}</div>'
                f'<div style="font-size:12px; color:#6B7280; margin-top:3px;">'
                f'{html.escape(method_plain)} • Page {r.best_page_number} • {date_str}</div>'
            )

        with hdr_right:
            match_cat = _match_category(r.match_type)
            if r.match_type.startswith(("Partial", "Expanded", "Fuzzy")):
                badge_label = (
                    f"{html.escape(r.similarity_display)} Cosine Sim (Expanded)"
                    if r.semantic_score > 0.0
                    else ("Fuzzy Match" if r.match_type.startswith("Fuzzy") else "Expanded Match")
                )
                score_badge = (
                    f'<span class="badge-score" style="background:#FEF3C7; color:#92400E; border-color:#FDE68A;">'
                    f'{badge_label}</span>'
                )
            elif match_cat == "Exact":
                score_badge = (
                    f'<span class="badge-score">{html.escape(r.similarity_display)} Exact</span>'
                )
            elif match_cat == "Hybrid":
                score_badge = (
                    f'<span class="badge-score" title="Cosine: {r.semantic_score*100:.1f}% • Exact: {r.lexical_score*100:.0f}%">'
                    f'{html.escape(r.similarity_display)} Hybrid</span>'
                )
            else:
                score_badge = (
                    f'<span class="badge-score" title="Cosine similarity level (NOT a statistical probability)">'
                    f'{html.escape(r.similarity_display)} Semantic</span>'
                )
            st.html(
                f'<div style="display:flex; justify-content:flex-end; align-items:center;">{score_badge}</div>'
            )

        # Row 3: Highlighted RTL Arabic Passage Box (rendered directly with st.html)
        st.html(
            f'<div style="background: #FFFDF7; border-right: 3px solid #E5D3AF; border-left: 3px solid #E5D3AF; '
            f'border-radius: 8px; padding: 10px 12px; margin: 4px 0;">'
            f'<div style="font-size: 10.5px; font-weight: 700; color: #790D16; text-transform: uppercase; '
            f'letter-spacing: 0.03em; margin-bottom: 5px;">Best Matching Passage</div>'
            f'<div dir="rtl" style="font-family: Cairo, Segoe UI, Tahoma, sans-serif; font-size: 14px; '
            f'line-height: 1.75; color: #1F2937; text-align: right; unicode-bidi: plaintext;">'
            f'{passage_html}</div>'
            f'</div>'
        )

        # Row 4: Location & Contextual Explanation
        st.html(
            f'<div dir="rtl" style="font-family: Cairo, Segoe UI, Tahoma, sans-serif; font-size: 12px; '
            f'color: #4B5563; background: #F8FAFC; border: 1px solid #E5E7EB; border-radius: 6px; '
            f'padding: 8px 10px; line-height: 1.6; text-align: right; unicode-bidi: plaintext;">'
            f'<strong>{html.escape(r.location_details)}</strong><br>'
            f'{html.escape(r.explanation)}'
            f'</div>'
        )

        # Row 5: Native Streamlit Action Buttons
        a1, a2, a3 = st.columns([5, 3.5, 2.5], gap="small")
        with a1:
            if st.button(
                f"Open Viewer (Page {r.best_page_number})",
                key=f"{context_prefix}_open_{r.document_id}_{r.best_page_number}_{idx}",
                type="primary" if is_active else "secondary",
                width="stretch"
            ):
                st.session_state["selected_doc_id"] = r.document_id
                st.session_state["active_viewer_page"] = r.best_page_number
                if switch_to_viewer:
                    st.session_state["ws_view_mode"] = "Split PDF View"
                st.rerun()

        with a2:
            if pdf_path and pdf_path.exists():
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "Download",
                        data=f.read(),
                        file_name=pdf_path.name,
                        mime=get_file_mime_type(pdf_path.name),
                        key=f"{context_prefix}_dl_{r.document_id}_{idx}",
                        width="stretch"
                    )

        with a3:
            del_k = f"{context_prefix}_del_confirm_{r.document_id}_{idx}"
            if not st.session_state.get(del_k, False):
                if st.button("Delete", key=f"{context_prefix}_del_{r.document_id}_{idx}", type="secondary", width="stretch"):
                    st.session_state[del_k] = True
                    st.rerun()
            else:
                if st.button("Confirm", key=f"{context_prefix}_del_ok_{r.document_id}_{idx}", type="primary", width="stretch"):
                    doc_service.delete_document(r.document_id)
                    st.session_state[del_k] = False
                    st.session_state["ws_search_results"] = None
                    st.session_state["ws_rag_response"] = None
                    st.rerun()


# =============================================================================
# VIEW 4: DOCUMENT LIBRARY (Manage, Filter, Inspect, Download & Delete All Files)
# =============================================================================

def _render_library_view(db: DatabaseManager, doc_service: DocumentService, documents: List[Document]) -> None:
    """Render View 4: Paginated Document Library for managing all uploaded PDFs & images."""
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 14px; flex-wrap: wrap; gap: 8px;">
            <div>
                <div class="workspace-title">Document Library ({len(documents)})</div>
                <div class="workspace-subtitle">Manage, filter, inspect, download, or delete all stored Arabic PDFs and images</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not documents:
        st.info("Your document library is currently empty. Go to 'Upload Documents' to add Arabic PDFs or images.")
        return

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([4.5, 2.8, 2.5, 2.2], gap="small")
        with f1:
            lib_kw = st.text_input("Search library", placeholder="Filter by title or filename...", label_visibility="collapsed", key="lib_filter_kw")
        with f2:
            lib_method = st.selectbox(
                "Method",
                options=["All", "Direct Text", "Arabic OCR", "Hybrid (Direct + OCR)"],
                label_visibility="collapsed",
                key="lib_filter_method"
            )
        with f3:
            lib_sort = st.selectbox(
                "Sort",
                options=["Newest First", "Title (A-Z)", "Pages (High to Low)"],
                label_visibility="collapsed",
                key="lib_sort_by"
            )
        with f4:
            if st.button("+ Upload New", key="lib_go_upload", type="primary", width="stretch"):
                st.session_state["ws_section"] = "upload"
                st.rerun()

    filtered_docs = []
    kw_clean = (lib_kw or "").strip().lower()
    for d in documents:
        if kw_clean and kw_clean not in d.display_title.lower() and kw_clean not in (d.final_filename or "").lower():
            continue
        if lib_method != "All" and _method_label_plain(d.extraction_method) != lib_method:
            continue
        filtered_docs.append(d)

    if lib_sort == "Title (A-Z)":
        filtered_docs.sort(key=lambda x: x.display_title)
    elif lib_sort == "Pages (High to Low)":
        filtered_docs.sort(key=lambda x: int(x.page_count or 0), reverse=True)
    else:
        filtered_docs.sort(key=lambda x: x.created_at or "", reverse=True)

    if not filtered_docs:
        st.info("No matching documents found in the library for this filter.")
        return

    per_page = 8
    total_items = len(filtered_docs)
    total_pages = max(1, math.ceil(total_items / per_page))
    curr_page = max(1, min(int(st.session_state.get("lib_page", 1)), total_pages))
    st.session_state["lib_page"] = curr_page

    start_i = (curr_page - 1) * per_page
    end_i = min(start_i + per_page, total_items)
    page_docs = filtered_docs[start_i:end_i]

    _render_pagination_bar(curr_page, total_pages, start_i + 1, end_i, total_items, "lib_page", "lib_pag_top")

    for doc in page_docs:
        pdf_path = Path(doc.file_path)
        doc_chunks = db.get_chunks_for_document(doc.id)
        chunk_cnt = len(doc_chunks)
        emb_cnt = sum(1 for c in doc_chunks if c.embedding is not None)
        file_tag = "IMAGE" if is_image_file(doc.final_filename) else "PDF"
        with st.container(border=True):
            c_title, c_meta, c_btns = st.columns([5.2, 3.3, 3.5], vertical_alignment="center")
            with c_title:
                st.markdown(
                    f"""
                    <div class="arabic-rtl" style="font-size: 14.5px; font-weight: 700; color: #111827;">
                        {html.escape(doc.display_title)}
                    </div>
                    <div style="font-size: 11.5px; color: #6B7280; margin-top: 2px;">
                        <span class="badge-page">{file_tag}</span> &nbsp;
                        Stored: <code>{html.escape(doc.final_filename)}</code>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with c_meta:
                st.markdown(
                    f"{_method_badge_html(doc.extraction_method)}<br>"
                    f"<span style='font-size: 12px; color: #4B5563;'>{doc.page_count}p • {chunk_cnt} chunks • {emb_cnt} vectors (384-d) • {doc.file_size_display} • {(doc.created_at or '')[:10]}</span>",
                    unsafe_allow_html=True
                )
            with c_btns:
                b1, b2, b3 = st.columns(3, gap="small")
                with b1:
                    if st.button("Inspect", key=f"lib_open_{doc.id}", type="primary", width="stretch"):
                        st.session_state["selected_doc_id"] = doc.id
                        st.session_state["active_viewer_page"] = 1
                        st.session_state["ws_section"] = "viewer"
                        st.rerun()
                with b2:
                    if pdf_path.exists():
                        with open(pdf_path, "rb") as f:
                            st.download_button(
                                "Save",
                                data=f.read(),
                                file_name=pdf_path.name,
                                mime=get_file_mime_type(pdf_path.name),
                                key=f"lib_dl_{doc.id}",
                                width="stretch"
                            )
                with b3:
                    dk = f"lib_del_ok_{doc.id}"
                    if not st.session_state.get(dk, False):
                        if st.button("Delete", key=f"lib_del_{doc.id}", type="secondary", width="stretch"):
                            st.session_state[dk] = True
                            st.rerun()
                    else:
                        if st.button("Confirm", key=f"lib_del_yes_{doc.id}", type="primary", width="stretch"):
                            doc_service.delete_document(doc.id)
                            st.session_state[dk] = False
                            st.session_state["ws_search_results"] = None
                            st.session_state["ws_rag_response"] = None
                            st.rerun()

    if total_pages > 1:
        _render_pagination_bar(curr_page, total_pages, start_i + 1, end_i, total_items, "lib_page", "lib_pag_bot")


# =============================================================================
# VIEW 5: DOCUMENT DETAILS & PDF / IMAGE VIEWER
# =============================================================================

def _render_inline_pdf_pane(db: DatabaseManager, documents: List[Document]) -> None:
    """Compact synchronized PDF / Image viewer pane used inside Split PDF View."""
    selected_doc = db.get_document_by_id(st.session_state.get("selected_doc_id"))
    if not selected_doc and documents:
        selected_doc = documents[0]
        st.session_state["selected_doc_id"] = selected_doc.id
    if not selected_doc:
        st.info("Select a document to preview.")
        return

    pdf_path = Path(selected_doc.file_path)
    total_pages = get_pdf_page_count(str(pdf_path)) if pdf_path.exists() else max(1, selected_doc.page_count)
    curr_page = max(1, min(int(st.session_state.get("active_viewer_page", 1)), total_pages))
    st.session_state["active_viewer_page"] = curr_page

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 6px;">
                <div class="arabic-rtl" style="font-size: 14px; font-weight: 700; color: #111827; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                    {html.escape(selected_doc.display_title)}
                </div>
                <div style="display: flex; gap: 6px; flex-shrink: 0;">
                    {_method_badge_html(selected_doc.extraction_method)}
                    <span class="badge-page">Page {curr_page} / {total_pages}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        n1, n2, n3, n4 = st.columns([3, 3, 3, 2], gap="small")
        with n1:
            if st.button("Prev", key="split_pdf_prev", disabled=(curr_page <= 1), width="stretch"):
                st.session_state["active_viewer_page"] = max(1, curr_page - 1)
                st.rerun()
        with n2:
            chosen_p = st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                value=curr_page,
                step=1,
                label_visibility="collapsed",
                key=f"split_pdf_num_{selected_doc.id}_{curr_page}"
            )
            if int(chosen_p) != curr_page:
                st.session_state["active_viewer_page"] = int(chosen_p)
                st.rerun()
        with n3:
            if st.button("Next", key="split_pdf_next", disabled=(curr_page >= total_pages), width="stretch"):
                st.session_state["active_viewer_page"] = min(total_pages, curr_page + 1)
                st.rerun()
        with n4:
            if pdf_path.exists():
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "↓",
                        data=f.read(),
                        file_name=pdf_path.name,
                        mime=get_file_mime_type(pdf_path.name),
                        key="split_pdf_dl",
                        width="stretch"
                    )

        tab_label = "Original Image" if is_image_file(str(pdf_path)) else "PDF Page"
        tab_pdf, tab_text = st.tabs([tab_label, "Extracted Arabic Text"])
        with tab_pdf:
            if pdf_path.exists():
                img_bytes = render_pdf_page_image(str(pdf_path), page_number=curr_page, dpi=160)
                if img_bytes:
                    st.image(img_bytes, alt=f"Page {curr_page} of {selected_doc.display_title}", width="stretch")
                else:
                    st.error("Unable to render document preview.")
            else:
                st.warning(f"Document file not found on disk: {pdf_path.name}")

        with tab_text:
            page_rec = db.get_page(selected_doc.id, curr_page)
            text_val = page_rec.original_text if page_rec else selected_doc.full_text
            if text_val:
                _render_html(
                    f'<div class="extracted-text-box arabic-rtl" dir="rtl">{html.escape(text_val)}</div>'
                )
            else:
                st.info("No extracted text recorded for this page.")


def _render_pdf_and_text_viewer(db: DatabaseManager, doc_service: DocumentService, documents: List[Document]) -> None:
    """Render View 5: Document Details & Side-by-Side PDF/Image + Extracted Arabic Text Viewer."""
    is_ar = (get_ui_lang() == "ar")
    if not documents:
        st.info(
            "لم يتم رفع أي مستندات بعد. اضغط على «+ محادثة / رفع جديد» في الشريط الجانبي للبدء."
            if is_ar else
            "No documents uploaded yet. Click '+ New Chat / Upload' in the sidebar to add documents."
        )
        return

    doc_map = {d.id: d for d in documents}
    curr_id = st.session_state.get("selected_doc_id")
    if curr_id not in doc_map:
        curr_id = documents[0].id
        st.session_state["selected_doc_id"] = curr_id

    top_c1, top_c2 = st.columns([8, 4], vertical_alignment="bottom")
    with top_c1:
        selected_id = st.selectbox(
            "اختر المستند للمعاينة" if is_ar else "Select Document to Inspect",
            options=[d.id for d in documents],
            index=[d.id for d in documents].index(curr_id),
            format_func=lambda did: f"{doc_map[did].display_title} ({_method_label_plain(doc_map[did].extraction_method)} • {doc_map[did].page_count}p)",
            key="full_viewer_doc_selector"
        )
        if selected_id != curr_id:
            st.session_state["selected_doc_id"] = selected_id
            st.session_state["active_viewer_page"] = 1
            st.rerun()

    with top_c2:
        if st.button(
            ":material/arrow_back: العودة للمحادثة" if is_ar else ":material/arrow_back: Back to Assistant",
            type="secondary",
            width="stretch",
            key="btn_back_to_assistant",
        ):
            st.session_state["ws_section"] = "search"
            st.rerun()

    doc = doc_map[selected_id]
    chunks = db.get_chunks_for_document(doc.id)
    pdf_path = Path(doc.file_path)
    total_pages = get_pdf_page_count(str(pdf_path)) if pdf_path.exists() else max(1, doc.page_count)
    curr_page = max(1, min(int(st.session_state.get("active_viewer_page", 1)), total_pages))
    st.session_state["active_viewer_page"] = curr_page

    # Warm Editorial Document Metadata Header
    _render_html(
        f'<div style="background:#FFFFFF; border:1px solid #EAE2DA; border-radius:16px; padding:14px 18px; '
        f'margin-bottom:14px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; '
        f'gap:10px; box-shadow:0 2px 10px rgba(91,29,44,0.04);">'
        f'<div style="min-width:0;">'
        f'<div class="arabic-rtl" style="font-size:17px; font-weight:800; color:#241C1E;">{html.escape(doc.display_title)}</div>'
        f'<div style="font-size:12px; color:#73686B; margin-top:3px; overflow-wrap:anywhere;">'
        f'{html.escape(doc.final_filename)}</div>'
        f'</div>'
        f'<div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">'
        f'{_method_badge_html(doc.extraction_method)}'
        f'<span class="badge-page">{doc.page_count} {"صفحة" if is_ar else "page(s)"}</span>'
        f'<span class="badge-page">{len(chunks)} {"مقطع" if is_ar else "chunk(s)"}</span>'
        f'<span class="badge-page">{html.escape(doc.file_size_display)}</span>'
        f'<span class="badge-page">{(doc.created_at or "")[:10]}</span>'
        f'</div>'
        f'</div>'
    )

    # Page Navigation + Download + Delete
    p1, p2, p3, p4, p5 = st.columns([2, 2.5, 2, 3, 2.5], gap="small")
    with p1:
        if st.button("◀ السابق" if is_ar else "◀ Prev Page", key="fv_prev", disabled=(curr_page <= 1), width="stretch"):
            st.session_state["active_viewer_page"] = max(1, curr_page - 1)
            st.rerun()
    with p2:
        new_p = st.number_input(
            "Page Number",
            min_value=1,
            max_value=total_pages,
            value=curr_page,
            step=1,
            label_visibility="collapsed",
            key=f"fv_num_{doc.id}_{curr_page}"
        )
        if int(new_p) != curr_page:
            st.session_state["active_viewer_page"] = int(new_p)
            st.rerun()
    with p3:
        if st.button("التالي ▶" if is_ar else "Next Page ▶", key="fv_next", disabled=(curr_page >= total_pages), width="stretch"):
            st.session_state["active_viewer_page"] = min(total_pages, curr_page + 1)
            st.rerun()
    with p4:
        if pdf_path.exists():
            with open(pdf_path, "rb") as f:
                st.download_button(
                    ":material/download: تحميل الملف" if is_ar else ":material/download: Download File",
                    data=f.read(),
                    file_name=pdf_path.name,
                    mime=get_file_mime_type(pdf_path.name),
                    key="fv_download",
                    width="stretch"
                )
    with p5:
        dk = f"fv_del_ok_{doc.id}"
        if not st.session_state.get(dk, False):
            if st.button(":material/delete: حذف" if is_ar else ":material/delete: Delete Doc", key="fv_del_btn", type="secondary", width="stretch"):
                st.session_state[dk] = True
                st.rerun()
        else:
            if st.button("تأكيد الحذف" if is_ar else "Confirm Delete", key="fv_del_yes", type="primary", width="stretch"):
                doc_service.delete_document(doc.id)
                st.session_state[dk] = False
                st.session_state["selected_doc_id"] = None
                st.session_state["ws_search_results"] = None
                st.session_state["ws_rag_response"] = None
                st.session_state["ws_section"] = "library"
                st.rerun()

    # Side-by-side: Original PDF/Image + Extracted Arabic Text (RTL)
    is_img_doc = is_image_file(str(pdf_path))
    col_pdf, col_txt = st.columns([1.1, 0.9], gap="medium")
    with col_pdf:
        with st.container(border=True):
            preview_heading = (
                (f"الصورة الأصلية — صفحة {curr_page} من {total_pages}" if is_ar else f"Original Uploaded Image — Frame {curr_page} of {total_pages}")
                if is_img_doc else
                (f"ملف PDF الأصلي — صفحة {curr_page} من {total_pages}" if is_ar else f"Original PDF — Page {curr_page} of {total_pages}")
            )
            _render_html(f'<div style="font-size:13.5px; font-weight:700; color:#241C1E; margin-bottom:8px;">{html.escape(preview_heading)}</div>')
            if pdf_path.exists():
                img_bytes = render_pdf_page_image(str(pdf_path), page_number=curr_page, dpi=180)
                if img_bytes:
                    st.image(img_bytes, alt=f"Document preview page {curr_page} of {doc.display_title}", width="stretch")
                else:
                    st.error("Failed to render document preview.")
            else:
                st.warning(f"File not found on disk: {pdf_path.name}")

    with col_txt:
        with st.container(border=True):
            page_rec = db.get_page(doc.id, curr_page)
            page_method = page_rec.extraction_method if page_rec else doc.extraction_method
            txt_heading = f"النص العربي المستخرج (صفحة {curr_page})" if is_ar else f"Extracted Arabic Text (Page {curr_page})"
            _render_html(
                f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">'
                f'<span style="font-size:13.5px; font-weight:700; color:#241C1E;">{html.escape(txt_heading)}</span>'
                f'{_method_badge_html(page_method)}'
                f'</div>'
            )
            page_text = page_rec.original_text if page_rec else doc.full_text
            if page_text and page_text.strip():
                _render_html(
                    f'<div class="extracted-text-box arabic-rtl" dir="rtl">{html.escape(page_text)}</div>'
                )
            else:
                st.info("لا يوجد نص مستخرج لهذه الصفحة." if is_ar else "No extracted text available for this page.")
