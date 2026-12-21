"""
ArabicDoc Intelligence - Dedicated AI Document Assistant Page (Complete RAG UI)
================================================================================
Provides a full conversational RAG experience built on top of the existing
MiniLM-L12 retrieval pipeline + separate pretrained Generative LLM:
  - Chat-style question input (`st.chat_input`) & persistent conversation history
  - Single-document, multi-document (comparative), and all-document scope selector
  - Configurable retrieval parameters (Top-K & Minimum Cosine Similarity Threshold)
  - Dedicated 4-mode Document Summarizer (Short Summary, Detailed Summary, Main Ideas,
    Important Points) with hierarchical Map-Reduce for long PDFs
  - Source citations with PDF title, original filename, page number, similarity score,
    expandable verbatim source passages, and direct "Open PDF (Page X)" jump buttons
  - Clear conversation button
"""

import html
import re
from typing import List, Dict, Any

import streamlit as st

from database.db_manager import DatabaseManager
from database.models import Document
from backend.search_engine import SearchEngine
from backend.rag_engine import ArabicRAGEngine, RAGResponse, SUMMARY_MODE_SPECS
from config.settings import DEFAULT_RAG_TOP_K, DEFAULT_RAG_MIN_SIMILARITY


def _method_badge_html(method: str) -> str:
    m = (method or "direct").lower()
    if m == "ocr":
        return '<span class="badge-ocr">Arabic OCR</span>'
    if m == "mixed":
        return '<span class="badge-mixed">Hybrid (Direct + OCR)</span>'
    return '<span class="badge-direct">Direct Text</span>'


def _init_assistant_state() -> None:
    defaults = {
        "ai_assistant_history": [],
        "ai_selected_doc_ids": [],
        "ai_top_k": DEFAULT_RAG_TOP_K,
        "ai_min_sim_pct": int(round(DEFAULT_RAG_MIN_SIMILARITY * 100)),
        "ai_summary_mode": "short",
        "ai_generation_mode": "fast_extractive",  # Default: Fast Extractive Mode (Instant < 0.1 s); LLM only when explicitly selected
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _serialize_rag_response(resp: RAGResponse) -> Dict[str, Any]:
    """Store a lightweight serializable record in session_state conversation history."""
    return {
        "question": resp.question,
        "answer_text": resp.answer_text,
        "backend_used": resp.backend_used,
        "model_name": resp.model_name,
        "retrieval_time_ms": resp.retrieval_time_ms,
        "generation_time_ms": resp.generation_time_ms,
        "is_grounded_in_docs": resp.is_grounded_in_docs,
        "response_type": resp.response_type,
        "summarized_document_title": resp.summarized_document_title,
        "sections_summarized": resp.sections_summarized,
        "fallback_notice": resp.fallback_notice,
        "grounded_prompt": resp.grounded_prompt,
        "sources": [
            {
                "document_id": s.document_id,
                "title": s.title,
                "original_filename": s.original_filename,
                "page_number": s.page_number,
                "chunk_index": s.chunk_index,
                "text": s.text,
                "similarity_score": s.similarity_score,
                "extraction_method": s.extraction_method,
            }
            for s in resp.sources
        ],
    }


def _render_assistant_message(turn_idx: int, record: Dict[str, Any]) -> None:
    """Render one assistant RAG turn with RTL/LTR formatting, citations, expandable passages & jump buttons."""
    answer_text = record.get("answer_text", "")
    is_ar = ArabicRAGEngine.is_arabic_query(answer_text)
    dir_attr = "rtl" if is_ar else "ltr"
    align_css = "right" if is_ar else "left"

    backend = record.get("backend_used", "grounded_fallback")
    model_name = record.get("model_name", "")
    resp_type = record.get("response_type", "qa")
    ret_ms = float(record.get("retrieval_time_ms", 0.0))
    gen_s = float(record.get("generation_time_ms", 0.0)) / 1000.0
    sum_title = record.get("summarized_document_title")
    sec_cnt = int(record.get("sections_summarized", 0))

    if backend == "ollama":
        model_badge = f'<span class="badge-ocr">LLM • {html.escape(model_name)}</span>'
    elif backend == "qwen2.5_hf":
        model_badge = f'<span class="badge-ocr">LLM • {html.escape(model_name)}</span>'
    elif not record.get("is_grounded_in_docs", True):
        model_badge = '<span class="badge-page">No Relevant Context</span>'
    else:
        model_badge = '<span class="badge-mixed">Grounded Extractive Synthesis</span>'

    type_labels = {
        "qa": "Grounded QA",
        "multi_doc_qa": "Multi-Document Comparison QA",
        "summary_short": "Short Summary",
        "summary_detailed": "Detailed Summary",
        "summary_main_ideas": "Main Ideas",
        "summary_important_points": "Important Points",
        "no_results": "Not Found in Documents",
    }
    type_badge = f'<span class="badge-score">{html.escape(type_labels.get(resp_type, "RAG"))}</span>'
    sec_badge = (
        f'<span class="badge-match">Map-Reduce: {sec_cnt} sections</span>'
        if sec_cnt > 1 else ""
    )

    # Top metadata strip
    st.html(
        f'<div style="display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px;">'
        f'{type_badge}'
        f'{model_badge}'
        f'{sec_badge}'
        f'<span class="badge-page">Retrieval {ret_ms:.0f} ms • Gen {gen_s:.2f} s</span>'
        f'</div>'
    )

    if sum_title:
        st.html(
            f'<div dir="rtl" style="font-family: Cairo, Segoe UI, Tahoma, sans-serif; font-size: 13px; '
            f'font-weight: 700; color: #790D16; margin-bottom: 6px; text-align: right;">'
            f'المستند الملخّص: «{html.escape(sum_title)}»</div>'
        )

    # Main answer box rendered via st.html (zero raw HTML)
    formatted_answer = re.sub(r"\r?\n", "<br>", html.escape(answer_text))
    border_color = "#790D16" if record.get("is_grounded_in_docs") else "#94A3B8"
    bg_color = "#FFFDF9" if record.get("is_grounded_in_docs") else "#F8FAFC"
    st.html(
        f'<div dir="{dir_attr}" style="font-family: Cairo, Inter, Segoe UI, Tahoma, sans-serif; '
        f'font-size: 15px; line-height: 1.85; color: #111827; background: {bg_color}; '
        f'border-right: 4px solid {border_color}; border-top: 1px solid #E5E7EB; '
        f'border-bottom: 1px solid #E5E7EB; border-left: 1px solid #E5E7EB; '
        f'border-radius: 10px; padding: 13px 16px; text-align: {align_css}; unicode-bidi: plaintext;">'
        f'{formatted_answer}'
        f'</div>'
    )

    if record.get("fallback_notice"):
        st.caption(f"ℹ️ {record['fallback_notice']}")

    # Source Citations & Expandable Source Passages
    sources: List[Dict[str, Any]] = record.get("sources") or []
    if sources:
        unique_docs = list(dict.fromkeys(s["title"] for s in sources))
        st.caption(
            f"Source Citations ({len(sources)} passage(s) across {len(unique_docs)} document(s)):"
        )

        # Quick Open PDF buttons per cited source (up to 4 per row)
        btn_cols = st.columns(min(4, len(sources)), gap="small")
        for s_idx, src in enumerate(sources[:4]):
            with btn_cols[s_idx]:
                short_t = src["title"][:24] + ("..." if len(src["title"]) > 24 else "")
                sim_str = "" if resp_type.startswith("summary_") else f" • {src['similarity_score'] * 100:.0f}%"
                if st.button(
                    f":material/picture_as_pdf: {short_t} (p.{src['page_number']}{sim_str})",
                    key=f"ai_open_src_{turn_idx}_{src['document_id']}_{src['page_number']}_{s_idx}",
                    type="secondary",
                    help=f"Open '{src['title']}' directly on Page {src['page_number']}",
                    width="stretch",
                ):
                    st.session_state["selected_doc_id"] = src["document_id"]
                    st.session_state["active_viewer_page"] = src["page_number"]
                    st.session_state["ws_section"] = "viewer"
                    st.rerun()

        # Expandable Verbatim Source Passages
        with st.expander(f"View Source Passages & Citations ({len(sources)})", expanded=False):
            for s_idx, src in enumerate(sources, 1):
                orig_fn = src.get("original_filename") or ""
                sim_badge = (
                    '<span class="badge-page">Document Section</span>'
                    if resp_type.startswith("summary_")
                    else f'<span class="badge-score">Cosine Sim: {src["similarity_score"] * 100:.1f}%</span>'
                )
                passage_safe = re.sub(r"\r?\n", "<br>", html.escape(src["text"]))
                st.html(
                    f'<div style="background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 8px; '
                    f'padding: 10px 12px; margin-bottom: 8px;">'
                    f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px;">'
                    f'<div dir="rtl" style="font-family: Cairo, Inter, sans-serif; font-size: 13.5px; font-weight: 700; color: #111827;">'
                    f'[{s_idx}] {html.escape(src["title"])}</div>'
                    f'<div style="display: flex; gap: 6px; align-items: center; flex-wrap: wrap;">'
                    f'{_method_badge_html(src.get("extraction_method", "direct"))}'
                    f'<span class="badge-page">Page {src["page_number"]}</span>'
                    f'{sim_badge}'
                    f'</div>'
                    f'</div>'
                    f'<div style="font-size: 11.5px; color: #6B7280; margin-bottom: 6px;">'
                    f'Original file: <code>{html.escape(orig_fn)}</code> • Doc ID: {src["document_id"]}</div>'
                    f'<div dir="rtl" style="font-family: Cairo, Segoe UI, Tahoma, sans-serif; font-size: 13.5px; '
                    f'line-height: 1.75; color: #1F2937; background: #FFFDF7; border-right: 3px solid #E5D3AF; '
                    f'padding: 8px 10px; border-radius: 6px; text-align: right; unicode-bidi: plaintext;">'
                    f'{passage_safe}</div>'
                    f'</div>'
                )


def render_ai_document_assistant_page(
    db: DatabaseManager,
    search_engine: SearchEngine,
    rag_engine: ArabicRAGEngine,
    documents: List[Document],
) -> None:
    """Render the dedicated AI Document Assistant page with RAG Chat, Multi-Doc QA & 4-Mode Summarization."""
    _init_assistant_state()

    status = rag_engine.get_status()
    gen_model_label = status.get("generator_model", "Ollama (qwen2.5:3b)")
    ollama_ready = bool(
        status.get("ollama_server_running") and status.get("ollama_required_model_installed")
        and status.get("ollama_error_code") is None
    )
    fallback_ready = bool(
        status.get("hf_model_cached_on_disk") or status.get("hf_model_loaded_in_ram")
    )
    if ollama_ready:
        llm_badge = f'<span class="badge-ocr">Primary LLM Ready: {html.escape(gen_model_label)}</span>'
    elif fallback_ready:
        llm_badge = f'<span class="badge-mixed">Fallback Active: {html.escape(gen_model_label)}</span>'
    else:
        llm_badge = '<span class="badge-mixed">Local LLM Unavailable</span>'

    # Header
    h_left, h_right = st.columns([9, 3], vertical_alignment="center")
    with h_left:
        st.html(
            f'<div style="margin-bottom: 8px;">'
            f'<div class="workspace-title">AI Document Assistant</div>'
            f'<div class="workspace-subtitle">Document-grounded Arabic &amp; English QA, multi-document comparison, and hierarchical PDF summarization</div>'
            f'<div style="display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px;">'
            f'<span class="badge-direct">Retriever: MiniLM-L12 (384-d)</span>'
            f'{llm_badge}'
            f'<span class="badge-score">Strictly Grounded Mode</span>'
            f'</div>'
            f'</div>'
        )
    with h_right:
        if st.button(
            ":material/delete_sweep: Clear Conversation",
            key="btn_ai_clear_chat",
            type="secondary",
            width="stretch",
            disabled=(len(st.session_state["ai_assistant_history"]) == 0),
        ):
            st.session_state["ai_assistant_history"] = []
            st.rerun()

    # Clear actionable diagnostic alert when primary Ollama Qwen2.5-3B is unavailable
    ollama_err = status.get("ollama_error_message")
    if not ollama_ready and ollama_err:
        fb_suffix = (
            f" Falling back automatically to local `{status.get('fallback_hf_model_name', 'Qwen/Qwen2.5-0.5B-Instruct')}`."
            if fallback_ready else ""
        )
        st.warning(f"{ollama_err}{fb_suffix}")

    if not documents:
        st.info("No indexed documents yet. Upload and confirm at least one Arabic PDF first.")
        if st.button(":material/upload_file: Go to Upload Documents", key="ai_empty_upload", type="primary"):
            st.session_state["ws_section"] = "upload"
            st.rerun()
        return

    doc_map = {d.id: d for d in documents}

    # Control Panels: Document Scope & Retrieval Settings + Dedicated 4-Mode Summarization
    ctrl_col1, ctrl_col2 = st.columns([1.15, 0.85], gap="medium")

    with ctrl_col1:
        with st.container(border=True):
            st.markdown("**:material/library_books: Document Selection & Retrieval Scope (Single or Multi-Doc QA)**")
            valid_prev = [did for did in st.session_state["ai_selected_doc_ids"] if did in doc_map]
            selected_ids = st.multiselect(
                "Select one or more PDFs (leave empty to search all uploaded documents)",
                options=[d.id for d in documents],
                default=valid_prev,
                format_func=lambda did: f"{doc_map[did].display_title} ({doc_map[did].page_count}p)",
                placeholder="All uploaded documents (select 2+ PDFs to compare them)...",
                key="ai_doc_multiselect",
            )
            st.session_state["ai_selected_doc_ids"] = selected_ids

            p1, p2 = st.columns(2, gap="small")
            with p1:
                top_k = st.slider(
                    "Top-K Retrieved Chunks",
                    min_value=1,
                    max_value=8,
                    value=int(st.session_state["ai_top_k"]),
                    step=1,
                    key="ai_topk_slider",
                )
                st.session_state["ai_top_k"] = top_k
            with p2:
                min_sim_pct = st.slider(
                    "Min Cosine Similarity (%)",
                    min_value=15,
                    max_value=70,
                    value=int(st.session_state["ai_min_sim_pct"]),
                    step=5,
                    help="Chunks below this cosine similarity (without an exact lexical match) are never sent to the LLM.",
                    key="ai_minsim_slider",
                )
                st.session_state["ai_min_sim_pct"] = min_sim_pct

            chosen_gen = st.segmented_control(
                "Response Generation Engine",
                options=["fast_extractive", "auto"],
                format_func=lambda m: (
                    "Fast Extractive Mode (Instant)" if m == "fast_extractive" else "Generative LLM Mode"
                ),
                default=st.session_state["ai_generation_mode"],
                key="ai_gen_mode_seg",
            )
            if chosen_gen:
                st.session_state["ai_generation_mode"] = chosen_gen

    with ctrl_col2:
        with st.container(border=True):
            st.markdown("**:material/summarize: Dedicated Document Summarization**")
            sum_doc_id = st.selectbox(
                "Choose PDF to summarize",
                options=[d.id for d in documents],
                format_func=lambda did: f"{doc_map[did].display_title} ({doc_map[did].page_count}p • {doc_map[did].extraction_method.upper()})",
                key="ai_sum_doc_select",
            )
            sum_mode = st.segmented_control(
                "Summary Type",
                options=["short", "detailed", "main_ideas", "important_points"],
                format_func=lambda m: SUMMARY_MODE_SPECS[m]["label"],
                default=st.session_state["ai_summary_mode"],
                key="ai_sum_mode_seg",
            )
            if sum_mode:
                st.session_state["ai_summary_mode"] = sum_mode

            if st.button(
                ":material/auto_awesome: Generate Grounded Summary",
                key="btn_ai_run_summary",
                type="primary",
                width="stretch",
            ):
                active_mode = st.session_state["ai_summary_mode"]
                gen_mode = st.session_state.get("ai_generation_mode", "auto")
                target_doc = doc_map[sum_doc_id]
                user_req_label = (
                    f"{SUMMARY_MODE_SPECS[active_mode]['label']} — {target_doc.display_title}"
                )
                if gen_mode == "fast_extractive":
                    sum_resp = rag_engine.summarize_document(
                        doc_id=sum_doc_id,
                        search_engine=search_engine,
                        summary_mode=active_mode,
                        allow_ollama=False,
                        allow_hf_download=False,
                        generation_mode="fast_extractive",
                    )
                else:
                    with st.spinner("Generating explanation..."):
                        sum_resp = rag_engine.summarize_document(
                            doc_id=sum_doc_id,
                            search_engine=search_engine,
                            summary_mode=active_mode,
                            allow_ollama=True,
                            allow_hf_download=False,
                            generation_mode="auto",
                        )
                st.session_state["ai_assistant_history"].append({
                    "role": "user",
                    "content": user_req_label,
                })
                st.session_state["ai_assistant_history"].append({
                    "role": "assistant",
                    "record": _serialize_rag_response(sum_resp),
                })
                st.rerun()

    st.divider()

    # Conversation History Area
    history: List[Dict[str, Any]] = st.session_state["ai_assistant_history"]
    if not history:
        st.html(
            '<div style="background: #FAFAFC; border: 1px solid #E5E7EB; border-radius: 12px; '
            'padding: 28px 20px; text-align: center; margin-bottom: 12px;">'
            '<div style="font-size: 16px; font-weight: 700; color: #111827; margin-bottom: 6px;">'
            'Ask questions across your uploaded Arabic PDFs</div>'
            '<div style="font-size: 13px; color: #6B7280; max-width: 620px; margin: 0 auto;">'
            'Ask a single-document question (e.g. «ما هي آثار الزواج المبكر؟»), compare multiple selected PDFs '
            '(e.g. «قارن بين آثار الزواج المبكر المذكورة في هذه المستندات»), or use the Summarization panel above.'
            '</div>'
            '</div>'
        )
    else:
        for idx, msg in enumerate(history):
            if msg["role"] == "user":
                with st.chat_message("user"):
                    u_txt = msg.get("content", "")
                    u_dir = "rtl" if ArabicRAGEngine.is_arabic_query(u_txt) else "ltr"
                    u_align = "right" if u_dir == "rtl" else "left"
                    st.html(
                        f'<div dir="{u_dir}" style="font-family: Cairo, Inter, sans-serif; font-size: 14.5px; '
                        f'font-weight: 600; color: #111827; text-align: {u_align}; unicode-bidi: plaintext;">'
                        f'{html.escape(u_txt)}</div>'
                    )
            else:
                with st.chat_message("assistant"):
                    _render_assistant_message(idx, msg["record"])

    # Chat-Style Question Input (Pinned at Bottom)
    user_question = st.chat_input(
        "Ask a question in Arabic or English about your uploaded PDFs...",
        key="ai_assistant_chat_input",
    )
    if user_question and user_question.strip():
        clean_q = user_question.strip()
        st.session_state["ai_assistant_history"].append({
            "role": "user",
            "content": clean_q,
        })

        with st.chat_message("user"):
            u_dir = "rtl" if ArabicRAGEngine.is_arabic_query(clean_q) else "ltr"
            st.html(
                f'<div dir="{u_dir}" style="font-family: Cairo, Inter, sans-serif; font-size: 14.5px; '
                f'font-weight: 600; color: #111827; text-align: {"right" if u_dir == "rtl" else "left"};">'
                f'{html.escape(clean_q)}</div>'
            )

        with st.chat_message("assistant"):
            gen_mode = st.session_state.get("ai_generation_mode", "auto")
            scope_ids = st.session_state.get("ai_selected_doc_ids") or None
            sel_id = (
                scope_ids[0]
                if scope_ids and len(scope_ids) == 1
                else st.session_state.get("selected_doc_id")
            )
            if gen_mode == "fast_extractive":
                rag_resp = rag_engine.answer_and_explain(
                    question=clean_q,
                    search_engine=search_engine,
                    top_k=int(st.session_state.get("ai_top_k", DEFAULT_RAG_TOP_K)),
                    scope_doc_ids=scope_ids,
                    selected_doc_id=sel_id,
                    min_cosine_sim=float(st.session_state.get("ai_min_sim_pct", 30)) / 100.0,
                    allow_ollama=False,
                    allow_hf_download=False,
                    generation_mode="fast_extractive",
                )
            else:
                with st.spinner("Generating explanation..."):
                    rag_resp = rag_engine.answer_and_explain(
                        question=clean_q,
                        search_engine=search_engine,
                        top_k=int(st.session_state.get("ai_top_k", DEFAULT_RAG_TOP_K)),
                        scope_doc_ids=scope_ids,
                        selected_doc_id=sel_id,
                        min_cosine_sim=float(st.session_state.get("ai_min_sim_pct", 30)) / 100.0,
                        allow_ollama=True,
                        allow_hf_download=False,
                        generation_mode="auto",
                    )
            rec = _serialize_rag_response(rag_resp)
            st.session_state["ai_assistant_history"].append({
                "role": "assistant",
                "record": rec,
            })
            st.rerun()
