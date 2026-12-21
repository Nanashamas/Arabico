"""
ArabicDoc Intelligence - All Files Workspace (Humata Screenshot 1 Reference)
=============================================================================
Clean SaaS File Management view matching Humata's All Files workspace layout:
- Compact 'All Files' section title + action buttons
- Elegant dashed upload zone
- High-density document table with PDF icons, metadata, and action menus
- Integrated Two-Stage Title Confirmation modal/card
"""

import time
import streamlit as st
from pathlib import Path
from typing import Optional

from database.db_manager import DatabaseManager
from backend.document_service import DocumentService
from frontend.translations import t, get_ui_lang


def render_file_workspace(db: DatabaseManager, doc_service: DocumentService):
    """Render the primary All Files workspace matching Humata Screenshot 1."""
    lang = get_ui_lang()
    is_ar = (lang == "ar")
    lang_class = "lang-ar" if is_ar else "lang-en"

    # 1. Section Title & Action Buttons Row
    st.markdown(f'<div class="{lang_class}">', unsafe_allow_html=True)
    
    col_title, col_actions = st.columns([6, 6])
    with col_title:
        st.markdown(
            f"""
            <div style="margin-bottom: 8px;">
                <span class="workspace-title">{t('workspace_title')}</span>
                <p class="workspace-subtitle">{t('workspace_subtitle')}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_actions:
        a_col1, a_col2, a_col3 = st.columns([4, 4, 3], gap="small")
        with a_col1:
            if st.button(f"🔍 {t('action_search')}", key="btn_go_search", type="primary", width="stretch"):
                st.session_state["current_view"] = "search"
                st.rerun()
        with a_col2:
            if st.button(f"🔄 {t('action_refresh')}", key="btn_refresh_files", type="secondary", width="stretch"):
                st.rerun()

    # 2. Elegant Dashed Upload Zone (Humata Style)
    st.markdown(
        f"""
        <div class="humata-upload-card {lang_class}">
            <div class="upload-icon-wrapper">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                    <polyline points="17 8 12 3 7 8"/>
                    <line x1="12" y1="3" x2="12" y2="15"/>
                </svg>
            </div>
            <div class="upload-primary-text">{t('upload_drag_title')}</div>
            <div class="upload-secondary-text">{t('upload_supported_formats')}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Integrated Streamlit Uploader
    uploaded_files = st.file_uploader(
        label=t('upload_browse_button'),
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="file_workspace_uploader"
    )

    # 3. Two-Stage Human-in-the-Loop Title Confirmation Handler
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_key = f"staged_{uploaded_file.name}_{uploaded_file.size}"
            if file_key not in st.session_state:
                with st.spinner(t('stage1_analyzing')):
                    try:
                        file_bytes = uploaded_file.read()
                        analysis = doc_service.stage_1_analyze(file_bytes, filename=uploaded_file.name)
                        st.session_state[file_key] = analysis
                    except Exception as e:
                        st.error(f"{t('error_generic')}: {e}")
                        continue

            analysis = st.session_state[file_key]
            
            # Title Confirmation Card
            with st.container():
                st.markdown(
                    f"""
                    <div style="background: #FFFFFF; border: 1.5px solid var(--primary-burgundy); border-radius: 10px; padding: 18px 20px; margin-bottom: 20px; box-shadow: var(--shadow-md);">
                        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px;">
                            <span style="font-size: 16px; font-weight: 700; color: #790D16;">📄 {t('stage2_confirm_title')}</span>
                            <span class="badge-ocr">{analysis.get('extraction_method', 'direct').upper()}</span>
                        </div>
                        <p style="font-size: 13px; color: #4B5563; margin-bottom: 12px;">{t('stage2_confirm_desc')}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                col_meta1, col_meta2 = st.columns(2)
                with col_meta1:
                    st.text_input(t('field_original_name'), value=analysis['original_filename'], disabled=True)
                with col_meta2:
                    confirmed_title = st.text_input(
                        t('field_confirmed_title'),
                        value=analysis['extracted_title'],
                        key=f"input_title_{file_key}"
                    )

                # Candidate Title Chips
                candidates = analysis.get("title_candidates", [])
                if len(candidates) > 1:
                    st.markdown(f"<div style='font-size: 12px; font-weight: 600; color: #6B7280; margin-top: 8px;'>{t('candidate_titles_label')}</div>", unsafe_allow_html=True)
                    chip_cols = st.columns(min(len(candidates), 3))
                    for idx, cand in enumerate(candidates[:3]):
                        with chip_cols[idx]:
                            if st.button(f"📌 {cand['title'][:40]}...", key=f"chip_{file_key}_{idx}", width="stretch"):
                                confirmed_title = cand['title']
                                st.rerun()

                btn_save_col, btn_cancel_col, _ = st.columns([3, 2, 7])
                with btn_save_col:
                    if st.button(f"💾 {t('btn_confirm_save')}", key=f"save_{file_key}", type="primary", width="stretch"):
                        with st.spinner("Saving, renaming, and indexing document..."):
                            save_res = doc_service.stage_2_confirm_and_save(analysis, confirmed_title=confirmed_title)
                            st.session_state.pop(file_key, None)
                            st.success(t('save_success'))
                            time.sleep(1)
                            st.rerun()

                with btn_cancel_col:
                    if st.button(t('btn_cancel'), key=f"cancel_{file_key}", type="secondary", width="stretch"):
                        st.session_state.pop(file_key, None)
                        st.rerun()

    # 4. Compact Document Table (Humata Style)
    documents = db.get_all_documents()
    
    if not documents:
        # Empty State
        st.markdown(
            f"""
            <div style="background: #FAFAFC; border: 1px solid #E5E7EB; border-radius: 12px; padding: 40px 20px; text-align: center; margin-top: 20px;">
                <div style="font-size: 36px; margin-bottom: 10px;">📂</div>
                <div style="font-size: 16px; font-weight: 700; color: #111827; margin-bottom: 6px;">{t('empty_files_title')}</div>
                <div style="font-size: 13.5px; color: #6B7280; max-width: 480px; margin: 0 auto;">{t('empty_files_desc')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # Table Header Row
    st.markdown(
        f"""
        <div class="humata-table-container {lang_class}">
            <div class="humata-table-header">
                <div style="width: 45%;">{t('table_col_name')}</div>
                <div style="width: 18%;">{t('table_col_date')}</div>
                <div style="width: 12%;">{t('table_col_pages')}</div>
                <div style="width: 15%;">{t('table_col_method')}</div>
                <div style="width: 10%; text-align: center;">{t('table_col_actions')}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Table Body Rows
    for doc in documents:
        row_col1, row_col2, row_col3, row_col4, row_col5 = st.columns([5, 2, 1, 2, 2], gap="small")
        
        with row_col1:
            # File title with PDF badge
            doc_title = doc.display_title
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; height: 38px;">
                    <span class="file-icon-pdf">PDF</span>
                    <span class="file-title-cell" title="{doc_title}">{doc_title[:55]}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

        with row_col2:
            date_str = (doc.created_at or "")[:10]
            st.markdown(f"<div style='color: #6B7280; font-size: 13px; line-height: 38px;'>{date_str}</div>", unsafe_allow_html=True)

        with row_col3:
            p_text = f"{doc.page_count} {t('table_col_pages').lower()}"
            st.markdown(f"<div style='font-size: 13px; color: #374151; line-height: 38px;'>{p_text}</div>", unsafe_allow_html=True)

        with row_col4:
            m = doc.extraction_method.lower()
            badge_cls = "badge-direct" if m == "direct" else ("badge-ocr" if m == "ocr" else "badge-mixed")
            badge_label = t(f"method_{m}", m.upper())
            st.markdown(f"<div style='line-height: 38px;'><span class='{badge_cls}'>{badge_label}</span></div>", unsafe_allow_html=True)

        with row_col5:
            # Action button: Open in Document Search Workspace
            btn_open, btn_del = st.columns(2)
            with btn_open:
                if st.button(t('action_open'), key=f"open_doc_{doc.id}", type="secondary", width="stretch"):
                    st.session_state["selected_doc_id"] = doc.id
                    st.session_state["current_view"] = "search"
                    st.rerun()

            with btn_del:
                # Delete with confirmation key
                del_key = f"confirm_del_{doc.id}"
                if del_key not in st.session_state:
                    st.session_state[del_key] = False

                if not st.session_state[del_key]:
                    if st.button("🗑️", key=f"del_icon_{doc.id}", type="secondary", width="stretch"):
                        st.session_state[del_key] = True
                        st.rerun()
                else:
                    if st.button("✓", key=f"del_yes_{doc.id}", type="primary", width="stretch"):
                        db.delete_document(doc.id)
                        st.session_state[del_key] = False
                        st.success(t('delete_success'))
                        time.sleep(0.5)
                        st.rerun()

        st.markdown("<div style='border-bottom: 1px solid #F1F5F9; margin-bottom: 4px;'></div>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
