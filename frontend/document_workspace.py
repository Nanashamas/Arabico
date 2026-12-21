"""
ArabicDoc Intelligence - Document Search Workspace (Grid & Split Views)
========================================================================
Supports:
- Two Primary Search Modes: Exact Search (Keywords) & Semantic Search (Vectors + Cosine Similarity) + Hybrid.
- Sentence-level extraction: Whole sentence, exact location (page, paragraph, sentence index), and self-explanation.
- Dual Layout Modes:
  1. Grid View: High-density card grid with sorting and filtering.
  2. Split View (Humata): 50% search results + 50% high-DPI synchronized PDF viewer.
"""

import streamlit as st
from pathlib import Path
from typing import List, Dict, Any, Optional

from database.db_manager import DatabaseManager
from backend.search_engine import SearchEngine, SearchResult
from frontend.components.pdf_viewer import render_pdf_page_image, get_pdf_page_count
from frontend.translations import t, get_ui_lang


def render_document_workspace(db: DatabaseManager, search_engine: SearchEngine):
    """Render the comprehensive search workspace supporting Grid View and Split View."""
    lang = get_ui_lang()
    is_ar = (lang == "ar")
    lang_class = "lang-ar" if is_ar else "lang-en"

    documents = db.get_all_documents()
    if not documents:
        st.info(t('empty_files_title'))
        return

    # Session State initializations
    if "selected_doc_id" not in st.session_state or not st.session_state["selected_doc_id"]:
        st.session_state["selected_doc_id"] = documents[0].id

    if "active_viewer_page" not in st.session_state:
        st.session_state["active_viewer_page"] = 1

    if "ws_query" not in st.session_state:
        st.session_state["ws_query"] = ""

    if "ws_search_results" not in st.session_state:
        st.session_state["ws_search_results"] = None

    if "ws_mode" not in st.session_state:
        st.session_state["ws_mode"] = "Exact"

    if "ws_view_layout" not in st.session_state:
        st.session_state["ws_view_layout"] = "grid"

    if "ws_sort_by" not in st.session_state:
        st.session_state["ws_sort_by"] = "similarity"

    if "ws_filter_method" not in st.session_state:
        st.session_state["ws_filter_method"] = "all"

    # Container with language direction class
    st.markdown(f'<div class="{lang_class}">', unsafe_allow_html=True)

    # =========================================================================
    # TOP CONTROL BAR: Search Input Composer, Modes & Layout Toggle
    # =========================================================================
    st.markdown(
        f"""
        <div style="background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 12px; padding: 14px 18px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="font-size: 17px; font-weight: 700; color: #111827;">🔍 {t('search_toolbar_title')}</span>
                    <span style="font-size: 12.5px; color: #6B7280;">({len(documents)} {t('all_files').lower()})</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Search Composer Form (Enter-key & Submit button support)
    with st.form(key="ws_main_search_form", clear_on_submit=False):
        c_in, c_btn = st.columns([10, 2], gap="small")
        with c_in:
            query_val = st.text_input(
                label="Search Input",
                value=st.session_state.get("ws_query", ""),
                placeholder=t('composer_placeholder'),
                label_visibility="collapsed",
                key="ws_query_input_box"
            )
        with c_btn:
            do_search = st.form_submit_button(
                f"🔍 {t('btn_search')}",
                type="primary",
                width="stretch"
            )

    # Handle Search Submission
    if do_search and query_val.strip():
        st.session_state["ws_query"] = query_val.strip()
        with st.spinner("Searching and analyzing sentences..."):
            res = search_engine.search(
                query=query_val.strip(),
                mode=st.session_state["ws_mode"],
                similarity_threshold=0.15,
                hybrid_alpha=0.60
            )
            st.session_state["ws_search_results"] = res
            if res.get("results"):
                top_hit = res["results"][0]
                st.session_state["selected_doc_id"] = top_hit.document_id
                st.session_state["active_viewer_page"] = top_hit.best_page_number
                st.session_state["v_page_num_input"] = top_hit.best_page_number
        st.rerun()

    # Toolbar Controls: Search Mode, View Layout, Scope, Sorting & Filtering
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([4, 3, 3, 2], gap="small")
    
    with ctrl_col1:
        mode_options = ["Exact", "Semantic", "Hybrid"]
        mode_labels = {
            "Exact": f"🎯 {t('mode_exact')}",
            "Semantic": f"🧠 {t('mode_semantic')}",
            "Hybrid": f"⚡ {t('mode_hybrid')}"
        }
        selected_mode = st.segmented_control(
            label=t('search_mode_label'),
            options=mode_options,
            format_func=lambda m: mode_labels.get(m, m),
            default=st.session_state["ws_mode"],
            label_visibility="collapsed",
            key="seg_search_mode"
        )
        if selected_mode and selected_mode != st.session_state.get("ws_mode"):
            st.session_state["ws_mode"] = selected_mode
            if st.session_state.get("ws_query"):
                res = search_engine.search(
                    query=st.session_state["ws_query"],
                    mode=selected_mode,
                    similarity_threshold=0.15,
                    hybrid_alpha=0.60
                )
                st.session_state["ws_search_results"] = res
                st.rerun()

    with ctrl_col2:
        # Layout Mode Selector (Grid vs Split View)
        view_options = ["grid", "split"]
        view_labels = {
            "grid": f"▦ {t('view_grid')}",
            "split": f"🌓 {t('view_split')}"
        }
        selected_view = st.segmented_control(
            label=t('view_mode_label'),
            options=view_options,
            format_func=lambda v: view_labels.get(v, v),
            default=st.session_state["ws_view_layout"],
            label_visibility="collapsed",
            key="seg_view_layout"
        )
        if selected_view:
            st.session_state["ws_view_layout"] = selected_view

    with ctrl_col3:
        # Document Scope Filter
        scope_choices = [0] + [d.id for d in documents]
        doc_lookup = {d.id: d.display_title for d in documents}

        def format_scope(did):
            if did == 0:
                return f"🌐 {t('search_scope_all')}"
            return f"📄 {doc_lookup.get(did, str(did))[:22]}..."

        selected_scope = st.selectbox(
            label="Scope",
            options=scope_choices,
            format_func=format_scope,
            index=0,
            label_visibility="collapsed",
            key="sb_search_scope"
        )

    with ctrl_col4:
        # Sort Selector
        sort_options = ["similarity", "title", "date"]
        sort_labels = {
            "similarity": f"📊 {t('sort_similarity')}",
            "title": f"🔤 {t('sort_title')}",
            "date": f"📅 {t('sort_date')}"
        }
        selected_sort = st.selectbox(
            label=t('sort_label'),
            options=sort_options,
            format_func=lambda s: sort_labels.get(s, s),
            index=0,
            label_visibility="collapsed",
            key="sb_search_sort"
        )
        st.session_state["ws_sort_by"] = selected_sort

    # Advanced Extraction Filter & Threshold
    with st.expander(f"⚙️ {t('filter_method_label')} & {t('similarity_threshold')}", expanded=False):
        f_c1, f_c2 = st.columns([6, 6])
        with f_c1:
            method_filter_opts = ["all", "direct", "ocr"]
            method_filter_labels = {
                "all": t('filter_all'),
                "direct": t('filter_direct'),
                "ocr": t('filter_ocr')
            }
            selected_method = st.radio(
                t('filter_method_label'),
                options=method_filter_opts,
                format_func=lambda m: method_filter_labels.get(m, m),
                horizontal=True,
                key="radio_filter_method"
            )
            st.session_state["ws_filter_method"] = selected_method

        with f_c2:
            sim_threshold = st.slider(
                f"{t('similarity_threshold')} (%)",
                min_value=0,
                max_value=100,
                value=15,
                step=5
            ) / 100.0

    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    # Retrieve & Filter Results
    search_res = st.session_state.get("ws_search_results")
    filtered_results: List[SearchResult] = []

    if search_res and search_res.get("results"):
        raw_results: List[SearchResult] = search_res["results"]
        for r in raw_results:
            if selected_scope != 0 and r.document_id != selected_scope:
                continue
            if st.session_state["ws_filter_method"] != "all" and r.extraction_method != st.session_state["ws_filter_method"]:
                continue
            if r.similarity_score < sim_threshold:
                continue
            filtered_results.append(r)

        # Apply Sorting
        if st.session_state["ws_sort_by"] == "similarity":
            filtered_results.sort(key=lambda x: x.similarity_score, reverse=True)
        elif st.session_state["ws_sort_by"] == "title":
            filtered_results.sort(key=lambda x: x.title)
        elif st.session_state["ws_sort_by"] == "date":
            filtered_results.sort(key=lambda x: x.upload_date, reverse=True)

    # Empty State Display if no search has run
    if search_res is None:
        st.markdown(
            f"""
            <div style="background: #FAFAFC; border: 1.5px dashed #E5E7EB; border-radius: 12px; padding: 48px 20px; text-align: center; margin-top: 10px;">
                <div style="font-size: 38px; margin-bottom: 12px;">💬</div>
                <div style="font-size: 16px; font-weight: 700; color: #1F2937; margin-bottom: 6px;">
                    {t('search_prompt_initial')}
                </div>
                <div style="font-size: 13px; color: #6B7280; max-width: 540px; margin: 0 auto;">
                    {t('mode_exact')} • {t('mode_semantic')} • {t('mode_hybrid')}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # No results found state
    if not filtered_results:
        st.markdown(
            f"""
            <div style="background: #FAFAFC; border: 1px solid #E5E7EB; border-radius: 12px; padding: 36px 20px; text-align: center; margin-top: 10px;">
                <div style="font-size: 32px; margin-bottom: 10px;">🔍</div>
                <div style="font-size: 16px; font-weight: 700; color: #1F2937; margin-bottom: 6px;">{t('no_results_title')}</div>
                <div style="font-size: 13px; color: #6B7280;">{t('no_results_desc')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # Results Header Stats
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; font-size: 13px; color: #4B5563;">
            <span><strong>{len(filtered_results)}</strong> {t('results_count')} ({st.session_state['ws_mode']})</span>
            <span>{search_res.get('execution_time_ms', 0):.1f} ms</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # =========================================================================
    # VIEW MODE 1: GRID VIEW (Full-Width Responsive Card Grid)
    # =========================================================================
    if st.session_state["ws_view_layout"] == "grid":
        grid_cols = st.columns(2, gap="medium")
        for idx, r in enumerate(filtered_results):
            col_target = grid_cols[idx % 2]
            with col_target:
                with st.container():
                    st.markdown(
                        f"""
                        <div style="background: #FFFFFF; border: 1.5px solid #E5E7EB; border-radius: 10px; padding: 16px 18px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.03);">
                            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px;">
                                <div style="font-size: 14.5px; font-weight: 700; color: #111827; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 65%;">
                                    📄 {r.title}
                                </div>
                                <div style="display: flex; gap: 6px; align-items: center;">
                                    <span class="badge-ocr">{r.extraction_method.upper()}</span>
                                    <span class="badge-page">{t('source_page')} {r.best_page_number}</span>
                                    <span class="badge-score">{r.similarity_display}</span>
                                </div>
                            </div>
                            
                            <!-- Location & Context -->
                            <div style="font-size: 11.5px; color: #6B7280; margin-bottom: 8px; background: #F8FAFC; padding: 4px 8px; border-radius: 4px; border: 1px solid #EEF2F6;">
                                📍 <strong>{t('location_label')}:</strong> {r.location_details}
                            </div>
                            
                            <!-- Full Extracted Sentence -->
                            <div style="background: #FFFDF7; border-right: 3px solid #E5D3AF; border-left: 3px solid #E5D3AF; padding: 10px 12px; border-radius: 6px; margin-bottom: 10px;">
                                <div style="font-size: 11px; font-weight: 700; color: #790D16; margin-bottom: 4px; text-transform: uppercase;">
                                    📜 {t('sentence_label')}
                                </div>
                                <div style="font-size: 13.5px; line-height: 1.6; color: #1F2937;">
                                    {r.highlighted_sentence or r.highlighted_passage}
                                </div>
                            </div>
                            
                            <!-- Contextual Explanation -->
                            <div style="font-size: 12px; line-height: 1.5; color: #4B5563; background: #FAFAFA; border: 1px solid #E5E7EB; border-radius: 6px; padding: 8px 10px; margin-bottom: 10px;">
                                💡 <strong>{t('explanation_label')}:</strong><br>
                                {r.explanation}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Action to Open and Inspect in PDF Viewer
                    if st.button(
                        f"📖 {t('open_pdf_button')} ({t('source_page')} {r.best_page_number}) ↗",
                        key=f"grid_open_btn_{r.document_id}_{r.best_page_number}_{idx}",
                        type="primary" if (r.document_id == st.session_state["selected_doc_id"] and r.best_page_number == st.session_state["active_viewer_page"]) else "secondary",
                        width="stretch"
                    ):
                        st.session_state["selected_doc_id"] = r.document_id
                        st.session_state["active_viewer_page"] = r.best_page_number
                        st.session_state["v_page_num_input"] = r.best_page_number
                        st.session_state["ws_view_layout"] = "split"
                        st.rerun()

    # =========================================================================
    # VIEW MODE 2: SPLIT VIEW (Humata 50/50 Split View with Synchronized PDF)
    # =========================================================================
    else:
        split_left, split_right = st.columns([1, 1], gap="medium")

        # LEFT COLUMN: Scrollable Result Cards
        with split_left:
            split_container = st.container(height=560)
            with split_container:
                for idx, r in enumerate(filtered_results):
                    is_active = (
                        r.document_id == st.session_state["selected_doc_id"] and
                        r.best_page_number == st.session_state["active_viewer_page"]
                    )
                    card_border = "#790D16" if is_active else "#E5E7EB"
                    card_bg = "#FFF9F9" if is_active else "#FFFFFF"

                    with st.container():
                        st.markdown(
                            f"""
                            <div style="background: {card_bg}; border: 1.5px solid {card_border}; border-radius: 8px; padding: 12px 14px; margin-bottom: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                                <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;">
                                    <div style="font-size: 13.5px; font-weight: 700; color: #111827; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 60%;">
                                        📄 {r.title}
                                    </div>
                                    <div style="display: flex; gap: 6px; align-items: center;">
                                        <span class="badge-page">{t('source_page')} {r.best_page_number}</span>
                                        <span class="badge-score">{r.similarity_display}</span>
                                    </div>
                                </div>
                                
                                <!-- Location & Context -->
                                <div style="font-size: 11px; color: #6B7280; margin-bottom: 6px;">
                                    📍 <strong>{t('location_label')}:</strong> {r.location_details}
                                </div>
                                
                                <!-- Full Extracted Sentence -->
                                <div style="background: #FFFDF7; border-right: 2px solid #E5D3AF; border-left: 2px solid #E5D3AF; padding: 8px 10px; border-radius: 4px; margin-bottom: 6px;">
                                    <div style="font-size: 10.5px; font-weight: 700; color: #790D16; margin-bottom: 3px;">
                                        📜 {t('sentence_label')}
                                    </div>
                                    <div style="font-size: 12.5px; line-height: 1.6; color: #1F2937;">
                                        {r.highlighted_sentence or r.highlighted_passage}
                                    </div>
                                </div>
                                
                                <!-- Contextual Explanation -->
                                <div style="font-size: 11.5px; line-height: 1.45; color: #4B5563; background: #FAFAFA; border: 1px solid #E5E7EB; border-radius: 4px; padding: 6px 8px; margin-bottom: 6px;">
                                    💡 <strong>{t('explanation_label')}:</strong> {r.explanation}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        if st.button(
                            f"📖 {t('action_open')} ({t('source_page')} {r.best_page_number}) ↗",
                            key=f"split_jump_btn_{r.document_id}_{r.best_page_number}_{idx}",
                            type="primary" if is_active else "secondary",
                            width="stretch"
                        ):
                            st.session_state["selected_doc_id"] = r.document_id
                            st.session_state["active_viewer_page"] = r.best_page_number
                            st.session_state["v_page_num_input"] = r.best_page_number
                            st.rerun()

                        st.markdown("<div style='margin-bottom: 6px;'></div>", unsafe_allow_html=True)

        # RIGHT COLUMN: Synchronized Real PDF Viewer
        with split_right:
            selected_doc = db.get_document_by_id(st.session_state["selected_doc_id"])
            if not selected_doc:
                selected_doc = documents[0]
                st.session_state["selected_doc_id"] = selected_doc.id

            pdf_path = Path(selected_doc.file_path)
            total_pages = selected_doc.page_count or 1
            if pdf_path.exists():
                total_pages = get_pdf_page_count(str(pdf_path))

            curr_page = max(1, min(st.session_state.get("active_viewer_page", 1), total_pages))
            st.session_state["active_viewer_page"] = curr_page

            # Viewer Header
            st.markdown(
                f"""
                <div style="background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
                    <div style="display: flex; align-items: center; justify-content: space-between;">
                        <div style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 65%;">
                            <span style="font-weight: 700; font-size: 14px; color: #111827;">📄 {selected_doc.display_title}</span>
                        </div>
                        <div>
                            <span class="badge-ocr">{selected_doc.extraction_method.upper()}</span>
                            <span class="badge-page">{t('viewer_page')} {curr_page} {t('viewer_of')} {total_pages}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Viewer Navigation Controls
            nav_col1, nav_col2, nav_col3, nav_col4 = st.columns([3, 4, 3, 2], gap="small")
            with nav_col1:
                if st.button(f"◀ {t('btn_prev_page')}", key="v_prev_btn", disabled=(curr_page <= 1), width="stretch"):
                    st.session_state["active_viewer_page"] = max(1, curr_page - 1)
                    st.session_state["v_page_num_input"] = st.session_state["active_viewer_page"]
                    st.rerun()

            with nav_col2:
                new_p = st.number_input(
                    label="Page Input",
                    min_value=1,
                    max_value=max(1, total_pages),
                    value=curr_page,
                    step=1,
                    label_visibility="collapsed",
                    key="v_page_num_input"
                )
                if new_p != curr_page:
                    st.session_state["active_viewer_page"] = int(new_p)
                    st.rerun()

            with nav_col3:
                if st.button(f"{t('btn_next_page')} ▶", key="v_next_btn", disabled=(curr_page >= total_pages), width="stretch"):
                    st.session_state["active_viewer_page"] = min(total_pages, curr_page + 1)
                    st.session_state["v_page_num_input"] = st.session_state["active_viewer_page"]
                    st.rerun()

            with nav_col4:
                if pdf_path.exists():
                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()
                    st.download_button("⬇", data=pdf_bytes, file_name=pdf_path.name, mime="application/pdf", width="stretch")

            # High-DPI Page Image
            viewer_container = st.container(height=500)
            with viewer_container:
                if pdf_path.exists():
                    page_img = render_pdf_page_image(str(pdf_path), page_number=curr_page, dpi=160)
                    if page_img:
                        st.image(page_img, width="stretch")
                    else:
                        st.error("Unable to render page image.")
                else:
                    st.warning(f"File not found on disk: {pdf_path.name}")

            # Quick Jump Pills for other pages
            doc_matches = [r for r in filtered_results if r.document_id == selected_doc.id]
            match_pages = sorted(list(set(r.best_page_number for r in doc_matches)))
            if len(match_pages) > 1:
                st.markdown(
                    f"<div style='font-size: 12px; font-weight: 600; color: #6B7280; margin-top: 8px;'>{t('viewer_matches_on_pages')}</div>",
                    unsafe_allow_html=True
                )
                j_cols = st.columns(min(len(match_pages), 6))
                for i, p_num in enumerate(match_pages[:6]):
                    with j_cols[i]:
                        if st.button(
                            f"P.{p_num}",
                            key=f"jmp_btn_{p_num}",
                            type="primary" if p_num == curr_page else "secondary",
                            width="stretch"
                        ):
                            st.session_state["active_viewer_page"] = p_num
                            st.session_state["v_page_num_input"] = p_num
                            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)
