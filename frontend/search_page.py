"""
ArabicDoc Intelligence - Multi-Modal Search & Humata-Inspired Split-View Interface
==================================================================================
Interactive search interface supporting Exact Keyword Matching, Dense Semantic Vectors,
and Hybrid Score Fusion with an integrated Humata AI-inspired Split View:
- Left Pane: Ranked Result Cards with transparent score breakdowns and keyword highlights.
- Right Pane: Source-Linked PDF Viewer with automatic jump to the strongest matching page.
"""

import streamlit as st
from typing import Dict, Any, List, Optional
from pathlib import Path

from backend.search_engine import SearchEngine, SearchResult
from backend.file_manager import FileManager
from frontend.components.cards import (
    render_method_badge,
    render_match_type_badge
)
from frontend.components.pdf_viewer import render_pdf_page_viewer
from utils.helpers import format_similarity_percentage


def render_search_page(search_engine: SearchEngine) -> None:
    """Render the comprehensive Arabic search view with Humata AI Split-View."""
    st.markdown('<h1 class="arabic-title">البحث في المستندات العربية</h1>', unsafe_allow_html=True)
    st.markdown("### Search Arabic Documents — Humata-Inspired Split View")
    st.markdown(
        "ابحث في كامل المستودع الرقمي للوثائق باستخدام **البحث الهجين (الموصى به)** أو **البحث الدلالي** أو **التطابق اللفظي التام**. "
        "يتيح لك العرض المنقسم معاينة وثيقة الـ PDF الأصلية والقفز مباشرة للصفحة المطابقة دون مغادرة نتائج البحث."
    )

    db_manager = search_engine.db

    # Initialize Split-View session state
    if "active_split_doc_id" not in st.session_state:
        st.session_state["active_split_doc_id"] = None
    if "active_split_target_page" not in st.session_state:
        st.session_state["active_split_target_page"] = 1

    # Search Mode Selector
    mode_options = ["البحث الهجين (Hybrid Fusion)", "البحث الدلالي (Semantic Vectors)", "التطابق اللفظي التام (Exact Match)"]
    selected_mode_label = st.radio(
        "نمط البحث المستندي:",
        mode_options,
        index=0,
        horizontal=True,
        help=(
            "البحث الهجين: يدمج بين التطابق اللفظي والتشابه المعنوي (60% دلالي + 40% لفظي).\n"
            "البحث الدلالي: يعتمد على متجهات التضمين الكثيفة لاسترجاع المفاهيم المتقاربة.\n"
            "التطابق التام: يبحث عن الكلمات والمصطلحات المحددة حرفياً."
        )
    )

    mode_map = {
        "البحث الهجين (Hybrid Fusion)": "Hybrid",
        "البحث الدلالي (Semantic Vectors)": "Semantic",
        "التطابق اللفظي التام (Exact Match)": "Exact"
    }
    search_mode = mode_map[selected_mode_label]

    # Search Input Bar
    c_input, c_btn = st.columns([5, 1])
    with c_input:
        query_text = st.text_input(
            "أدخل استعلام البحث باللغة العربية:",
            placeholder="مثال: الذكاء الاصطناعي، التعلم العميق، الشبكات العصبية، التعرف الضوئي على الحروف...",
            key="search_query_input"
        )
    with c_btn:
        st.write("")
        st.write("")
        search_triggered = st.button("🔍 بحث", type="primary", width="stretch")

    # Advanced Filters Expander
    with st.expander("⚙️ إعدادات وفلاتر البحث المتقدمة", expanded=False):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)

        with f_col1:
            threshold = st.slider(
                "حد العتبة الأدنى للتشابه (%):",
                min_value=0,
                max_value=100,
                value=15,
                step=5,
                help="الحد الأدنى لنسبة التشابه المطلوبة لظهور المستند في النتائج."
            ) / 100.0

        with f_col2:
            method_filter = st.selectbox(
                "فلترة حسب نوع الاستخراج:",
                ["الكل (All)", "استخراج مباشر (direct)", "تعرف ضوئي (ocr)", "مختلط (mixed)"],
                index=0
            )
            filter_map = {
                "الكل (All)": "all",
                "استخراج مباشر (direct)": "direct",
                "تعرف ضوئي (ocr)": "ocr",
                "مختلط (mixed)": "mixed"
            }
            clean_filter = filter_map[method_filter]

        with f_col3:
            sort_by = st.selectbox(
                "ترتيب النتائج حسب:",
                ["درجة التشابه (الأعلى أولاً)", "عنوان المستند (أ-ي)", "تاريخ الإضافة (الأحدث أولاً)"],
                index=0
            )
            sort_key = "similarity" if "التشابه" in sort_by else ("title" if "عنوان" in sort_by else "date")

        with f_col4:
            view_mode = st.radio(
                "نمط العرض:",
                ["🌓 عرض منقسم (Humata Split View)", "📄 عرض البطاقات كاملة"],
                index=0,
                horizontal=True
            )

        in_result_filter = st.text_input(
            "تصفية داخل النتائج المعروضة:",
            placeholder="اكتب كلمة لتصفية النتائج الحالية..."
        )

    # Execute Search
    if query_text and query_text.strip():
        with st.spinner(f"جاري البحث بنمط '{selected_mode_label}'..."):
            search_response = search_engine.search(
                query=query_text.strip(),
                mode=search_mode,
                similarity_threshold=threshold,
                extraction_method_filter=clean_filter if clean_filter != "all" else None,
                sort_by=sort_key
            )

        results: List[SearchResult] = search_response["results"]

        # Apply client-side in-result filter
        if in_result_filter:
            kw = in_result_filter.strip().lower()
            results = [r for r in results if kw in r.title.lower() or kw in r.best_passage.lower()]

        total_matched = len(results)

        # Header with latency & match counts
        st.markdown(
            f"### تم العثور على **{total_matched}** مستند(ات) مطابقة في "
            f"`{search_response['execution_time_ms']:.1f} مللي ثانية`"
        )

        if total_matched == 0:
            st.warning(
                f"لم يتطابق أي مستند مع استعلامك '{query_text}' بمستوى عتبة {threshold:.0%}. "
                "جرّب خفض حد العتبة أو استخدام نمط البحث الهجين أو صياغة كلمات بحث مختلفة."
            )
            return

        # Auto-select first result if nothing is selected or previous selection is invalid
        valid_doc_ids = [r.document_id for r in results]
        if st.session_state["active_split_doc_id"] not in valid_doc_ids:
            st.session_state["active_split_doc_id"] = results[0].document_id
            st.session_state["active_split_target_page"] = results[0].best_page_number

        # ---------------------------------------------------------------------
        # SPLIT VIEW vs FULL WIDTH
        # ---------------------------------------------------------------------
        is_split = "Split View" in view_mode

        if is_split:
            col_left, col_right = st.columns([1, 1], gap="medium")
        else:
            col_left = st.container()
            col_right = None

        # LEFT PANE: Ranked Results List
        with col_left:
            st.caption("نتائج البحث مرتبة تنازلياً حسب الأفضلية:")
            for idx, res in enumerate(results, 1):
                is_selected = (res.document_id == st.session_state["active_split_doc_id"])
                border_color = "#790D16" if is_selected else "#D8C39B"
                card_bg = "#FFFFFF" if not is_selected else "#FDFBF7"

                with st.container():
                    st.markdown(
                        f"""
                        <div class="result-card" style="border-right-width: {'5px' if is_selected else '3px'}; border-right-color: {border_color}; background-color: {card_bg};">
                            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 6px;">
                                <div style="flex: 1;">
                                    <div style="font-size: 13px; font-weight: 700; color: #59605A; margin-bottom: 2px;">
                                        النتيجة #{idx:02d} {'<span style="color: #790D16; font-size: 12px;">(المستند المعروض حالياً)</span>' if is_selected else ''}
                                    </div>
                                    <h3 class="arabic-title" style="margin: 0; color: #790D16; font-size: 19px;">
                                        {res.title}
                                    </h3>
                                    <div style="color: #59605A; font-size: 12.5px; margin-top: 4px;">
                                        الملف المحفوظ: <code>{res.final_filename}</code> | الحجم: {res.file_size_display}
                                    </div>
                                </div>
                                <div style="text-align: right; min-width: 90px;">
                                    <div style="font-size: 22px; font-weight: 800; color: #790D16;">
                                        {res.similarity_display}
                                    </div>
                                    <div style="font-size: 11px; color: #59605A;">
                                        درجة التطابق
                                    </div>
                                </div>
                            </div>
                            
                            <div style="margin: 8px 0; display: flex; flex-wrap: wrap; gap: 6px; align-items: center;">
                                {render_match_type_badge(res.match_type)}
                                {render_method_badge(res.extraction_method)}
                                <span class="badge" style="background: #E5D3AF; color: #56090F; border: 1px solid #D8C39B;">
                                    🎯 أقوى مقطع: صفحة {res.best_page_number} من {res.page_count}
                                </span>
                            </div>

                            <div style="font-size: 12px; color: #59605A; margin: 4px 0;">
                                <strong>تفكيك النتيجة:</strong> تقارب دلالي: <code>{res.semantic_score:.1%}</code> | تطابق لفظي: <code>{res.lexical_score:.1%}</code>
                            </div>

                            <div class="passage-box">
                                {res.highlighted_passage}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Sub-matches expander if document contains multiple matching passages
                    extra_matches = [m for m in res.all_matching_chunks if m["page_number"] != res.best_page_number]
                    if extra_matches:
                        with st.expander(f"📑 مواضع أخرى مطابقة في هذا المستند ({len(extra_matches)} مقاطع إضافية)"):
                            for extra in extra_matches[:3]:
                                st.markdown(f"**صفحة {extra['page_number']}** (درجة: {extra['score']:.1%}):")
                                st.markdown(f"<div class='passage-box' style='font-size: 13.5px; padding: 10px 14px;'>{extra['highlighted_text']}</div>", unsafe_allow_html=True)
                                if st.button(f"🔍 قفز لصفحة {extra['page_number']} في المستعرض", key=f"jump_{res.document_id}_{extra['chunk_index']}"):
                                    st.session_state["active_split_doc_id"] = res.document_id
                                    st.session_state["active_split_target_page"] = extra["page_number"]
                                    st.rerun()

                    # Card Action Controls
                    btn_c1, btn_c2, btn_c3 = st.columns([2.5, 2, 2])
                    with btn_c1:
                        btn_label = "👁️ معاينة في المستعرض" if is_split else f"📖 فتح في المستعرض (صفحة {res.best_page_number})"
                        if st.button(btn_label, key=f"select_doc_{res.document_id}_{idx}", type="primary" if is_selected else "secondary", width="stretch"):
                            st.session_state["active_split_doc_id"] = res.document_id
                            st.session_state["active_split_target_page"] = res.best_page_number
                            if not is_split:
                                st.session_state["selected_doc_id"] = res.document_id
                                st.session_state["selected_target_page"] = res.best_page_number
                                st.session_state["current_page_nav"] = "Document Details & Viewer"
                            st.rerun()

                    with btn_c2:
                        fm = FileManager()
                        pdf_data = fm.get_pdf_bytes(res.final_filename)
                        if pdf_data:
                            st.download_button(
                                label="💾 تحميل PDF",
                                data=pdf_data,
                                file_name=res.final_filename,
                                mime="application/pdf",
                                key=f"dl_split_{res.document_id}_{idx}",
                                width="stretch"
                            )

                    with btn_c3:
                        if st.button("🔍 تفاصيل كاملة", key=f"details_btn_{res.document_id}_{idx}", width="stretch"):
                            st.session_state["selected_doc_id"] = res.document_id
                            st.session_state["selected_target_page"] = res.best_page_number
                            st.session_state["current_page_nav"] = "Document Details & Viewer"
                            st.rerun()

                    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

        # RIGHT PANE: Source-Linked PDF Viewer (Humata AI Experience)
        if is_split and col_right is not None:
            with col_right:
                active_id = st.session_state.get("active_split_doc_id")
                active_doc = db_manager.get_document_by_id(active_id) if active_id else None

                if active_doc:
                    target_p = st.session_state.get("active_split_target_page", 1)

                    st.markdown(
                        f"""
                        <div class="title-confirm-card" style="padding: 16px 20px; margin-bottom: 14px; border-top: 3.5px solid #790D16;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <div style="font-size: 12px; color: #59605A; font-weight: 600;">
                                        مستعرض الوثيقة الأصلية (Linked PDF Viewer)
                                    </div>
                                    <h4 class="arabic-title" style="margin: 2px 0 0 0; color: #790D16; font-size: 17px;">
                                        {active_doc.display_title}
                                    </h4>
                                </div>
                                <span class="badge" style="background: #E5D3AF; color: #56090F;">
                                    {active_doc.page_count} صفحة
                                </span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Interactive PDF page viewer
                    render_pdf_page_viewer(
                        pdf_path=active_doc.file_path,
                        total_pages=active_doc.page_count,
                        target_page=target_p,
                        key_prefix="split_viewer",
                        db_manager=db_manager,
                        document_id=active_doc.id
                    )
                else:
                    st.info("👈 اختر أحد نتائج البحث من القائمة لمعاينة وثيقة الـ PDF الخاصة به مباشرة هنا.")
    else:
        st.markdown(
            """
            <div class="empty-state-card">
                <div class="empty-state-icon">🔍</div>
                <div class="empty-state-title">ابدأ البحث الذكي في وثائقك العربية</div>
                <div class="empty-state-desc">
                    اكتب سؤالك أو المصطلح المطلوب في شريط البحث أعلاه، أو انقر على أحد نماذج الاستعلامات المقترحة أدناه لتجربة استرجاع المعلومات فوراً:
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        sample_queries = [
            "الذكاء الاصطناعي ومعالجة اللغات",
            "التعلم العميق",
            "الشبكات العصبية الاصطناعية",
            "التعرف الضوئي على الحروف",
            "استرجاع المعلومات"
        ]
        q_cols = st.columns(len(sample_queries))
        for q_idx, sample_q in enumerate(sample_queries):
            with q_cols[q_idx]:
                if st.button(f"💡 {sample_q}", key=f"sample_q_{q_idx}", width="stretch"):
                    st.session_state["search_query_input"] = sample_q
                    st.rerun()

    # Technical Presentation Guide Accordion
    with st.expander("📚 التفسير الرياضي واللغوي لمعادلة البحث الهجين (للمناقشة مع الأستاذ)", expanded=False):
        st.markdown(
            """
            #### معادلة ومبادئ البحث المستندي الذكي في ArabicDoc Intelligence
            
            1. **التضمين الشعاعي الكثيف (Dense Sentence Embeddings):**
               يقوم نموذج الترانسفورمر المتعدد اللغات (`paraphrase-multilingual-MiniLM-L12-v2`) بتمثيل مقاطع النصوص واستعلامات البحث في فضاء شعاعي كثيف بطول 384 بعداً:
               $$\\mathbf{u} = \\text{Embed}(\\text{Chunk}), \\quad \\mathbf{q} = \\text{Embed}(\\text{Query})$$
            
            2. **مقياس جيب التمام (Cosine Similarity Metric):**
               $$\\cos(\\theta) = \\frac{\\mathbf{q} \\cdot \\mathbf{u}}{\\|\\mathbf{q}\\|_2 \\|\\mathbf{u}\\|_2} = \\mathbf{q} \\cdot \\mathbf{u}$$
               نظراً لتوحيد أطوال المتجهات شعاعياً ($L_2\\text{-normalized}$).

            3. **الدمج الهجين الموزون (Hybrid Score Fusion):**
               يتم دمج درجة التطابق اللفظي ($S_{\\text{lexical}}$) والتشابه الدلالي ($S_{\\text{semantic}}$) بنسبة 60% إلى 40%:
               $$\\text{Score}_{\\text{hybrid}} = 0.60 \\times S_{\\text{semantic}} + 0.40 \\times S_{\\text{lexical}}$$
               تضمن هذه المعادلة تفوق المستندات التي تتفق دلالياً مع استعلام الباحث حتى لو اختلفت صياغة الكلمات، مع إعطاء أفضلية قصوى للمصطلحات المتطابقة لفظياً.
            """
        )
