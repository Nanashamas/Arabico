"""
ArabicDoc Intelligence - Document Ingestion & Two-Stage Title Confirmation
==========================================================================
Interactive two-stage upload and processing pipeline:
Stage 1: Pre-save Analysis, Arabic OCR, Title Discovery, and Candidate Ranking
Stage 2: Human-in-the-Loop Title Confirmation, File Renaming, Pages DB, Chunking, and Dense Embeddings
"""

import streamlit as st
from typing import List, Dict, Any, Optional
from backend.document_service import DocumentService
from utils.validators import validate_pdf_bytes
from frontend.components.cards import render_method_badge


def render_upload_page(doc_service: DocumentService) -> None:
    """Render the two-stage PDF upload, title confirmation, and indexing view."""
    st.markdown('<h1 class="arabic-title">رفع ومعالجة المستندات العربية</h1>', unsafe_allow_html=True)
    st.markdown("### Two-Stage Arabic PDF Ingestion & Title Confirmation")
    st.markdown(
        "نظام ذكي لمعالجة وثائق الـ PDF العربية يمر بمرحلتين: "
        "**المرحلة الأولى:** فحص الملفات، استخراج النصوص أو تطبيق الـ OCR، واستكشاف العنوان الداخلي واقتراح البدائل. "
        "**المرحلة الثانية:** مراجعة المستخدم للعنوان وتأكيده قبل إعادة تسمية الملف وتخزينه وتوليد التضمينات الدلالية."
    )

    # Initialize Session State collections
    if "pending_analyses" not in st.session_state:
        st.session_state["pending_analyses"] = {}  # key: filename -> analysis dict
    if "ingested_history" not in st.session_state:
        st.session_state["ingested_history"] = []

    # File Uploader
    uploaded_files = st.file_uploader(
        "اختر ملفات PDF باللغة العربية (يمكن اختيار أكثر من ملف):",
        type=["pdf"],
        accept_multiple_files=True,
        help="يدعم وثائق PDF النصية، والممسوحة ضوئياً عبر التعرف الضوئي (OCR)، والمستندات المختلطة."
    )

    if uploaded_files:
        c_status, c_act = st.columns([3, 1])
        with c_status:
            st.info(f"📁 تم تحديد **{len(uploaded_files)}** ملف(ات) جاهزة للتحليل الأولي.")
        with c_act:
            if st.button("🔍 تحليل المستندات (المرحلة 1)", type="primary", width="stretch"):
                progress_bar = st.progress(0.0)
                status_box = st.empty()

                for idx, uploaded_file in enumerate(uploaded_files):
                    file_bytes = uploaded_file.read()
                    filename = uploaded_file.name
                    status_box.markdown(f"**جاري فحص واستخراج النصوص والـ OCR:** `{filename}`...")

                    # Validate PDF format
                    is_valid, msg = validate_pdf_bytes(file_bytes)
                    if not is_valid:
                        st.error(f"❌ تم رفض الملف `{filename}`: {msg}")
                        continue

                    try:
                        # Stage 1: Analyze structure, OCR, title candidates without DB/disk commit
                        analysis = doc_service.stage_1_analyze(
                            file_source=file_bytes,
                            filename=filename
                        )
                        st.session_state["pending_analyses"][filename] = analysis
                    except Exception as e:
                        st.error(f"❌ حدث خطأ أثناء تحليل `{filename}`: {str(e)}")

                    progress_bar.progress((idx + 1) / len(uploaded_files))

                status_box.success("✅ اكتمل التحليل الأولي! يرجى مراجعة وتأكيد العناوين أدناه قبل الحفظ النهائي.")
                st.rerun()

    # -------------------------------------------------------------------------
    # STAGE 1: Interactive Title Review & Confirmation Cards
    # -------------------------------------------------------------------------
    pending = st.session_state["pending_analyses"]

    if pending:
        st.markdown("---")
        st.markdown("## 📝 مراجعة وتأكيد عناوين المستندات (المرحلة 1 ← المرحلة 2)")
        st.markdown(
            "> **تنبيه:** لم يتم حفظ الملفات بعد في قاعدة البيانات. يمكنك اختيار أحد العناوين المقترحة أدناه "
            "أو كتابة عنوان مخصص، ثم النقر على **تأكيد وحفظ**."
        )

        col_all_act1, col_all_act2, _ = st.columns([2, 2, 4])
        with col_all_act1:
            if st.button("✅ تأكيد وحفظ جميع المستندات بالعناوين المقترحة", width="stretch"):
                for fname, item in list(pending.items()):
                    effective = st.session_state.get(f"input_title_{fname}", item["extracted_title"])
                    save_res = doc_service.stage_2_confirm_and_save(item, confirmed_title=effective)
                    st.session_state["ingested_history"].insert(0, save_res)
                    del st.session_state["pending_analyses"][fname]
                st.success("🎉 تم حفظ وفهرسة جميع المستندات بنجاح!")
                st.rerun()

        with col_all_act2:
            if st.button("🗑️ إلغاء جميع المعاينات", width="stretch"):
                st.session_state["pending_analyses"] = {}
                st.rerun()

        # Display Review Card for each pending document
        for fname, item in list(pending.items()):
            with st.container():
                st.markdown(
                    f"""
                    <div class="title-confirm-card">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px;">
                            <div>
                                <span style="font-size: 14px; color: #59605A;">اسم الملف الأصلي:</span>
                                <code style="font-size: 14px;">{item['original_filename']}</code>
                            </div>
                            <div>
                                {render_method_badge(item['extraction_method'])}
                                <span style="font-size: 12px; color: #59605A; margin-right: 8px;">
                                    {item['page_count']} صفحة | {item['file_size_bytes'] / 1024:.1f} KB
                                </span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                card_col_left, card_col_right = st.columns([3, 2])

                with card_col_left:
                    # Title discovery metadata
                    st.markdown(
                        f"**العنوان المكتشف تلقائياً:** "
                        f"<span style='color: #790D16; font-size: 17px; font-weight: bold;'>{item['extracted_title']}</span> "
                        f"<span style='background: #E5D3AF; color: #56090F; padding: 2px 8px; border-radius: 12px; font-size: 12px;'>"
                        f"نسبة الثقة: {item['title_confidence']:.0%}</span>",
                        unsafe_allow_html=True
                    )
                    st.caption(f"طريقة الاستكشاف: {item['title_method']}")

                    # Clickable candidate title options
                    candidates = item.get("title_candidates", [])
                    if len(candidates) > 1:
                        st.markdown("**العناوين البديلة المكتشفة (انقر على أحدها لاختياره):**")
                        chip_cols = st.columns(len(candidates[:4]))
                        for c_idx, cand in enumerate(candidates[:4]):
                            with chip_cols[c_idx]:
                                cand_text = cand["title"]
                                label_btn = f"📌 {cand_text[:28]}..." if len(cand_text) > 30 else f"📌 {cand_text}"
                                if st.button(label_btn, key=f"chip_{fname}_{c_idx}", width="stretch"):
                                    st.session_state[f"input_title_{fname}"] = cand_text
                                    st.rerun()

                    # Editable text input for confirmed title
                    current_input = st.session_state.get(f"input_title_{fname}", item["extracted_title"])
                    confirmed_user_title = st.text_input(
                        "✏️ العنوان النهائي المعتمد للمستند (يمكنك تعديله يدوياً):",
                        value=current_input,
                        key=f"input_title_{fname}"
                    )

                    st.markdown(
                        f"📄 **الاسم الفيزيائي المقترح في القرص:** `storage/pdfs/{doc_service.file_mgr.sanitize_filename(confirmed_user_title)}.pdf`"
                    )

                with card_col_right:
                    # First page text preview expander
                    with st.expander("👁️ معاينة مقتطف الصفحة الأولى من المستند", expanded=False):
                        first_page = item["pages"][0]["text"] if item.get("pages") else ""
                        snippet = first_page[:350] + "..." if len(first_page) > 350 else first_page
                        st.markdown(f"<div class='passage-box'>{snippet}</div>", unsafe_allow_html=True)

                    st.write("")
                    # Action buttons for this specific document
                    b_col1, b_col2 = st.columns(2)
                    with b_col1:
                        if st.button("✅ تأكيد وحفظ", key=f"save_btn_{fname}", type="primary", width="stretch"):
                            with st.spinner("جاري حفظ الملف وتوليد التضمينات الدلالية..."):
                                save_res = doc_service.stage_2_confirm_and_save(
                                    item,
                                    confirmed_title=confirmed_user_title
                                )
                                st.session_state["ingested_history"].insert(0, save_res)
                                del st.session_state["pending_analyses"][fname]
                            st.success(f"تم حفظ المستند: '{save_res['confirmed_title']}'")
                            st.rerun()

                    with b_col2:
                        if st.button("❌ تجاهل", key=f"discard_{fname}", width="stretch"):
                            del st.session_state["pending_analyses"][fname]
                            st.rerun()

                st.markdown("---")

    # -------------------------------------------------------------------------
    # STAGE 2 SUCCESS: Recently Ingested Documents History
    # -------------------------------------------------------------------------
    history = st.session_state["ingested_history"]
    if history:
        st.markdown("## 🎉 المستندات التي تم حفظها وفهرستها في هذه الجلسة")
        for res in history[:5]:
            with st.container():
                st.markdown(
                    f"""
                    <div class="result-card" style="border-right-color: #059669; padding: 18px 22px;">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                            <div>
                                <h3 class="arabic-title" style="margin: 0; color: #790D16; font-size: 19px;">
                                    {res['confirmed_title']}
                                </h3>
                                <div style="font-size: 13px; color: #59605A; margin-top: 4px;">
                                    الملف الأصلي: <code>{res['original_filename']}</code> ← المحفوظ: <code>{res['final_filename']}</code>
                                </div>
                            </div>
                            <span class="badge" style="background: #DCFCE7; color: #166534; border: 1px solid #86EFAC;">
                                تم الحفظ بنجاح
                            </span>
                        </div>
                        <div style="margin-top: 12px; display: flex; gap: 12px; font-size: 13px; color: #59605A;">
                            <span>• عدد الصفحات المحفوظة: {res.get('pages_stored', res.get('page_count', 1))}</span>
                            <span>• المقاطع المفهرسة: {res.get('chunks_count', 0)}</span>
                            <span>• طريقة الاستخراج: {render_method_badge(res['extraction_method'])}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                h_col1, h_col2, _ = st.columns([2, 2, 4])
                with h_col1:
                    if st.button("📖 عرض المستند في المستعرض", key=f"hist_view_{res['document_id']}"):
                        st.session_state["selected_doc_id"] = res["document_id"]
                        st.session_state["selected_target_page"] = 1
                        st.session_state["current_page_nav"] = "Document Details & Viewer"
                        st.rerun()
                with h_col2:
                    if st.button("🔍 البحث في المستندات", key=f"hist_search_{res['document_id']}"):
                        st.session_state["current_page_nav"] = "Search Documents"
                        st.rerun()
