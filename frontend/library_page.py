"""
ArabicDoc Intelligence - Document Library Management View
=========================================================
Provides repository overview, metadata filtering, sorting, full-text inspection,
and safe cascading document deletion with Color Hunt & Humata AI styling.
"""

import streamlit as st
from typing import List
from database.db_manager import DatabaseManager
from backend.document_service import DocumentService
from backend.file_manager import FileManager
from frontend.components.cards import render_method_badge, render_stat_card


def render_library_page(db: DatabaseManager, doc_service: DocumentService) -> None:
    """Render the document library table, metrics, and management view."""
    st.markdown('<h1 class="arabic-title">مكتبة المستندات والوثائق</h1>', unsafe_allow_html=True)
    st.markdown("### Document Repository & File Management")
    st.markdown(
        "استعرض وأدر كامل الوثائق المفهرسة في النظام. يمكنك تصفح تفاصيل المستندات، "
        "معاينتها، تنزيل النسخ المعاد تسميتها، أو حذف المستندات القديمة بأمان."
    )

    docs = db.get_all_documents()
    stats = db.get_stats()

    if not docs:
        st.info("📂 مستودع الوثائق فارغ حالياً. تفضل برفع مستنداتك من صفحة **Upload Documents**.")
        if st.button("🚀 الانتقال لصفحة رفع المستندات", type="primary"):
            st.session_state["current_page_nav"] = "Upload Documents"
            st.rerun()
        return

    # Top Repository KPI Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_stat_card("إجمالي الوثائق", stats["total_docs"], icon="📚", color="#790D16")
    with m2:
        render_stat_card("إجمالي الصفحات", stats["total_pages"], icon="📄", color="#2B5573")
    with m3:
        render_stat_card("المقاطع الدلالية", stats["total_chunks"], icon="🧩", color="#8A5E12")
    with m4:
        render_stat_card("وثائق التعرف الضوئي", stats["ocr_docs"], icon="👁️", color="#9E1B26")

    st.markdown("---")

    # Filter & Sort Controls
    col_search, col_method, col_sort = st.columns([3, 1.5, 2])
    with col_search:
        search_filter = st.text_input(
            "بحث في المكتبة:",
            placeholder="ابحث بالعنوان المؤكد أو اسم الملف الأصلي أو المحفوظ..."
        )
    with col_method:
        method_filter = st.selectbox(
            "طريقة الاستخراج:",
            ["الكل (All)", "استخراج مباشر (direct)", "تعرف ضوئي (ocr)", "مختلط (mixed)"],
            index=0
        )
        method_map = {
            "الكل (All)": "all",
            "استخراج مباشر (direct)": "direct",
            "تعرف ضوئي (ocr)": "ocr",
            "مختلط (mixed)": "mixed"
        }
        clean_method = method_map[method_filter]

    with col_sort:
        sort_by = st.selectbox(
            "ترتيب المستندات حسب:",
            [
                "تاريخ الإضافة (الأحدث أولاً)",
                "عنوان المستند (أ-ي)",
                "عدد الصفحات (الأكبر أولاً)",
                "حجم الملف (الأكبر أولاً)"
            ],
            index=0
        )

    # Filter Logic
    filtered_docs = docs
    if search_filter:
        kw = search_filter.strip().lower()
        filtered_docs = [
            d for d in filtered_docs
            if kw in d.display_title.lower() or kw in d.original_filename.lower() or kw in d.final_filename.lower()
        ]

    if clean_method != "all":
        filtered_docs = [d for d in filtered_docs if d.extraction_method.lower() == clean_method.lower()]

    # Sort Logic
    if "تاريخ" in sort_by:
        filtered_docs.sort(key=lambda d: d.created_at or "", reverse=True)
    elif "عنوان" in sort_by:
        filtered_docs.sort(key=lambda d: d.display_title)
    elif "الصفحات" in sort_by:
        filtered_docs.sort(key=lambda d: d.page_count, reverse=True)
    elif "حجم" in sort_by:
        filtered_docs.sort(key=lambda d: d.file_size_bytes, reverse=True)

    st.markdown(f"عرض **{len(filtered_docs)}** من أصل **{len(docs)}** وثيقة مفهرسة:")

    fm = FileManager()

    # Render Document Cards
    for doc in filtered_docs:
        with st.container():
            st.markdown(
                f"""
                <div class="doc-card" style="padding: 18px 22px; margin-bottom: 12px; border-right-width: 4px; border-right-color: #790D16;">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                        <div style="flex: 1;">
                            <h3 class="arabic-title" style="margin: 0; color: #790D16; font-size: 19px;">
                                {doc.display_title}
                            </h3>
                            <div style="font-size: 13px; color: #59605A; margin-top: 4px;">
                                <strong>الملف الأصلي:</strong> <code>{doc.original_filename}</code> ➔ 
                                <strong>الملف المحفوظ:</strong> <code>{doc.final_filename}</code>
                            </div>
                        </div>
                        <div>
                            {render_method_badge(doc.extraction_method)}
                        </div>
                    </div>
                    
                    <div style="margin-top: 10px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 12.5px; color: #59605A;">
                        <span>📄 <strong>{doc.page_count}</strong> صفحة</span>
                        <span>💾 <strong>{doc.file_size_display}</strong></span>
                        <span>🧩 <strong>{len(doc.chunks)}</strong> مقطع مفهرس</span>
                        <span>📅 <strong>تاريخ الرفع:</strong> {doc.created_at}</span>
                        {f'<span style="background: #FEF3C7; color: #92400E; padding: 2px 8px; border-radius: 10px;">OCR على {doc.ocr_page_count} صفحة</span>' if doc.has_ocr else ''}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Action Buttons Row
            btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([2.5, 2, 2, 2.5])

            with btn_col1:
                if st.button("👁️ استعراض وتفاصيل", key=f"lib_view_{doc.id}", type="primary", width="stretch"):
                    st.session_state["selected_doc_id"] = doc.id
                    st.session_state["selected_target_page"] = 1
                    st.session_state["current_page_nav"] = "Document Details & Viewer"
                    st.rerun()

            with btn_col2:
                pdf_bytes = fm.get_pdf_bytes(doc.final_filename)
                if pdf_bytes:
                    st.download_button(
                        label="💾 تحميل PDF",
                        data=pdf_bytes,
                        file_name=doc.final_filename,
                        mime="application/pdf",
                        key=f"lib_dl_{doc.id}",
                        width="stretch"
                    )

            with btn_col3:
                if st.button("🔍 بحث في الوثيقة", key=f"lib_search_{doc.id}", width="stretch"):
                    st.session_state["active_split_doc_id"] = doc.id
                    st.session_state["active_split_target_page"] = 1
                    st.session_state["current_page_nav"] = "Search Documents"
                    st.rerun()

            with btn_col4:
                with st.expander("🗑️ حذف آمن"):
                    st.warning(f"هل أنت متأكد من حذف المستند '{doc.display_title}' نهائياً؟")
                    st.caption("سيتم حذف الملف الفيزيائي، وسجلات الصفحات، ومصفوفات التضمين.")
                    if st.button("تأكيد الحذف النهائي", key=f"confirm_del_{doc.id}", type="secondary"):
                        if doc_service.delete_document(doc.id):
                            st.success("تم حذف الوثيقة وملفاتها بنجاح.")
                            st.rerun()
                        else:
                            st.error("فشل في حذف الوثيقة.")

            st.markdown("<div style='margin-bottom: 8px;'></div>", unsafe_allow_html=True)
