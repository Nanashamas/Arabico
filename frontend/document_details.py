"""
ArabicDoc Intelligence - Document Details & Deep Inspection View
================================================================
Displays comprehensive document metadata, interactive PDF page viewer,
page-by-page database records (SQLite 'pages' table), and dense semantic chunk
embedding vector diagnostics.
"""

import streamlit as st
import numpy as np
from database.db_manager import DatabaseManager
from backend.document_service import DocumentService
from backend.file_manager import FileManager
from frontend.components.pdf_viewer import render_pdf_page_viewer
from frontend.components.cards import render_method_badge


def render_document_details_page(db: DatabaseManager, doc_service: DocumentService) -> None:
    """Render the comprehensive document inspection view."""
    selected_doc_id = st.session_state.get("selected_doc_id")
    target_page = st.session_state.get("selected_target_page", 1)

    if not selected_doc_id:
        st.warning("لم يتم تحديد أي مستند. يرجى اختيار مستند من صفحة **البحث** أو **مكتبة المستندات**.")
        if st.button("⬅️ الانتقال إلى مكتبة المستندات", type="primary"):
            st.session_state["current_page_nav"] = "Document Library"
            st.rerun()
        return

    doc_info = doc_service.get_document_details(selected_doc_id)
    if not doc_info:
        st.error(f"تعذر تحميل بيانات المستند رقم {selected_doc_id}.")
        return

    doc = doc_info["document"]
    pages = doc_info.get("pages", [])
    chunks = doc_info["chunks"]

    # Navigation header
    col_back, col_actions = st.columns([1, 2])
    with col_back:
        if st.button("⬅️ العودة للمكتبة"):
            st.session_state["current_page_nav"] = "Document Library"
            st.rerun()

    with col_actions:
        fm = FileManager()
        pdf_bytes = fm.get_pdf_bytes(doc.final_filename)
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            if pdf_bytes:
                st.download_button(
                    label="💾 تحميل نسخة الـ PDF الأصلية",
                    data=pdf_bytes,
                    file_name=doc.final_filename,
                    mime="application/pdf",
                    key=f"details_dl_{doc.id}",
                    width="stretch"
                )
        with col_act2:
            if st.button("🔍 البحث في هذا المستند", key=f"details_search_{doc.id}", width="stretch"):
                st.session_state["active_split_doc_id"] = doc.id
                st.session_state["active_split_target_page"] = target_page
                st.session_state["current_page_nav"] = "Search Documents"
                st.rerun()

    # Document Header Title
    st.markdown(
        f'<h1 class="arabic-title" style="margin-top: 10px; font-size: 26px;">{doc.display_title}</h1>',
        unsafe_allow_html=True
    )

    # Document Metadata Card
    st.markdown(
        f"""
        <div class="doc-card" style="padding: 18px 24px; margin-bottom: 22px; border-top: 3.5px solid #790D16;">
            <div style="display: flex; flex-wrap: wrap; gap: 20px; font-size: 13.5px; color: #59605A;">
                <div><strong>اسم الملف الأصلي:</strong> <code>{doc.original_filename}</code></div>
                <div><strong>اسم الملف المحفوظ:</strong> <code>{doc.final_filename}</code></div>
                <div><strong>طريقة الاستخراج:</strong> {render_method_badge(doc.extraction_method)}</div>
                <div><strong>عدد الصفحات:</strong> <code>{doc.page_count}</code></div>
                <div><strong>حجم الملف:</strong> <code>{doc.file_size_display}</code></div>
                <div><strong>المقاطع الدلالية:</strong> <code>{len(chunks)}</code></div>
                <div><strong>تاريخ الفهرسة:</strong> {doc.created_at}</div>
                {f'<div style="color: #92400E;"><strong>صفحات الـ OCR:</strong> {doc.ocr_page_count}</div>' if doc.has_ocr else ''}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Tabbed Interface
    tab_viewer, tab_pages, tab_chunks, tab_fulltext = st.tabs([
        "📄 مستعرض صفحات الـ PDF",
        "📑 سجل الصفحات في قاعدة البيانات (Pages Table)",
        "🧩 المقاطع الدلالية وفضاء المتجهات (Vector Space)",
        "📝 النص الكامل المجمع"
    ])

    # TAB 1: Interactive PDF Page Viewer
    with tab_viewer:
        if target_page > 1:
            st.info(f"🎯 المقطع الأكثر صلة موجود في **الصفحة {target_page}**.")
        render_pdf_page_viewer(
            pdf_path=doc.file_path,
            total_pages=doc.page_count,
            target_page=target_page,
            key_prefix=f"details_doc_{doc.id}",
            db_manager=db,
            document_id=doc.id
        )

    # TAB 2: SQLite 'pages' Table Inspector
    with tab_pages:
        st.subheader(f"📑 سجلات الصفحات الفردية في قاعدة البيانات ({len(pages)} صفحة)")
        st.markdown(
            "يعرض هذا القسم السجلات المخزنة في جدول `pages` المستقل، "
            "حيث يتم حفظ النص الخام والنص المعالج وطريقة الاستخراج لكل صفحة على حدة."
        )

        if pages:
            page_numbers = [p.page_number for p in pages]
            selected_page_num = st.selectbox(
                "اختر الصفحة لعرض بياناتها وسجلها:",
                page_numbers,
                index=page_numbers.index(target_page) if target_page in page_numbers else 0
            )

            current_page_record = next((p for p in pages if p.page_number == selected_page_num), pages[0])

            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                st.markdown(f"**رقم الصفحة:** `{current_page_record.page_number}`")
            with p_col2:
                st.markdown(f"**طريقة الاستخراج:** {render_method_badge(current_page_record.extraction_method)}", unsafe_allow_html=True)
            with p_col3:
                st.markdown(f"**الإحصاءات:** `{current_page_record.word_count}` كلمة | `{current_page_record.char_count}` حرف")

            st.markdown("**النص العربي الأصلي المستخرج للصفحة:**")
            st.markdown(
                f"<div class='passage-box' style='max-height: 380px; overflow-y: auto;'>{current_page_record.original_text}</div>",
                unsafe_allow_html=True
            )

            with st.expander("معاينة النص بعد التسوية اللغوية (Normalized Text):"):
                st.markdown(
                    f"<div class='passage-box' style='font-size: 13.5px;'>{current_page_record.normalized_text}</div>",
                    unsafe_allow_html=True
                )
        else:
            st.warning("لم يتم العثور على سجلات في جدول `pages` لهذا المستند.")

    # TAB 3: Semantic Chunks & Embedding Vectors Diagnostics
    with tab_chunks:
        st.subheader(f"🧩 المقاطع الدلالية المفهرسة وفضاء المتجهات ({len(chunks)} مقطع)")
        st.markdown(
            "تقسم النصوص إلى مقاطع دلالية متداخلة بطول 150 كلمة وتداخل 35 كلمة مع الحفاظ على رقم الصفحة. "
            "يتم تحويل كل مقطع إلى متجه كثيف بطول 384 بعداً عبر نموذج الترانسفورمر وحفظه كـ `BLOB` في SQLite."
        )

        for c in chunks:
            vec = c.embedding_vector
            vec_status = "✅ متوفر في SQLite كـ BLOB" if vec is not None else "⚠️ غير متاح"
            vec_norm = float(np.linalg.norm(vec)) if vec is not None else 0.0

            with st.expander(
                f"المقطع #{c.chunk_index + 1} — صفحة {c.page_number} ({c.word_count} كلمة / {c.char_count} حرف)"
            ):
                st.markdown(f"**النص الأصلي للعرض:**\n\n<div class='passage-box'>{c.raw_text}</div>", unsafe_allow_html=True)
                st.markdown(f"**النص المعالج للتضمين (Clean Text):**\n_{c.clean_text}_")

                st.markdown("---")
                st.markdown("#### 🔬 فحص فضاء التضمين الشعاعي (Vector Space Inspector)")
                v_col1, v_col2, v_col3 = st.columns(3)
                with v_col1:
                    st.write(f"• **أبعاد المتجه:** `384` بُعداً")
                with v_col2:
                    st.write(f"• **طول المتجه ($L_2$ Norm):** `{vec_norm:.4f}` (موحد شعاعياً)")
                with v_col3:
                    st.write(f"• **حالة التخزين:** {vec_status}")

                if vec is not None and len(vec) >= 10:
                    first_coords = ", ".join([f"{x:.4f}" for x in vec[:5]])
                    last_coords = ", ".join([f"{x:.4f}" for x in vec[-5:]])
                    st.caption(f"إحداثيات أول 5 أبعاد: `[{first_coords}, ...]`")
                    st.caption(f"إحداثيات آخر 5 أبعاد: `[..., {last_coords}]`")

    # TAB 4: Full Extracted Document Text
    with tab_fulltext:
        st.subheader("📝 النص الكامل للمستند")
        if doc.full_text:
            st.text_area(
                "نص المستند الكامل:",
                value=doc.full_text,
                height=480,
                key=f"full_doc_text_{doc.id}"
            )
        else:
            st.warning("لا يوجد نص كامل مستخرج لهذا المستند.")
