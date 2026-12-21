"""
ArabicDoc Intelligence - Interactive PDF Viewer Component
==========================================================
Renders PDF pages directly as high-resolution images via PyMuPDF with
page controls, zoom selection, and automatic jumping to query match pages.
Designed for Humata AI split-view integration.
"""

import html
import io
import streamlit as st
from pathlib import Path
from typing import Optional, Any
from PIL import Image, ImageOps
from backend.pdf_processor import PDFProcessor
from utils.validators import is_image_file


def render_pdf_page_image(pdf_path: str, page_number: int = 1, dpi: int = 160) -> Optional[bytes]:
    """
    Render a single page of a PDF (via PyMuPDF) OR a frame of an uploaded image
    (PNG, JPG, JPEG, WEBP, BMP, TIFF via Pillow with EXIF orientation) as PNG bytes.
    """
    if is_image_file(pdf_path):
        try:
            with Image.open(pdf_path) as img:
                frame_count = max(1, int(getattr(img, "n_frames", 1)))
                target_idx = max(0, min(page_number - 1, frame_count - 1))
                if frame_count > 1:
                    img.seek(target_idx)
                frame = ImageOps.exif_transpose(img.copy())
                if frame.mode not in ("RGB", "RGBA"):
                    frame = frame.convert("RGB")
                buf = io.BytesIO()
                frame.save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return None

    processor = PDFProcessor()
    return processor.render_page_image(pdf_path, page_number=page_number, dpi=dpi)


def get_pdf_page_count(pdf_path: str) -> int:
    """Return total page/frame count of a PDF or uploaded image file."""
    if is_image_file(pdf_path):
        try:
            with Image.open(pdf_path) as img:
                return max(1, int(getattr(img, "n_frames", 1)))
        except Exception:
            return 1

    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        doc = fitz.open(pdf_path)
        count = len(doc)
        doc.close()
        return max(1, count)
    except Exception:
        try:
            processor = PDFProcessor()
            return processor.get_page_count(pdf_path)
        except Exception:
            return 1


def render_pdf_page_viewer(
    pdf_path: str,
    total_pages: int,
    target_page: int = 1,
    key_prefix: str = "viewer",
    db_manager: Optional[Any] = None,
    document_id: Optional[int] = None
) -> None:
    """
    Render an interactive PDF viewer widget for split-view or full-page inspection:
    - High-resolution page rendering via PyMuPDF
    - Navigation controls (First, Prev, Next, Last, Number input)
    - Auto-synchronization with search match target page
    - Page text inspection tab using SQLite 'pages' table
    """
    path_obj = Path(pdf_path)
    if not path_obj.exists():
        st.error(f"❌ لم يتم العثور على ملف الـ PDF في القرص: {pdf_path}")
        return

    session_key = f"{key_prefix}_current_page"
    last_target_key = f"{key_prefix}_last_target"
    last_path_key = f"{key_prefix}_last_path"

    # Synchronize page when target_page or document changes
    if (
        session_key not in st.session_state or
        st.session_state.get(last_target_key) != target_page or
        st.session_state.get(last_path_key) != str(path_obj)
    ):
        st.session_state[session_key] = max(1, min(target_page, max(1, total_pages)))
        st.session_state[last_target_key] = target_page
        st.session_state[last_path_key] = str(path_obj)

    current_page = st.session_state[session_key]

    # Target page notification banner & quick jump
    if target_page > 1 and current_page != target_page:
        col_jump_msg, col_jump_btn = st.columns([3, 1])
        with col_jump_msg:
            st.info(f"🎯 المقطع المطابق موجود في **الصفحة {target_page}**.")
        with col_jump_btn:
            if st.button(f"قفز لصفحة {target_page}", key=f"{key_prefix}_jump_match"):
                st.session_state[session_key] = target_page
                st.rerun()

    # Viewer Control Bar
    col1, col2, col3, col4, col5 = st.columns([1, 1, 2, 1, 1])

    with col1:
        if st.button("⏮️ الأولى", key=f"{key_prefix}_btn_first", disabled=(current_page <= 1), width="stretch"):
            st.session_state[session_key] = 1
            st.rerun()

    with col2:
        if st.button("◀️ السابقة", key=f"{key_prefix}_btn_prev", disabled=(current_page <= 1), width="stretch"):
            st.session_state[session_key] = max(1, current_page - 1)
            st.rerun()

    with col3:
        input_page = st.number_input(
            f"الصفحة (1 من {total_pages})",
            min_value=1,
            max_value=max(1, total_pages),
            value=current_page,
            key=f"{key_prefix}_num_input",
            label_visibility="collapsed"
        )
        if input_page != current_page:
            st.session_state[session_key] = input_page
            st.rerun()

    with col4:
        if st.button("التالية ▶️", key=f"{key_prefix}_btn_next", disabled=(current_page >= total_pages), width="stretch"):
            st.session_state[session_key] = min(total_pages, current_page + 1)
            st.rerun()

    with col5:
        if st.button("الأخيرة ⏭️", key=f"{key_prefix}_btn_last", disabled=(current_page >= total_pages), width="stretch"):
            st.session_state[session_key] = total_pages
            st.rerun()

    # Tabs: Rendered Image vs Extracted Page Text
    tab_img, tab_text = st.tabs(["📄 صورة الصفحة الأصلية", "📝 النص المستخرج للصفحة"])

    with tab_img:
        processor = PDFProcessor()
        with st.spinner(f"جاري عرض الصفحة {current_page}..."):
            img_bytes = processor.render_page_image(str(path_obj), current_page, dpi=180)

        if img_bytes:
            st.image(
                img_bytes,
                caption=f"صفحة {current_page} من {total_pages} — {path_obj.name}",
                width="stretch"
            )
        else:
            st.warning(f"تعذر عرض الصفحة {current_page}.")

    with tab_text:
        # Retrieve page text from database if document_id and db_manager are available
        page_text = ""
        method_label = "استخراج مباشر"
        if db_manager and document_id:
            db_page = db_manager.get_page(document_id, current_page)
            if db_page:
                page_text = db_page.original_text
                method_label = "تعرف ضوئي (OCR)" if db_page.extraction_method == "ocr" else "استخراج مباشر"

        if page_text:
            st.caption(f"طريقة الاستخراج لهذه الصفحة: **{method_label}** | عدد الكلمات: **{len(page_text.split())}**")
            st.html(
                f'<div class="passage-box arabic-rtl" dir="rtl" style="max-height: 480px; overflow-y: auto; white-space: pre-wrap;">'
                f'{html.escape(page_text)}</div>'
            )
        else:
            st.info("لم يتم العثور على نص مسجل لهذه الصفحة أو أن المستند لم يتم حفظه بعد في جدول الصفحات.")
