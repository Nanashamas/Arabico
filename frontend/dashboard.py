"""
ArabicDoc Intelligence - Dashboard & System Analytics View
==========================================================
Displays repository metrics, OCR vs Direct distribution, NLP pipeline diagram,
and component health checks (Tesseract, Model, Database) in full Arabic RTL layout.
"""

import streamlit as st
from database.db_manager import DatabaseManager
from backend.embedding_engine import EmbeddingEngine
from backend.ocr_engine import ArabicOCREngine
from frontend.components.cards import render_stat_card, render_pipeline_banner


def render_dashboard_page(
    db: DatabaseManager,
    embedder: EmbeddingEngine,
    ocr: ArabicOCREngine
) -> None:
    """Render the main system overview dashboard with Humata AI visual styling."""
    st.markdown('<h1 class="arabic-title">نظام الذكاء المستندي العربي</h1>', unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size: 15px; color: #59605A; margin-bottom: 18px;' class='arabic-text'>"
        "منصة جامعية متقدمة لاسترجاع الوثائق والملفات العربية الذكية، تدمج بين "
        "<strong>التعرف الضوئي على الحروف (Arabic OCR)</strong>، "
        "و<strong>استكشاف العناوين الداخلية وإعادة التسمية التلقائية</strong>، "
        "و<strong>البحث الدلالي الهجين بالترانسفورمر</strong>."
        "</div>",
        unsafe_allow_html=True
    )

    # Render NLP Pipeline Banner
    render_pipeline_banner()

    # System Metrics (Color Hunt Palette: Burgundy, Dusty Blue, Warm Amber)
    stats = db.get_stats()
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_stat_card("إجمالي الوثائق", stats["total_docs"], icon="📚", color="#790D16")
    with col2:
        render_stat_card("إجمالي الصفحات", stats["total_pages"], icon="📄", color="#2B5573")
    with col3:
        render_stat_card("المقاطع الدلالية", stats["total_chunks"], icon="🧩", color="#8A5E12")
    with col4:
        render_stat_card("وثائق التعرف الضوئي", stats["ocr_docs"], icon="👁️", color="#9E1B26")

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    # Quick Action Buttons (Humata AI Workflow)
    q_col1, q_col2, q_col3 = st.columns(3)
    with q_col1:
        if st.button("📤 رفع مستند جديد وتأكيد العنوان", width="stretch", type="primary"):
            st.session_state["current_page_nav"] = "📤 رفع وتحليل المستندات (Upload & Review)"
            st.rerun()
    with q_col2:
        if st.button("🔍 تجربة البحث الذكي المنقسم (Split-View)", width="stretch"):
            st.session_state["current_page_nav"] = "🔍 البحث الذكي المنقسم (Smart Search)"
            st.rerun()
    with q_col3:
        if st.button("📚 تصفح مكتبة الوثائق والفحص", width="stretch"):
            st.session_state["current_page_nav"] = "📚 مكتبة الوثائق (Document Library)"
            st.rerun()

    st.markdown("---")

    # Ingestion Method Breakdown & System Diagnostics
    c_left, c_right = st.columns([1, 1], gap="large")

    with c_left:
        st.subheader("📊 توزيع طرق استخراج ومعالجة الوثائق")
        if stats["total_docs"] == 0:
            st.info("لا توجد وثائق مفهرسة بعد. تفضل برفع ملفات PDF من صفحة رفع المستندات.")
        else:
            total = max(1, stats["total_docs"])
            direct_pct = (stats["direct_docs"] / total) * 100
            ocr_pct = (stats["pure_ocr_docs"] / total) * 100
            mixed_pct = (stats["mixed_docs"] / total) * 100

            st.write(f"• **استخراج نصي مباشر (Direct Text)**: {stats['direct_docs']} وثيقة ({direct_pct:.1f}%)")
            st.progress(direct_pct / 100)
            st.write(f"• **تعرف ضوئي عربي ممسوح (Arabic OCR)**: {stats['pure_ocr_docs']} وثيقة ({ocr_pct:.1f}%)")
            st.progress(ocr_pct / 100)
            st.write(f"• **مستندات مختلطة (Direct + OCR)**: {stats['mixed_docs']} وثيقة ({mixed_pct:.1f}%)")
            st.progress(mixed_pct / 100)

    with c_right:
        st.subheader("⚙️ حالة محركات الذكاء الاصطناعي والـ OCR")
        ocr_info = ocr.get_status()
        emb_info = embedder.get_status()

        # OCR Status Card
        if ocr_info["is_configured"]:
            engine_label = "Windows Native OCR (ar-SA)" if ocr_info["active_engine"] == "winocr" else "Tesseract OCR (ara)"
            st.success(f"✅ **محرك التعرف الضوئي (OCR)**: `{engine_label}` نشط وجاهز.\n- {ocr_info['message']}")
        else:
            st.error(f"❌ **التعرف الضوئي**: غير مفعل.\n- `{ocr_info['message']}`")

        # Embedding Engine Status
        if not emb_info["fallback_mode"]:
            st.success(
                f"✅ **نموذج التضمين الدلالي**: `paraphrase-multilingual-MiniLM-L12-v2` (384 أبعاد شعاعية على معالج CPU).\n"
                f"- المنصة: `{emb_info['active_backend']}` (Native HuggingFace Transformers)."
            )
        else:
            st.warning(f"⚠️ **نموذج التضمين**: وضع الأمان الاحتياطي نشط.")

    st.markdown("---")

    # Recent Search Queries
    st.subheader("🔍 استعلامات البحث الأخيرة")
    recent = db.get_recent_searches(limit=5)
    if recent:
        for r in recent:
            st.markdown(
                f"- **`{r['query_text']}`** (نمط: `{r['search_mode']}`) — "
                f"*{r['results_count']} مستند مطابق في {r['execution_time_ms']:.1f} مللي ثانية* "
                f"<span style='color: #828B83; font-size: 12px;'>({r['created_at']})</span>",
                unsafe_allow_html=True
            )
    else:
        st.write("لم يتم تسجيل أي عمليات بحث بعد. جرب البحث في صفحة **البحث الذكي**.")
