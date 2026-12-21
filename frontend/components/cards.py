"""
ArabicDoc Intelligence - Reusable UI Card Components
===================================================
HTML and Streamlit widgets for metrics, badges, search results, and metadata,
following the Humata AI-inspired layout and Color Hunt Burgundy/Beige/Ivory/Blue palette.
"""

import streamlit as st
from typing import Dict, Any, Optional, List
from utils.helpers import format_similarity_percentage


def render_stat_card(
    label: str,
    value: Any,
    icon: str = "📊",
    color: str = "#790D16"
) -> None:
    """Render a styled metric card with Color Hunt styling."""
    st.markdown(
        f"""
        <div class="stat-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-size: 26px;">{icon}</span>
                <span class="stat-value" style="color: {color};">{value}</span>
            </div>
            <div class="stat-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_method_badge(method: str) -> str:
    """Return HTML string for an extraction method badge."""
    m = method.lower()
    if m == "direct":
        return '<span class="badge badge-direct">استخراج مباشر (Direct)</span>'
    elif m == "ocr":
        return '<span class="badge badge-ocr">تعرف ضوئي (Arabic OCR)</span>'
    elif m == "mixed":
        return '<span class="badge badge-mixed">مختلط (Direct + OCR)</span>'
    return f'<span class="badge badge-direct">{method}</span>'


def render_match_type_badge(match_type: str) -> str:
    """Return HTML string for search match type badge."""
    m = match_type.lower()
    if "exact" in m:
        return '<span class="badge badge-exact">تطابق لفظي تام (Exact)</span>'
    elif "semantic" in m:
        return '<span class="badge badge-semantic">تقارب دلالي (Semantic)</span>'
    elif "hybrid" in m:
        return f'<span class="badge badge-hybrid">بحث هجين ({match_type})</span>'
    return f'<span class="badge badge-hybrid">{match_type}</span>'


def render_pipeline_banner() -> None:
    """Render the official end-to-end NLP pipeline banner required by the professor."""
    st.markdown(
        """
        <div class="pipeline-banner">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="font-size: 14px; font-weight: 700; color: #E5D3AF; letter-spacing: 0.5px;">
                    مسار المعالجة اللغوية والاسترجاع الذكي (End-to-End Arabic NLP Pipeline)
                </div>
                <div style="font-size: 11px; background: rgba(229, 211, 175, 0.2); padding: 3px 10px; border-radius: 20px; color: #F5EFE1;">
                    مشروع جامعي متقدم (+5 درجات إضافية)
                </div>
            </div>
            <div style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12.5px;">
                <span class="pipeline-chip">1. وثيقة PDF عربية</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip">2. كشف الصفحات الممسوحة</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip" style="background: rgba(174, 196, 212, 0.25); border-color: #AEC4D4;">3. استخراج مباشر / OCR</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip">4. استكشاف العنوان الداخلي</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip" style="background: rgba(229, 211, 175, 0.25); border-color: #E5D3AF;">5. إعادة التسمية التلقائية</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip">6. التقطيع الدلالي المتداخل</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip" style="background: rgba(174, 196, 212, 0.25); border-color: #AEC4D4;">7. متجهات التضمين (MiniLM / E5)</span>
                <span style="color: #E5D3AF;">←</span>
                <span class="pipeline-chip" style="background: rgba(121, 13, 22, 0.4); border-color: #E5D3AF;">8. الاسترجاع الهجين والترتيب</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
