"""
ArabicDoc Intelligence - Centralized Bilingual Localization System
===================================================================
Provides complete, uncompromising bilingual UI strings for English (EN)
and Arabic (AR) interface modes. Never mixes languages in the same view.
"""

TRANSLATIONS = {
    "en": {
        # App Branding & Meta
        "app_name": "ArabicDoc",
        "app_badge": "Intelligence",
        "app_subtitle": "Intelligent Arabic Document Retrieval & Understanding",
        
        # Header & Navigation
        "all_files": "All Files",
        "search_workspace": "Search Workspace",
        "settings": "Settings & Diagnostics",
        "presentation_guide": "Presentation Guide",
        "header_search_placeholder": "Search files, extracted content, or questions...",
        "upload_button": "Upload PDF",
        "language_label": "Language",
        
        # File Workspace (Home)
        "workspace_title": "All Files",
        "workspace_subtitle": "Manage, search, and analyze your Arabic PDF document library",
        "action_search": "Search Documents",
        "action_upload": "Upload",
        "action_refresh": "Refresh",
        "table_col_select": "Select",
        "table_col_name": "Name",
        "table_col_date": "Date Created",
        "table_col_pages": "Pages",
        "table_col_method": "Extraction",
        "table_col_actions": "Actions",
        "action_open": "Open",
        "action_delete": "Delete",
        "action_download": "Download",
        "method_direct": "Direct Text",
        "method_ocr": "Arabic OCR",
        "method_mixed": "Hybrid (Direct + OCR)",
        "empty_files_title": "No documents uploaded yet",
        "empty_files_desc": "Drag and drop Arabic PDF files below to start indexing and semantic retrieval.",
        "delete_confirm": "Are you sure you want to delete this document?",
        "delete_success": "Document deleted successfully.",
        
        # Upload Area
        "upload_drag_title": "Drag and drop your files here",
        "upload_browse_button": "Browse files",
        "upload_supported_formats": "Arabic PDF documents supported • Max 50MB",
        "upload_processing_title": "Analyzing Document...",
        "stage1_analyzing": "Running OCR detection and font hierarchy analysis...",
        "stage2_confirm_title": "Confirm Document Title",
        "stage2_confirm_desc": "Review the automatically discovered internal title before saving and renaming.",
        "field_original_name": "Original Filename",
        "field_detected_title": "Detected Title",
        "field_confirmed_title": "Confirmed Title (Physical Filename)",
        "field_page_count": "Pages",
        "field_extraction_method": "Extraction Method",
        "field_proposed_filename": "Proposed Safe Filename",
        "btn_confirm_save": "Confirm & Save",
        "btn_cancel": "Cancel",
        "candidate_titles_label": "Candidate Titles Found in Document:",
        "save_success": "Document processed, renamed, and indexed successfully!",
        
        # Search & Document Workspace (Split View & Grid)
        "search_toolbar_title": "Document Search",
        "mode_hybrid": "Hybrid Search",
        "mode_semantic": "Semantic Search",
        "mode_exact": "Exact Search",
        "search_mode_label": "Search Mode",
        "view_mode_label": "Layout View",
        "view_grid": "Grid View",
        "view_split": "Split View (with PDF)",
        "sort_label": "Sort By",
        "sort_similarity": "Similarity Score (High to Low)",
        "sort_title": "Document Title (A-Z)",
        "sort_date": "Date Added (Newest First)",
        "filter_method_label": "Extraction Method",
        "filter_all": "All Methods",
        "filter_direct": "Direct Text Only",
        "filter_ocr": "Arabic OCR Only",
        "sentence_label": "Full Extracted Sentence",
        "location_label": "Location & Occurrence",
        "explanation_label": "Contextual Explanation & Meaning",
        "open_pdf_button": "Open PDF Viewer",
        "search_scope_all": "All Documents",
        "search_scope_current": "Current Document Only",
        "similarity_threshold": "Threshold",
        "hybrid_alpha": "Semantic Weight",
        "composer_placeholder": "Ask a question or search keywords in Arabic...",
        "btn_search": "Search",
        "btn_clear": "Clear",
        "results_count": "Results Found",
        "execution_time": "Latency",
        "score_similarity": "Similarity",
        "score_lexical": "Lexical",
        "score_hybrid": "Hybrid",
        "source_page": "Page",
        "best_matching_passage": "Best Matching Passage",
        "no_results_title": "No matching passages found",
        "no_results_desc": "Try adjusting your query, lowering the similarity threshold, or switching search modes.",
        "search_prompt_initial": "Enter an Arabic query or question below to search across your indexed documents.",
        
        # PDF Viewer (Right Panel)
        "viewer_title": "Document Viewer",
        "viewer_no_doc": "Select a document from the table or search results to preview.",
        "viewer_page": "Page",
        "viewer_of": "of",
        "btn_prev_page": "Previous",
        "btn_next_page": "Next",
        "viewer_zoom": "Zoom",
        "viewer_matches_on_pages": "Matches on Pages:",
        "viewer_jump_to_match": "Jump to Match",
        "tab_pdf_view": "PDF View",
        "tab_pages_inspector": "Pages Table",
        "tab_vectors": "384-d Vectors",
        "tab_full_text": "Extracted Text",
        
        # Diagnostics & Presentation Guide
        "diagnostics_title": "System Architecture & University Defense Guide",
        "diag_ocr_engine": "OCR Engine Status",
        "diag_embedding_model": "Embedding Model",
        "diag_database": "SQLite Relational Database",
        "diag_documents_indexed": "Documents Indexed",
        "diag_total_chunks": "Indexed Chunks",
        "math_cosine_title": "Cosine Similarity Formula",
        "math_hybrid_title": "Hybrid Ranking Formulation",
        "bonus_points_title": "Very Advanced Category (+5 Bonus Points) Features",
        "qa_title": "Professor Defense Q&A",
        
        # Status & Notifications
        "status_loading": "Loading...",
        "status_ready": "Ready",
        "error_generic": "An error occurred during operation."
    },
    "ar": {
        # App Branding & Meta
        "app_name": "ArabicDoc",
        "app_badge": "الذكاء المستندي",
        "app_subtitle": "منظومة الاسترجاع الذكي والفهم الدلالي للوثائق العربية",
        
        # Header & Navigation
        "all_files": "جميع الملفات",
        "search_workspace": "مساحة البحث والاسترجاع",
        "settings": "الإعدادات والتشخيص الأكاديمي",
        "presentation_guide": "دليل المناقشة",
        "header_search_placeholder": "ابحث في الملفات، النصوص المستخرجة، أو اطرح سؤالاً...",
        "upload_button": "رفع ملف PDF",
        "language_label": "اللغة",
        
        # File Workspace (Home)
        "workspace_title": "جميع الملفات",
        "workspace_subtitle": "إدارة وبحث وتحليل مكتبة المستندات العربية الموثوقة",
        "action_search": "البحث في المستندات",
        "action_upload": "رفع مستند",
        "action_refresh": "تحديث",
        "table_col_select": "تحديد",
        "table_col_name": "اسم المستند",
        "table_col_date": "تاريخ الإنشاء",
        "table_col_pages": "الصفحات",
        "table_col_method": "طريقة الاستخراج",
        "table_col_actions": "الإجراءات",
        "action_open": "فتح",
        "action_delete": "حذف",
        "action_download": "تحميل",
        "method_direct": "نص رقمي مباشر",
        "method_ocr": "تعرف ضوئي (OCR)",
        "method_mixed": "هجين (نص + OCR)",
        "empty_files_title": "لا توجد مستندات مرفوعة بعد",
        "empty_files_desc": "اسحب وأفلت ملفات PDF العربية في المربع أدناه لبدء الفهرسة والبحث الدلالي.",
        "delete_confirm": "هل أنت متأكد من رغبتك في حذف هذا المستند؟",
        "delete_success": "تم حذف المستند بنجاح.",
        
        # Upload Area
        "upload_drag_title": "اسحب وأفلت ملفاتك هنا",
        "upload_browse_button": "تصفح الملفات",
        "upload_supported_formats": "يدعم مستندات PDF العربية • الحجم الأقصى 50 ميجابايت",
        "upload_processing_title": "جارٍ تحليل المستند...",
        "stage1_analyzing": "جارٍ فحص الطبقات النصية واكتشاف العنوان من التسلسل الهرمي للخطوط...",
        "stage2_confirm_title": "تأكيد عنوان المستند وإعادة التسمية",
        "stage2_confirm_desc": "راجع العنوان الداخلي المكتشف آلياً قبل الاعتماد وإعادة التسمية الفيزيائية.",
        "field_original_name": "اسم الملف الأصلي",
        "field_detected_title": "العنوان الداخلي المكتشف",
        "field_confirmed_title": "العنوان المعتمد (الاسم الفيزيائي)",
        "field_page_count": "عدد الصفحات",
        "field_extraction_method": "طريقة الاستخراج",
        "field_proposed_filename": "الاسم الفيزيائي الآمن المقترح",
        "btn_confirm_save": "تأكيد وحفظ المستند",
        "btn_cancel": "إلغاء",
        "candidate_titles_label": "عناوين مرشحة مكتشفة داخل المستند:",
        "save_success": "تمت معالجة المستند وتسميته وفهرسته بنجاح!",
        
        # Search & Document Workspace (Split View & Grid)
        "search_toolbar_title": "البحث في المستندات",
        "mode_hybrid": "البحث الهجين (Hybrid)",
        "mode_semantic": "البحث الدلالي (Semantic)",
        "mode_exact": "البحث اللفظي (Exact)",
        "search_mode_label": "نمط البحث المستندي",
        "view_mode_label": "نمط العرض",
        "view_grid": "شبكة النتائج (Grid View)",
        "view_split": "عرض منقسم مع الـ PDF (Split View)",
        "sort_label": "ترتيب النتائج حسب",
        "sort_similarity": "درجة التشابه (الأعلى أولاً)",
        "sort_title": "عنوان المستند (أ-ي)",
        "sort_date": "تاريخ الإضافة (الأحدث أولاً)",
        "filter_method_label": "طريقة الاستخراج",
        "filter_all": "كافة الطرق",
        "filter_direct": "نص رقمي مباشر فقط",
        "filter_ocr": "تعرف ضوئي (OCR) فقط",
        "sentence_label": "الجملة المستخرجة بالكامل",
        "location_label": "موضع الورود والسياق",
        "explanation_label": "شرح سياق الجملة ومعناها",
        "open_pdf_button": "معاينة وفتح الـ PDF",
        "search_scope_all": "كافة المستندات",
        "search_scope_current": "المستند المحدد فقط",
        "similarity_threshold": "عتبة التشابه",
        "hybrid_alpha": "الوزن الدلالي",
        "composer_placeholder": "اطرح سؤالاً أو ابحث عن كلمات مفتاحية باللغة العربية...",
        "btn_search": "بحث",
        "btn_clear": "مسح",
        "results_count": "نتائج مطابقة",
        "execution_time": "زمن التنفيذ",
        "score_similarity": "نسبة التطابق",
        "score_lexical": "تطابق لفظي",
        "score_hybrid": "تطابق هجين",
        "source_page": "صفحة",
        "best_matching_passage": "المقطع الأكثر تطابقاً",
        "no_results_title": "لم يتم العثور على مقاطع مطابقة",
        "no_results_desc": "جرب تغيير صياغة الاستعلام، خفض عتبة التشابه، أو التبديل لنمط البحث الهجين.",
        "search_prompt_initial": "أدخل استعلامك أو سؤالك باللغة العربية أدناه للبحث في المقاطع الدلالية المفهرسة.",
        
        # PDF Viewer (Right Panel)
        "viewer_title": "عارض المستندات",
        "viewer_no_doc": "اختر مستنداً من الجدول أو من نتائج البحث لمعاينته هنا.",
        "viewer_page": "صفحة",
        "viewer_of": "من",
        "btn_prev_page": "السابق",
        "btn_next_page": "التالي",
        "viewer_zoom": "تكبير",
        "viewer_matches_on_pages": "مطابقات في الصفحات:",
        "viewer_jump_to_match": "الانتقال للمطابقة",
        "tab_pdf_view": "معاينة PDF",
        "tab_pages_inspector": "جدول الصفحات (Pages)",
        "tab_vectors": "فضاء المتجهات (384-d)",
        "tab_full_text": "النص الكامل المستخرج",
        
        # Diagnostics & Presentation Guide
        "diagnostics_title": "هندسة النظام ودليل المناقشة الأكاديمية",
        "diag_ocr_engine": "حالة محرك OCR العربي",
        "diag_embedding_model": "نموذج التضمين الرياضي",
        "diag_database": "قاعدة البيانات العلائقية SQLite",
        "diag_documents_indexed": "المستندات المفهرسة",
        "diag_total_chunks": "المقاطع النصية",
        "math_cosine_title": "معادلة تشابه جيب التمام",
        "math_hybrid_title": "معادلة الترتيب الهجين",
        "bonus_points_title": "ميزات الفئة المتقدمة جداً (+5 درجات إضافية)",
        "qa_title": "بنك أسئلة المناقشة ونماذج الإجابة",
        
        # Status & Notifications
        "status_loading": "جارٍ التحميل...",
        "status_ready": "جاهز",
        "error_generic": "حدث خطأ أثناء تنفيذ العملية."
    }
}


_GLOBAL_LANG_FALLBACK = "en"


def get_ui_lang() -> str:
    """Retrieve current language from session state with fallback to 'en'."""
    global _GLOBAL_LANG_FALLBACK
    try:
        import streamlit as st
        if "ui_lang" not in st.session_state:
            st.session_state["ui_lang"] = _GLOBAL_LANG_FALLBACK
        return st.session_state["ui_lang"]
    except Exception:
        return _GLOBAL_LANG_FALLBACK


def set_ui_lang(lang: str) -> None:
    """Set language in session state ('en' or 'ar')."""
    global _GLOBAL_LANG_FALLBACK
    if lang in ("en", "ar"):
        _GLOBAL_LANG_FALLBACK = lang
        try:
            import streamlit as st
            st.session_state["ui_lang"] = lang
        except Exception:
            pass


def t(key: str, default: str = "") -> str:
    """Translate key according to current session language."""
    lang = get_ui_lang()
    return TRANSLATIONS.get(lang, {}).get(key, default or key)
