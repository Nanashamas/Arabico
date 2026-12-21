"""
ArabicDoc Intelligence - Global Horizontal Header (Humata Style)
================================================================
Replaces the old permanent vertical sidebar with a full-width, clean SaaS header.
Contains branding, global search, direct workspace navigation, and bilingual switch (EN | AR).
"""

import streamlit as st
from frontend.translations import t, get_ui_lang, set_ui_lang


def render_humata_header(search_engine=None):
    """
    Render top horizontal application header matching Humata Screenshot 1 & 2.
    Controls page navigation and global language state.
    """
    lang = get_ui_lang()
    is_ar = (lang == "ar")
    
    if "current_view" not in st.session_state:
        st.session_state["current_view"] = "files"  # 'files', 'search', 'settings'
        
    # Language container class
    lang_class = "lang-ar" if is_ar else "lang-en"
    
    # 3-column top navigation bar
    col_brand, col_nav, col_right = st.columns([3, 5, 4], gap="small")
    
    with col_brand:
        # Brand logo and title
        st.markdown(
            f"""
            <div class="{lang_class}" style="display: flex; align-items: center; gap: 10px; padding-top: 4px;">
                <div style="width: 34px; height: 34px; background: #790D16; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: #FFFFFF; font-weight: 800; font-size: 16px; box-shadow: 0 2px 4px rgba(121, 13, 22, 0.2);">
                    ع
                </div>
                <div>
                    <span style="font-size: 19px; font-weight: 800; color: #111827; letter-spacing: -0.02em;">ArabicDoc</span>
                    <span style="font-size: 11px; font-weight: 600; color: #790D16; background: rgba(121, 13, 22, 0.08); padding: 2px 8px; border-radius: 9999px; border: 1px solid rgba(121, 13, 22, 0.2); margin-inline-start: 6px;">
                        {t('app_badge')}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_nav:
        # Workspace tabs
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        curr = st.session_state["current_view"]
        
        with btn_col1:
            if st.button(
                f"📁 {t('all_files')}",
                key="nav_all_files",
                type="primary" if curr == "files" else "secondary",
                width="stretch"
            ):
                st.session_state["current_view"] = "files"
                st.rerun()

        with btn_col2:
            if st.button(
                f"🔍 {t('search_workspace')}",
                key="nav_search_ws",
                type="primary" if curr == "search" else "secondary",
                width="stretch"
            ):
                st.session_state["current_view"] = "search"
                st.rerun()

        with btn_col3:
            if st.button(
                f"⚙️ {t('settings')}",
                key="nav_settings",
                type="primary" if curr == "settings" else "secondary",
                width="stretch"
            ):
                st.session_state["current_view"] = "settings"
                st.rerun()

    with col_right:
        # Language Switcher (EN | AR) and Upload shortcut
        ctrl_col1, ctrl_col2 = st.columns([2, 2], gap="small")
        
        with ctrl_col1:
            # Language toggle button group
            l_col1, l_col2 = st.columns(2)
            with l_col1:
                if st.button("EN", key="btn_lang_en", type="primary" if lang == "en" else "secondary", width="stretch"):
                    set_ui_lang("en")
                    st.rerun()
            with l_col2:
                if st.button("AR", key="btn_lang_ar", type="primary" if lang == "ar" else "secondary", width="stretch"):
                    set_ui_lang("ar")
                    st.rerun()

        with ctrl_col2:
            if st.button(f"⬆ {t('upload_button')}", key="header_upload_quick", type="secondary", width="stretch"):
                st.session_state["current_view"] = "files"
                st.session_state["focus_upload"] = True
                st.rerun()

    # Subtle horizontal divider below header
    st.markdown(
        """
        <div style="border-bottom: 1px solid #E5E7EB; margin-top: 10px; margin-bottom: 20px;"></div>
        """,
        unsafe_allow_html=True
    )
