"""
Arabico — Page 1: Authentication (Sign In / Create Account)
===========================================================
Split-screen editorial authentication experience backed by existing SQLite
AuthService (salted PBKDF2-HMAC-SHA256 + persistent session tokens).
"""

import streamlit as st
from backend.auth_service import AuthService
from frontend.translations import get_ui_lang, set_ui_lang


def render_auth_page(auth_service: AuthService) -> None:
    """Render the split-screen luxury authentication experience before entering the workspace."""
    lang = get_ui_lang()
    is_ar = (lang == "ar")
    dir_attr = "rtl" if is_ar else "ltr"
    align_css = "right" if is_ar else "left"
    font_css = "Cairo, Inter, sans-serif" if is_ar else "Inter, Cairo, sans-serif"

    # Discreet top-right language switcher
    _, top_right = st.columns([9.5, 2.5])
    with top_right:
        l1, l2 = st.columns(2, gap="small")
        with l1:
            if st.button("EN", key="auth_lang_en", type="primary" if not is_ar else "secondary", width="stretch"):
                set_ui_lang("en")
                st.rerun()
        with l2:
            if st.button("AR", key="auth_lang_ar", type="primary" if is_ar else "secondary", width="stretch"):
                set_ui_lang("ar")
                st.rerun()

    st.html('<div style="margin:10px 0;"></div>')

    # Balanced desktop split-screen (auto-collapses to centered form on mobile via custom.css)
    _, col_brand, col_form, _ = st.columns([0.6, 5.2, 5.6, 0.6], gap="large", vertical_alignment="center")

    with col_brand:
        brand_tagline = (
            "من المستندات الممسوحة ضوئياً إلى معرفة عربية دقيقة وقابلة للسؤال."
            if is_ar
            else "From scanned Arabic pages to searchable, answerable knowledge."
        )
        brand_step = (
            "مثال توضيحي • PDF / OCR → نص قابل للبحث → إجابة موثقة"
            if is_ar
            else "Illustrative preview • Arabic Document → OCR → Searchable Text → AI Answer"
        )
        st.html(
            f'<div class="auth-showcase-panel" dir="{dir_attr}" style="font-family:{font_css}; text-align:{align_css};">'
            f'<div>'
            f'<div style="display:flex; align-items:center; gap:12px; margin-bottom:24px;">'
            f'<div style="width:42px; height:42px; border-radius:12px; background:rgba(255,255,255,0.14); '
            f'border:1px solid rgba(215,195,174,0.35); display:flex; align-items:center; justify-content:center; '
            f'font-family:Cairo, sans-serif; font-size:22px; font-weight:800; color:#FFFFFF;">ع</div>'
            f'<div>'
            f'<div style="font-size:20px; font-weight:800; letter-spacing:-0.01em; color:#FFFFFF;">Arabico</div>'
            f'<div style="font-size:11.5px; color:#D7C3AE;">Arabic Document Intelligence</div>'
            f'</div>'
            f'</div>'
            f'<div style="font-size:clamp(1.25rem, 1.05rem + 0.8vw, 1.65rem); font-weight:800; line-height:1.35; color:#FFFFFF; margin-bottom:18px;">'
            f'{brand_tagline}</div>'
            f'</div>'
            f'<div style="background:rgba(255,255,255,0.09); border:1px solid rgba(215,195,174,0.28); '
            f'border-radius:16px; padding:18px; backdrop-filter:blur(6px);">'
            f'<div style="font-size:11px; color:#D7C3AE; margin-bottom:10px; font-weight:600;">{brand_step}</div>'
            f'<div dir="rtl" style="background:rgba(255,255,255,0.95); color:#241C1E; border-radius:11px; '
            f'padding:12px 14px; font-family:Cairo, sans-serif; font-size:13px; line-height:1.7; text-align:right;">'
            f'«تُعدّ رقمنة الوثائق العربية خطوة محورية في <span style="background:#FBE5A2; padding:0 4px; border-radius:3px; font-weight:700;">استرجاع المعرفة</span> بدقة وسرعة عالية.»'
            f'</div>'
            f'</div>'
            f'</div>'
        )

    with col_form:
        welcome_heading = "مرحباً بك في Arabico" if is_ar else "Welcome to Arabico"
        welcome_sub = (
            "مستنداتك العربية، بذكاء أكبر."
            if is_ar
            else "Your Arabic documents, intelligently connected."
        )

        st.html(
            f'<div class="auth-hero-card" dir="{dir_attr}" style="text-align:center; font-family:{font_css};">'
            f'<div class="brand-emblem" style="width:48px; height:48px; font-size:24px; margin-bottom:14px;">ع</div>'
            f'<div style="font-size:clamp(1.35rem, 1.15rem + 0.7vw, 1.65rem); font-weight:800; color:#241C1E; letter-spacing:-0.02em; margin-bottom:4px;">'
            f'{welcome_heading}</div>'
            f'<div style="font-size:14px; color:#73686B;">{welcome_sub}</div>'
            f'</div>'
        )

        tab_signin_label = "تسجيل الدخول" if is_ar else "Sign In"
        tab_signup_label = "إنشاء حساب" if is_ar else "Create Account"

        tab_in, tab_up = st.tabs([tab_signin_label, tab_signup_label])

        # ---- SIGN IN TAB ----
        with tab_in:
            with st.container(border=True):
                with st.form(key="form_sign_in", clear_on_submit=False):
                    email = st.text_input(
                        "البريد الإلكتروني" if is_ar else "Email address",
                        placeholder="name@example.com",
                        key="signin_email"
                    )
                    password = st.text_input(
                        "كلمة المرور" if is_ar else "Password",
                        type="password",
                        placeholder="••••••••",
                        key="signin_password"
                    )
                    submitted = st.form_submit_button(
                        "تسجيل الدخول" if is_ar else "Sign In",
                        type="primary",
                        width="stretch"
                    )

                if submitted:
                    ok, msg, payload = auth_service.sign_in(email, password)
                    if ok and payload:
                        _persist_login(payload)
                        st.rerun()
                    else:
                        st.error(msg)

        # ---- CREATE ACCOUNT TAB ----
        with tab_up:
            with st.container(border=True):
                with st.form(key="form_sign_up", clear_on_submit=False):
                    full_name = st.text_input(
                        "الاسم الكامل" if is_ar else "Full Name",
                        placeholder="Sara Al-Mansouri" if not is_ar else "سارة المنصوري",
                        key="signup_name"
                    )
                    new_email = st.text_input(
                        "البريد الإلكتروني" if is_ar else "Email address",
                        placeholder="name@example.com",
                        key="signup_email"
                    )
                    new_password = st.text_input(
                        "كلمة المرور (6 أحرف على الأقل)" if is_ar else "Password (min 6 characters)",
                        type="password",
                        placeholder="••••••••",
                        key="signup_password"
                    )
                    confirm_password = st.text_input(
                        "تأكيد كلمة المرور" if is_ar else "Confirm Password",
                        type="password",
                        placeholder="••••••••",
                        key="signup_confirm"
                    )
                    create_btn = st.form_submit_button(
                        "إنشاء حساب" if is_ar else "Create Account",
                        type="primary",
                        width="stretch"
                    )

                if create_btn:
                    ok, msg, payload = auth_service.sign_up(
                        full_name=full_name,
                        email=new_email,
                        password=new_password,
                        confirm_password=confirm_password
                    )
                    if ok and payload:
                        _persist_login(payload)
                        st.rerun()
                    else:
                        st.error(msg)


def _persist_login(payload: dict) -> None:
    """Save authenticated user and persistent session token in Streamlit state & query params."""
    user = payload["user"]
    token = payload["token"]
    st.session_state["auth_user"] = user
    st.session_state["auth_token"] = token
    st.query_params["session"] = token
