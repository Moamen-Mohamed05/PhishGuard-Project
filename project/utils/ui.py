"""Shared UI components and styling helpers for PhishGuard."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from utils.database import DatabaseError, init_db
from utils.prediction import get_model_status

ASSETS_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def _load_css() -> None:
    """Inject custom cybersecurity SaaS styles into the current Streamlit page."""
    if ASSETS_CSS_PATH.exists():
        css = ASSETS_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def setup_page(page_title: str, page_icon: str = "🛡️") -> None:
    """Configure page metadata, load CSS, initialize DB, and render sidebar info."""
    st.set_page_config(
        page_title=f"{page_title} | PhishGuard",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_css()

    db_ready = True
    db_error_msg = ""
    try:
        init_db()
    except DatabaseError as exc:
        db_ready = False
        db_error_msg = str(exc)

    status = get_model_status()

    with st.sidebar:
        st.markdown("### 🛡️ PhishGuard")
        st.caption("Email Phishing Detection & Analytics")
        st.divider()

        if status["is_demo"]:
            st.markdown(
                "<span class='pg-status-badge pg-badge-warning'>DEMO MODE</span>",
                unsafe_allow_html=True,
            )
            st.caption("Using temporary heuristic rules — not the final Deep Learning models.")
        else:
            st.markdown(
                "<span class='pg-status-badge pg-badge-info'>DL MODELS ACTIVE</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Running predictions with {status.get('mode_label', 'LSTM + BiLSTM models')}.")

        st.markdown("---")
        if db_ready:
            st.success("SQLite Database: Connected", icon="✅")
        else:
            st.error("SQLite Database: Unavailable", icon="⚠️")
            st.caption(db_error_msg)

        st.caption("Privacy: Full email text is never stored in the database.")


def render_hero(title: str, subtitle: str) -> None:
    """Render a consistent top page header."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="pg-hero">
            <div class="pg-hero-title">{safe_title}</div>
            <p class="pg-hero-subtitle">{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demo_banner() -> None:
    """Display a visible warning banner whenever the temporary demo module is active."""
    status = get_model_status()
    if status["is_demo"]:
        st.markdown(
            """
            <div class="pg-demo-banner">
                <span>⚠️</span>
                <span>DEMO MODE – NOT THE FINAL AI MODEL: Predictions currently use a temporary rule-based heuristic module until the trained Deep Learning models are integrated.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent_color: str = "#F1F5F9",
) -> None:
    """Render a styled KPI metric card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="pg-kpi-card">
            <div class="pg-kpi-label">{safe_label}</div>
            <div class="pg-kpi-value" style="color: {accent_color};">{safe_value}</div>
            <div class="pg-kpi-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result(result: dict) -> None:
    """Render the Email Analyzer prediction result card for 3 classes (Legitimate, Spam, Phishing)."""
    prediction = str(result.get("prediction", "Unknown"))
    confidence = float(result.get("confidence", 0.0))
    explanation = html.escape(str(result.get("explanation", "")))
    is_demo = bool(result.get("is_demo", True))
    winner_model = html.escape(str(result.get("winner_model", "LSTM + BiLSTM")))

    if prediction == "Phishing":
        card_class = "pg-result-phishing"
        card_inline_style = ""
        badge_class = "pg-badge-danger"
        status_icon = "🚨"
        status_headline = "Phishing Threat Detected"
    elif prediction == "Spam":
        card_class = "pg-result-legitimate"
        card_inline_style = "border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.08);"
        badge_class = "pg-badge-warning"
        status_icon = "⚠️"
        status_headline = "Spam / Promotional Email Detected"
    else:
        card_class = "pg-result-legitimate"
        card_inline_style = ""
        badge_class = "pg-badge-safe"
        status_icon = "✅"
        status_headline = "Likely Legitimate Email"

    model_badge = (
        "<span class='pg-status-badge pg-badge-warning' style='margin-left:0.5rem;'>"
        "DEMO MODE – NOT THE FINAL AI MODEL</span>"
        if is_demo
        else f"<span class='pg-status-badge pg-badge-info' style='margin-left:0.5rem;'>{winner_model} MODEL</span>"
    )

    st.markdown(
        f"""
        <div class="{card_class}" style="{card_inline_style}">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.65rem;">
                <div>
                    <span class="pg-status-badge {badge_class}">{status_icon} {html.escape(prediction)}</span>
                    {model_badge}
                </div>
                <div style="font-size:1.35rem; font-weight:700; color:#F1F5F9;">
                    Confidence: {confidence:.1f}%
                </div>
            </div>
            <div style="font-size:1.1rem; font-weight:600; color:#F1F5F9; margin-bottom:0.35rem;">
                {status_headline}
            </div>
            <p style="margin:0; color:#CBD5E1; font-size:0.95rem; line-height:1.5;">
                {explanation}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(max(int(round(confidence)), 0), 100), text=f"Prediction Confidence: {confidence:.1f}%")


def render_url_result(url_result: dict) -> None:
    """Render the optional URL risk inspection result box."""
    risk = url_result.get("risk_level", "Low")
    if risk == "High":
        badge_class = "pg-badge-danger"
        icon = "⛔"
    elif risk == "Medium":
        badge_class = "pg-badge-warning"
        icon = "⚠️"
    else:
        badge_class = "pg-badge-safe"
        icon = "🔒"

    safe_url = html.escape(str(url_result.get("url", "")))
    safe_summary = html.escape(str(url_result.get("summary", "")))
    findings = url_result.get("findings", [])
    findings_html = "".join(
        f"<li style='margin-bottom:0.2rem;'>{html.escape(str(item))}</li>" for item in findings
    )

    st.markdown(
        f"""
        <div class="pg-url-box">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.45rem;">
                <strong style="color:#E2E8F0;">Submitted URL Risk Assessment (Demo Check)</strong>
                <span class="pg-status-badge {badge_class}">{icon} {html.escape(risk)} Risk</span>
            </div>
            <div style="font-family:monospace; font-size:0.85rem; color:#94A3B8; word-break:break-all; margin-bottom:0.45rem;">
                {safe_url}
            </div>
            <p style="margin:0 0 0.5rem 0; color:#CBD5E1; font-size:0.92rem;">{safe_summary}</p>
            <ul style="margin:0; padding-left:1.2rem; color:#94A3B8; font-size:0.88rem;">
                {findings_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )