"""PhishGuard - Streamlit Main Entry Point."""

from __future__ import annotations

import streamlit as st

from utils.database import DatabaseError
from utils.prediction import get_model_status
from utils.statistics import get_kpi_metrics
from utils.ui import render_demo_banner, render_hero, render_kpi_card, setup_page

setup_page(page_title="Home", page_icon="🛡️")

render_hero(
    title="PhishGuard — Email Phishing Detection Platform",
    subtitle=(
        "Analyze suspicious email messages for phishing indicators, inspect embedded URLs, "
        "and track detection trends from a unified SQLite analytics dashboard."
    ),
)

render_demo_banner()

# Live system snapshot from SQLite
try:
    kpis = get_kpi_metrics()
    db_error = None
except DatabaseError as exc:
    kpis = {
        "total_emails": 0,
        "phishing_count": 0,
        "legitimate_count": 0,
        "phishing_percentage": 0.0,
        "avg_confidence": 0.0,
    }
    db_error = str(exc)

if db_error:
    st.warning(f"Could not load database metrics: {db_error}")

col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card(
        label="Emails Analyzed",
        value=str(kpis["total_emails"]),
        subtitle="Stored in local SQLite",
        accent_color="#38BDF8",
    )
with col2:
    render_kpi_card(
        label="Phishing Detected",
        value=str(kpis["phishing_count"]),
        subtitle=f"{kpis['phishing_percentage']:.1f}% of analyzed emails",
        accent_color="#F87171",
    )
with col3:
    render_kpi_card(
        label="Legitimate Emails",
        value=str(kpis["legitimate_count"]),
        subtitle="Cleared by active engine",
        accent_color="#34D399",
    )
with col4:
    status = get_model_status()
    engine_short = "Demo Rules" if status["is_demo"] else "LSTM Model"
    render_kpi_card(
        label="Prediction Engine",
        value=engine_short,
        subtitle="Ready for LSTM drop-in",
        accent_color="#FBBF24" if status["is_demo"] else "#22D3EE",
    )

st.markdown("### Workspace Modules")

nav_col1, nav_col2, nav_col3 = st.columns(3)

with nav_col1:
    st.markdown(
        """
        <div class="pg-card">
            <div class="pg-card-title">01 / Inspection</div>
            <h4 style="margin:0 0 0.4rem 0;">Email Analyzer</h4>
            <p style="color:#94A3B8; font-size:0.9rem; margin-bottom:0;">
                Paste suspicious email content and an optional URL to run phishing analysis
                and log non-sensitive results to SQLite.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Email_Analyzer.py", label="Open Email Analyzer →", width="stretch")

with nav_col2:
    st.markdown(
        """
        <div class="pg-card">
            <div class="pg-card-title">02 / Telemetry</div>
            <h4 style="margin:0 0 0.4rem 0;">Statistics Dashboard</h4>
            <p style="color:#94A3B8; font-size:0.9rem; margin-bottom:0;">
                Explore live KPIs, Phishing vs. Legitimate breakdowns, time trends,
                and recent prediction history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Statistics.py", label="Open Statistics Dashboard →", width="stretch")

with nav_col3:
    st.markdown(
        """
        <div class="pg-card">
            <div class="pg-card-title">03 / Documentation</div>
            <h4 style="margin:0 0 0.4rem 0;">About PhishGuard</h4>
            <p style="color:#94A3B8; font-size:0.9rem; margin-bottom:0;">
                Learn why phishing detection matters, how the pipeline works,
                and how the final LSTM model will connect.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_About.py", label="Read About PhishGuard →", width="stretch")
