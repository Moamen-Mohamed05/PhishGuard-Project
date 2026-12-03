"""Page 3: About PhishGuard."""

from __future__ import annotations

import streamlit as st

from utils.ui import render_demo_banner, render_hero, setup_page

setup_page(page_title="About PhishGuard", page_icon="ℹ️")

render_hero(
    title="About PhishGuard",
    subtitle=(
        "An end-to-end email phishing detection web application built with Python, Streamlit, "
        "and SQLite—designed for seamless integration with a trained LSTM Deep Learning model."
    ),
)

render_demo_banner()

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        """
        <div class="pg-card">
            <div class="pg-card-title">Overview</div>
            <h4 style="margin:0 0 0.5rem 0;">What PhishGuard Does</h4>
            <p style="color:#CBD5E1; font-size:0.94rem; line-height:1.6; margin:0;">
                PhishGuard helps users evaluate suspicious email text and quickly determine whether
                an email looks <strong>Phishing</strong> or <strong>Legitimate</strong>. Alongside each
                classification, it reports a confidence percentage, a short explanation, an optional
                URL risk inspection, and live telemetry stored in a local SQLite database.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="pg-card">
            <div class="pg-card-title">Cybersecurity Context</div>
            <h4 style="margin:0 0 0.5rem 0;">Why Phishing Detection Matters</h4>
            <p style="color:#CBD5E1; font-size:0.94rem; line-height:1.6; margin:0;">
                Phishing remains one of the most common initial attack vectors for credential theft,
                financial fraud, and ransomware. Attackers rely on urgency, impersonation, and deceptive
                links to bypass user caution. Automated text analysis gives users a fast second opinion
                before clicking links or sharing sensitive information.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="pg-card">
        <div class="pg-card-title">System Pipeline</div>
        <h4 style="margin:0 0 0.65rem 0;">How the Application Works</h4>
        <p style="color:#CBD5E1; font-size:0.94rem; line-height:1.6; margin-bottom:0.75rem;">
            PhishGuard separates the user interface, prediction engine, and database storage into clean modules:
        </p>
        <ol style="color:#CBD5E1; font-size:0.93rem; line-height:1.7; margin:0; padding-left:1.25rem;">
            <li><strong>User Input:</strong> The user pastes email text (and optionally a URL) on the <em>Email Analyzer</em> page.</li>
            <li><strong>Prediction Interface (<code>utils/prediction.py</code>):</strong> Exposes a single stable <code>predict_email(email_text)</code> function to the UI.</li>
            <li><strong>Model Engine:</strong> Currently routes to the temporary heuristic module (<code>utils/demo_predictor.py</code>), and will later route to the trained LSTM model.</li>
            <li><strong>Privacy-Safe Logging (<code>utils/database.py</code>):</strong> Saves only the prediction, confidence, timestamp, and non-sensitive metadata to SQLite—never the email text itself.</li>
            <li><strong>Live Analytics (<code>pages/2_Statistics.py</code>):</strong> Reads from the exact same SQLite database to render KPIs, charts, and the recent activity log.</li>
        </ol>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "**Current Engine Notice (Demo Version):** PhishGuard is currently running in **DEMO MODE** "
    "using a temporary rule-based heuristic predictor. It is **not** the final Deep Learning model. "
    "Once Mohamed Shaker finishes training the LSTM model, the `.keras` model and tokenizer files "
    "will be placed in the `model/` folder and connected inside `utils/prediction.py` without modifying "
    "the Streamlit pages, statistics dashboard, or SQLite database.",
    icon="⚠️",
)
