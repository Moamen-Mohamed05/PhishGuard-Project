"""Page 1: Email Analyzer."""

from __future__ import annotations

import time

import streamlit as st

from utils.database import DatabaseError, save_prediction
from utils.prediction import (
    ModelFilesNotFoundError,
    PredictionError,
    get_model_status,
    predict_email,
)
from utils.ui import (
    render_demo_banner,
    render_hero,
    render_prediction_result,
    render_url_result,
    setup_page,
)
from utils.url_analyzer import analyze_url

MIN_EMAIL_CHARS = 15
MIN_EMAIL_WORDS = 3

SAMPLE_PHISHING_EMAIL = (
    "URGENT SECURITY ALERT: Dear Customer, we detected unauthorized login activity on your "
    "banking account. Your account has been temporarily suspended within 24 hours unless you "
    "verify your account immediately. Click here to confirm your password and billing details: "
    "http://192.168.10.45/verify-login"
)

SAMPLE_PHISHING_URL = "http://secure-login-verify.example.xyz/account/update"

SAMPLE_LEGITIMATE_EMAIL = (
    "Hi team, please find attached the agenda for tomorrow's quarterly project review meeting "
    "at 10:00 AM. Let me know if you have any slides to add before the standup. Best regards, Sara"
)

SAMPLE_LEGITIMATE_URL = "https://docs.python.org/3/library/sqlite3.html"

setup_page(page_title="Email Analyzer", page_icon="🔍")

render_hero(
    title="Email Phishing Analyzer",
    subtitle=(
        "Submit suspicious email text and an optional link below to inspect phishing signals. "
        "Only prediction metadata is saved to the statistics database—never the email body."
    ),
)

render_demo_banner()

if "analyzer_email_text" not in st.session_state:
    st.session_state["analyzer_email_text"] = ""
if "analyzer_url_text" not in st.session_state:
    st.session_state["analyzer_url_text"] = ""

# Quick sample loaders for testing and demonstrations
sample_col1, sample_col2, sample_col3, _ = st.columns([1.3, 1.4, 0.9, 2.4])
with sample_col1:
    if st.button("Load Phishing Sample", width="stretch"):
        st.session_state["analyzer_email_text"] = SAMPLE_PHISHING_EMAIL
        st.session_state["analyzer_url_text"] = SAMPLE_PHISHING_URL
with sample_col2:
    if st.button("Load Legitimate Sample", width="stretch"):
        st.session_state["analyzer_email_text"] = SAMPLE_LEGITIMATE_EMAIL
        st.session_state["analyzer_url_text"] = SAMPLE_LEGITIMATE_URL
with sample_col3:
    if st.button("Clear", width="stretch"):
        st.session_state["analyzer_email_text"] = ""
        st.session_state["analyzer_url_text"] = ""

email_text = st.text_area(
    label="Suspicious Email Content",
    key="analyzer_email_text",
    height=230,
    placeholder="Paste the full body of the email you want to inspect...",
    help="Enter at least 15 characters and 3 words for analysis.",
)

url_text = st.text_input(
    label="Optional URL Found in Email",
    key="analyzer_url_text",
    placeholder="e.g., https://example.com/login (optional)",
    help="If the email contains a suspicious link, paste it here for a separate URL risk check.",
)

analyze_clicked = st.button("Analyze Email", type="primary")

if analyze_clicked:
    cleaned_email = email_text.strip()
    word_count = len(cleaned_email.split())

    if not cleaned_email:
        st.warning("Please enter or paste an email message before clicking **Analyze Email**.")
    elif len(cleaned_email) < MIN_EMAIL_CHARS or word_count < MIN_EMAIL_WORDS:
        st.warning(
            f"The entered email text is too short ({len(cleaned_email)} characters, {word_count} words). "
            f"Please enter at least {MIN_EMAIL_CHARS} characters and {MIN_EMAIL_WORDS} words."
        )
    else:
        try:
            with st.spinner("Analyzing email content and indicators..."):
                time.sleep(0.25)
                prediction_result = predict_email(cleaned_email)
                url_result = analyze_url(url_text) if url_text.strip() else None

            st.markdown("### Analysis Result")
            render_prediction_result(prediction_result)

            # Display side-by-side LSTM vs BiLSTM comparison
            if prediction_result.get("lstm_result") and prediction_result.get("bilstm_result"):
                st.markdown("#### Model Comparison: LSTM vs BiLSTM")
                agreement_note = (
                    "Both models agreed on the classification."
                    if prediction_result.get("agreement")
                    else "Models disagreed; decision selected based on confidence & security priority."
                )
                st.info(
                    f"**Selected Best Model:** {prediction_result['winner_model']} "
                    f"({prediction_result['prediction']} — {prediction_result['confidence']}%) · {agreement_note}"
                )

                col_lstm, col_bilstm = st.columns(2)
                with col_lstm:
                    r_lstm = prediction_result["lstm_result"]
                    st.markdown("**1. Unidirectional LSTM**")
                    st.metric(
                        label="Prediction",
                        value=r_lstm["prediction"],
                        delta=f"{r_lstm['confidence']}% Confidence",
                    )
                    st.caption(
                        f"Probabilities → Phishing: {r_lstm['probabilities']['Phishing']}% | "
                        f"Spam: {r_lstm['probabilities']['Spam']}% | "
                        f"Legitimate: {r_lstm['probabilities']['Legitimate']}%"
                    )

                with col_bilstm:
                    r_bilstm = prediction_result["bilstm_result"]
                    st.markdown("**2. Bidirectional LSTM (BiLSTM)**")
                    st.metric(
                        label="Prediction",
                        value=r_bilstm["prediction"],
                        delta=f"{r_bilstm['confidence']}% Confidence",
                    )
                    st.caption(
                        f"Probabilities → Phishing: {r_bilstm['probabilities']['Phishing']}% | "
                        f"Spam: {r_bilstm['probabilities']['Spam']}% | "
                        f"Legitimate: {r_bilstm['probabilities']['Legitimate']}%"
                    )

            if url_result is not None:
                render_url_result(url_result)

            # Save non-sensitive prediction metadata to SQLite
            model_status = get_model_status()
            url_risk_label = url_result["risk_level"] if url_result is not None else "Not Provided"
            try:
                record_id = save_prediction(
                    prediction=prediction_result["prediction"],
                    confidence=prediction_result["confidence"],
                    email_length=len(cleaned_email),
                    url_risk=url_risk_label,
                    model_mode=model_status["mode_code"],
                )
                st.caption(
                    f"Saved to SQLite analytics history (Record #{record_id} · "
                    f"Email text was NOT stored)."
                )
            except (DatabaseError, ValueError) as db_exc:
                st.warning(
                    "Prediction completed, but the result could not be saved to the SQLite database: "
                    f"{db_exc}"
                )

        except ModelFilesNotFoundError as exc:
            st.error(f"Model Configuration Error: {exc}")
        except (PredictionError, ValueError) as exc:
            st.error(f"Prediction Error: {exc}")
        except Exception as exc:
            st.error(f"An unexpected error occurred during analysis: {exc}")