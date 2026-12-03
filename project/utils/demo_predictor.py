"""Temporary heuristic demo predictor for PhishGuard.

IMPORTANT:
- This module is a TEMPORARY placeholder used while the real LSTM Deep Learning
  model is still being trained.
- It uses transparent keyword and pattern heuristics, NOT machine learning.
- All demo logic is isolated here so it can be cleanly replaced in
  `utils/prediction.py` without modifying any UI or database code.
"""

from __future__ import annotations

import re

# Weighted heuristic rules: (pattern, weight, human-readable indicator)
_PHISHING_RULES: list[tuple[str, int, str]] = [
    (r"\b(verify your account|confirm your identity|update your account)\b", 24, "account verification request"),
    (r"\b(account (has been )?(suspended|locked|restricted|disabled|compromised))\b", 26, "account suspension threat"),
    (r"\b(urgent|immediately|action required|within 24 hours|final notice|act now)\b", 18, "high-urgency pressure language"),
    (r"\b(password|passcode|pin|login credentials|sign in here|reset your password)\b", 18, "credential harvesting wording"),
    (r"\b(bank account|credit card|ssn|social security|wire transfer|billing issue|payment failed)\b", 22, "sensitive financial request"),
    (r"\b(unauthorized (login|access|activity)|security alert|unusual sign-in)\b", 18, "security alert lure"),
    (r"\b(click here|click below|verify now|login now)\b", 14, "directive link call-to-action"),
    (r"\b(dear customer|dear user|valued member|dear client)\b", 10, "generic greeting"),
    (r"\b(congratulations|you have won|claim your prize|free gift|lottery)\b", 22, "reward or prize lure"),
    (r"https?://\d{1,3}(?:\.\d{1,3}){3}", 28, "raw IP address link in email"),
    (r"https?://(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|is\.gd)/", 18, "shortened URL inside email"),
    (r"http://[^\s]+", 12, "unencrypted HTTP link"),
]

_LEGITIMATE_CUES: list[tuple[str, int]] = [
    (r"\b(meeting|agenda|minutes|calendar invite|quarterly review|standup)\b", 10),
    (r"\b(regards|best regards|sincerely|kind regards|thanks|thank you)\b", 8),
    (r"\b(attached is|please find attached|let me know if you have questions)\b", 8),
]


def predict_email(email_text: str) -> dict:
    """Run temporary rule-based phishing heuristics on email text.

    Returns a dictionary with:
        - prediction: "Phishing" or "Legitimate"
        - confidence: float percentage between 50.0 and 97.5
        - explanation: short plain-language summary of triggered demo rules
        - is_demo: True
    """
    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Email text must be a non-empty string.")

    cleaned = email_text.strip()
    lowered = cleaned.lower()

    risk_score = 0
    matched_indicators: list[str] = []

    for pattern, weight, label in _PHISHING_RULES:
        if re.search(pattern, lowered):
            risk_score += weight
            matched_indicators.append(label)

    # Check excessive punctuation or shouting as mild urgency cues
    exclamation_count = cleaned.count("!")
    if exclamation_count >= 3:
        risk_score += 8
        matched_indicators.append("excessive exclamation marks")

    uppercase_words = re.findall(r"\b[A-Z]{4,}\b", cleaned)
    if len(uppercase_words) >= 3:
        risk_score += 8
        matched_indicators.append("multiple all-caps words")

    # Apply mild downward adjustment for benign workplace cues if strong threats aren't stacked
    benign_bonus = 0
    for pattern, weight in _LEGITIMATE_CUES:
        if re.search(pattern, lowered):
            benign_bonus += weight

    net_score = max(0, risk_score - min(benign_bonus, 16))

    # Decision threshold: >= 28 points classifies as Phishing in this demo heuristic
    if net_score >= 28:
        prediction = "Phishing"
        # Map net_score [28..110+] smoothly into [65.0..97.0]%
        confidence = min(97.0, round(65.0 + (net_score - 28) * 0.42, 1))
        top_reasons = ", ".join(matched_indicators[:3])
        explanation = (
            f"Demo heuristic flagged phishing indicators: {top_reasons}. "
            "(Rule-based demo check — not the final Deep Learning model.)"
        )
    else:
        prediction = "Legitimate"
        # Fewer risk points -> higher legitimate confidence [68.0..95.0]%
        confidence = max(68.0, round(95.0 - net_score * 0.9, 1))
        if matched_indicators:
            explanation = (
                f"Low overall risk in demo check (minor cue: {matched_indicators[0]}), "
                "below phishing threshold. (Rule-based demo check — not the final Deep Learning model.)"
            )
        else:
            explanation = (
                "No common phishing keywords, urgency threats, or suspicious link patterns "
                "were detected by the demo heuristic. (Rule-based demo check — not the final Deep Learning model.)"
            )

    return {
        "prediction": prediction,
        "confidence": float(confidence),
        "explanation": explanation,
        "is_demo": True,
    }
