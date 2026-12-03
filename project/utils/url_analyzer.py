"""Optional heuristic URL risk analyzer for PhishGuard.

Kept separate from `predict_email(email_text)` so the future LSTM model
interface remains focused purely on email text classification.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

_SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "cutt.ly",
    "rb.gy",
}

_SUSPICIOUS_TLDS = {".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".click", ".zip", ".ru"}

_SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "secure",
    "update",
    "confirm",
    "wallet",
    "banking",
    "account",
    "password",
)


def analyze_url(url: str) -> dict | None:
    """Inspect an optional URL string and return a risk assessment dict.

    Returns None when the URL input is empty.
    """
    if not url or not url.strip():
        return None

    raw = url.strip()
    if any(ch.isspace() for ch in raw):
        return {
            "url": raw,
            "risk_level": "Medium",
            "summary": "The entered URL contains whitespace and could not be parsed cleanly.",
            "findings": ["Malformed URL format (contains spaces)"],
        }

    normalized = raw if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) else f"http://{raw}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()

    if not host or "." not in host:
        return {
            "url": raw,
            "risk_level": "Medium",
            "summary": "The entered text does not look like a complete web domain.",
            "findings": ["Incomplete or invalid hostname"],
        }

    score = 0
    findings: list[str] = []

    # 1. Unencrypted HTTP scheme
    if parsed.scheme.lower() == "http" and raw.lower().startswith("http://"):
        score += 20
        findings.append("Uses unencrypted HTTP instead of HTTPS")

    # 2. Raw IP address host
    try:
        ipaddress.ip_address(host)
        score += 40
        findings.append("Uses a raw IP address instead of a domain name")
    except ValueError:
        pass

    # 3. '@' symbol obfuscation
    if "@" in normalized:
        score += 35
        findings.append("Contains '@' symbol (often used to mask destination)")

    # 4. Punycode lookalike domain
    if "xn--" in host:
        score += 30
        findings.append("Uses Punycode ('xn--') which can disguise lookalike domains")

    # 5. URL shortener
    if host in _SHORTENER_DOMAINS:
        score += 30
        findings.append(f"Uses URL shortener ({host}) hiding the final destination")

    # 6. Suspicious TLD
    for tld in _SUSPICIOUS_TLDS:
        if host.endswith(tld):
            score += 20
            findings.append(f"Uses higher-risk top-level domain ({tld})")
            break

    # 7. Excessive subdomains or very long URL
    if host.count(".") >= 3:
        score += 15
        findings.append("Contains many nested subdomains")
    if len(normalized) > 90:
        score += 15
        findings.append("Unusually long URL")

    # 8. Sensitive keywords in URL path/host
    lower_full = normalized.lower()
    matched_kw = [kw for kw in _SUSPICIOUS_KEYWORDS if kw in lower_full]
    if matched_kw:
        score += 15
        findings.append(f"Contains sensitive action keywords ({', '.join(matched_kw[:3])})")

    if score >= 45:
        risk_level = "High"
        summary = "Multiple suspicious URL patterns were detected. Avoid clicking this link."
    elif score >= 20:
        risk_level = "Medium"
        summary = "Some cautionary URL signals were found. Verify the sender domain carefully."
    else:
        risk_level = "Low"
        summary = "No major structural URL red flags were detected by the demo URL check."

    if not findings:
        findings.append("HTTPS / standard domain structure with no heuristic flags")

    return {
        "url": raw,
        "risk_level": risk_level,
        "summary": summary,
        "findings": findings,
    }
