"""Statistics aggregation helpers for the PhishGuard Dashboard.

All metrics, chart series, and recent activity tables are derived dynamically
from the SQLite database via `utils/database.py`. No hardcoded data is used.
"""

from __future__ import annotations

import pandas as pd

from utils.database import get_all_predictions, get_recent_predictions, get_summary_stats


def get_kpi_metrics() -> dict:
    """Compute top-level KPI metrics from the SQLite database."""
    summary = get_summary_stats()
    total = summary["total_count"]
    phishing = summary["phishing_count"]
    legitimate = summary["legitimate_count"]

    phishing_pct = round((phishing / total) * 100.0, 1) if total > 0 else 0.0
    legitimate_pct = round((legitimate / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total_emails": total,
        "phishing_count": phishing,
        "legitimate_count": legitimate,
        "phishing_percentage": phishing_pct,
        "legitimate_percentage": legitimate_pct,
        "avg_confidence": summary["avg_confidence"],
    }


def get_distribution_df() -> pd.DataFrame:
    """Return Phishing vs Legitimate counts as a DataFrame."""
    summary = get_summary_stats()
    total = summary["total_count"]
    if total == 0:
        return pd.DataFrame(columns=["Classification", "Count", "Percentage"])

    phishing = summary["phishing_count"]
    legitimate = summary["legitimate_count"]
    return pd.DataFrame(
        [
            {
                "Classification": "Phishing",
                "Count": phishing,
                "Percentage": round((phishing / total) * 100.0, 1),
            },
            {
                "Classification": "Legitimate",
                "Count": legitimate,
                "Percentage": round((legitimate / total) * 100.0, 1),
            },
        ]
    )


def get_activity_over_time_df() -> pd.DataFrame:
    """Aggregate analyzed emails over time (grouped by date and classification)."""
    records = get_all_predictions()
    if not records:
        return pd.DataFrame(columns=["Date", "Phishing", "Legitimate", "Total"])

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["created_at"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    if df.empty:
        return pd.DataFrame(columns=["Date", "Phishing", "Legitimate", "Total"])

    df["Date"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    grouped = (
        df.pivot_table(
            index="Date",
            columns="prediction",
            values="id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )

    for col in ("Phishing", "Legitimate"):
        if col not in grouped.columns:
            grouped[col] = 0

    grouped["Total"] = grouped["Phishing"] + grouped["Legitimate"]
    return grouped[["Date", "Phishing", "Legitimate", "Total"]].sort_values("Date").reset_index(drop=True)


def get_recent_activity_df(limit: int = 25) -> pd.DataFrame:
    """Return formatted recent prediction activity for charts and tables."""
    records = get_recent_predictions(limit=limit)
    if not records:
        return pd.DataFrame(
            columns=[
                "ID",
                "Prediction",
                "Confidence (%)",
                "Analyzed At",
                "URL Risk",
                "Email Length",
                "Engine",
            ]
        )

    df = pd.DataFrame(records)
    df = df.rename(
        columns={
            "id": "ID",
            "prediction": "Prediction",
            "confidence": "Confidence (%)",
            "created_at": "Analyzed At",
            "url_risk": "URL Risk",
            "email_length": "Email Length",
            "model_mode": "Engine",
        }
    )
    return df[
        [
            "ID",
            "Prediction",
            "Confidence (%)",
            "Analyzed At",
            "URL Risk",
            "Email Length",
            "Engine",
        ]
    ]
