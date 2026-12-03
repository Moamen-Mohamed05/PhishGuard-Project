"""Page 2: Statistics Dashboard."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.database import DatabaseError
from utils.statistics import (
    get_activity_over_time_df,
    get_distribution_df,
    get_kpi_metrics,
    get_recent_activity_df,
)
from utils.ui import render_demo_banner, render_hero, render_kpi_card, setup_page

setup_page(page_title="Statistics Dashboard", page_icon="📊")

render_hero(
    title="Detection Statistics Dashboard",
    subtitle=(
        "Live analytics read directly from PhishGuard's SQLite database. "
        "Every new prediction saved in the Email Analyzer updates these charts automatically."
    ),
)

render_demo_banner()

top_left, top_right = st.columns([4, 1])
with top_right:
    if st.button("Refresh Data", width="stretch"):
        st.rerun()

try:
    kpis = get_kpi_metrics()
    dist_df = get_distribution_df()
    timeline_df = get_activity_over_time_df()
    recent_df = get_recent_activity_df(limit=25)
except DatabaseError as exc:
    st.error(f"Unable to load statistics from the SQLite database: {exc}")
    st.stop()

# KPI Cards Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    render_kpi_card(
        label="Total Analyzed Emails",
        value=str(kpis["total_emails"]),
        subtitle="All recorded analyses",
        accent_color="#38BDF8",
    )
with kpi2:
    render_kpi_card(
        label="Detected Phishing",
        value=str(kpis["phishing_count"]),
        subtitle="Flagged as Phishing",
        accent_color="#F87171",
    )
with kpi3:
    render_kpi_card(
        label="Legitimate Emails",
        value=str(kpis["legitimate_count"]),
        subtitle="Classified as Legitimate",
        accent_color="#34D399",
    )
with kpi4:
    render_kpi_card(
        label="Phishing Detection %",
        value=f"{kpis['phishing_percentage']:.1f}%",
        subtitle=f"Avg confidence: {kpis['avg_confidence']:.1f}%",
        accent_color="#FBBF24",
    )

st.markdown("---")

# Handle empty database state gracefully
if kpis["total_emails"] == 0:
    st.info(
        "No predictions have been recorded in the database yet. "
        "Analyze an email on the **Email Analyzer** page to populate live charts and activity logs."
    )
    try:
        st.page_link("pages/1_Email_Analyzer.py", label="Go to Email Analyzer →")
    except KeyError:
        pass
    st.stop()

# Row 1 of Charts: Distribution + Analyzed Emails Over Time
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### Phishing vs. Legitimate Distribution")
    fig_dist = px.pie(
        dist_df,
        names="Classification",
        values="Count",
        hole=0.55,
        color="Classification",
        color_discrete_map={"Phishing": "#EF4444", "Legitimate": "#10B981"},
    )
    fig_dist.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker=dict(line=dict(color="#0F172A", width=2)),
    )
    fig_dist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(t=20, b=20, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_dist, width="stretch")

with chart_col2:
    st.markdown("#### Analyzed Emails Over Time")
    fig_time = go.Figure()
    fig_time.add_trace(
        go.Bar(
            x=timeline_df["Date"],
            y=timeline_df["Phishing"],
            name="Phishing",
            marker_color="#EF4444",
        )
    )
    fig_time.add_trace(
        go.Bar(
            x=timeline_df["Date"],
            y=timeline_df["Legitimate"],
            name="Legitimate",
            marker_color="#10B981",
        )
    )
    fig_time.update_layout(
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        xaxis=dict(title="Date", type="category", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="Emails Analyzed", dtick=1, gridcolor="rgba(148,163,184,0.12)"),
        margin=dict(t=20, b=20, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_time, width="stretch")

# Row 2: Recent Prediction Activity Chart
st.markdown("#### Recent Prediction Activity (Confidence & Outcome)")
chronological_recent = recent_df.iloc[::-1].copy()
chronological_recent["Run"] = chronological_recent.apply(
    lambda row: f"#{row['ID']} ({row['Analyzed At'][11:16]})", axis=1
)

fig_recent = px.bar(
    chronological_recent,
    x="Run",
    y="Confidence (%)",
    color="Prediction",
    color_discrete_map={"Phishing": "#EF4444", "Legitimate": "#10B981"},
    hover_data=["Analyzed At", "URL Risk", "Engine"],
)
fig_recent.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#E2E8F0"),
    xaxis=dict(title="Recent Analyses", type="category", gridcolor="rgba(148,163,184,0.12)"),
    yaxis=dict(title="Confidence (%)", range=[0, 105], gridcolor="rgba(148,163,184,0.12)"),
    margin=dict(t=15, b=20, l=10, r=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(fig_recent, width="stretch")

# Recent Activity Table
st.markdown("#### Recent Activity Log")
st.dataframe(
    recent_df,
    hide_index=True,
    width="stretch",
    column_config={
        "Confidence (%)": st.column_config.NumberColumn(format="%.1f%%"),
        "Email Length": st.column_config.NumberColumn(format="%d chars"),
    },
)
