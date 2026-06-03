"""Trade Promotion Pre-Decision Co-pilot — Dashboard (home page)."""

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_generator import (
    get_historical_promotions,
    get_baseline_units,
    get_dashboard_kpis,
    PRODUCTS,
    ACCOUNTS,
    PROMO_TYPES,
)
from utils.lift_model import train_models

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Trade Promo Co-pilot | Databricks",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATABRICKS_RED = "#FF3621"
SUCCESS = "#00A878"
WARNING = "#FFB800"
DANGER = "#FF3621"
NEUTRAL = "#0070D1"

st.markdown(f"""
<style>
  [data-testid="stAppViewContainer"] {{ background-color: #F8F9FA; }}
  .kpi-card {{
    background: white;
    border-radius: 10px;
    padding: 20px 24px;
    border-left: 4px solid {DATABRICKS_RED};
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
  }}
  .kpi-value {{ font-size: 2rem; font-weight: 700; color: #1a1a2e; margin: 0; }}
  .kpi-label {{ font-size: 0.78rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin: 0; }}
  .kpi-delta {{ font-size: 0.85rem; font-weight: 600; margin-top: 4px; }}
  .delta-up {{ color: {SUCCESS}; }}
  .delta-down {{ color: {DANGER}; }}
  .section-title {{ font-size: 1.1rem; font-weight: 700; color: #1a1a2e; margin-bottom: 0; }}
  .badge-go {{ background: #d1fae5; color: #065f46; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }}
  .badge-no {{ background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }}
  .badge-cond {{ background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }}
  div[data-testid="stSidebarContent"] {{ background: #1C2526; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data():
    promos = get_historical_promotions()
    baselines = get_baseline_units()
    return promos, baselines


@st.cache_resource(show_spinner=False)
def load_models():
    # train_models needs the promo history — fetch it inside the cached resource
    p, _ = load_data()
    return train_models(p)


with st.spinner("Loading Databricks Delta tables…"):
    promos, baselines = load_data()
    lift_model, cann_model = load_models()

# Store in session state for pages
st.session_state["promos"] = promos
st.session_state["baselines"] = baselines
st.session_state["lift_model"] = lift_model
st.session_state["cann_model"] = cann_model

kpis = get_dashboard_kpis(promos)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"""
    <div style="padding: 12px 0 24px 0;">
      <div style="color: {DATABRICKS_RED}; font-size: 1.3rem; font-weight: 800; letter-spacing: -0.02em;">
        ⚡ Trade Co-pilot
      </div>
      <div style="color: #9ca3af; font-size: 0.72rem; margin-top: 2px;">
        Powered by Databricks + Claude
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Navigation**")
    st.page_link("app.py", label="📊 Portfolio Dashboard", icon=None)
    st.page_link("pages/1_🎯_Scenario_Builder.py", label="🎯 Scenario Builder", icon=None)
    st.page_link("pages/2_🤖_Genie_Assistant.py", label="🤖 Genie Assistant", icon=None)

    st.divider()
    st.markdown("**Data sources**")
    st.caption("✅ `gold.promotion_history` (480 events)")
    st.caption("✅ `gold.account_baselines` (10 SKU × 8 accounts)")
    st.caption("✅ `mlflow://promo_lift_gbm/production`")
    st.caption("✅ Anthropic Claude (Genie NL interface)")

    st.divider()
    st.caption("Beverages Division · UK · FY2025")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(f"""
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:8px;">
  <div>
    <h1 style="margin:0; font-size:1.8rem; font-weight:800; color:#1a1a2e;">
      📊 Portfolio Trade Dashboard
    </h1>
    <p style="margin:4px 0 0 0; color:#6b7280; font-size:0.9rem;">
      Beverages Division · All Accounts · FY2025 YTD (Jan–Jun)
    </p>
  </div>
  <div style="text-align:right;">
    <div style="font-size:0.75rem; color:#9ca3af;">Last refreshed</div>
    <div style="font-size:0.85rem; font-weight:600; color:#374151;">Today 08:42 GMT</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------

def _fmt_gbp(v):
    if abs(v) >= 1_000_000:
        return f"£{v/1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"£{v/1_000:.0f}K"
    return f"£{v:.0f}"


def _delta_html(current, prior, suffix="%", higher_is_better=True):
    diff = current - prior
    sign = "+" if diff >= 0 else ""
    better = (diff >= 0) == higher_is_better
    cls = "delta-up" if better else "delta-down"
    arrow = "▲" if diff >= 0 else "▼"
    return f'<span class="{cls}">{arrow} {sign}{diff:.1f}{suffix} vs prior year</span>'


c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="kpi-card">
      <p class="kpi-label">Total Trade Spend YTD</p>
      <p class="kpi-value">{_fmt_gbp(kpis['total_trade_spend_ytd'])}</p>
      <div class="kpi-delta">{_delta_html(kpis['total_trade_spend_ytd'], kpis['total_trade_spend_py'], '£', higher_is_better=False)}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="kpi-card">
      <p class="kpi-label">ROI-Positive Events</p>
      <p class="kpi-value">{kpis['roi_positive_pct_ytd']:.0f}%</p>
      <div class="kpi-delta">{_delta_html(kpis['roi_positive_pct_ytd'], kpis['roi_positive_pct_py'], 'pp')}</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="kpi-card">
      <p class="kpi-label">Weighted Avg ROI</p>
      <p class="kpi-value">{kpis['avg_roi_ytd']:+.1f}%</p>
      <div class="kpi-delta">{_delta_html(kpis['avg_roi_ytd'], kpis['avg_roi_py'], 'pp')}</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="kpi-card">
      <p class="kpi-label">Events YTD</p>
      <p class="kpi-value">{kpis['events_ytd']:,}</p>
      <div class="kpi-delta">{_delta_html(kpis['events_ytd'], kpis['events_py'], '', higher_is_better=True)}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Charts row 1: ROI by account + Spend vs ROI scatter
# ---------------------------------------------------------------------------

col_left, col_right = st.columns([1, 1.2])

with col_left:
    st.markdown('<p class="section-title">Average ROI by Account</p>', unsafe_allow_html=True)
    st.caption("YTD · all promo types · vs 0% benchmark")

    ytd = promos[promos["year"] == 2025]
    acc_roi = ytd.groupby("account_name")["roi_pct"].mean().reset_index()
    acc_roi = acc_roi.sort_values("roi_pct", ascending=True)
    acc_roi["color"] = acc_roi["roi_pct"].apply(lambda x: SUCCESS if x > 0 else DANGER)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=acc_roi["roi_pct"],
        y=acc_roi["account_name"],
        orientation="h",
        marker_color=acc_roi["color"],
        text=acc_roi["roi_pct"].apply(lambda x: f"{x:+.1f}%"),
        textposition="outside",
    ))
    fig.add_vline(x=0, line_dash="solid", line_color="#374151", line_width=1.5)
    fig.update_layout(
        height=320, margin=dict(l=10, r=60, t=10, b=10),
        xaxis_title="Average ROI %", yaxis_title="",
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        font=dict(family="Inter, sans-serif", size=12),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.markdown('<p class="section-title">Trade Investment vs. ROI — Event Scatter</p>', unsafe_allow_html=True)
    st.caption("Each bubble = 1 promo event · size = |net P&L impact| · YTD")

    scatter_df = ytd.copy()
    scatter_df["abs_impact"] = scatter_df["total_net_impact"].abs().clip(100, 200_000)
    color_map = {"GO": SUCCESS, "CONDITIONAL": WARNING, "NO-GO": DANGER}

    fig2 = go.Figure()
    for verdict, grp in scatter_df.groupby("verdict"):
        fig2.add_trace(go.Scatter(
            x=grp["trade_investment"],
            y=grp["roi_pct"],
            mode="markers",
            name=verdict,
            marker=dict(
                size=grp["abs_impact"].apply(lambda v: max(6, min(24, v / 4000))),
                color=color_map.get(verdict, "#9ca3af"),
                opacity=0.7,
                line=dict(width=0.5, color="white"),
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Account: %{customdata[1]}<br>"
                "SKU: %{customdata[2]}<br>"
                "Investment: £%{x:,.0f}<br>"
                "ROI: %{y:.1f}%<extra></extra>"
            ),
            customdata=grp[["promo_type", "account_name", "sku_short"]].values,
        ))
    fig2.add_hline(y=0, line_dash="dash", line_color="#374151", line_width=1)
    fig2.update_layout(
        height=320, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Trade Investment (£)", yaxis_title="ROI %",
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", y=-0.15),
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0", tickprefix="£", tickformat=",.0f"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0", ticksuffix="%"),
        font=dict(family="Inter, sans-serif", size=12),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------------
# Charts row 2: ROI distribution + Spend by promo type
# ---------------------------------------------------------------------------

col3, col4 = st.columns(2)

with col3:
    st.markdown('<p class="section-title">ROI Distribution — All Events YTD</p>', unsafe_allow_html=True)
    st.caption("Dashed lines: value-neutral (0%) and industry avg destroy threshold (−15%)")

    fig3 = go.Figure()
    fig3.add_trace(go.Histogram(
        x=ytd["roi_pct"],
        nbinsx=30,
        marker_color=NEUTRAL,
        opacity=0.8,
        name="Events",
    ))
    fig3.add_vline(x=0, line_dash="dash", line_color=DANGER, line_width=2, annotation_text="Break-even", annotation_position="top")
    fig3.add_vline(x=-15, line_dash="dot", line_color="#9ca3af", line_width=1.5, annotation_text="−15% threshold")
    fig3.update_layout(
        height=290, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="ROI %", yaxis_title="# Events",
        plot_bgcolor="white", paper_bgcolor="white",
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0", ticksuffix="%"),
        font=dict(family="Inter, sans-serif", size=12),
    )
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.markdown('<p class="section-title">Trade Spend by Mechanic — YTD</p>', unsafe_allow_html=True)
    st.caption("% of total trade investment by promotion type")

    spend_by_type = ytd.groupby("promo_type")["trade_investment"].sum().reset_index()
    fig4 = px.pie(
        spend_by_type, values="trade_investment", names="promo_type",
        color_discrete_sequence=px.colors.qualitative.Set2,
        hole=0.45,
    )
    fig4.update_traces(textposition="outside", textinfo="percent+label")
    fig4.update_layout(
        height=290, margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        font=dict(family="Inter, sans-serif", size=12),
    )
    st.plotly_chart(fig4, use_container_width=True)

# ---------------------------------------------------------------------------
# Recent events table
# ---------------------------------------------------------------------------

st.divider()
st.markdown('<p class="section-title">Recent Promotion Events</p>', unsafe_allow_html=True)
st.caption("Last 20 events — click Scenario Builder to model a new one")

recent = promos.nlargest(20, "event_date")[
    ["event_date", "account_name", "sku_short", "promo_type",
     "lift_pct_actual", "trade_investment", "total_net_impact", "roi_pct", "verdict"]
].copy()
recent["event_date"] = recent["event_date"].astype(str)
recent["trade_investment"] = recent["trade_investment"].apply(lambda x: f"£{x:,.0f}")
recent["total_net_impact"] = recent["total_net_impact"].apply(lambda x: f"£{x:+,.0f}")
recent["roi_pct"] = recent["roi_pct"].apply(lambda x: f"{x:+.1f}%")
recent["lift_pct_actual"] = recent["lift_pct_actual"].apply(lambda x: f"+{x:.0f}%")
recent.columns = ["Date", "Account", "SKU", "Mechanic", "Lift", "Investment", "Net P&L", "ROI", "Verdict"]

st.dataframe(recent, use_container_width=True, hide_index=True, height=360)
