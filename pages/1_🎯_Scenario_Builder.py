"""KAM Scenario Builder — pre-decision P&L analysis."""

import os
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.data_generator import PRODUCTS, ACCOUNTS, PROMO_TYPES, get_baseline_units
from utils.lift_model import predict_scenario
from utils.economics import calculate_promo_economics

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Scenario Builder | Trade Co-pilot", page_icon="🎯", layout="wide")

DATABRICKS_RED = "#FF3621"
SUCCESS = "#00A878"
WARNING = "#FFB800"
DANGER = "#FF3621"

st.markdown(f"""
<style>
  [data-testid="stAppViewContainer"] {{ background-color: #F8F9FA; }}
  .result-card {{
    background: white;
    border-radius: 10px;
    padding: 20px 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    margin-bottom: 12px;
  }}
  .verdict-box {{
    border-radius: 10px;
    padding: 18px 24px;
    margin-bottom: 12px;
  }}
  .metric-row {{ display: flex; gap: 16px; flex-wrap: wrap; }}
  .metric-item {{ flex: 1; min-width: 120px; }}
  .metric-val {{ font-size: 1.6rem; font-weight: 700; color: #1a1a2e; }}
  .metric-lbl {{ font-size: 0.72rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load shared state
# ---------------------------------------------------------------------------

if "lift_model" not in st.session_state:
    st.warning("Navigate to the Dashboard first to load models.")
    st.stop()

lift_model = st.session_state["lift_model"]
cann_model = st.session_state["cann_model"]

@st.cache_data(show_spinner=False)
def _baselines():
    return get_baseline_units()

baselines = _baselines()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("""
<h1 style="margin:0; font-size:1.8rem; font-weight:800; color:#1a1a2e;">🎯 Scenario Builder</h1>
<p style="margin:4px 0 16px 0; color:#6b7280; font-size:0.9rem;">
  Pre-decision P&L analysis for key account managers · powered by Databricks ML
</p>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Layout: inputs (left) | results (right)
# ---------------------------------------------------------------------------

left, right = st.columns([1, 1.4], gap="large")

with left:
    st.markdown("#### Promotion Parameters")

    account_names = ACCOUNTS["name"].tolist()
    account_name = st.selectbox("Retail Account", account_names, index=0)
    acc = ACCOUNTS[ACCOUNTS["name"] == account_name].iloc[0]

    sku_names = PRODUCTS["name"].tolist()
    sku_name = st.selectbox("SKU / Pack", sku_names, index=0)
    sku = PRODUCTS[PRODUCTS["name"] == sku_name].iloc[0]

    pt_names = PROMO_TYPES["name"].tolist()
    promo_type_name = st.selectbox("Promotion Mechanic", pt_names, index=1)
    pt = PROMO_TYPES[PROMO_TYPES["name"] == promo_type_name].iloc[0]

    st.divider()

    # Promo price
    default_depth = float(pt["avg_depth_pct"])
    if default_depth > 0:
        default_promo_price = round(float(sku["rrp"]) * (1 - default_depth / 100), 2)
    else:
        default_promo_price = float(sku["rrp"])

    col_rrp, col_pp = st.columns(2)
    with col_rrp:
        st.metric("RRP", f"£{sku['rrp']:.2f}")
    with col_pp:
        promo_price = st.number_input(
            "Promo Price (£)", min_value=0.10, max_value=float(sku["rrp"]),
            value=default_promo_price, step=0.01, format="%.2f",
        )

    actual_depth = ((float(sku["rrp"]) - promo_price) / float(sku["rrp"])) * 100
    st.caption(f"Effective depth: **{actual_depth:.1f}%** discount to RRP")

    trade_funding_pct = st.slider(
        "Trade Funding Rate (%)",
        min_value=5.0, max_value=35.0,
        value=float(pt["typical_funding_pct"] * 100),
        step=0.5, format="%.1f%%",
    )

    st.divider()

    week_of_year = st.slider("Start Week (1=Jan, 27=Jul, 40=Oct)", 1, 52, 27)
    duration_weeks = st.radio("Duration", [1, 2, 3, 4], index=1, horizontal=True, format_func=lambda x: f"{x}wk")

    run = st.button("⚡ Run Analysis", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Results panel
# ---------------------------------------------------------------------------

with right:
    if not run:
        st.info("Configure the promotion parameters and click **Run Analysis** to see the pre-decision P&L.")
        st.markdown("""
        **How it works:**
        1. The lift model (GBM, trained on 480 historical events) predicts incremental volume
        2. Economics engine calculates manufacturer P&L *after* funding and cannibalization
        3. Recommendation accounts for companion SKU impact — the number KAMs often miss

        > *"The analysis needs to reach the person at the moment of the trade-off."*
        """)
    else:
        # Get baseline units for this SKU × account
        bl = baselines[
            (baselines["sku_id"] == sku["sku_id"]) &
            (baselines["account_id"] == acc["account_id"])
        ]["baseline_units_pw"].values
        baseline_units = int(bl[0]) if len(bl) > 0 else 5000

        with st.spinner("Querying `gold.account_baselines`… running lift model…"):
            lift_pct, cann_pct = predict_scenario(
                lift_model, cann_model,
                promo_type_id=int(pt["type_id"]),
                promo_depth_pct=actual_depth,
                account_size_index=float(acc["size_index"]),
                pack_size_ml=int(sku["pack_size_ml"]),
                is_multipack=(sku["pack_type"] == "multipack"),
                week_of_year=week_of_year,
                duration_weeks=int(duration_weeks),
                baseline_units_pw=baseline_units,
            )

        # Companion SKU cannibalization
        companion_sku_id = sku.get("companion_sku")
        if companion_sku_id and str(companion_sku_id) != "None":
            comp = PRODUCTS[PRODUCTS["sku_id"] == companion_sku_id].iloc[0]
            companion_margin = float(comp["rrp"] - comp["cost"])
            comp_bl = baselines[
                (baselines["sku_id"] == companion_sku_id) &
                (baselines["account_id"] == acc["account_id"])
            ]["baseline_units_pw"].values
            comp_baseline = int(comp_bl[0]) if len(comp_bl) > 0 else 1000
            cann_units_pw = int(comp_baseline * cann_pct / 100)
            companion_name = comp["name"]
        else:
            companion_margin = 0.0
            cann_units_pw = 0
            companion_name = None

        econ = calculate_promo_economics(
            baseline_units_per_week=baseline_units,
            baseline_rrp=float(sku["rrp"]),
            baseline_cost=float(sku["cost"]),
            promo_price=float(promo_price),
            lift_pct=lift_pct / 100,
            trade_funding_pct=trade_funding_pct / 100,
            duration_weeks=int(duration_weeks),
            cannibalized_units_per_week=cann_units_pw,
            companion_margin_per_unit=companion_margin,
        )
        rec = econ["recommendation"]

        # Verdict banner
        verdict_bg = {"GO": "#d1fae5", "CONDITIONAL": "#fef3c7", "NO-GO": "#fee2e2"}
        verdict_border = {"GO": SUCCESS, "CONDITIONAL": WARNING, "NO-GO": DANGER}

        st.markdown(f"""
        <div class="verdict-box" style="background:{verdict_bg[rec['verdict']]}; border-left: 5px solid {verdict_border[rec['verdict']]};">
          <div style="font-size:1.4rem; font-weight:800; color:{verdict_border[rec['verdict']]};">
            {rec['emoji']} {rec['verdict']}
          </div>
          <div style="margin-top:6px; color:#374151; font-size:0.9rem;">{rec['rationale']}</div>
        </div>
        """, unsafe_allow_html=True)

        # Key metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Lift", f"+{lift_pct:.0f}%")
        m2.metric("Incr. Units", f"+{econ['incremental_units']:,}")
        m3.metric("Net P&L", f"£{econ['total_net_impact']:+,.0f}")
        m4.metric("ROI", f"{econ['roi_pct']:+.1f}%", delta_color="normal")

        st.markdown("---")

        # P&L Waterfall chart
        st.markdown("**P&L Bridge (Manufacturer View)**")
        wf = econ["waterfall"]
        labels = [w["label"] for w in wf]
        values = [w["value"] for w in wf]

        # Build waterfall manually
        running = 0
        measures = []
        bar_values = []
        for i, (lbl, val) in enumerate(zip(labels, values)):
            if i == len(labels) - 1:
                measures.append("total")
            else:
                measures.append("relative")
            bar_values.append(val)

        colors = []
        for i, v in enumerate(bar_values):
            if i == len(bar_values) - 1:
                colors.append(SUCCESS if v >= 0 else DANGER)
            else:
                colors.append(SUCCESS if v >= 0 else DANGER)

        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=bar_values,
            text=[f"£{v:+,.0f}" for v in bar_values],
            textposition="outside",
            connector={"line": {"color": "#d1d5db"}},
            increasing={"marker": {"color": SUCCESS}},
            decreasing={"marker": {"color": DANGER}},
            totals={"marker": {"color": "#0070D1"}},
        ))
        fig_wf.update_layout(
            height=280, margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="£", plot_bgcolor="white", paper_bgcolor="white",
            font=dict(family="Inter, sans-serif", size=12),
            yaxis=dict(showgrid=True, gridcolor="#f0f0f0", tickprefix="£", tickformat=",.0f"),
        )
        st.plotly_chart(fig_wf, use_container_width=True)

        # Cannibalization detail
        if companion_name:
            st.markdown("**Cannibalization Impact**")
            c1, c2, c3 = st.columns(3)
            c1.metric("Companion SKU", companion_name)
            c2.metric("Units lost / week", f"-{cann_units_pw:,}")
            c3.metric("Margin loss", f"£{econ['cann_margin_loss']:,.0f}", delta_color="inverse")

            if econ["cann_margin_loss"] > abs(econ["total_net_impact"]) * 0.3:
                st.warning(f"⚠️ Cannibalization accounts for a **significant portion** of the net impact. "
                           f"Consider whether the multipack buyer will switch back post-promo.")

        # Decision helper
        with st.expander("💡 What would make this a GO?"):
            if rec["verdict"] != "GO":
                breakeven_funding = None
                for test_f in np.arange(0.01, trade_funding_pct / 100, 0.005):
                    test_econ = calculate_promo_economics(
                        baseline_units_per_week=baseline_units,
                        baseline_rrp=float(sku["rrp"]),
                        baseline_cost=float(sku["cost"]),
                        promo_price=float(promo_price),
                        lift_pct=lift_pct / 100,
                        trade_funding_pct=test_f,
                        duration_weeks=int(duration_weeks),
                        cannibalized_units_per_week=cann_units_pw,
                        companion_margin_per_unit=companion_margin,
                    )
                    if test_econ["roi_pct"] > 0:
                        breakeven_funding = test_f * 100
                        break

                if breakeven_funding:
                    st.markdown(f"- Negotiate funding rate down to **≤{breakeven_funding:.1f}%** (currently {trade_funding_pct:.1f}%)")
                st.markdown("- Switch to **Feature+Display** (no price reduction = no funding cost, still +27% lift)")
                st.markdown("- Reduce duration to **1 week** to limit total trade investment")
                if sku["pack_type"] == "single" and companion_name:
                    st.markdown(f"- Apply promo to **{companion_name}** instead — multipacks cannibalise less")
            else:
                st.success("This event is already a GO. No changes needed.")
