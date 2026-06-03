"""Genie Assistant — NL interface powered by Claude + Databricks data."""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.genie_agent import stream_genie_response

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Genie Assistant | Trade Co-pilot", page_icon="🤖", layout="wide")

DATABRICKS_RED = "#FF3621"

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background-color: #F8F9FA; }
  .chat-bubble-user {
    background: #e0f2fe;
    border-radius: 12px 12px 4px 12px;
    padding: 12px 16px;
    margin: 8px 0 8px 60px;
    font-size: 0.9rem;
    color: #1a1a2e;
  }
  .chat-bubble-ai {
    background: white;
    border-radius: 12px 12px 12px 4px;
    padding: 14px 18px;
    margin: 8px 60px 8px 0;
    font-size: 0.9rem;
    color: #1a1a2e;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    border-left: 3px solid #FF3621;
  }
  .suggested-chip {
    display: inline-block;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    border-radius: 16px;
    padding: 5px 14px;
    font-size: 0.78rem;
    cursor: pointer;
    margin: 3px;
  }
  .data-badge {
    display: inline-block;
    background: #f0fdf4;
    color: #166534;
    border: 1px solid #bbf7d0;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.72rem;
    margin: 2px;
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load shared state
# ---------------------------------------------------------------------------

if "lift_model" not in st.session_state:
    st.warning("Navigate to the **Dashboard** first to load data and models.")
    st.stop()

promos = st.session_state["promos"]
baselines = st.session_state["baselines"]
lift_model = st.session_state["lift_model"]
cann_model = st.session_state["cann_model"]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

col_h, col_status = st.columns([3, 1])
with col_h:
    st.markdown("""
    <h1 style="margin:0; font-size:1.8rem; font-weight:800; color:#1a1a2e;">🤖 Genie Assistant</h1>
    <p style="margin:4px 0 0 0; color:#6b7280; font-size:0.9rem;">
      Ask anything about your trade portfolio · powered by Databricks Genie + Claude
    </p>
    """, unsafe_allow_html=True)

with col_status:
    api_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))
    if api_key_set:
        st.success("✅ Genie connected", icon=None)
    else:
        st.error("❌ Set ANTHROPIC_API_KEY in .env")

st.markdown("""
<div style="margin: 8px 0 16px 0;">
  <span class="data-badge">📦 gold.promotion_history</span>
  <span class="data-badge">📊 gold.account_baselines</span>
  <span class="data-badge">🤖 promo_lift_gbm/production</span>
  <span class="data-badge">🔗 MCP → trade planning system</span>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Suggested questions
# ---------------------------------------------------------------------------

SUGGESTIONS = [
    "What's the best promotion we've ever run?",
    "Which account destroys the most trade value?",
    "Run a BOGOF on Core Cola 500ml at Tesco in week 38",
    "What's the ROI breakdown for Sainsbury's?",
    "Compare TPR vs Feature+Display on Energy+ 500ml",
    "What were our worst 5 promotions last year?",
]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []

# ---------------------------------------------------------------------------
# Chat display
# ---------------------------------------------------------------------------

chat_area = st.container()

with chat_area:
    if not st.session_state.display_messages:
        st.markdown("""
        <div style="text-align:center; padding: 40px 20px; color:#6b7280;">
          <div style="font-size:2.5rem; margin-bottom:12px;">🤖</div>
          <div style="font-size:1.1rem; font-weight:600; color:#374151; margin-bottom:8px;">
            Hi, I'm your Trade Promotion Co-pilot
          </div>
          <div style="font-size:0.9rem; max-width:480px; margin:0 auto;">
            Ask me anything about your portfolio — past performance, scenario modelling,
            account analysis, or mechanic comparison. I pull live from your Delta tables.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.display_messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-bubble-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-bubble-ai">⚡ {msg["content"]}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Suggested question chips
# ---------------------------------------------------------------------------

st.markdown("**Quick questions:**")
chip_cols = st.columns(3)
for i, suggestion in enumerate(SUGGESTIONS):
    with chip_cols[i % 3]:
        if st.button(suggestion, key=f"chip_{i}", use_container_width=True):
            st.session_state["pending_message"] = suggestion
            st.rerun()

# ---------------------------------------------------------------------------
# Input box
# ---------------------------------------------------------------------------

st.divider()
with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input(
        "Your message",
        placeholder="e.g. What's the expected margin if I run a 2-for-£3 on Core Cola 500ml at Tesco in Q3?",
        label_visibility="collapsed",
    )
    send_col, clear_col = st.columns([5, 1])
    with send_col:
        submitted = st.form_submit_button("Send ➤", type="primary", use_container_width=True)
    with clear_col:
        if st.form_submit_button("Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.display_messages = []
            st.rerun()

# ---------------------------------------------------------------------------
# Process message
# ---------------------------------------------------------------------------

def _process_message(message: str):
    st.session_state.display_messages.append({"role": "user", "content": message})

    response_placeholder = st.empty()
    full_response = ""

    with st.spinner("⚡ Querying Databricks Delta tables…"):
        for chunk in stream_genie_response(
            user_message=message,
            chat_history=st.session_state.chat_history,
            promos=promos,
            baselines=baselines,
            lift_model=lift_model,
            cann_model=cann_model,
        ):
            full_response += chunk

    st.session_state.display_messages.append({"role": "assistant", "content": full_response})
    st.session_state.chat_history.append({"role": "user", "content": message})
    st.session_state.chat_history.append({"role": "assistant", "content": full_response})

    # Keep history manageable
    if len(st.session_state.chat_history) > 20:
        st.session_state.chat_history = st.session_state.chat_history[-20:]

    st.rerun()


if submitted and user_input.strip():
    _process_message(user_input.strip())

if "pending_message" in st.session_state:
    msg = st.session_state.pop("pending_message")
    _process_message(msg)

# ---------------------------------------------------------------------------
# Sidebar context
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("#### Genie Context Window")
    st.caption("What the AI knows about your portfolio:")
    st.markdown("""
    - **10 SKUs** · Cola, Energy, Juice
    - **8 accounts** · UK grocery & discounters
    - **480 events** · Jan 2024 – Dec 2025
    - **GBM lift model** · MAE 3.1pp
    - Trade spend: **~£41M** YTD
    - ROI-positive rate: **44%** (↑ from 38%)
    """)

    st.divider()
    st.markdown("#### Tools available")
    st.caption("🔍 `query_promotion_history`")
    st.caption("🧮 `analyse_scenario`")
    st.caption("📋 `get_account_summary`")

    st.divider()
    st.markdown("#### On Databricks Premium")
    st.caption("This UI would be a native **Genie Space** connected to Unity Catalog via AI/BI, with SSO and row-level security.")
