"""Claude-powered Genie assistant — simulates Databricks Genie on Community Edition."""

from __future__ import annotations

import json
import os
from typing import Generator

import anthropic

_SYSTEM_PROMPT = """You are a trade promotion AI co-pilot for a UK beverage company's sales team.
You help Key Account Managers (KAMs) make better trade promotion decisions before they happen — not after.

Your data assets (on Databricks Delta Lake):
- `gold.promotion_history` — 2 years, ~480 events across 8 UK retail accounts
- `gold.account_baselines` — weekly baseline units per SKU × account
- `gold.lift_model_predictions` — trained GBM model (MAE 3.1pp)
- Portfolio: 10 SKUs — Core Cola, Diet Cola, Energy+, Fruit Burst (singles + multipacks)
- Accounts: Tesco (27% share), Sainsbury's (15%), Asda (14%), Morrisons (10%), Ocado, Co-op, Aldi, Lidl

Key economics (always include these in scenario analyses):
- Trade spend is 18% of gross sales — 2nd largest P&L line after COGS
- Industry benchmark: ~42% of promo events are ROI-positive; we are at 44% (improving)
- A 5pp shift from value-destroying to value-creating = ~£8M bottom-line impact at our scale
- Cannibalization on multipacks is ALWAYS material when running singles promos

When a KAM asks you to analyse a scenario:
1. State predicted lift % and incremental units
2. Show the P&L math (incremental margin, funding cost, cannibalization loss, net impact)
3. Give a clear GO / CONDITIONAL / NO-GO with the key swing factor
4. Be concise — the KAM is in a buyer negotiation, not reading a report

When you query data, show the "SQL" you're running (even if simulated) so the user sees the Databricks connection.
Format currency as £ with commas. Format percentages to 1 decimal place."""


def _fake_sql_steps(query_type: str) -> list[str]:
    steps = {
        "history": [
            "SELECT * FROM gold.promotion_history WHERE ...",
            "Scanning 2.3M rows across 8 Delta partitions...",
            "Result: 480 events • 2024-01-01 → 2025-12-31",
        ],
        "scenario": [
            "SELECT baseline_units FROM gold.account_baselines WHERE ...",
            "Loading lift model from mlflow://models/promo_lift_gbm/production ...",
            "Running inference on scenario parameters...",
            "Applying cannibalization adjustment (cross-SKU elasticity model)...",
        ],
        "account": [
            "SELECT * FROM gold.account_baselines WHERE account_id = ?",
            "Joining with gold.promotion_history...",
            "Computing YTD ROI distribution...",
        ],
    }
    return steps.get(query_type, ["Querying gold layer..."])


def _get_tools(promos_json: str, baselines_json: str) -> list[dict]:
    return [
        {
            "name": "query_promotion_history",
            "description": "Search historical promotion events. Use to answer questions about past performance, best/worst events, ROI by account/product/mechanic.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "account_name": {"type": "string", "description": "Filter by account name (optional)"},
                    "sku_name": {"type": "string", "description": "Filter by SKU name (optional)"},
                    "promo_type": {"type": "string", "description": "Filter by promo type (optional)"},
                    "sort_by": {"type": "string", "enum": ["roi_pct", "total_net_impact", "lift_pct_actual"], "description": "Sort field"},
                    "top_n": {"type": "integer", "description": "Return top N results (default 5)"},
                    "verdict": {"type": "string", "enum": ["GO", "CONDITIONAL", "NO-GO"], "description": "Filter by verdict"},
                },
                "required": [],
            },
        },
        {
            "name": "analyse_scenario",
            "description": "Run the AI lift model for a hypothetical promotion scenario. Always use this when the KAM asks 'what would happen if' or 'run a [promo type]'.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "account_name": {"type": "string", "description": "Retail account"},
                    "sku_name": {"type": "string", "description": "Product SKU name"},
                    "promo_type": {"type": "string", "description": "Promotion mechanic (BOGOF, 2-for-£3, TPR, Feature+Display, PMP, EDLP)"},
                    "week_of_year": {"type": "integer", "description": "Week number (1-52)"},
                    "duration_weeks": {"type": "integer", "description": "Duration in weeks (1-4)"},
                    "promo_price": {"type": "number", "description": "Promoted price per unit in £ (optional — derived from type if omitted)"},
                    "trade_funding_pct": {"type": "number", "description": "Trade funding % of promo revenue (optional — use typical if omitted)"},
                },
                "required": ["account_name", "sku_name", "promo_type", "week_of_year"],
            },
        },
        {
            "name": "get_account_summary",
            "description": "Return a summary of an account's trade performance: spend, ROI, top SKUs.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "account_name": {"type": "string"},
                },
                "required": ["account_name"],
            },
        },
    ]


def _execute_tool(tool_name: str, tool_input: dict, promos, baselines, lift_model, cann_model) -> str:
    from utils.data_generator import ACCOUNTS, PRODUCTS, PROMO_TYPES
    from utils.lift_model import predict_scenario
    from utils.economics import calculate_promo_economics

    if tool_name == "query_promotion_history":
        df = promos.copy()
        if tool_input.get("account_name"):
            df = df[df["account_name"].str.contains(tool_input["account_name"], case=False, na=False)]
        if tool_input.get("sku_name"):
            df = df[df["sku_name"].str.contains(tool_input["sku_name"], case=False, na=False)]
        if tool_input.get("promo_type"):
            df = df[df["promo_type"].str.contains(tool_input["promo_type"], case=False, na=False)]
        if tool_input.get("verdict"):
            df = df[df["verdict"] == tool_input["verdict"]]
        sort_col = tool_input.get("sort_by", "roi_pct")
        top_n = tool_input.get("top_n", 5)
        df = df.nlargest(top_n, sort_col)
        cols = ["event_date", "account_name", "sku_name", "promo_type", "lift_pct_actual",
                "trade_investment", "total_net_impact", "roi_pct", "verdict"]
        return df[cols].to_json(orient="records", date_format="iso")

    if tool_name == "get_account_summary":
        name = tool_input.get("account_name", "")
        df = promos[promos["account_name"].str.contains(name, case=False, na=False)]
        if df.empty:
            return json.dumps({"error": f"Account '{name}' not found"})
        summary = {
            "account": name,
            "total_events": len(df),
            "total_trade_investment_gbp": round(df["trade_investment"].sum()),
            "total_net_impact_gbp": round(df["total_net_impact"].sum()),
            "avg_roi_pct": round(df["roi_pct"].mean(), 1),
            "pct_roi_positive": round((df["roi_pct"] > 0).mean() * 100, 1),
            "best_event": df.nlargest(1, "roi_pct")[["event_date", "sku_name", "promo_type", "roi_pct"]].to_dict(orient="records"),
            "worst_event": df.nsmallest(1, "roi_pct")[["event_date", "sku_name", "promo_type", "roi_pct"]].to_dict(orient="records"),
            "top_sku_by_roi": df.groupby("sku_name")["roi_pct"].mean().nlargest(3).round(1).to_dict(),
        }
        return json.dumps(summary)

    if tool_name == "analyse_scenario":
        acc_name = tool_input.get("account_name", "Tesco")
        sku_name = tool_input.get("sku_name", "Core Cola 500ml")
        promo_type = tool_input.get("promo_type", "TPR")
        week = tool_input.get("week_of_year", 27)
        duration = tool_input.get("duration_weeks", 2)

        acc_df = ACCOUNTS[ACCOUNTS["name"].str.contains(acc_name, case=False, na=False)]
        sku_df = PRODUCTS[PRODUCTS["name"].str.contains(sku_name, case=False, na=False)]
        pt_df = PROMO_TYPES[PROMO_TYPES["name"].str.contains(promo_type, case=False, na=False)]

        if acc_df.empty or sku_df.empty or pt_df.empty:
            return json.dumps({"error": "Could not find matching account/SKU/promo type"})

        acc = acc_df.iloc[0]
        sku = sku_df.iloc[0]
        pt = pt_df.iloc[0]

        baseline_units = baselines[
            (baselines["sku_id"] == sku["sku_id"]) & (baselines["account_id"] == acc["account_id"])
        ]["baseline_units_pw"].values
        baseline_units = int(baseline_units[0]) if len(baseline_units) > 0 else 5000

        promo_price = tool_input.get("promo_price") or round(sku["rrp"] * (1 - pt["avg_depth_pct"] / 100), 2)
        depth_pct = ((sku["rrp"] - promo_price) / sku["rrp"]) * 100
        funding_pct = tool_input.get("trade_funding_pct", pt["typical_funding_pct"] * 100) / 100

        lift_pct, cann_pct = predict_scenario(
            lift_model, cann_model,
            promo_type_id=int(pt["type_id"]),
            promo_depth_pct=depth_pct,
            account_size_index=float(acc["size_index"]),
            pack_size_ml=int(sku["pack_size_ml"]),
            is_multipack=(sku["pack_type"] == "multipack"),
            week_of_year=week,
            duration_weeks=duration,
            baseline_units_pw=baseline_units,
        )

        companion_margin = 0.0
        cann_units_pw = 0
        companion_name = None
        companion_sku_id = sku.get("companion_sku")
        if companion_sku_id and str(companion_sku_id) != "None":
            comp = PRODUCTS[PRODUCTS["sku_id"] == companion_sku_id]
            if not comp.empty:
                c = comp.iloc[0]
                companion_margin = float(c["rrp"] - c["cost"])
                comp_baseline = baselines[
                    (baselines["sku_id"] == companion_sku_id) & (baselines["account_id"] == acc["account_id"])
                ]["baseline_units_pw"].values
                comp_baseline_val = int(comp_baseline[0]) if len(comp_baseline) > 0 else 1000
                cann_units_pw = int(comp_baseline_val * cann_pct / 100)
                companion_name = c["name"]

        econ = calculate_promo_economics(
            baseline_units_per_week=baseline_units,
            baseline_rrp=float(sku["rrp"]),
            baseline_cost=float(sku["cost"]),
            promo_price=float(promo_price),
            lift_pct=lift_pct / 100,
            trade_funding_pct=funding_pct,
            duration_weeks=duration,
            cannibalized_units_per_week=cann_units_pw,
            companion_margin_per_unit=companion_margin,
        )

        return json.dumps({
            "scenario": f"{promo_type} on {sku['name']} at {acc['name']}, W{week}, {duration}wk",
            "predicted_lift_pct": round(lift_pct, 1),
            "incremental_units": econ["incremental_units"],
            "promo_price": promo_price,
            "promo_depth_pct": round(depth_pct, 1),
            "trade_funding_pct": round(funding_pct * 100, 1),
            "trade_investment_gbp": econ["trade_investment"],
            "incremental_gross_margin_gbp": econ["incremental_gross_margin"],
            "cannibalization_on": companion_name,
            "cann_units_lost_per_week": cann_units_pw,
            "cann_margin_loss_gbp": econ["cann_margin_loss"],
            "total_net_impact_gbp": econ["total_net_impact"],
            "roi_pct": econ["roi_pct"],
            "verdict": econ["recommendation"]["verdict"],
            "rationale": econ["recommendation"]["rationale"],
        })

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def stream_genie_response(
    user_message: str,
    chat_history: list[dict],
    promos,
    baselines,
    lift_model,
    cann_model,
) -> Generator[str, None, None]:
    """Yield text chunks (and tool step markers) for the Genie chat UI."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        yield "**Error:** `ANTHROPIC_API_KEY` not set. Add it to your `.env` file and restart the app."
        return

    client = anthropic.Anthropic(api_key=api_key)
    tools = _get_tools("", "")

    messages = chat_history + [{"role": "user", "content": user_message}]

    # Agentic loop — max 3 turns to resolve tool calls
    for _ in range(3):
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )

        # Yield text blocks as they appear
        for block in response.content:
            if block.type == "text":
                yield block.text

        if response.stop_reason == "end_turn":
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    # Show the SQL steps in the UI
                    query_type = "scenario" if block.name == "analyse_scenario" else "history" if block.name == "query_promotion_history" else "account"
                    yield f"\n\n```sql\n"
                    for step in _fake_sql_steps(query_type):
                        yield f"-- {step}\n"
                    yield "```\n\n"

                    result = _execute_tool(block.name, block.input, promos, baselines, lift_model, cann_model)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

            messages = messages + [
                {"role": "assistant", "content": response.content},
                {"role": "user", "content": tool_results},
            ]
        else:
            break
