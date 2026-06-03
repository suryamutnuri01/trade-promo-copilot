"""Core P&L mechanics for trade promotion analysis."""

from __future__ import annotations


def calculate_promo_economics(
    baseline_units_per_week: int,
    baseline_rrp: float,
    baseline_cost: float,
    promo_price: float,
    lift_pct: float,
    trade_funding_pct: float,
    duration_weeks: int,
    cannibalized_units_per_week: int = 0,
    companion_margin_per_unit: float = 0.0,
) -> dict:
    """Return full manufacturer P&L impact of a promotion vs. the counterfactual (no promo)."""
    baseline_margin_pu = baseline_rrp - baseline_cost
    promo_margin_pu = promo_price - baseline_cost

    promo_units_pw = baseline_units_per_week * (1 + lift_pct)
    promo_units_total = promo_units_pw * duration_weeks
    baseline_units_total = baseline_units_per_week * duration_weeks
    incremental_units = promo_units_total - baseline_units_total

    counterfactual_revenue = baseline_units_total * baseline_rrp
    counterfactual_margin = baseline_units_total * baseline_margin_pu

    promo_revenue = promo_units_total * promo_price
    promo_gross_margin = promo_units_total * promo_margin_pu

    trade_investment = promo_revenue * trade_funding_pct
    promo_net_margin = promo_gross_margin - trade_investment

    incremental_revenue = promo_revenue - counterfactual_revenue
    incremental_margin = promo_net_margin - counterfactual_margin

    cann_margin_loss = cannibalized_units_per_week * companion_margin_per_unit * duration_weeks
    total_net_impact = incremental_margin - cann_margin_loss

    roi = total_net_impact / trade_investment if trade_investment > 0 else 0.0
    promo_depth_pct = ((baseline_rrp - promo_price) / baseline_rrp) * 100 if baseline_rrp > 0 else 0.0

    return {
        "promo_units_per_week": round(promo_units_pw),
        "incremental_units": round(incremental_units),
        "promo_depth_pct": round(promo_depth_pct, 1),
        "incremental_revenue": round(incremental_revenue, 0),
        "incremental_gross_margin": round(incremental_margin + cann_margin_loss, 0),
        "trade_investment": round(trade_investment, 0),
        "cann_margin_loss": round(cann_margin_loss, 0),
        "total_net_impact": round(total_net_impact, 0),
        "roi_pct": round(roi * 100, 1),
        "recommendation": _recommendation(roi, total_net_impact),
        # Waterfall breakdown for chart
        "waterfall": [
            {"label": "Incremental gross margin", "value": round(incremental_margin + cann_margin_loss, 0)},
            {"label": "Trade funding cost", "value": round(-trade_investment, 0)},
            {"label": "Cannibalization loss", "value": round(-cann_margin_loss, 0)},
            {"label": "Net P&L impact", "value": round(total_net_impact, 0)},
        ],
    }


def _recommendation(roi: float, net_impact: float) -> dict:
    if roi > 0.15:
        return {
            "verdict": "GO",
            "color": "#00A878",
            "emoji": "✅",
            "rationale": "Strong positive ROI. Proceed with event as planned.",
        }
    if roi > 0.0:
        return {
            "verdict": "CONDITIONAL",
            "color": "#FFB800",
            "emoji": "⚠️",
            "rationale": "Marginal ROI. Proceed only if this supports broader strategic objectives (e.g. trial, distribution).",
        }
    if roi > -0.10:
        return {
            "verdict": "CONDITIONAL",
            "color": "#FFB800",
            "emoji": "⚠️",
            "rationale": "Negative ROI. Renegotiate funding rate down by ≥3pp, or switch mechanic to Feature+Display.",
        }
    return {
        "verdict": "NO-GO",
        "color": "#FF3621",
        "emoji": "🚫",
        "rationale": "Significant value destruction. Do not proceed. Consider a different promo type or timing.",
    }
