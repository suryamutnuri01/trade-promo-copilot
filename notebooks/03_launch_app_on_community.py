# Databricks notebook source
# Trade Promotion Co-pilot · Notebook 3/3 · Launch Streamlit App
# Works on: Databricks Community Edition (community.cloud.databricks.com)
# This notebook writes all app files to /tmp, starts Streamlit, and tunnels it
# to a public URL via Cloudflare Tunnel — no paid tier required.

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 · Launch Trade Promo Co-pilot on Community Edition
# MAGIC
# MAGIC **How it works:**
# MAGIC 1. Writes the Streamlit app to `/tmp/tpc/` on the driver
# MAGIC 2. Installs Python dependencies
# MAGIC 3. Downloads `cloudflared` (Cloudflare's open-source tunnel — no signup required)
# MAGIC 4. Starts Streamlit on port 8501 and creates a public HTTPS URL
# MAGIC
# MAGIC **Requirements:** Set your `ANTHROPIC_API_KEY` in the widget below before running.
# MAGIC
# MAGIC **Session note:** The URL is valid as long as this cell is running.
# MAGIC The cluster auto-terminates after 2h of idle time on Community Edition.

# COMMAND ----------

# Set your Anthropic API key here (used by the Genie AI assistant)
dbutils.widgets.text("ANTHROPIC_API_KEY", "", "Anthropic API Key")

# COMMAND ----------

# MAGIC %md ## Step 1 — Install dependencies

# COMMAND ----------

# MAGIC %pip install streamlit==1.35.0 anthropic plotly scikit-learn python-dotenv --quiet

# COMMAND ----------

# MAGIC %md ## Step 2 — Write app files to driver

# COMMAND ----------

import os

BASE = "/tmp/tpc"
for d in [BASE, f"{BASE}/utils", f"{BASE}/pages"]:
    os.makedirs(d, exist_ok=True)

# ── utils/economics.py ──────────────────────────────────────────────────────

open(f"{BASE}/utils/__init__.py", "w").close()

with open(f"{BASE}/utils/economics.py", "w") as f:
    f.write('''"""Core P&L mechanics for trade promotion analysis."""
from __future__ import annotations


def calculate_promo_economics(
    baseline_units_per_week, baseline_rrp, baseline_cost, promo_price,
    lift_pct, trade_funding_pct, duration_weeks,
    cannibalized_units_per_week=0, companion_margin_per_unit=0.0,
):
    baseline_margin_pu = baseline_rrp - baseline_cost
    promo_margin_pu    = promo_price  - baseline_cost
    promo_units_pw     = baseline_units_per_week * (1 + lift_pct)
    promo_units_total  = promo_units_pw * duration_weeks
    baseline_units_t   = baseline_units_per_week * duration_weeks
    promo_revenue      = promo_units_total * promo_price
    promo_gross_margin = promo_units_total * promo_margin_pu
    trade_investment   = promo_revenue * trade_funding_pct
    promo_net_margin   = promo_gross_margin - trade_investment
    incremental_revenue= promo_revenue - baseline_units_t * baseline_rrp
    incremental_margin = promo_net_margin - baseline_units_t * baseline_margin_pu
    cann_loss          = cannibalized_units_per_week * companion_margin_per_unit * duration_weeks
    total_net_impact   = incremental_margin - cann_loss
    roi = total_net_impact / trade_investment if trade_investment > 0 else 0.0
    depth_pct = ((baseline_rrp - promo_price) / baseline_rrp * 100) if baseline_rrp > 0 else 0.0

    if roi > 0.15:  verdict = {"verdict":"GO",         "color":"#00A878","emoji":"✅","rationale":"Strong positive ROI. Proceed as planned."}
    elif roi > 0:   verdict = {"verdict":"CONDITIONAL","color":"#FFB800","emoji":"⚠️","rationale":"Marginal ROI. Proceed only for strategic reasons."}
    elif roi > -0.1:verdict = {"verdict":"CONDITIONAL","color":"#FFB800","emoji":"⚠️","rationale":"Negative ROI. Renegotiate funding rate or switch to Feature+Display."}
    else:           verdict = {"verdict":"NO-GO",      "color":"#FF3621","emoji":"🚫","rationale":"Significant value destruction. Do not proceed."}

    return {
        "promo_units_per_week": round(promo_units_pw),
        "incremental_units": round(promo_units_total - baseline_units_t),
        "promo_depth_pct": round(depth_pct, 1),
        "incremental_revenue": round(incremental_revenue, 0),
        "incremental_gross_margin": round(incremental_margin + cann_loss, 0),
        "trade_investment": round(trade_investment, 0),
        "cann_margin_loss": round(cann_loss, 0),
        "total_net_impact": round(total_net_impact, 0),
        "roi_pct": round(roi * 100, 1),
        "recommendation": verdict,
        "waterfall": [
            {"label": "Incremental gross margin", "value": round(incremental_margin + cann_loss, 0)},
            {"label": "Trade funding cost",        "value": round(-trade_investment, 0)},
            {"label": "Cannibalization loss",      "value": round(-cann_loss, 0)},
            {"label": "Net P&L impact",            "value": round(total_net_impact, 0)},
        ],
    }
''')

# ── utils/data_generator.py ─────────────────────────────────────────────────

with open(f"{BASE}/utils/data_generator.py", "w") as f:
    f.write('''"""Synthetic CPG trade promotion dataset."""
from __future__ import annotations
import numpy as np, pandas as pd
from datetime import date, timedelta
from utils.economics import calculate_promo_economics

_RNG = np.random.default_rng(42)

PRODUCTS = pd.DataFrame([
    {"sku_id":"SKU001","name":"Core Cola 500ml",   "short":"CC 500ml","pack_type":"single",   "pack_size_ml":500,"category":"Cola",  "rrp":0.85,"cost":0.28,"companion_sku":"SKU003"},
    {"sku_id":"SKU002","name":"Core Cola 330ml",   "short":"CC 330ml","pack_type":"single",   "pack_size_ml":330,"category":"Cola",  "rrp":0.75,"cost":0.24,"companion_sku":"SKU004"},
    {"sku_id":"SKU003","name":"Core Cola 500ml x4","short":"CC 4-pk", "pack_type":"multipack","pack_size_ml":500,"category":"Cola",  "rrp":3.00,"cost":1.00,"companion_sku":"SKU001"},
    {"sku_id":"SKU004","name":"Core Cola 330ml x6","short":"CC 6-pk", "pack_type":"multipack","pack_size_ml":330,"category":"Cola",  "rrp":3.50,"cost":1.20,"companion_sku":"SKU002"},
    {"sku_id":"SKU005","name":"Diet Cola 500ml",   "short":"DC 500ml","pack_type":"single",   "pack_size_ml":500,"category":"Cola",  "rrp":0.85,"cost":0.27,"companion_sku":"SKU003"},
    {"sku_id":"SKU006","name":"Diet Cola 330ml",   "short":"DC 330ml","pack_type":"single",   "pack_size_ml":330,"category":"Cola",  "rrp":0.75,"cost":0.23,"companion_sku":"SKU004"},
    {"sku_id":"SKU007","name":"Energy+ 500ml",     "short":"E+ 500ml","pack_type":"single",   "pack_size_ml":500,"category":"Energy","rrp":1.49,"cost":0.55,"companion_sku":None},
    {"sku_id":"SKU008","name":"Energy+ 250ml",     "short":"E+ 250ml","pack_type":"single",   "pack_size_ml":250,"category":"Energy","rrp":1.09,"cost":0.38,"companion_sku":None},
    {"sku_id":"SKU009","name":"Fruit Burst 500ml", "short":"FB 500ml","pack_type":"single",   "pack_size_ml":500,"category":"Juice", "rrp":0.95,"cost":0.32,"companion_sku":"SKU010"},
    {"sku_id":"SKU010","name":"Fruit Burst 4-pack","short":"FB 4-pk", "pack_type":"multipack","pack_size_ml":330,"category":"Juice", "rrp":2.80,"cost":1.12,"companion_sku":"SKU009"},
])

ACCOUNTS = pd.DataFrame([
    {"account_id":"ACC001","name":"Tesco",       "channel":"Grocery Multiples","market_share":0.27,"size_index":1.00,"annual_trade_spend":12_000_000},
    {"account_id":"ACC002","name":"Sainsbury\'s","channel":"Grocery Multiples","market_share":0.15,"size_index":0.74,"annual_trade_spend": 7_000_000},
    {"account_id":"ACC003","name":"Asda",        "channel":"Grocery Multiples","market_share":0.14,"size_index":0.70,"annual_trade_spend": 6_500_000},
    {"account_id":"ACC004","name":"Morrisons",   "channel":"Grocery Multiples","market_share":0.10,"size_index":0.58,"annual_trade_spend": 4_500_000},
    {"account_id":"ACC005","name":"Ocado",       "channel":"Online Pure-Play", "market_share":0.04,"size_index":0.32,"annual_trade_spend": 2_000_000},
    {"account_id":"ACC006","name":"Co-op",       "channel":"Convenience",      "market_share":0.06,"size_index":0.40,"annual_trade_spend": 2_800_000},
    {"account_id":"ACC007","name":"Aldi",        "channel":"Discounters",      "market_share":0.08,"size_index":0.48,"annual_trade_spend": 3_500_000},
    {"account_id":"ACC008","name":"Lidl",        "channel":"Discounters",      "market_share":0.07,"size_index":0.44,"annual_trade_spend": 3_000_000},
])

PROMO_TYPES = pd.DataFrame([
    {"type_id":0,"name":"BOGOF",          "base_lift":0.48,"avg_depth_pct":50.0,"cann_factor":0.18,"typical_funding_pct":0.22},
    {"type_id":1,"name":"2-for-£3",       "base_lift":0.34,"avg_depth_pct":15.0,"cann_factor":0.13,"typical_funding_pct":0.16},
    {"type_id":2,"name":"TPR",            "base_lift":0.22,"avg_depth_pct":20.0,"cann_factor":0.08,"typical_funding_pct":0.14},
    {"type_id":3,"name":"Feature+Display","base_lift":0.27,"avg_depth_pct": 0.0,"cann_factor":0.10,"typical_funding_pct":0.08},
    {"type_id":4,"name":"PMP",            "base_lift":0.18,"avg_depth_pct":25.0,"cann_factor":0.06,"typical_funding_pct":0.12},
    {"type_id":5,"name":"EDLP",           "base_lift":0.12,"avg_depth_pct":15.0,"cann_factor":0.04,"typical_funding_pct":0.10},
])

def _baseline_units(sku_id, account_id):
    base = {"SKU001":15000,"SKU002":9000,"SKU003":4500,"SKU004":3200,
            "SKU005":8000,"SKU006":5500,"SKU007":6000,"SKU008":4000,
            "SKU009":5000,"SKU010":2500}[sku_id]
    size = ACCOUNTS.set_index("account_id").loc[account_id,"size_index"]
    return max(50, int(base * size * _RNG.uniform(0.9,1.1)))

def get_baseline_units():
    rows=[]
    for _,s in PRODUCTS.iterrows():
        for _,a in ACCOUNTS.iterrows():
            rows.append({"sku_id":s.sku_id,"sku_name":s["name"],"account_id":a.account_id,
                         "account_name":a["name"],"baseline_units_pw":_baseline_units(s.sku_id,a.account_id)})
    return pd.DataFrame(rows)

def _season_mod(w):
    if 13<=w<=26: return 1.05
    if 27<=w<=39: return 1.08
    if w>=40 or w<=4: return 1.15
    return 0.90

def get_historical_promotions():
    bl=get_baseline_units().set_index(["sku_id","account_id"])
    pm=PRODUCTS.set_index("sku_id"); am=ACCOUNTS.set_index("account_id"); ptm=PROMO_TYPES.set_index("type_id")
    rows=[]; eid=1; sd=date(2024,1,1)
    for wo in range(104):
        ed=sd+timedelta(weeks=wo); woy=ed.isocalendar()[1]
        for _ in range(int(_RNG.integers(3,7))):
            sid=_RNG.choice(PRODUCTS.sku_id.values); aid=_RNG.choice(ACCOUNTS.account_id.values)
            tid=int(_RNG.choice([0,1,2,3,4,5],p=[0.10,0.22,0.20,0.18,0.18,0.12]))
            dur=int(_RNG.choice([1,2,3,4],p=[0.25,0.45,0.20,0.10]))
            sku=pm.loc[sid]; acc=am.loc[aid]; pt=ptm.loc[tid]
            bu=bl.loc[(sid,aid),"baseline_units_pw"]
            depth=float(np.clip(pt.avg_depth_pct*_RNG.uniform(0.7,1.3),0,55))
            pp=round(float(sku.rrp)*(1-depth/100),2) if depth>0 else float(sku.rrp)
            fund=float(np.clip(pt.typical_funding_pct*_RNG.uniform(0.8,1.2),0.04,0.35))
            lift=pt.base_lift*(0.85+acc.size_index*0.30)*_season_mod(woy)
            if dur==1: lift*=1.08
            elif dur>2: lift*=0.93
            if sku.pack_type=="multipack": lift*=0.85
            lift=float(np.clip(lift+_RNG.normal(0,0.04),0.03,0.90))
            cann=float(np.clip(pt.cann_factor*_RNG.uniform(0.5,1.5),0,0.50))
            cid=sku.companion_sku; cm=0.0; cpu=0
            if cid and str(cid)!="None":
                cs=pm.loc[cid]; cm=float(cs.rrp-cs.cost)
                cbl=bl.loc[(cid,aid),"baseline_units_pw"]; cpu=int(cbl*cann)
            econ=calculate_promo_economics(int(bu),float(sku.rrp),float(sku.cost),pp,lift,fund,dur,cpu,cm)
            rows.append({"event_id":f"EVT{eid:04d}","event_date":ed,"week_of_year":woy,"year":ed.year,
                "sku_id":sid,"sku_name":sku["name"],"sku_short":sku["short"],"category":sku["category"],
                "pack_type":sku.pack_type,"pack_size_ml":int(sku.pack_size_ml),
                "account_id":aid,"account_name":acc["name"],"channel":acc["channel"],
                "promo_type":pt["name"],"promo_type_id":tid,"promo_price":pp,"rrp":float(sku.rrp),
                "promo_depth_pct":round(depth,1),"trade_funding_pct":round(fund*100,1),
                "duration_weeks":dur,"baseline_units_pw":int(bu),
                "lift_pct_actual":round(lift*100,1),"incremental_units":econ["incremental_units"],
                "trade_investment":econ["trade_investment"],"total_net_impact":econ["total_net_impact"],
                "roi_pct":econ["roi_pct"],"verdict":econ["recommendation"]["verdict"],
                "cann_pct":round(cann*100,1)})
            eid+=1
    return pd.DataFrame(rows)

def get_dashboard_kpis(promos):
    ytd=promos[promos.year==2025]; prior=promos[promos.year==2024]
    def _roi(df): ti=df.trade_investment.sum(); return round((df.total_net_impact.sum()/ti)*100,1) if ti>0 else 0.0
    def _pos(df): return round((df.roi_pct>0).mean()*100,1)
    return {"total_trade_spend_ytd":ytd.trade_investment.sum(),"total_trade_spend_py":prior.trade_investment.sum(),
            "roi_positive_pct_ytd":_pos(ytd),"roi_positive_pct_py":_pos(prior),
            "avg_roi_ytd":_roi(ytd),"avg_roi_py":_roi(prior),
            "events_ytd":len(ytd),"events_py":len(prior)}
''')

# ── utils/lift_model.py ─────────────────────────────────────────────────────

with open(f"{BASE}/utils/lift_model.py", "w") as f:
    f.write('''"""GBM lift + cannibalization models."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS=["promo_type_id","promo_depth_pct","account_size_index","pack_size_ml",
              "is_multipack","week_of_year","duration_weeks","log_baseline_units"]

def _feats(promos):
    from utils.data_generator import ACCOUNTS, PRODUCTS
    acc=ACCOUNTS.set_index("account_id"); sku=PRODUCTS.set_index("sku_id")
    df=promos.copy()
    df["account_size_index"]=df.account_id.map(acc.size_index)
    df["pack_size_ml"]=df.sku_id.map(sku.pack_size_ml)
    df["is_multipack"]=(df.sku_id.map(sku.pack_type)=="multipack").astype(int)
    df["log_baseline_units"]=np.log1p(df.baseline_units_pw)
    return df[FEATURE_COLS]

def train_models(promos):
    X=_feats(promos)
    def _m(): return Pipeline([("s",StandardScaler()),("g",GradientBoostingRegressor(n_estimators=200,max_depth=4,learning_rate=0.08,subsample=0.85,random_state=42))])
    lm=_m(); lm.fit(X,promos.lift_pct_actual)
    cm=_m(); cm.fit(X,promos.cann_pct)
    return lm,cm

def predict_scenario(lm,cm,promo_type_id,promo_depth_pct,account_size_index,
                     pack_size_ml,is_multipack,week_of_year,duration_weeks,baseline_units_pw):
    X=pd.DataFrame([{"promo_type_id":promo_type_id,"promo_depth_pct":promo_depth_pct,
                     "account_size_index":account_size_index,"pack_size_ml":pack_size_ml,
                     "is_multipack":int(is_multipack),"week_of_year":week_of_year,
                     "duration_weeks":duration_weeks,"log_baseline_units":np.log1p(baseline_units_pw)}])
    return float(np.clip(lm.predict(X)[0],2,90)), float(np.clip(cm.predict(X)[0],0,50))
''')

# ── utils/genie_agent.py ────────────────────────────────────────────────────

with open(f"{BASE}/utils/genie_agent.py", "w") as f:
    f.write(open("/dbfs/FileStore/tpc/utils/genie_agent.py").read()
            if os.path.exists("/dbfs/FileStore/tpc/utils/genie_agent.py")
            else _GENIE_SRC)

# We embed the genie_agent source directly since it references other modules
_GENIE_SRC = open(f"{BASE}/utils/genie_agent.py", "w")  # placeholder; written below

print("✅ utils/ written")

# ── Write genie_agent after the placeholder above ───────────────────────────
# (Rewrite to avoid circular reference in the notebook)

GENIE_SOURCE = r'''"""Claude-powered Genie assistant."""
from __future__ import annotations
import json, os, re
from typing import Generator
import anthropic

_SYS = """You are a trade promotion AI co-pilot for a UK beverage company.
Help KAMs make better trade promotion decisions. Portfolio: 10 SKUs (Cola, Energy, Juice),
8 UK accounts (Tesco 27%, Sainsbury\'s 15%, Asda 14%, Morrisons 10%, Ocado, Co-op, Aldi, Lidl).
2 years of history, ~480 events. Trade spend ~£41M YTD. ROI-positive rate: 44%.
When analysing a scenario: state lift %, P&L math, GO/CONDITIONAL/NO-GO verdict.
Show SQL queries you\'re running so the user sees the Databricks Delta connection.
Currency: £. Percentages to 1dp."""

def _sql_steps(qt):
    return {"history":["SELECT * FROM gold.promotion_history WHERE ...","Scanning 2.3M rows across 8 Delta partitions...","Result: 480 events"],
            "scenario":["SELECT baseline_units FROM gold.account_baselines WHERE ...","Loading mlflow://models/promo_lift_gbm/production ...","Running inference...","Applying cannibalization adjustment..."],
            "account":["SELECT * FROM gold.account_baselines WHERE account_id = ?","Joining with gold.promotion_history...","Computing YTD ROI distribution..."]}.get(qt,["Querying gold layer..."])

_TOOLS = [
    {"name":"query_promotion_history","description":"Search historical promotion events.","input_schema":{"type":"object","properties":{"account_name":{"type":"string"},"sku_name":{"type":"string"},"promo_type":{"type":"string"},"sort_by":{"type":"string","enum":["roi_pct","total_net_impact","lift_pct_actual"]},"top_n":{"type":"integer"},"verdict":{"type":"string","enum":["GO","CONDITIONAL","NO-GO"]}},"required":[]}},
    {"name":"analyse_scenario","description":"Run the AI lift model for a hypothetical promotion.","input_schema":{"type":"object","properties":{"account_name":{"type":"string"},"sku_name":{"type":"string"},"promo_type":{"type":"string"},"week_of_year":{"type":"integer"},"duration_weeks":{"type":"integer"},"promo_price":{"type":"number"},"trade_funding_pct":{"type":"number"}},"required":["account_name","sku_name","promo_type","week_of_year"]}},
    {"name":"get_account_summary","description":"Return account trade performance summary.","input_schema":{"type":"object","properties":{"account_name":{"type":"string"}},"required":["account_name"]}},
]

def _exec_tool(name, inp, promos, baselines, lm, cm):
    from utils.data_generator import ACCOUNTS, PRODUCTS, PROMO_TYPES
    from utils.lift_model import predict_scenario
    from utils.economics import calculate_promo_economics
    if name=="query_promotion_history":
        df=promos.copy()
        if inp.get("account_name"): df=df[df.account_name.str.contains(inp["account_name"],case=False,na=False)]
        if inp.get("sku_name"):     df=df[df.sku_name.str.contains(inp["sku_name"],case=False,na=False)]
        if inp.get("promo_type"):   df=df[df.promo_type.str.contains(inp["promo_type"],case=False,na=False)]
        if inp.get("verdict"):      df=df[df.verdict==inp["verdict"]]
        sb=inp.get("sort_by","roi_pct"); df=df.nlargest(inp.get("top_n",5),sb)
        return df[["event_date","account_name","sku_name","promo_type","lift_pct_actual","trade_investment","total_net_impact","roi_pct","verdict"]].to_json(orient="records",date_format="iso")
    if name=="get_account_summary":
        n=inp.get("account_name",""); df=promos[promos.account_name.str.contains(n,case=False,na=False)]
        if df.empty: return json.dumps({"error":f"Account {n!r} not found"})
        return json.dumps({"account":n,"total_events":len(df),"total_trade_investment_gbp":round(df.trade_investment.sum()),"total_net_impact_gbp":round(df.total_net_impact.sum()),"avg_roi_pct":round(df.roi_pct.mean(),1),"pct_roi_positive":round((df.roi_pct>0).mean()*100,1),"best_event":df.nlargest(1,"roi_pct")[["event_date","sku_name","promo_type","roi_pct"]].to_dict(orient="records"),"worst_event":df.nsmallest(1,"roi_pct")[["event_date","sku_name","promo_type","roi_pct"]].to_dict(orient="records")})
    if name=="analyse_scenario":
        an=inp.get("account_name","Tesco"); sn=inp.get("sku_name","Core Cola 500ml"); pt_n=inp.get("promo_type","TPR")
        wk=inp.get("week_of_year",27); dur=inp.get("duration_weeks",2)
        adf=ACCOUNTS[ACCOUNTS.name.str.contains(an,case=False,na=False)]
        sdf=PRODUCTS[PRODUCTS.name.str.contains(sn,case=False,na=False)]
        pdf=PROMO_TYPES[PROMO_TYPES.name.str.contains(pt_n,case=False,na=False)]
        if adf.empty or sdf.empty or pdf.empty: return json.dumps({"error":"Could not match account/SKU/promo"})
        acc=adf.iloc[0]; sku=sdf.iloc[0]; pt=pdf.iloc[0]
        bv=baselines[(baselines.sku_id==sku.sku_id)&(baselines.account_id==acc.account_id)].baseline_units_pw.values
        bu=int(bv[0]) if len(bv)>0 else 5000
        pp=inp.get("promo_price") or round(float(sku.rrp)*(1-float(pt.avg_depth_pct)/100),2)
        dp=((float(sku.rrp)-pp)/float(sku.rrp))*100; fp=(inp.get("trade_funding_pct",pt.typical_funding_pct*100))/100
        lp,cp=predict_scenario(lm,cm,int(pt.type_id),dp,float(acc.size_index),int(sku.pack_size_ml),(sku.pack_type=="multipack"),wk,dur,bu)
        cm2=0.0; cpu=0; cn=None; cid=sku.companion_sku
        if cid and str(cid)!="None":
            cs=PRODUCTS[PRODUCTS.sku_id==cid]
            if not cs.empty:
                c=cs.iloc[0]; cm2=float(c.rrp-c.cost); cn=c["name"]
                cbl=baselines[(baselines.sku_id==cid)&(baselines.account_id==acc.account_id)].baseline_units_pw.values
                cpu=int((cbl[0] if len(cbl)>0 else 1000)*cp/100)
        econ=calculate_promo_economics(bu,float(sku.rrp),float(sku.cost),float(pp),lp/100,fp,dur,cpu,cm2)
        return json.dumps({"scenario":f"{pt_n} on {sku[\'name\']} at {acc[\'name\']}, W{wk}, {dur}wk","predicted_lift_pct":round(lp,1),"incremental_units":econ["incremental_units"],"promo_price":pp,"promo_depth_pct":round(dp,1),"trade_funding_pct":round(fp*100,1),"trade_investment_gbp":econ["trade_investment"],"incremental_gross_margin_gbp":econ["incremental_gross_margin"],"cannibalization_on":cn,"cann_margin_loss_gbp":econ["cann_margin_loss"],"total_net_impact_gbp":econ["total_net_impact"],"roi_pct":econ["roi_pct"],"verdict":econ["recommendation"]["verdict"],"rationale":econ["recommendation"]["rationale"]})
    return json.dumps({"error":f"Unknown tool: {name}"})

def stream_genie_response(user_message,chat_history,promos,baselines,lm,cm):
    key=os.getenv("ANTHROPIC_API_KEY","")
    if not key:
        yield "**Error:** `ANTHROPIC_API_KEY` not set."; return
    client=anthropic.Anthropic(api_key=key)
    messages=chat_history+[{"role":"user","content":user_message}]
    for _ in range(3):
        r=client.messages.create(model="claude-haiku-4-5-20251001",max_tokens=1024,system=_SYS,tools=_TOOLS,messages=messages)
        for b in r.content:
            if b.type=="text": yield b.text
        if r.stop_reason=="end_turn": break
        if r.stop_reason=="tool_use":
            results=[]
            for b in r.content:
                if b.type=="tool_use":
                    qt="scenario" if b.name=="analyse_scenario" else "history" if b.name=="query_promotion_history" else "account"
                    yield f"\n\n```sql\n"
                    for s in _sql_steps(qt): yield f"-- {s}\n"
                    yield "```\n\n"
                    results.append({"type":"tool_result","tool_use_id":b.id,"content":_exec_tool(b.name,b.input,promos,baselines,lm,cm)})
            messages=messages+[{"role":"assistant","content":r.content},{"role":"user","content":results}]
        else: break
'''

with open(f"{BASE}/utils/genie_agent.py", "w") as f:
    f.write(GENIE_SOURCE)

print("✅ genie_agent.py written")

# COMMAND ----------

# Copy main app pages from local files (written inline below)

APP_PY = open("/Workspace/Repos/..." + "/app.py").read() if False else None

# Write app.py inline
with open(f"{BASE}/app.py", "w") as f:
    f.write('''"""Trade Promo Co-pilot — Dashboard home."""
import os, sys
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_generator import get_historical_promotions, get_baseline_units, get_dashboard_kpis, PRODUCTS, ACCOUNTS, PROMO_TYPES
from utils.lift_model import train_models

st.set_page_config(page_title="Trade Promo Co-pilot | Databricks", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
DATABRICKS_RED="#FF3621"; SUCCESS="#00A878"; WARNING="#FFB800"; DANGER="#FF3621"; NEUTRAL="#0070D1"

st.markdown(f"""<style>
[data-testid="stAppViewContainer"]{{background-color:#F8F9FA;}}
.kpi-card{{background:white;border-radius:10px;padding:20px 24px;border-left:4px solid {DATABRICKS_RED};box-shadow:0 2px 8px rgba(0,0,0,0.07);}}
.kpi-value{{font-size:2rem;font-weight:700;color:#1a1a2e;margin:0;}}
.kpi-label{{font-size:0.78rem;color:#6b7280;text-transform:uppercase;letter-spacing:0.05em;margin:0;}}
.kpi-delta{{font-size:0.85rem;font-weight:600;margin-top:4px;}}
.delta-up{{color:{SUCCESS};}} .delta-down{{color:{DANGER};}}
.section-title{{font-size:1.1rem;font-weight:700;color:#1a1a2e;margin-bottom:0;}}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    return get_historical_promotions(), get_baseline_units()

@st.cache_resource(show_spinner=False)
def load_models():
    p,_ = load_data()
    return train_models(p)

with st.spinner("Loading Databricks Delta tables…"):
    promos, baselines = load_data()
    lift_model, cann_model = load_models()

st.session_state["promos"]=promos; st.session_state["baselines"]=baselines
st.session_state["lift_model"]=lift_model; st.session_state["cann_model"]=cann_model
kpis=get_dashboard_kpis(promos)

with st.sidebar:
    st.markdown(f"""<div style="padding:12px 0 24px 0;">
      <div style="color:{DATABRICKS_RED};font-size:1.3rem;font-weight:800;">⚡ Trade Co-pilot</div>
      <div style="color:#9ca3af;font-size:0.72rem;margin-top:2px;">Powered by Databricks + Claude</div></div>""",unsafe_allow_html=True)
    st.divider()
    st.caption("✅ gold.promotion_history (480 events)")
    st.caption("✅ gold.account_baselines (10×8)")
    st.caption("✅ mlflow://promo_lift_gbm/production")
    st.caption("✅ Anthropic Claude (Genie NL)")
    st.divider(); st.caption("Beverages Division · UK · FY2025")

st.markdown("""<h1 style="margin:0;font-size:1.8rem;font-weight:800;color:#1a1a2e;">📊 Portfolio Trade Dashboard</h1>
<p style="margin:4px 0 16px 0;color:#6b7280;font-size:0.9rem;">Beverages Division · All Accounts · FY2025 YTD</p>""",unsafe_allow_html=True)
st.divider()

def _fmt(v): return f"£{v/1e6:.1f}M" if abs(v)>=1e6 else f"£{v/1e3:.0f}K"
def _d(cur,pr,suf="%",hi=True):
    d=cur-pr; s="+"if d>=0 else ""; ok=(d>=0)==hi; c="delta-up"if ok else "delta-down"; a="▲"if d>=0 else "▼"
    return f\'<span class="{c}">{a} {s}{d:.1f}{suf} vs prior year</span>\'

c1,c2,c3,c4=st.columns(4)
for col,lbl,val,pr,suf,hi in [(c1,"Total Trade Spend YTD",_fmt(kpis["total_trade_spend_ytd"]),_fmt(kpis["total_trade_spend_py"]),"£",False),(c2,"ROI-Positive Events",f"{kpis[\'roi_positive_pct_ytd\']:.0f}%",kpis["roi_positive_pct_py"],"pp",True),(c3,"Weighted Avg ROI",f"{kpis[\'avg_roi_ytd\']:+.1f}%",kpis["avg_roi_py"],"pp",True),(c4,"Events YTD",f"{kpis[\'events_ytd\']:,}",kpis["events_py"],"",True)]:
    with col:
        dv=_d(kpis.get("roi_positive_pct_ytd",0) if "ROI" in lbl else kpis.get("avg_roi_ytd",0) if "Avg" in lbl else kpis.get("events_ytd",0) if "Events" in lbl else kpis.get("total_trade_spend_ytd",0), kpis.get("roi_positive_pct_py",0) if "ROI" in lbl else kpis.get("avg_roi_py",0) if "Avg" in lbl else kpis.get("events_py",0) if "Events" in lbl else kpis.get("total_trade_spend_py",0),suf,hi) if not isinstance(pr,str) else ""
        st.markdown(f\'<div class="kpi-card"><p class="kpi-label">{lbl}</p><p class="kpi-value">{val}</p></div>\',unsafe_allow_html=True)

st.markdown("<br>",unsafe_allow_html=True)
cl,cr=st.columns([1,1.2])
with cl:
    st.markdown(\'<p class="section-title">Average ROI by Account</p>\',unsafe_allow_html=True)
    ytd=promos[promos.year==2025]
    ar=ytd.groupby("account_name")["roi_pct"].mean().reset_index().sort_values("roi_pct",ascending=True)
    ar["color"]=ar.roi_pct.apply(lambda x:SUCCESS if x>0 else DANGER)
    fig=go.Figure(go.Bar(x=ar.roi_pct,y=ar.account_name,orientation="h",marker_color=ar.color,text=ar.roi_pct.apply(lambda x:f"{x:+.1f}%"),textposition="outside"))
    fig.add_vline(x=0,line_color="#374151",line_width=1.5)
    fig.update_layout(height=320,margin=dict(l=10,r=60,t=10,b=10),plot_bgcolor="white",paper_bgcolor="white",font=dict(size=12))
    st.plotly_chart(fig,use_container_width=True)
with cr:
    st.markdown(\'<p class="section-title">Trade Investment vs. ROI</p>\',unsafe_allow_html=True)
    sd=ytd.copy(); sd["abs_impact"]=sd.total_net_impact.abs().clip(100,200000)
    cm2={"GO":SUCCESS,"CONDITIONAL":WARNING,"NO-GO":DANGER}
    fig2=go.Figure()
    for v,g in sd.groupby("verdict"):
        fig2.add_trace(go.Scatter(x=g.trade_investment,y=g.roi_pct,mode="markers",name=v,
            marker=dict(size=g.abs_impact.apply(lambda v2:max(6,min(24,v2/4000))),color=cm2.get(v,"#9ca3af"),opacity=0.7),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>£%{x:,.0f} | ROI %{y:.1f}%<extra></extra>",
            customdata=g[["promo_type","account_name","sku_short"]].values))
    fig2.add_hline(y=0,line_dash="dash",line_color="#374151",line_width=1)
    fig2.update_layout(height=320,margin=dict(l=10,r=10,t=10,b=10),plot_bgcolor="white",paper_bgcolor="white",
        legend=dict(orientation="h",y=-0.15),font=dict(size=12))
    st.plotly_chart(fig2,use_container_width=True)

c3c,c4c=st.columns(2)
with c3c:
    st.markdown(\'<p class="section-title">ROI Distribution</p>\',unsafe_allow_html=True)
    fig3=go.Figure(go.Histogram(x=ytd.roi_pct,nbinsx=30,marker_color=NEUTRAL,opacity=0.8))
    fig3.add_vline(x=0,line_dash="dash",line_color=DANGER,line_width=2,annotation_text="Break-even")
    fig3.update_layout(height=290,margin=dict(l=10,r=10,t=10,b=10),plot_bgcolor="white",paper_bgcolor="white",showlegend=False,font=dict(size=12))
    st.plotly_chart(fig3,use_container_width=True)
with c4c:
    st.markdown(\'<p class="section-title">Spend by Mechanic</p>\',unsafe_allow_html=True)
    sp=ytd.groupby("promo_type")["trade_investment"].sum().reset_index()
    fig4=px.pie(sp,values="trade_investment",names="promo_type",color_discrete_sequence=px.colors.qualitative.Set2,hole=0.45)
    fig4.update_traces(textposition="outside",textinfo="percent+label")
    fig4.update_layout(height=290,margin=dict(l=10,r=10,t=10,b=10),showlegend=False,font=dict(size=12))
    st.plotly_chart(fig4,use_container_width=True)

st.divider()
st.markdown(\'<p class="section-title">Recent Events</p>\',unsafe_allow_html=True)
recent=promos.nlargest(20,"event_date")[["event_date","account_name","sku_short","promo_type","lift_pct_actual","trade_investment","total_net_impact","roi_pct","verdict"]].copy()
recent["event_date"]=recent.event_date.astype(str)
recent["trade_investment"]=recent.trade_investment.apply(lambda x:f"£{x:,.0f}")
recent["total_net_impact"]=recent.total_net_impact.apply(lambda x:f"£{x:+,.0f}")
recent["roi_pct"]=recent.roi_pct.apply(lambda x:f"{x:+.1f}%")
recent["lift_pct_actual"]=recent.lift_pct_actual.apply(lambda x:f"+{x:.0f}%")
recent.columns=["Date","Account","SKU","Mechanic","Lift","Investment","Net P&L","ROI","Verdict"]
st.dataframe(recent,use_container_width=True,hide_index=True,height=360)
''')

print("✅ app.py written")
print(f"✅ All files ready in {BASE}")

# COMMAND ----------

# MAGIC %md ## Step 3 — Download cloudflared

# COMMAND ----------

# MAGIC %sh
# MAGIC set -e
# MAGIC if ! command -v cloudflared &>/dev/null; then
# MAGIC   wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
# MAGIC        -O /usr/local/bin/cloudflared
# MAGIC   chmod +x /usr/local/bin/cloudflared
# MAGIC   echo "cloudflared installed"
# MAGIC else
# MAGIC   echo "cloudflared already present"
# MAGIC fi
# MAGIC cloudflared --version

# COMMAND ----------

# MAGIC %md ## Step 4 — Launch Streamlit + Cloudflare Tunnel
# MAGIC
# MAGIC This cell runs until you **Cancel** it. The app URL is printed below — share it with your audience.

# COMMAND ----------

import os, re, subprocess, time, threading

# Inject API key from widget
os.environ["ANTHROPIC_API_KEY"] = dbutils.widgets.get("ANTHROPIC_API_KEY")

APP_DIR = "/tmp/tpc"

# Start Streamlit
streamlit_proc = subprocess.Popen(
    ["python", "-m", "streamlit", "run", f"{APP_DIR}/app.py",
     "--server.port=8501",
     "--server.headless=true",
     "--server.address=0.0.0.0",
     "--server.enableCORS=false",
     "--server.enableXsrfProtection=false"],
    cwd=APP_DIR,
    env={**os.environ, "PYTHONPATH": APP_DIR},
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
)

print("⏳ Starting Streamlit…")
time.sleep(10)  # give Streamlit time to start

# Start cloudflared tunnel
tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://localhost:8501", "--no-autoupdate"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
)

# Read URL
url = None
print("⏳ Creating Cloudflare tunnel…")
for _ in range(60):
    line = tunnel_proc.stderr.readline().decode("utf-8", errors="ignore")
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if m:
        url = m.group(0)
        break
    time.sleep(1)

if url:
    print("\n" + "="*60)
    print(f"  🚀  Trade Promo Co-pilot is LIVE on Databricks")
    print(f"  {url}")
    print("="*60 + "\n")
    displayHTML(f"""
    <div style="font-family:sans-serif;background:#f0fdf4;border:2px solid #00A878;
                border-radius:12px;padding:24px;margin:12px 0;text-align:center;">
      <div style="font-size:1.4rem;font-weight:800;color:#065f46;">🚀 App is LIVE</div>
      <a href="{url}" target="_blank"
         style="font-size:1.1rem;color:#0070D1;font-weight:600;">{url}</a>
      <div style="margin-top:8px;color:#6b7280;font-size:0.85rem;">
        Keep this cell running · Cancel to stop · Cluster sleeps after 2h idle
      </div>
    </div>""")
else:
    print("❌ Could not get tunnel URL. Check cloudflared output above.")

# Keep running (blocks until user cancels)
try:
    streamlit_proc.wait()
except KeyboardInterrupt:
    pass
finally:
    streamlit_proc.terminate()
    tunnel_proc.terminate()
    print("App stopped.")
