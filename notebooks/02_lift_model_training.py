# Databricks notebook source
# Trade Promotion Co-pilot · Notebook 2/2 · Lift Model Training + MLflow
# Run AFTER 01_data_setup.py  |  Requires: Unity Catalog enabled workspace

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 · Promotion Lift Model — MLflow Training
# MAGIC
# MAGIC Reads from `workspace.trade_promo.gold_promotion_history` and trains two models:
# MAGIC - **Lift model** → predicts incremental volume lift % for a new scenario
# MAGIC - **Cannibalization model** → predicts companion SKU volume loss %
# MAGIC
# MAGIC Both logged to MLflow with metrics, feature importance, and model signature.

# COMMAND ----------

# MAGIC %pip install scikit-learn --quiet

# COMMAND ----------

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md ## Load training data from Unity Catalog

# COMMAND ----------

raw       = spark.table("workspace.trade_promo.gold_promotion_history").toPandas()
accounts  = spark.table("workspace.trade_promo.silver_accounts").toPandas()
skus      = spark.table("workspace.trade_promo.silver_skus").toPandas()

raw = raw.merge(accounts[["account_id", "size_index"]], on="account_id", how="left")
raw = raw.merge(skus[["sku_id", "pack_size_ml", "pack_type"]], on="sku_id", how="left")

raw["is_multipack"]       = (raw["pack_type"] == "multipack").astype(int)
raw["log_baseline_units"] = np.log1p(raw["baseline_units_pw"])

FEATURES = [
    "promo_type_id", "promo_depth_pct", "size_index",
    "pack_size_ml", "is_multipack", "week_of_year",
    "duration_weeks", "log_baseline_units",
]

X      = raw[FEATURES]
y_lift = raw["lift_pct_actual"]
y_cann = raw["cann_pct"]

print(f"Training rows: {len(X):,} | Features: {len(FEATURES)}")
print(f"Lift range:  {y_lift.min():.1f}% – {y_lift.max():.1f}%")
print(f"Cann range:  {y_cann.min():.1f}% – {y_cann.max():.1f}%")

# COMMAND ----------

# MAGIC %md ## Train & log to MLflow

# COMMAND ----------

GBR_PARAMS = dict(n_estimators=200, max_depth=4, learning_rate=0.08, subsample=0.85, random_state=42)

mlflow.set_experiment("/trade-promo-copilot")

def train_and_log(run_name, X, y, params):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("gbr",    GradientBoostingRegressor(**params)),
    ])
    cv_maes = -cross_val_score(pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")
    pipeline.fit(X, y)
    train_mae = mean_absolute_error(y, pipeline.predict(X))
    feat_imp  = dict(zip(FEATURES, pipeline.named_steps["gbr"].feature_importances_))

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metric("train_mae",   round(train_mae, 3))
        mlflow.log_metric("cv_mae_mean", round(cv_maes.mean(), 3))
        mlflow.log_metric("cv_mae_std",  round(cv_maes.std(), 3))
        for feat, imp in feat_imp.items():
            mlflow.log_metric(f"fi_{feat}", round(imp, 4))
        sig  = mlflow.models.infer_signature(X, pipeline.predict(X))
        mlflow.sklearn.log_model(pipeline, run_name, signature=sig, input_example=X.iloc[:1])
        run_id = mlflow.active_run().info.run_id

    print(f"{run_name}: CV MAE = {cv_maes.mean():.2f} ± {cv_maes.std():.2f} pp  |  run_id={run_id}")
    return pipeline

lift_model = train_and_log("promo_lift_gbm",  X, y_lift, GBR_PARAMS)
cann_model = train_and_log("promo_cann_gbm",  X, y_cann, GBR_PARAMS)

# COMMAND ----------

# MAGIC %md ## Feature importance

# COMMAND ----------

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, model) in zip(axes, [("Lift", lift_model), ("Cannibalization", cann_model)]):
    imp = pd.Series(model.named_steps["gbr"].feature_importances_, index=FEATURES).sort_values(ascending=True)
    imp.plot.barh(ax=ax, color="#FF3621")
    ax.set_title(f"{name} Model — Feature Importance", fontweight="bold")
    ax.set_xlabel("Relative importance")
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md ## Inference example — the exact call the app makes

# COMMAND ----------

scenario = pd.DataFrame([{
    "promo_type_id":     1,
    "promo_depth_pct":  14.7,
    "size_index":        1.00,
    "pack_size_ml":       500,
    "is_multipack":         0,
    "week_of_year":        27,
    "duration_weeks":       2,
    "log_baseline_units": np.log1p(15_000),
}])

lift_pred = float(lift_model.predict(scenario)[0])
cann_pred = float(cann_model.predict(scenario)[0])

baseline, promo_price, rrp, cost, fund = 15_000, 0.725, 0.85, 0.28, 0.16
lift = lift_pred / 100
promo_units = baseline * (1 + lift) * 2
trade_inv   = promo_units * promo_price * fund
incr_gm     = promo_units * (promo_price - cost) - baseline * 2 * (rrp - cost) - trade_inv
cann_loss   = int(4500 * cann_pred / 100) * (3.00 - 1.00) * 2
net_impact  = incr_gm - cann_loss
roi         = net_impact / trade_inv

print(f"Scenario: 2-for-£3 on Core Cola 500ml at Tesco, W27, 2 weeks")
print(f"  Predicted lift:          +{lift_pred:.1f}%")
print(f"  Predicted cannibalization: -{cann_pred:.1f}% on 4-pack")
print(f"  Trade investment:         £{trade_inv:,.0f}")
print(f"  Net manufacturer impact:  £{net_impact:+,.0f}")
print(f"  ROI:                      {roi*100:+.1f}%")
print(f"  Verdict: {'GO' if roi > 0.15 else 'CONDITIONAL' if roi > -0.1 else 'NO-GO'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ Models logged — check Experiments tab
# MAGIC
# MAGIC Go to **Experiments → /trade-promo-copilot** to see both runs with:
# MAGIC - CV MAE (lift model typically ~3–4 pp)
# MAGIC - Feature importance (promo_depth_pct and size_index dominate)
# MAGIC - Logged model artifact (downloadable, deployable via Model Serving on Premium)
# MAGIC
# MAGIC ## Setting up Genie Space (next step)
# MAGIC
# MAGIC 1. Left sidebar → **Genie**
# MAGIC 2. **New Genie Space** → name it "Trade Promo Co-pilot"
# MAGIC 3. Add these tables:
# MAGIC    - `workspace.trade_promo.gold_promotion_history`
# MAGIC    - `workspace.trade_promo.gold_account_baselines`
# MAGIC    - `workspace.trade_promo.silver_skus`
# MAGIC    - `workspace.trade_promo.silver_accounts`
# MAGIC 4. Paste the instructions from the README into the "General instructions" box
# MAGIC 5. Add the sample questions below as "Suggested questions"

# COMMAND ----------

# Genie Space instructions — copy this into your Genie Space "General instructions" box

GENIE_INSTRUCTIONS = """
You are a trade promotion AI co-pilot for a UK beverage company's sales team.
Help Key Account Managers understand trade promotion ROI and make better decisions.

Data context:
- gold_promotion_history: 480 historical promotion events (2024–2025), 8 UK retail accounts, 10 SKUs
- Columns: event_date, account_name, sku_name, promo_type, lift_pct_actual, trade_investment, net_margin_impact, roi_pct, verdict (GO/CONDITIONAL/NO-GO), cann_pct
- gold_account_baselines: weekly baseline units per SKU × account (no promo)
- silver_skus: product catalogue with RRP, cost, pack type, category
- silver_accounts: account names, channels, market share

Key business context:
- Trade spend is ~18% of gross sales — 2nd largest P&L line after COGS
- roi_pct > 0 = value-creating; roi_pct < 0 = value-destroying
- verdict = GO means ROI > 15%; CONDITIONAL means -10% to 15%; NO-GO means below -10%
- Cannibalization (cann_pct) = % volume lost on companion SKU when single-pack is promoted

Always be concise and commercial. KAMs are in buyer negotiations — give them numbers they can use.
Format currency as £ with thousands separators. Round percentages to 1 decimal place.
"""

GENIE_SAMPLE_QUESTIONS = [
    "What percentage of our promotions were ROI-positive last year?",
    "Which account has the highest average ROI?",
    "Show me the 5 best-performing promotions by net margin impact",
    "What's the average lift for BOGOF vs TPR across all accounts?",
    "Which SKU category drives the most trade investment?",
    "Show me all NO-GO events at Tesco in 2025",
    "What's the total trade spend and net P&L impact by channel?",
    "Which promo type has the highest cannibalization rate?",
]

print("=== GENIE SPACE INSTRUCTIONS (copy into General Instructions box) ===")
print(GENIE_INSTRUCTIONS)
print("\n=== SAMPLE QUESTIONS (add these to your Genie Space) ===")
for i, q in enumerate(GENIE_SAMPLE_QUESTIONS, 1):
    print(f"{i}. {q}")
