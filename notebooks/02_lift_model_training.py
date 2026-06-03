# Databricks notebook source
# Trade Promotion Co-pilot · Notebook 2/2 · Lift Model Training + MLflow
# Run AFTER 01_data_setup.py
# Requires: DBR 14.x+ with MLflow pre-installed (Community Edition: use sklearn, not Model Serving)

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 · Promotion Lift Model — MLflow Training
# MAGIC
# MAGIC Trains two GradientBoosting models on `gold_promotion_history`:
# MAGIC - **Lift model** → predicts incremental unit lift % for a new scenario
# MAGIC - **Cannibalization model** → predicts companion SKU volume loss %
# MAGIC
# MAGIC Both logged to MLflow with feature importance, eval metrics, and signature.
# MAGIC
# MAGIC **On Databricks Premium:** register to Unity Catalog model registry → deploy via Model Serving
# MAGIC → expose as REST endpoint → Databricks App calls it with <50ms latency.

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

spark.sql("USE hive_metastore.trade_promo")

# COMMAND ----------

# MAGIC %md ## Feature Engineering

# COMMAND ----------

raw = spark.table("gold_promotion_history").toPandas()
baselines = spark.table("gold_account_baselines").toPandas()
accounts  = spark.table("silver_accounts").toPandas()
skus      = spark.table("silver_skus").toPandas()

# Join in structural features
raw = raw.merge(accounts[["account_id", "size_index"]], on="account_id", how="left")
raw = raw.merge(skus[["sku_id", "pack_size_ml", "pack_type"]], on="sku_id", how="left")

raw["is_multipack"]       = (raw["pack_type"] == "multipack").astype(int)
raw["log_baseline_units"] = np.log1p(raw["baseline_units_pw"])

FEATURES = [
    "promo_type_id", "promo_depth_pct", "size_index",
    "pack_size_ml", "is_multipack", "week_of_year",
    "duration_weeks", "log_baseline_units",
]

X     = raw[FEATURES]
y_lift = raw["lift_pct_actual"]
y_cann = raw["cann_pct"]

print(f"Training dataset: {len(X):,} events | {len(FEATURES)} features")
print(f"Lift range: {y_lift.min():.1f}% – {y_lift.max():.1f}%")
print(f"Cann range: {y_cann.min():.1f}% – {y_cann.max():.1f}%")

# COMMAND ----------

# MAGIC %md ## Train & Log to MLflow

# COMMAND ----------

GBR_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.08,
    subsample=0.85,
    random_state=42,
)

def train_and_log(model_name, X, y, params):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("gbr",    GradientBoostingRegressor(**params)),
    ])
    cv_maes = -cross_val_score(pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")
    pipeline.fit(X, y)
    train_mae = mean_absolute_error(y, pipeline.predict(X))
    feature_imp = dict(zip(FEATURES, pipeline.named_steps["gbr"].feature_importances_))

    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        mlflow.log_metric("train_mae",    round(train_mae, 3))
        mlflow.log_metric("cv_mae_mean",  round(cv_maes.mean(), 3))
        mlflow.log_metric("cv_mae_std",   round(cv_maes.std(), 3))
        for feat, imp in feature_imp.items():
            mlflow.log_metric(f"fi_{feat}", round(imp, 4))
        signature = mlflow.models.infer_signature(X, pipeline.predict(X))
        mlflow.sklearn.log_model(pipeline, model_name, signature=signature,
                                 input_example=X.iloc[:1])
        run_id = mlflow.active_run().info.run_id
    print(f"{model_name}: CV MAE = {cv_maes.mean():.2f} ± {cv_maes.std():.2f} pp | Run: {run_id}")
    return pipeline, run_id


mlflow.set_experiment("/trade-promo-copilot")

lift_pipeline, lift_run_id = train_and_log("promo_lift_gbm",  X, y_lift, GBR_PARAMS)
cann_pipeline, cann_run_id = train_and_log("promo_cann_gbm",  X, y_cann, GBR_PARAMS)

# COMMAND ----------

# MAGIC %md ## Feature Importance

# COMMAND ----------

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, pipeline) in zip(axes, [("Lift", lift_pipeline), ("Cannibalization", cann_pipeline)]):
    imp = pd.Series(
        pipeline.named_steps["gbr"].feature_importances_,
        index=FEATURES
    ).sort_values(ascending=True)
    imp.plot.barh(ax=ax, color="#FF3621")
    ax.set_title(f"{name} Model — Feature Importance", fontweight="bold")
    ax.set_xlabel("Relative importance")
    ax.spines[["top","right"]].set_visible(False)

plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md ## Inference Example
# MAGIC
# MAGIC Simulate the exact call the Databricks App (or REST API) makes when a KAM submits a scenario.

# COMMAND ----------

scenario = pd.DataFrame([{
    "promo_type_id":     1,       # 2-for-£3
    "promo_depth_pct":  14.7,    # (0.85 → 0.725)/0.85
    "size_index":        1.00,   # Tesco
    "pack_size_ml":       500,
    "is_multipack":         0,
    "week_of_year":        27,   # July
    "duration_weeks":       2,
    "log_baseline_units": np.log1p(15_000),
}])

lift_pred = float(lift_pipeline.predict(scenario)[0])
cann_pred = float(cann_pipeline.predict(scenario)[0])

print(f"Scenario: 2-for-£3 on Core Cola 500ml at Tesco, W27, 2 weeks")
print(f"  Predicted lift:            +{lift_pred:.1f}%")
print(f"  Predicted cannibalization: -{cann_pred:.1f}% on companion (4-pack)")

# Quick P&L math
baseline = 15_000
promo_price = 0.725
rrp, cost = 0.85, 0.28
lift = lift_pred / 100
fund = 0.16

promo_units = baseline * (1 + lift) * 2
base_units  = baseline * 2
incr_rev    = promo_units * promo_price - base_units * rrp
trade_inv   = promo_units * promo_price * fund
incr_gm     = promo_units * (promo_price - cost) - base_units * (rrp - cost) - trade_inv
cann_loss   = int(4500 * cann_pred / 100) * (3.00 - 1.00) * 2
net_impact  = incr_gm - cann_loss
roi         = net_impact / trade_inv

print(f"\n  Incremental revenue:       £{incr_rev:+,.0f}")
print(f"  Trade investment:          £{trade_inv:,.0f}")
print(f"  Cannibalization loss:     £{cann_loss:,.0f}")
print(f"  Net manufacturer impact:   £{net_impact:+,.0f}")
print(f"  ROI:                       {roi*100:+.1f}%")
print(f"  Verdict:                   {'GO' if roi > 0.15 else 'CONDITIONAL' if roi > -0.1 else 'NO-GO'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What's next on Databricks Premium
# MAGIC
# MAGIC | Feature | Community Edition | Premium |
# MAGIC |---|---|---|
# MAGIC | Delta tables | ✅ | ✅ + Unity Catalog governance |
# MAGIC | MLflow tracking | ✅ | ✅ + Model Registry + CI/CD |
# MAGIC | Model serving | ❌ | ✅ Real-time REST API (<50ms) |
# MAGIC | Genie Space | ❌ | ✅ Native NL → SQL, no code |
# MAGIC | Databricks App | ❌ | ✅ Hosted, SSO, row-level security |
# MAGIC | MCP connectors | ❌ | ✅ Write back to SAP TPM / Salesforce |
# MAGIC | AI/BI Dashboard | ❌ | ✅ Auto-generated, embedded in App |
