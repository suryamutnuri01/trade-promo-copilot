# Databricks notebook source
# Trade Promotion Co-pilot · Notebook 1/2 · Synthetic Data → Unity Catalog Delta Tables
# Requires: Unity Catalog enabled workspace (default on all new Databricks workspaces)
# Catalog: workspace   Schema: trade_promo

# COMMAND ----------

# MAGIC %md
# MAGIC # 01 · Synthetic Trade Promo Data → Unity Catalog Delta Lake
# MAGIC
# MAGIC **What this notebook does:**
# MAGIC 1. Creates schema `workspace.trade_promo` in Unity Catalog
# MAGIC 2. Generates 2 years of realistic synthetic UK beverages trade promo data
# MAGIC 3. Writes four Delta tables:
# MAGIC    - `workspace.trade_promo.silver_skus` — 10-SKU product catalogue
# MAGIC    - `workspace.trade_promo.silver_accounts` — 8 UK retail accounts
# MAGIC    - `workspace.trade_promo.gold_promotion_history` — 480 historical events with ROI
# MAGIC    - `workspace.trade_promo.gold_account_baselines` — weekly baseline units per SKU × account
# MAGIC
# MAGIC These tables power both the Genie Space and the Streamlit app.

# COMMAND ----------

# MAGIC %md ## Setup — Unity Catalog schema

# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.trade_promo")
spark.sql("USE CATALOG workspace")
spark.sql("USE SCHEMA trade_promo")
print("✅ Using workspace.trade_promo")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import *
import numpy as np
from datetime import date, timedelta

# COMMAND ----------

# MAGIC %md ## Silver: Products (SKUs)

# COMMAND ----------

products_data = [
    ("SKU001", "Core Cola 500ml",    "CC 500ml", "single",    500, "Cola",   0.85, 0.28, "SKU003"),
    ("SKU002", "Core Cola 330ml",    "CC 330ml", "single",    330, "Cola",   0.75, 0.24, "SKU004"),
    ("SKU003", "Core Cola 500ml x4", "CC 4-pk",  "multipack", 500, "Cola",   3.00, 1.00, "SKU001"),
    ("SKU004", "Core Cola 330ml x6", "CC 6-pk",  "multipack", 330, "Cola",   3.50, 1.20, "SKU002"),
    ("SKU005", "Diet Cola 500ml",    "DC 500ml", "single",    500, "Cola",   0.85, 0.27, "SKU003"),
    ("SKU006", "Diet Cola 330ml",    "DC 330ml", "single",    330, "Cola",   0.75, 0.23, "SKU004"),
    ("SKU007", "Energy+ 500ml",      "E+ 500ml", "single",    500, "Energy", 1.49, 0.55,  None),
    ("SKU008", "Energy+ 250ml",      "E+ 250ml", "single",    250, "Energy", 1.09, 0.38,  None),
    ("SKU009", "Fruit Burst 500ml",  "FB 500ml", "single",    500, "Juice",  0.95, 0.32, "SKU010"),
    ("SKU010", "Fruit Burst 4-pack", "FB 4-pk",  "multipack", 330, "Juice",  2.80, 1.12, "SKU009"),
]

sku_schema = StructType([
    StructField("sku_id",        StringType()),
    StructField("name",          StringType()),
    StructField("short_name",    StringType()),
    StructField("pack_type",     StringType()),
    StructField("pack_size_ml",  IntegerType()),
    StructField("category",      StringType()),
    StructField("rrp",           DoubleType()),
    StructField("cost",          DoubleType()),
    StructField("companion_sku", StringType()),
])

skus_df = spark.createDataFrame(products_data, schema=sku_schema)
skus_df = skus_df.withColumn("margin_pct", F.round((F.col("rrp") - F.col("cost")) / F.col("rrp") * 100, 1))

skus_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("workspace.trade_promo.silver_skus")
print(f"✅ workspace.trade_promo.silver_skus — {skus_df.count()} rows")

# COMMAND ----------

# MAGIC %md ## Silver: Retail Accounts

# COMMAND ----------

accounts_data = [
    ("ACC001", "Tesco",        "Grocery Multiples", 0.27, 1.00, 12_000_000),
    ("ACC002", "Sainsbury's",  "Grocery Multiples", 0.15, 0.74,  7_000_000),
    ("ACC003", "Asda",         "Grocery Multiples", 0.14, 0.70,  6_500_000),
    ("ACC004", "Morrisons",    "Grocery Multiples", 0.10, 0.58,  4_500_000),
    ("ACC005", "Ocado",        "Online Pure-Play",  0.04, 0.32,  2_000_000),
    ("ACC006", "Co-op",        "Convenience",       0.06, 0.40,  2_800_000),
    ("ACC007", "Aldi",         "Discounters",       0.08, 0.48,  3_500_000),
    ("ACC008", "Lidl",         "Discounters",       0.07, 0.44,  3_000_000),
]

acc_schema = StructType([
    StructField("account_id",         StringType()),
    StructField("name",               StringType()),
    StructField("channel",            StringType()),
    StructField("market_share",       DoubleType()),
    StructField("size_index",         DoubleType()),
    StructField("annual_trade_spend", LongType()),
])

accounts_df = spark.createDataFrame(accounts_data, schema=acc_schema)
accounts_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("workspace.trade_promo.silver_accounts")
print(f"✅ workspace.trade_promo.silver_accounts — {accounts_df.count()} rows")

# COMMAND ----------

# MAGIC %md ## Gold: Promotion History
# MAGIC
# MAGIC 480 synthetic weekly promo events with realistic lift economics.
# MAGIC Partitioned by `year` and `account_id` for fast Genie queries.

# COMMAND ----------

rng = np.random.default_rng(42)

PROMO_TYPES = [
    (0, "BOGOF",           0.48, 50.0, 0.18, 0.22),
    (1, "2-for-£3",        0.34, 15.0, 0.13, 0.16),
    (2, "TPR",             0.22, 20.0, 0.08, 0.14),
    (3, "Feature+Display", 0.27,  0.0, 0.10, 0.08),
    (4, "PMP",             0.18, 25.0, 0.06, 0.12),
    (5, "EDLP",            0.12, 15.0, 0.04, 0.10),
]

BASELINES = {
    "SKU001": 15000, "SKU002": 9000,  "SKU003": 4500, "SKU004": 3200,
    "SKU005": 8000,  "SKU006": 5500,  "SKU007": 6000, "SKU008": 4000,
    "SKU009": 5000,  "SKU010": 2500,
}

SIZE_INDEX = {
    "ACC001": 1.00, "ACC002": 0.74, "ACC003": 0.70, "ACC004": 0.58,
    "ACC005": 0.32, "ACC006": 0.40, "ACC007": 0.48, "ACC008": 0.44,
}

PRODUCTS_MAP = {r[0]: r for r in products_data}
ACCOUNTS_MAP = {r[0]: r for r in accounts_data}
PT_MAP       = {r[0]: r for r in PROMO_TYPES}

COMPANION = {
    "SKU001": "SKU003", "SKU002": "SKU004", "SKU003": "SKU001", "SKU004": "SKU002",
    "SKU005": "SKU003", "SKU006": "SKU004", "SKU009": "SKU010", "SKU010": "SKU009",
}

def season_mod(woy):
    if 13 <= woy <= 26: return 1.05
    if 27 <= woy <= 39: return 1.08
    if woy >= 40 or woy <= 4: return 1.15
    return 0.90

rows = []
event_id = 1
start_date = date(2024, 1, 1)

for week_offset in range(104):
    ev_date = start_date + timedelta(weeks=week_offset)
    woy     = ev_date.isocalendar()[1]

    for _ in range(int(rng.integers(3, 7))):
        sku_id  = rng.choice([p[0] for p in products_data])
        acc_id  = rng.choice([a[0] for a in accounts_data])
        type_id = int(rng.choice([0,1,2,3,4,5], p=[0.10,0.22,0.20,0.18,0.18,0.12]))
        dur     = int(rng.choice([1,2,3,4], p=[0.25,0.45,0.20,0.10]))

        sku = PRODUCTS_MAP[sku_id]
        acc = ACCOUNTS_MAP[acc_id]
        pt  = PT_MAP[type_id]
        _, _, base_lift, avg_depth, cann_factor, fund_pct = pt

        bl    = max(50, int(BASELINES[sku_id] * SIZE_INDEX[acc_id] * rng.uniform(0.9, 1.1)))
        depth = float(np.clip(avg_depth * rng.uniform(0.7, 1.3), 0, 55))
        pp    = round(sku[6] * (1 - depth / 100), 2) if depth > 0 else sku[6]
        fund  = float(np.clip(fund_pct * rng.uniform(0.8, 1.2), 0.04, 0.35))

        lift = base_lift * (0.85 + SIZE_INDEX[acc_id] * 0.30) * season_mod(woy)
        if dur == 1:   lift *= 1.08
        elif dur > 2:  lift *= 0.93
        if sku[3] == "multipack": lift *= 0.85
        lift = float(np.clip(lift + rng.normal(0, 0.04), 0.03, 0.90))
        cann = float(np.clip(cann_factor * rng.uniform(0.5, 1.5), 0, 0.50))

        # P&L math
        promo_units = bl * (1 + lift) * dur
        base_units  = bl * dur
        promo_rev   = promo_units * pp
        promo_gm    = promo_units * (pp - sku[7])
        trade_inv   = promo_rev * fund
        incr_margin = (promo_gm - trade_inv) - (base_units * (sku[6] - sku[7]))

        cid = COMPANION.get(sku_id)
        cann_loss = 0.0
        if cid:
            cs = PRODUCTS_MAP[cid]
            cbl = max(50, int(BASELINES[cid] * SIZE_INDEX[acc_id] * rng.uniform(0.9, 1.1)))
            cann_loss = int(cbl * cann) * (cs[6] - cs[7]) * dur

        net_impact = incr_margin - cann_loss
        roi        = net_impact / trade_inv if trade_inv > 0 else 0.0

        if roi > 0.15:     verdict = "GO"
        elif roi > -0.10:  verdict = "CONDITIONAL"
        else:               verdict = "NO-GO"

        rows.append((
            f"EVT{event_id:04d}", str(ev_date), woy, ev_date.year,
            sku_id, sku[1], sku[2], sku[5], sku[3], int(sku[4]),
            acc_id, acc[1], acc[2],
            pt[1], type_id,
            float(pp), float(sku[6]), round(depth, 1),
            round(fund * 100, 1), dur, bl,
            round(lift * 100, 1), int(promo_units - base_units),
            round(trade_inv, 2), round(net_impact, 2),
            round(roi * 100, 1), verdict,
            round(cann * 100, 1),
        ))
        event_id += 1

promo_schema = StructType([
    StructField("event_id",          StringType()),
    StructField("event_date",        StringType()),
    StructField("week_of_year",      IntegerType()),
    StructField("year",              IntegerType()),
    StructField("sku_id",            StringType()),
    StructField("sku_name",          StringType()),
    StructField("sku_short",         StringType()),
    StructField("category",          StringType()),
    StructField("pack_type",         StringType()),
    StructField("pack_size_ml",      IntegerType()),
    StructField("account_id",        StringType()),
    StructField("account_name",      StringType()),
    StructField("channel",           StringType()),
    StructField("promo_type",        StringType()),
    StructField("promo_type_id",     IntegerType()),
    StructField("promo_price",       DoubleType()),
    StructField("rrp",               DoubleType()),
    StructField("promo_depth_pct",   DoubleType()),
    StructField("trade_funding_pct", DoubleType()),
    StructField("duration_weeks",    IntegerType()),
    StructField("baseline_units_pw", IntegerType()),
    StructField("lift_pct_actual",   DoubleType()),
    StructField("incremental_units", IntegerType()),
    StructField("trade_investment",  DoubleType()),
    StructField("net_margin_impact", DoubleType()),
    StructField("roi_pct",           DoubleType()),
    StructField("verdict",           StringType()),
    StructField("cann_pct",          DoubleType()),
])

promos_df = (spark.createDataFrame(rows, schema=promo_schema)
             .withColumn("event_date", F.to_date("event_date")))

(promos_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("year", "account_id")
    .saveAsTable("workspace.trade_promo.gold_promotion_history"))

print(f"✅ workspace.trade_promo.gold_promotion_history — {promos_df.count()} events")

# COMMAND ----------

# MAGIC %md ## Gold: Account Baselines

# COMMAND ----------

baseline_rows = []
for sku_id, base_units in BASELINES.items():
    sku = PRODUCTS_MAP[sku_id]
    for acc_id, size_idx in SIZE_INDEX.items():
        acc = ACCOUNTS_MAP[acc_id]
        bl  = max(50, int(base_units * size_idx * rng.uniform(0.9, 1.1)))
        baseline_rows.append((sku_id, sku[1], acc_id, acc[1], bl))

bl_schema = StructType([
    StructField("sku_id",            StringType()),
    StructField("sku_name",          StringType()),
    StructField("account_id",        StringType()),
    StructField("account_name",      StringType()),
    StructField("baseline_units_pw", IntegerType()),
])

bl_df = spark.createDataFrame(baseline_rows, schema=bl_schema)
bl_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable("workspace.trade_promo.gold_account_baselines")
print(f"✅ workspace.trade_promo.gold_account_baselines — {bl_df.count()} rows")

# COMMAND ----------

# MAGIC %md ## Validation

# COMMAND ----------

display(spark.sql("""
SELECT
  year,
  COUNT(*)                                                                    AS events,
  ROUND(SUM(trade_investment) / 1e6, 2)                                      AS trade_spend_gbp_m,
  ROUND(AVG(roi_pct), 1)                                                      AS avg_roi_pct,
  ROUND(SUM(CASE WHEN roi_pct > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS pct_roi_positive,
  COUNT(DISTINCT account_name)                                                AS accounts,
  COUNT(DISTINCT sku_name)                                                    AS skus
FROM workspace.trade_promo.gold_promotion_history
GROUP BY year
ORDER BY year
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ Tables ready — next steps
# MAGIC
# MAGIC | Table | Rows | Use |
# MAGIC |---|---|---|
# MAGIC | `workspace.trade_promo.silver_skus` | 10 | SKU catalogue |
# MAGIC | `workspace.trade_promo.silver_accounts` | 8 | Account master |
# MAGIC | `workspace.trade_promo.gold_promotion_history` | ~480 | Genie + ML training |
# MAGIC | `workspace.trade_promo.gold_account_baselines` | 80 | Scenario baseline |
# MAGIC
# MAGIC **Run notebook 02 → train the lift model in MLflow**
# MAGIC **Then set up your Genie Space → point it at `gold_promotion_history`**
