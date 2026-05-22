# ---
# jupyter:
#   jupytext:
#     formats: py:percent,notebooks//ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: base
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Penmanshiel Wind Farm - SCADA Analysis (2021)
#
# <img src="../data/raw/WT Farm.png" width="800"/>
#
# **Site:** Penmanshiel, Scotland - 14 x Senvion MM82 (2,050 kW each, 28.7 MW total)  
# **Data:** 10-minute SCADA readings from Greenbyte, full year 2021
#
# This notebook covers the full pipeline from raw data to faulty sensor detection:
# 1. Load and overview
# 2. Column selection
# 3. NaN handling, power curves, and signal correlation
# 4. Fault analysis
# 5. Quality checks (range, flat signal, spike, ramp, regime change)
# 6. Rolling Fisher Z - faulty sensor detection

# %%
import sys
import warnings
from pathlib import Path
import importlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

_cwd = Path().resolve()
PROJECT_ROOT = _cwd if (_cwd / "data").exists() else _cwd.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR       = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR   = PROJECT_ROOT / "reports" / "figures"
SIGNAL_XLSX   = RAW_DIR / "Penmanshiel_WT_dataSignalMapping.xlsx"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3})

# %% [markdown]
# ## 1. Load Data
#
# Load all 14 turbines for 2021. Each turbine has one SCADA CSV and one status CSV.

# %%
from load_data import load_farm_scada, load_farm_status
import data_cleaning as dc
from eda import (
    plot_power_curves,
    fleet_spearman_heatmap,
    plot_turbine_error_types,
    plot_turbine_error_heatmap,
)
from quality_checks import run_quality_filter

dc = importlib.reload(dc)
load_signal_register     = dc.load_signal_register
filter_signals           = dc.filter_signals
handle_nulls             = dc.handle_nulls
filter_selected_faults   = dc.filter_selected_faults
summarise_errors         = dc.summarise_errors
summarise_turbine_errors = dc.summarise_turbine_errors

scada_raw = load_farm_scada(RAW_DIR, year=2021)
status    = load_farm_status(RAW_DIR, year=2021)

print(f"Turbines   : {sorted(scada_raw['turbine_id'].unique())}")
print(f"Date range : {scada_raw.index.min().date()} to {scada_raw.index.max().date()}")
print(f"Shape      : {scada_raw.shape[0]:,} rows x {scada_raw.shape[1]} columns")
print(f"Status events: {len(status):,}")

# %% [markdown]
# ## 2. Column Selection
#
# The raw SCADA export contains ~130 columns including statistical variants (std, min, max)
# for each signal. Keep only the 10-min mean columns that appear in the OEM signal register,
# plus `turbine_id` and `Data Availability`.
#
# Farm-level signals (PMU, GMS, Grid Meter) are excluded - they are the same value for all
# turbines and carry no per-turbine information.
# Column selection is done first so NaN handling only processes the signals that actually need.

# %%
signal_register = load_signal_register(SIGNAL_XLSX)
scada_filtered  = filter_signals(scada_raw, signal_register)

print(f"Columns before : {scada_raw.shape[1] - 1}")
print(f"Columns after  : {scada_filtered.shape[1] - 1}")
print(f"Signals kept   : {scada_filtered.shape[1] - 2}")

# %% [markdown]
# ## 3. NaN Handling
#
# Two strategies applied in order:
#
# | Step | Cause | Strategy |
# |---|---|---|
# | 1 | Energy meter gap (DA=1) | Derive: kWh = Power (kW) x (10/60) - physically exact |
# | 2 | Any remaining sensor gap (DA=1) | IterativeImputer - predicts each missing value from all other correlated signals |
#
# Downtime rows (DA=0 or overlapping a status fault) are never touched.
#
# The fleet-average Spearman correlation map below is computed across all 14 turbines.
# Each per-turbine correlation matrix is Fisher Z transformed (arctanh), averaged,
# then back-transformed (tanh). This removes turbine-specific noise and shows the
# signal relationships that hold consistently across the fleet - validating that
# IterativeImputer has strong predictors to work with.

# %%
scada, imputation_log = handle_nulls(scada_filtered, status=status)
processed_scada_path = PROCESSED_DIR / "scada_filtered_imputed.csv"
scada.to_csv(processed_scada_path, index_label="Timestamp")

signal_cols = [c for c in scada.columns if c not in ("turbine_id", "Data Availability")]
nan_before = scada_filtered.drop(columns="turbine_id").isna().sum().sum()
nan_after  = scada.drop(columns="turbine_id").isna().sum().sum()
preserved_downtime = int(imputation_log["preserved_downtime"].sum())
remaining_operational = int(nan_after - preserved_downtime)
print(f"NaN filled    : {nan_before - nan_after:,}  ({(nan_before - nan_after) / nan_before * 100:.1f}%)")
print(
    f"NaN remaining : {nan_after:,}  ({nan_after / nan_before * 100:.1f}%) "
    f"| preserved downtime/fault gaps: {preserved_downtime:,}"
)
if remaining_operational:
    print(f"Unresolved operational NaN: {remaining_operational:,}  (imputer could not infer these)")

# %%
# NaN % per turbine
sig_cols = [c for c in scada.columns if c not in ("turbine_id", "Data Availability")]
nan_per_turbine = (
    scada.groupby("turbine_id")[sig_cols]
    .apply(lambda g: g.isna().mean().mean() * 100)
    .sort_index()
)

fig, ax = plt.subplots(figsize=(10, 4))
nan_per_turbine.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
ax.set_ylabel("% NaN (all signals)")
ax.set_xlabel("Turbine")
ax.set_title("Average NaN % per Turbine (after interpolation)")
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "nan_per_turbine.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Insight:** 
# If NaN % is uniform across all turbines for a signal, the sensor was genuinely
# offline fleet-wide. If only one or two turbines show high NaN for
# a signal, it points to a turbine-specific sensor fault or extended downtime period.

# %% [markdown]
# ### Power Curves
#
# Each turbine's binned median power curve (0.5 m/s bins) plotted against
# the farm median reference. Turbines tracking below the farm median across
# the mid-speed range indicate underperformance.

# %%
p8_table = plot_power_curves(scada, FIGURES_DIR)
p8_table

# %%
# Spearman correlation averaged across all 14 turbines via Fisher Z.
# Each turbine matrix is transformed (arctanh), averaged, then back-transformed (tanh).
corr = fleet_spearman_heatmap(scada, figures_dir=FIGURES_DIR)

# %% [markdown]
# **Insight - Fleet-average Spearman correlation map (14 turbines, Fisher Z averaged):**
#
# Energy Export is most strongly correlated with:
# - **Current L1 / L2 / L3** and **Voltage L1 / L2 / L3** - direct electrical output signals
# - **Rotor speed** and **Wind speed** - aerodynamic drive chain
# - **Transformer temperature** - load-driven heating
# - **Gear oil pump pressure** and **Gear oil inlet pressure** - mechanical load indicators
#
# Averaging across 14 turbines via Fisher Z suppresses turbine-specific noise, leaving
# only correlations that hold consistently fleet-wide.
#
# Power-related features (Power kW, Apparent power, Grid current) are excluded from
# correlation-based sensor analysis to avoid circular relationships with the target.

# %% [markdown]
# ## 4. Fault Analysis
#
# Status logs record every event. Operational and external stops are filtered out first,
# keeping only genuine mechanical faults.
#
# **Selected genuine faults:**
# - Frequency converter not ready
# - Missing gear oil (high rpm)
# - Charging circuit pitch
# - Smoke warning nacelle stop
# - Service generator brushes
#
# **Excluded (operational / external stops):**
# - Battery test
# - Manual stop
# - Externally stopped
# - Hydraulic oil flushing operation
# - Cable autounwind
# - Max. wind speed
# - Icing (anemometer)
#
# Grouped by: fault code, message, event type (Status), turbine, month.

# %%
grouped = summarise_errors(status)
n_events   = int(grouped["frequency"].sum())
n_downtime = grouped["downtime_hrs"].sum()

print(f"All status events     : {len(status):,}")
print(f"Genuine fault events  : {n_events:,}")
print(f"Genuine fault downtime: {n_downtime:.1f} hrs")
grouped

# %% [markdown]
# **Insight:**
#
# Although the wind farm recorded over 91,000 status events in 2021, only 19 were identified
# as genuine turbine faults, contributing approximately 153 hours of downtime. The most
# significant issue was repeated nacelle smoke warnings in WT11 and WT12.

# %%
selected_faults = filter_selected_faults(status).copy()
if "Timestamp start" in selected_faults.columns:
    selected_faults["month"] = selected_faults["Timestamp start"].dt.to_period("M").astype(str)

# %%
turbine_summary = summarise_turbine_errors(status)

# %%
plot_turbine_error_types(grouped, FIGURES_DIR)
plot_turbine_error_heatmap(grouped, FIGURES_DIR, value_col="frequency")
plot_turbine_error_heatmap(grouped, FIGURES_DIR, value_col="downtime_hrs")

# %% [markdown]
# **Insight:**
#
# The fault analysis shows that WT11 was the most problematic turbine in the fleet,
# experiencing the highest number of genuine fault types, events, and downtime.
#
# The most frequent recurring issue was "Frequency converter not ready" in WT11,
# followed by "Charging circuit pitch" faults affecting WT07 and WT11, indicating
# potential converter-control and pitch-system reliability concerns. 
#
# In addition,"Missing gear oil (high rpm)" events were observed across multiple turbines,
# suggesting intermittent drivetrain lubrication issues, while smoke warning nacelle
# stop events in WT11 and WT12 contributed disproportionately to the total downtime
# and may indicate more severe thermal or electrical reliability problems.

# %%
monthly = (
    selected_faults.groupby(["month", "turbine_id"])["duration_min"]
    .sum().div(60).unstack(fill_value=0)
)

fig, ax = plt.subplots(figsize=(14, 5))
monthly.plot(kind="bar", ax=ax, stacked=True, colormap="tab20",
             edgecolor="white", width=0.8)
ax.set_ylabel("Downtime (hrs)")
ax.set_xlabel("Month")
ax.set_title("Monthly Selected Fault Downtime by Turbine (2021)")
ax.legend(title="Turbine", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "monthly_downtime.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Insight:**
#
# WT11 and WT12 experienced the majority of their fault downtime at the beginning of the year,
# concentrated between January and March, with no further significant fault events recorded
# for the rest of the period.

# %% [markdown]
# ## 5. Quality Checks
#
# Five statistical checks are applied to every turbine x signal combination.
# Any signal with at least one flagged reading is reported.
# This can be used directly as a **faulty sensor identification method** -
# a signal flagged consistently on one turbine but not others points to a
# sensor fault rather than a process change.
#
# | Check | Rule | Threshold | What it detects |
# |---|---|---|---|
# | **Range** | Value outside OEM min/max from signal register | As defined per signal in `Penmanshiel_WT_dataSignalMapping.xlsx` | Physically impossible reading |
# | **Flat** | Rolling std < tolerance over consecutive window | std < 0.001 over 6 periods (1 hour) | Stuck or frozen sensor |
# | **Spike** | Single-point deviation from rolling median > k x IQR | k = 4, window = 7 periods | Transient outlier |
# | **Ramp** | Value outside global Q1 - k x IQR or Q3 + k x IQR | k = 3 | Sustained drift or step-change away from normal operating band |
# | **Regime change** | Max mean shift between adjacent time segments > threshold x global std | 6 segments, threshold = 1.5 | Sudden persistent shift in signal level |
#

# %%
qc = run_quality_filter(scada, SIGNAL_XLSX)
print(f"Turbine-signal pairs flagged : {len(qc)}")
print(f"Total flagged readings       : {qc['total_flags'].sum():,}")
qc.head(15)

# %% [markdown]
# **Insight:**
#
# The signal quality analysis identified 882 turbine-signal pairs exhibiting abnormal
# sensor behaviour.
#
# The most frequently flagged signals were "Metal particle count" and "Metal particle
# count counter," primarily due to extremely high flat-line behaviour (n_flat), where
# the signals remained nearly constant for long periods.
#
# Highly flagged flat signals may themselves become indicators of instrumentation
# reliability issues or inactive monitoring channels.
#
# Spike and ramp detections were comparatively low, suggesting that most problematic
# signals were dominated by stability or frozen-value issues rather than noisy fluctuations.
#
# Since poor-quality sensors can distort anomaly detection and digital twin models,
# signal quality filtering is important before performing predictive maintenance analytics.

# %% [markdown]
# ## 6. Rolling Fisher Z - Faulty Sensor Detection
#
# A 6-hour sliding window (**36 steps x 10 min**, overlap = 35/36 steps = 5h 50min)
# computes Spearman correlation between every signal and active power.
# The Fisher Z transform (`z = arctanh(r)`) converts the bounded correlation [-1, 1]
# to an unbounded scale, making window-level averages meaningful.
#
# Steps:
# 1. Compute rolling Spearman correlation for every window (step = 1)
# 2. Average all Fisher Z values across windows -> back-transform (tanh) -> average correlation map
# 3. Plot mean Fisher Z vs time to identify faulty sensor candidates
#
# **Note on validation:** neighbouring windows share 35 of 36 periods - use time-based
# splits, not random train/test splits, on this data.

# %%
TURBINE    = "WT01"
TARGET_COL = "Energy Export (kWh)"
WINDOW     = 36   # 6 hours at 10-min resolution

tdf = (
    scada[scada["turbine_id"] == TURBINE]
    .drop(columns="turbine_id")
    .sort_index()
)
tdf = tdf[tdf["Data Availability"] == 1]
tdf = tdf.dropna(axis=1, how="all")
tdf = tdf.loc[:, tdf.std() > 0]

print(f"{TURBINE}: {len(tdf):,} fully-operational rows | {tdf.shape[1] - 1} signals")

# %%
def rolling_fisher_z(df, target, window=36, step=1):
    sig_cols = [c for c in df.columns if c not in (target, "Data Availability")]
    records  = []
    for i in range(window, len(df) + 1, step):
        chunk = df.iloc[i - window : i]
        if chunk[target].std() < 1e-6:
            continue
        r = chunk[sig_cols].corrwith(chunk[target], method="spearman").clip(-0.9999, 0.9999)
        z = np.arctanh(r)
        row = {"timestamp": chunk.index[-1], "mean_z": z.mean()}
        row.update(z.to_dict())
        records.append(row)
    return pd.DataFrame(records).set_index("timestamp")

print("Computing rolling Fisher Z (step=1, overlap=35/36) ...")
z_10min   = rolling_fisher_z(tdf, TARGET_COL, window=WINDOW, step=1)
z_signals = z_10min.drop(columns="mean_z", errors="ignore")
print(f"Windows: {len(z_10min):,}  |  Signals: {z_signals.shape[1]}")

# %%
fig, ax = plt.subplots(figsize=(16, 4))
ax.plot(z_10min.index, z_10min["mean_z"], lw=0.7, color="steelblue")
ax.axhline(0, color="grey", lw=0.8, ls="--")
ax.set_ylabel("Mean Fisher Z")
ax.set_xlabel("Time")
ax.set_title(f"Rolling 6h Spearman Fisher Z vs {TARGET_COL} - {TURBINE} (2021)")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fisher_z_timeseries.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Average correlation map: mean Fisher Z across all windows -> back-transform (tanh)
z_avg    = z_signals.mean().sort_values()
corr_avg = np.tanh(z_avg)
labels   = [c.split("(")[0].strip()[:40] for c in corr_avg.index]
colors   = ["coral" if v < 0 else "steelblue" for v in corr_avg.values]

fig, ax = plt.subplots(figsize=(10, 12))
ax.barh(labels, corr_avg.values, color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Average Spearman correlation (Fisher Z averaged)")
ax.set_title(f"Average Signal Correlation with {TARGET_COL} - {TURBINE}")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fisher_z_avg_correlation.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Insight:** Periods where mean Fisher Z drops towards zero indicate that signals have
# lost their usual relationship with power output - a hallmark of sensor degradation or
# fault. The 10-min step reveals fine-grained transient drops; the 50-min step shows
# sustained trends more clearly.

# %%
THRESHOLD = 0.5

summary = pd.DataFrame({
    "mean_z": z_signals.mean(),
    "std_z":  z_signals.std(),
    "min_z":  z_signals.min(),
    "max_z":  z_signals.max(),
}).sort_values("std_z", ascending=False)

summary["unstable"] = summary["std_z"] > THRESHOLD
summary.index = summary.index.str.split("(").str[0].str.strip()

print(f"Unstable signals (std_z > {THRESHOLD}): {summary['unstable'].sum()} / {len(summary)}")
summary.head(20)
