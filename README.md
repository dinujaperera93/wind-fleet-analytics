# Penmanshiel Wind Farm - SCADA Analysis

Exploratory data analysis and signal quality assessment for the Penmanshiel wind farm SCADA dataset.

**Dataset:** [Zenodo 5946808](https://zenodo.org/records/5946808)  
**Site:** Penmanshiel, Scotland - 14 x Senvion MM82 turbines, 28.7 MW total  
**Period:** 2021 (January - June), 10-minute resolution

> **For all executed results, plots, and outputs refer to the notebook:**
> [`notebooks/penmanshiel_analysis.ipynb`](notebooks/penmanshiel_analysis.ipynb)

---

## Project Structure

```
├── penmanshiel_analysis.py     # Analysis script (source of truth - syncs to notebook)
├── main.py                     # Pipeline orchestrator: load -> clean -> EDA -> quality checks
├── load_data.py                # SCADA and status CSV loaders
├── data_cleaning.py            # NaN handling, column selection, fault aggregation
├── eda.py                      # Power curves, fleet Spearman correlation, fault plots
├── quality_checks.py           # Statistical signal quality checks
├── pyproject.toml              # Project dependencies
│
├── data/
│   ├── raw/                    # Zenodo dataset (SCADA CSVs, status CSVs, signal mapping)
│   └── processed/              # Parquet files written by main.py
│
├── notebooks/
│   └── penmanshiel_analysis.ipynb   # Executed notebook with all outputs
│
└── reports/
    └── figures/                # All saved plots (PNG)
```

---

## How to Run

```bash
pip install -r requirements.txt

# Full pipeline (load -> clean -> EDA -> quality checks)
python main.py

# Open the notebook
jupyter notebook notebooks/penmanshiel_analysis.ipynb

# After editing penmanshiel_analysis.py, sync to notebook
python -m jupytext --sync penmanshiel_analysis.py
```

---

## Workflow

### 1. Load (`load_data.py`)
Reads raw Greenbyte SCADA CSVs (14 turbines, 26,064 rows each). Each file has variable-length
`#`-prefixed metadata before the column header. The loader detects the header row by finding
the first line with 3+ commas, then reads from there. Duration strings (`HH:MM:SS`) in status
files are converted to decimal minutes using `pd.to_timedelta`.

### 2. Column Selection (`data_cleaning.py` - `filter_signals`)
The raw export contains ~134 columns including statistical variants (std, min, max) per signal.
The signal register (`Penmanshiel_WT_dataSignalMapping.xlsx`) defines the 64 turbine-level
signals to keep. Farm-level signals (PMU, GMS, Grid Meter) are excluded as they carry no
per-turbine information.

**Result:** 134 -> 64 columns retained.

### 3. NaN Handling (`data_cleaning.py` - `handle_nulls`)
Two strategies applied in order:

| Step | Cause | Strategy |
|---|---|---|
| 1 | Energy meter gap (DA=1) | Derive: kWh = Power (kW) x (10/60) - physically exact |
| 2 | Any remaining sensor gap (DA=1) | IterativeImputer - predicts each missing value from all other correlated signals |

Downtime rows (`Data Availability = 0` or overlapping a genuine fault event) are never touched.

**Result:** 926,904 readings filled (94.0%) - 58,878 NaNs retained as preserved downtime gaps.

> **Insight:** If NaN % is uniform across all turbines for a signal, the sensor was genuinely
> offline fleet-wide. If only one or two turbines show high NaN for a signal, it points to a
> turbine-specific sensor fault or extended downtime period.

### 3.1 Power Curves (`eda.py` - `plot_power_curves`)
Each turbine's binned median power curve (0.5 m/s bins) is plotted against the farm median
reference. Turbines tracking below the farm median across the mid-speed range indicate
underperformance.

### 3.2 Fleet-Average Spearman Correlation (`eda.py` - `fleet_spearman_heatmap`)
Per-turbine Spearman correlation matrices are computed on operational rows (`Power > 50 kW`),
Fisher Z transformed (`arctanh`), averaged across all 14 turbines, then back-transformed
(`tanh`). This suppresses turbine-specific noise and shows only correlations that hold
consistently fleet-wide.

> **Insight:** Energy Export is most strongly correlated with:
> - **Current L1 / L2 / L3** and **Voltage L1 / L2 / L3** - direct electrical output signals
> - **Rotor speed** and **Wind speed** - aerodynamic drive chain
> - **Transformer temperature** - load-driven heating
> - **Gear oil pump pressure** and **Gear oil inlet pressure** - mechanical load indicators
>
> Power-related features (Power kW, Apparent power, Grid current) are excluded from
> correlation-based sensor analysis to avoid circular relationships with the target.

### 4. Fault Analysis (`data_cleaning.py` - `filter_selected_faults`, `summarise_errors`)
Status logs record every event (91,852 total). Operational and external stops are filtered out
first, keeping only genuine mechanical faults. Results are grouped by fault code, message,
event type (Status), turbine, and month.

**Selected genuine faults:**
- Frequency converter not ready
- Missing gear oil (high rpm)
- Charging circuit pitch
- Smoke warning nacelle stop
- Service generator brushes

**Excluded (operational / external stops):**
- Battery test, Manual stop, Externally stopped, Hydraulic oil flushing operation,
  Cable autounwind, Max. wind speed, Icing (anemometer)

> **Insight:** Although the wind farm recorded over 91,000 status events in 2021, only 19 were
> identified as genuine turbine faults, contributing approximately 153 hours of downtime. The
> most significant issue was repeated nacelle smoke warnings in WT11 and WT12.

> **Insight:** WT11 was the most problematic turbine in the fleet, experiencing the highest
> number of genuine fault types, events, and downtime. The most frequent recurring issue was
> "Frequency converter not ready" in WT11, followed by "Charging circuit pitch" faults affecting
> WT07 and WT11, indicating potential converter-control and pitch-system reliability concerns.
> "Missing gear oil (high rpm)" events were observed across multiple turbines, suggesting
> intermittent drivetrain lubrication issues, while smoke warning nacelle stop events in WT11
> and WT12 contributed disproportionately to total downtime.

> **Insight:** WT11 and WT12 experienced the majority of their fault downtime at the beginning
> of the year, concentrated between January and March, with no further significant fault events
> for the rest of the period.

### 5. Quality Checks (`quality_checks.py` - `run_quality_filter`)
Five statistical checks applied to every turbine x signal combination. Any signal with at least
one flagged reading is reported. This can be used as a **faulty sensor identification method** -
a signal flagged consistently on one turbine but not others points to a sensor fault rather than
a process change.

| Check | Rule | Threshold | What it detects |
|---|---|---|---|
| **Range** | Value outside OEM min/max | Per-signal from signal register | Physically impossible reading |
| **Flat** | Rolling std < tolerance | std < 0.001 over 6 periods (1 hour) | Stuck or frozen sensor |
| **Spike** | Deviation from rolling median > k x IQR | k = 4, window = 7 periods | Transient outlier |
| **Ramp** | Value outside global Q1/Q3 band | k = 3 x IQR | Sustained drift or step-change |
| **Regime change** | Mean shift between adjacent segments | 6 segments, threshold = 1.5 x global std | Sudden persistent shift in signal level |

> **Insight:** The signal quality analysis identified 882 turbine-signal pairs exhibiting
> abnormal sensor behaviour. The most frequently flagged signals were "Metal particle count"
> and "Metal particle count counter," primarily due to extremely high flat-line behaviour,
> where the signals remained nearly constant for long periods. Since poor-quality sensors can
> distort anomaly detection and digital twin models, signal quality filtering is important
> before performing predictive maintenance analytics.

### 6. Rolling Fisher Z Correlation (`penmanshiel_analysis.py`)
A 6-hour sliding window (**36 steps x 10 min**, overlap = 35/36 = 5h 50min) computes
Spearman correlation between every signal and active power. The Fisher Z transform
(`z = arctanh(r)`) converts the bounded correlation [-1, 1] to an unbounded scale,
making window-level averages meaningful.

Three outputs are produced:
1. **Fisher Z vs time** - mean Fisher Z per window plotted over the full year
2. **Average correlation map** - mean Fisher Z across all windows back-transformed (tanh)
   to give one stable correlation estimate per signal
3. **Per-signal instability table** - signals ranked by Fisher Z std (most erratic first)

> **Insight:** A signal whose Fisher Z drops sharply or becomes erratic over time is a
> faulty sensor candidate - it has lost its normal relationship with power output.

**Result:** 51 of 63 signals on WT01 flagged as unstable (std_z > 0.5).

---
