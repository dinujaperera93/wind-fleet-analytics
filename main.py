"""
main.py - Penmanshiel Wind Farm Analytics Pipeline

Steps:
  1. Load 2021 SCADA + status CSVs (all 14 turbines)
  2. NaN handling
  3. Column selection using signal register
  4. Save to data/processed/
  5. EDA - power curves, correlation, fault analysis
  6. Signal quality + faulty sensor analysis

Dataset: https://zenodo.org/records/5946808
Run with: python main.py
Sync notebook: python -m jupytext --sync penmanshiel_analysis.py
"""
import sys
import runpy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from load_data import load_farm_scada, load_farm_status
from data_cleaning import handle_nulls, filter_signals, load_signal_register, summarise_errors
from eda import (
    plot_power_curves,
    plot_turbine_error_types,
    plot_turbine_error_heatmap,
)

ROOT          = Path(__file__).resolve().parent
BASE_DIR      = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR   = ROOT / "reports" / "figures"
SIGNAL_XLSX   = BASE_DIR / "Penmanshiel_WT_dataSignalMapping.xlsx"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":

    # 1. Load 2021 data - all 14 turbines
    print("Step 1: Load ")
    scada_raw = load_farm_scada(BASE_DIR, year=2021)
    status    = load_farm_status(BASE_DIR, year=2021)
    print(f"  Raw SCADA: {scada_raw.shape[0]:,} rows, {scada_raw['turbine_id'].nunique()} turbines")

    # 2. Column selection - keep only registered turbine signals
    print("\n Step 2: Column selection")
    signal_register = load_signal_register(SIGNAL_XLSX)
    scada_filtered  = filter_signals(scada_raw, signal_register)
    print(f"  Columns before: {scada_raw.shape[1] - 1}  |  after: {scada_filtered.shape[1] - 1}")

    # 3. NaN handling - multi-strategy imputation, preserve downtime NaNs
    print("\nStep 3: NaN handling")
    nan_before                  = scada_filtered.drop(columns="turbine_id").isna().sum().sum()
    scada_processed, impute_log = handle_nulls(scada_filtered, status=status)
    nan_after                   = scada_processed.drop(columns="turbine_id").isna().sum().sum()
    print(f"  NaN filled: {nan_before - nan_after:,}  |  remaining: {nan_after:,}")
    print(impute_log.to_string())

    # 4. Save processed data
    print("\nStep 4: Save")
    scada_processed.to_parquet(PROCESSED_DIR / "scada_clean.parquet")
    status.to_parquet(PROCESSED_DIR / "status.parquet")
    print(f"  scada_clean.parquet  ({scada_processed.shape[0]:,} rows, {scada_processed.shape[1]} cols)")
    print(f"  status.parquet       ({len(status):,} events)")

    # 5. EDA
    print("\nStep 5: EDA")
    plot_power_curves(scada_processed, FIGURES_DIR)

    top_faults = summarise_errors(status)
    print(top_faults.head(10).to_string())
    plot_turbine_error_types(top_faults, FIGURES_DIR)
    plot_turbine_error_heatmap(top_faults, FIGURES_DIR, value_col="frequency")
    plot_turbine_error_heatmap(top_faults, FIGURES_DIR, value_col="downtime_hrs")

    # 6. Signal quality analysis
    print("\nStep 6: Signal Quality")
    runpy.run_path(str(ROOT / "penmanshiel_analysis.py"), run_name="__main__")
