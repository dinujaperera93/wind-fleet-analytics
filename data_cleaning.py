import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

from eda import filter_mechanical_faults

_INTERVAL_HRS = 10 / 60
_GENUINE_FAULT_MESSAGES = [
    "Frequency converter not ready",
    "Missing gear oil (high rpm)",
    "Charging circuit pitch",
    "Smoke warning nacelle stop",
    "Service generator brushes",
]


def _status_fault_mask(index, status, turbine_id):
    # True where timestamp falls inside a mechanical fault event for this turbine.
    mask = pd.Series(False, index=index)
    if status is None:
        return mask
    mech = filter_mechanical_faults(status)
    for _, row in mech[mech["turbine_id"] == turbine_id].iterrows():
        ts, te = row.get("Timestamp start"), row.get("Timestamp end")
        if pd.notna(ts) and pd.notna(te):
            mask |= (index >= ts) & (index <= te)
    return mask


def load_signal_register(xlsx_path):
    df = pd.read_excel(xlsx_path, engine="openpyxl").dropna(how="all")
    turbine_sigs = df[~df["TitleGreenbyte"].str.contains("PMU|GMS|Grid Meter", case=False, na=False)]
    return turbine_sigs["TitleGreenbyte"].tolist()


def filter_signals(scada_df, signal_register):
    always_keep = {"turbine_id", "Data Availability"}
    selected = [
        col for col in scada_df.columns
        if col in always_keep or any(title in col for title in signal_register)
    ]
    return scada_df[selected]


def handle_nulls(df, status=None):
    """
    Two-step NaN imputation. Downtime rows (DA=0 or overlapping a status fault) are never touched.

    Step 1 - Energy formula  : Energy Export = Power (kW) x (10/60)  [physics-exact]
    Step 2 - IterativeImputer: all remaining sensor gaps on operational rows are filled
                               using all other signals as predictors (multivariate regression).
                               PCA loadings in the notebook validate that strong predictors exist.

    Returns (df_clean, audit)
    """
    signal_cols = [c for c in df.columns if c not in ("turbine_id", "Data Availability")]
    audit_rows  = []

    def _impute(group):
        tid      = group["turbine_id"].iloc[0]
        g        = group.copy().sort_index()
        orig     = g[signal_cols].copy()
        orig_nan = orig.isna()

        da_down   = (g["Data Availability"] == 0) if "Data Availability" in g.columns \
                     else pd.Series(False, index=g.index)
        st_down   = _status_fault_mask(g.index, status, tid)
        no_impute = da_down | st_down

        s = orig.copy()

        # Step 1: Energy Export from Power
        power_col = next((c for c in signal_cols if c == "Power (kW)"), None)
        if power_col:
            for col in signal_cols:
                if "energy" not in col.lower():
                    continue
                fill = orig_nan[col] & ~no_impute
                if fill.any():
                    s.loc[fill, col] = (s.loc[fill, power_col] * _INTERVAL_HRS).clip(lower=0)
        snap1 = s.isna()

        # Step 2: IterativeImputer on all operational signals
        op_idx = g.index[~no_impute]
        n_iter = 0
        if snap1.loc[op_idx].any().any():
            sub = s.loc[op_idx, signal_cols]
            try:
                filled = pd.DataFrame(
                    IterativeImputer(max_iter=5, random_state=42).fit_transform(sub),
                    index=sub.index, columns=signal_cols,
                )
                for col in signal_cols:
                    rows = snap1.loc[op_idx, col]
                    rows = rows[rows].index
                    if len(rows):
                        s.loc[rows, col] = filled.loc[rows, col]
                        n_iter += len(rows)
            except Exception:
                pass
        snap2 = s.isna()

        ni = no_impute.values[:, np.newaxis]
        audit_rows.append({
            "turbine_id":           tid,
            "original_nan":         int(orig_nan.values.sum()),
            "preserved_downtime":   int((orig_nan.values  &  ni).sum()),
            "filled_energy_power":  int((orig_nan.values  & ~snap1.values & ~ni).sum()),
            "filled_iterative":     int((snap1.values     & ~snap2.values & ~ni).sum()),
            "remaining_nan":        int(snap2.values.sum()),
        })

        g[signal_cols] = s
        return g

    result = df.groupby("turbine_id", group_keys=False).apply(_impute)
    return result, pd.DataFrame(audit_rows).set_index("turbine_id")


def filter_selected_faults(status):
    stop_faults = status.dropna(subset=["duration_min"]).copy()
    stop_faults = stop_faults[stop_faults["duration_min"] > 0]
    if "Status" in stop_faults.columns:
        stop_faults = stop_faults[
            stop_faults["Status"].astype(str).str.strip().str.lower() == "stop"
        ]
    if "Message" in stop_faults.columns:
        stop_faults["Message"] = stop_faults["Message"].astype(str).str.strip()
        stop_faults = stop_faults[
            stop_faults["Message"].isin(_GENUINE_FAULT_MESSAGES)
        ]
    return stop_faults


def summarise_errors(status):
    stop_faults = filter_selected_faults(status).copy()
    if "Timestamp start" in stop_faults.columns:
        stop_faults["month"] = (
            stop_faults["Timestamp start"].dt.to_period("M").astype(str)
        )
    else:
        stop_faults["month"] = "Unknown"

    group_cols = [c for c in ["Code", "Message", "Status", "turbine_id", "month"]
                  if c in stop_faults.columns]

    return (
        stop_faults
        .groupby(group_cols, dropna=False)
        .agg(
            frequency   =("duration_min", "count"),
            downtime_hrs=("duration_min", lambda x: x.sum() / 60),
            avg_dur_min =("duration_min", "mean"),
        )
        .round({"downtime_hrs": 2, "avg_dur_min": 1})
        .sort_values("downtime_hrs", ascending=False)
    )


def list_error_types(status):
    stop_faults = status.dropna(subset=["duration_min"]).copy()
    stop_faults = stop_faults[stop_faults["duration_min"] > 0]
    if "Status" in stop_faults.columns:
        stop_faults = stop_faults[
            stop_faults["Status"].astype(str).str.strip().str.lower() == "stop"
        ]
    messages = stop_faults.get("Message", pd.Series(dtype="object")).dropna().astype(str).str.strip()
    return sorted(messages[messages.ne("")].unique().tolist())


def summarise_turbine_errors(status):
    grouped = summarise_errors(status).reset_index()
    return (
        grouped.groupby("turbine_id", dropna=False)
        .agg(
            error_types=("Message", "nunique"),
            total_events=("frequency", "sum"),
            total_downtime_hrs=("downtime_hrs", "sum"),
        )
        .sort_values(["error_types", "total_events", "total_downtime_hrs"], ascending=False)
    )
