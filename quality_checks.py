import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_signal_ranges(xlsx_path):
    df = pd.read_excel(xlsx_path, engine="openpyxl").dropna(how="all")
    df = df[~df["TitleGreenbyte"].str.contains("PMU|GMS|Grid Meter", case=False, na=False)]
    df["MinValue"] = pd.to_numeric(df["MinValue"], errors="coerce")
    df["MaxValue"] = pd.to_numeric(df["MaxValue"], errors="coerce")
    return df.set_index("TitleGreenbyte")[["MinValue", "MaxValue"]]


def _match_signal(col, titles):
    for title in titles:
        if title in col:
            return title
    return None


def _flag_range(series, min_val, max_val):
    # Values outside the OEM acceptable range from the signal register.
    mask = pd.Series(False, index=series.index)
    if pd.notna(min_val):
        mask |= series < min_val
    if pd.notna(max_val):
        mask |= series > max_val
    return mask


def _flag_flat(series, window=6, tol=1e-3):
    # Rolling std near zero - stuck or frozen sensor.
    return series.rolling(window).std() < tol


def _flag_spike(series, window=7, k=4):
    # Single-point deviation from rolling median > k * IQR.
    med = series.rolling(window, center=True).median()
    q75 = series.rolling(window, center=True).quantile(0.75)
    q25 = series.rolling(window, center=True).quantile(0.25)
    iqr = (q75 - q25).clip(lower=0.1)
    return (series - med).abs() > k * iqr


def _flag_ramp(series, k=3.0):
    # Sustained period where many values sit far outside the IQR band - broad abnormal behaviour.
    # Unlike _flag_spike (single point), this catches gradual drift or step-changes.
    x = series.dropna()
    if len(x) < 20:
        return pd.Series(False, index=series.index)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return pd.Series(False, index=series.index)
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def _flag_regime_change(series, n_segments=6, threshold=1.5):
    # Detects a sudden persistent shift in signal mean between consecutive time segments.
    # A shift > threshold * global_std between adjacent segments is flagged.
    x = series.dropna()
    if len(x) < n_segments * 5:
        return 0
    global_std = x.std()
    if global_std == 0:
        return 0
    segs = np.array_split(x, n_segments)
    means = [s.mean() for s in segs]
    max_shift = max(abs(means[i + 1] - means[i]) for i in range(len(means) - 1))
    return 1 if max_shift / global_std > threshold else 0


def run_quality_filter(scada, xlsx_path):
    ranges = load_signal_ranges(xlsx_path)
    signal_cols = [c for c in scada.columns if c not in ("turbine_id", "Data Availability")]

    records = []
    for tid, group in scada.groupby("turbine_id"):
        for col in signal_cols:
            s = group[col].dropna()
            if len(s) < 10:
                continue

            title   = _match_signal(col, ranges.index)
            n_range = n_flat = n_spike = n_ramp = n_regime = 0

            if title is not None:
                row     = ranges.loc[title]
                n_range = int(_flag_range(group[col], row["MinValue"], row["MaxValue"]).sum())

            n_flat   = int(_flag_flat(group[col]).sum())
            n_spike  = int(_flag_spike(group[col]).sum())
            n_ramp   = int(_flag_ramp(group[col]).sum())
            n_regime = _flag_regime_change(group[col])

            total = n_range + n_flat + n_spike + n_ramp + n_regime
            if total > 0:
                records.append({
                    "turbine_id":  tid,
                    "signal":      col,
                    "n_range":     n_range,
                    "n_flat":      n_flat,
                    "n_spike":     n_spike,
                    "n_ramp":      n_ramp,
                    "n_regime":    n_regime,
                    "total_flags": total,
                    "pct_flagged": round(total / len(group) * 100, 2),
                })

    return pd.DataFrame(records).sort_values("total_flags", ascending=False)


def fault_correlation_analysis(scada, turbine_id, sensors, target=None,
                                start=None, end=None, window=36, step=1):
    """
    Rolling 6-hour Fisher Z health score for a targeted sensor group.

    Parameters
    ----------
    scada       : DataFrame with turbine_id column and DatetimeIndex
    turbine_id  : e.g. "WT01"
    sensors     : list of substrings to match signal names
                  e.g. ["bearing", "temperature"] or ["Wind speed", "Power"]
    target      : if given, correlate each sensor with this column;
                  if None, compute mean pairwise correlation within the group
    start, end  : optional date strings to slice the time frame e.g. "2021-03"
    window      : number of 10-min periods (default 36 = 6 hours)
    step        : window advance in periods (default 1 = 10-min step)

    Returns
    -------
    DataFrame indexed by timestamp with mean_z and one column per sensor pair / sensor
    """
    tdf = (
        scada[scada["turbine_id"] == turbine_id]
        .drop(columns="turbine_id")
        .sort_index()
    )
    if start or end:
        tdf = tdf.loc[start:end]
    tdf = tdf[tdf["Data Availability"] == 1].drop(columns="Data Availability", errors="ignore")

    # Select sensor columns by substring match
    sensor_cols = [c for c in tdf.columns if any(s.lower() in c.lower() for s in sensors)]
    if not sensor_cols:
        raise ValueError(f"No columns matched sensors={sensors}")

    if target and target not in tdf.columns:
        raise ValueError(f"Target column '{target}' not found")

    records = []
    for i in range(window, len(tdf) + 1, step):
        chunk = tdf.iloc[i - window : i]

        if target:
            if chunk[target].std() < 1e-6:
                continue
            r = chunk[sensor_cols].corrwith(chunk[target]).clip(-0.9999, 0.9999)
            z = np.arctanh(r)
        else:
            corr = chunk[sensor_cols].corr().clip(-0.9999, 0.9999)
            # Upper triangle only - unique pairs
            mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
            vals = corr.where(mask).stack()
            z = np.arctanh(vals)

        row = {"timestamp": chunk.index[-1], "mean_z": float(z.mean())}
        row.update(z.rename(str).to_dict())
        records.append(row)

    return pd.DataFrame(records).set_index("timestamp")


def plot_fault_health(health, turbine_id, sensors, anomaly_std=2.0, figures_dir=None):
    """
    Plot mean Fisher Z health score over time with anomaly band.

    Periods where mean_z drops below (mean - anomaly_std * std) are highlighted -
    the signal group has lost its normal internal correlation structure.
    """
    z = health["mean_z"]
    mu, sigma = z.mean(), z.std()
    threshold = mu - anomaly_std * sigma

    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(z.index, z, lw=0.8, color="steelblue", label="Mean Fisher Z")
    ax.axhline(mu,        color="grey",  lw=1,   ls="--", label=f"Mean ({mu:.2f})")
    ax.axhline(threshold, color="coral", lw=1.2, ls="--",
               label=f"Anomaly threshold ({anomaly_std}σ below mean)")
    ax.fill_between(z.index, z, threshold,
                    where=(z < threshold), color="coral", alpha=0.3, label="Anomaly region")
    ax.set_ylabel("Mean Fisher Z")
    ax.set_xlabel("Time")
    ax.set_title(f"Correlation Health Score - {turbine_id}  |  sensors: {', '.join(sensors)}")
    ax.legend(fontsize=8)
    plt.tight_layout()

    if figures_dir:
        fig.savefig(figures_dir / f"fault_health_{turbine_id}.png", dpi=150, bbox_inches="tight")
    plt.show()
    return fig
