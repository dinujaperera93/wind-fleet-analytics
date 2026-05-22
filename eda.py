import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3})


def plot_power_curves(scada, figures_dir):
    op = scada[
        (scada["Power (kW)"] > 50) &
        (scada["Wind speed (m/s)"].between(2, 25))
    ].copy()
    op["ws_bin"] = (op["Wind speed (m/s)"] / 0.5).round() * 0.5

    # Farm median curve used as reference instead of external OEM values
    farm_median = op.groupby("ws_bin")["Power (kW)"].median()

    turbines = sorted(op["turbine_id"].unique())
    ncols = 5
    nrows = (len(turbines) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 3.2), sharey=True)
    axes_flat = axes.flatten()
    p8_results = []

    for idx, tid in enumerate(turbines):
        ax = axes_flat[idx]
        tdf = op[op["turbine_id"] == tid]
        binned = tdf.groupby("ws_bin")["Power (kW)"].median().reset_index()

        ax.plot(farm_median.index, farm_median.values, color="grey", lw=1.5, ls="--", label="Farm median", zorder=1)
        ax.scatter(tdf["Wind speed (m/s)"], tdf["Power (kW)"], s=0.3, alpha=0.15, color="steelblue", zorder=2)
        ax.plot(binned["ws_bin"], binned["Power (kW)"], color="orangered", lw=2, label="Binned median", zorder=3)

        p8 = binned.loc[binned["ws_bin"].between(7.75, 8.25), "Power (kW)"]
        p8_results.append({"Turbine": tid, "P@8m/s (kW)": round(float(p8.mean()), 0) if len(p8) else float("nan")})

        ax.set_title(tid, fontsize=10)
        ax.set_xlim(0, 22)
        ax.set_ylim(-50, 2200)
        if idx % ncols == 0:
            ax.set_ylabel("Power (kW)")
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("Wind speed (m/s)")

    for j in range(len(turbines), len(axes_flat)):
        axes_flat[j].set_visible(False)

    axes_flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Power Curves - Penmanshiel 2021", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "plot_power_curves.png", dpi=150, bbox_inches="tight")
    plt.show()

    return pd.DataFrame(p8_results).set_index("Turbine")



def spearman_heatmap(scada, turbine_id, figures_dir):
    tdf = (
        scada[(scada["turbine_id"] == turbine_id) & (scada["Power (kW)"] > 50)]
        .drop(columns=["turbine_id", "Data Availability"], errors="ignore")
    )
    corr = tdf.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(22, 18))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)),
                ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.3, cbar_kws={"shrink": 0.6})
    ax.set_title(f"Spearman Correlation - {turbine_id} (operational periods)", fontsize=12)
    plt.tight_layout()
    fig.savefig(figures_dir / "plot_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()
    return corr


def fleet_spearman_heatmap(scada, figures_dir, power_col="Power (kW)"):
    """Compute per-turbine Spearman correlation matrices, average via Fisher Z, plot fleet map."""
    turbines = sorted(scada["turbine_id"].unique())
    z_stack  = []
    signals  = None

    for tid in turbines:
        tdf = (
            scada[(scada["turbine_id"] == tid) & (scada[power_col] > 50)]
            .drop(columns=["turbine_id", "Data Availability"], errors="ignore")
            .dropna(axis=1, how="all")
        )
        if tdf.shape[0] < 50:
            continue
        corr = tdf.corr(method="spearman")
        common = corr.columns if signals is None else signals.intersection(corr.columns)
        signals = common
        z = np.arctanh(corr.loc[common, common].values.clip(-0.9999, 0.9999))
        z_stack.append(z)
        print(f"  {tid}: {tdf.shape[0]:,} rows, {len(common)} signals")

    z_mean   = np.mean(z_stack, axis=0)
    corr_avg = pd.DataFrame(np.tanh(z_mean), index=signals, columns=signals)

    fig, ax = plt.subplots(figsize=(22, 18))
    sns.heatmap(
        corr_avg,
        mask=np.triu(np.ones_like(corr_avg, dtype=bool)),
        ax=ax, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.3, cbar_kws={"shrink": 0.6},
    )
    ax.set_title(
        f"Fleet-Average Spearman Correlation ({len(z_stack)} turbines, Fisher Z averaged)",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(figures_dir / "plot_correlation_matrix_fleet.png", dpi=150, bbox_inches="tight")
    plt.show()
    return corr_avg


# Keywords and categories that identify operational / external stops - not mechanical faults
_EXCLUDE_MESSAGE = [
    "battery", "wind < start", "low wind", "manual stop", "manual start",
    "grid", "curtail", "shadow", "noise", "ice", "bird", "bat",
    "sector management", "remote stop", "communication unavailable",
    "brake program",
]
_EXCLUDE_IEC = [
    "Full Performance",
    "Out of Environmental Specification",
    "Technical Standby",
]
_EXCLUDE_SERVICE = [
    "External stop (low wind speed)",
    "External stop (grid)",
    "External stop (climate)",
    "Manual stop",
    "System OK",
    "Remote stop",
    "Operating states",
]


def filter_mechanical_faults(status):
    # Keep only genuine mechanical fault events - remove operational and external stops.
    df = status.dropna(subset=["duration_min"])
    df = df[df["duration_min"] > 0]

    if "Status" in df.columns:
        df = df[df["Status"] == "Stop"]

    if "IEC category" in df.columns:
        df = df[~df["IEC category"].isin(_EXCLUDE_IEC)]

    if "Service contract category" in df.columns:
        pattern = "|".join(_EXCLUDE_SERVICE)
        df = df[~df["Service contract category"].str.contains(pattern, case=False, na=False)]

    if "Message" in df.columns:
        pattern = "|".join(_EXCLUDE_MESSAGE)
        df = df[~df["Message"].str.contains(pattern, case=False, na=False)]

    return df.reset_index(drop=True)


def filter_stop_faults(status):
    # Keep only positive-duration stop events.
    df = status.dropna(subset=["duration_min"]).copy()
    df = df[df["duration_min"] > 0]

    if "Status" in df.columns:
        df = df[df["Status"].astype(str).str.strip().str.lower() == "stop"]

    return df.reset_index(drop=True)


def fault_summary(status):
    # Grouped fault table: code × message × IEC category - with downtime, events, turbine count.
    mech = filter_mechanical_faults(status)
    cols = ["Code", "Message", "IEC category"]
    available = [c for c in cols if c in mech.columns]
    return (
        mech.groupby(available, dropna=False)
        .agg(
            events      =("duration_min", "count"),
            downtime_hrs=("duration_min", lambda x: x.sum() / 60),
            turbines    =("turbine_id",   "nunique"),
            avg_dur_min =("duration_min", "mean"),
        )
        .round({"downtime_hrs": 2, "avg_dur_min": 1})
        .sort_values("downtime_hrs", ascending=False)
    )


def plot_fault_analysis(status, figures_dir, n=10):
    mech = filter_mechanical_faults(status)

    print(f"All events     : {len(status):,}")
    print(f"Mechanical only: {len(mech):,}  "
          f"({len(mech)/len(status)*100:.1f}% of total)")
    print(f"Total mechanical downtime: {mech['duration_min'].sum()/60:.0f} hrs")

    label_col = mech.apply(
        lambda r: f"{r['Code']} - {str(r.get('Message',''))[:35]}", axis=1
    )
    mech = mech.copy()
    mech["label"] = label_col

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # 1. Top issues by total downtime
    ax = axes[0, 0]
    top_dt = (
        mech.groupby("label")["duration_min"]
        .sum().div(60)
        .nlargest(n)
        .sort_values()
    )
    top_dt.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Downtime (hours)")
    ax.set_title(f"Top {n} Mechanical Faults by Downtime")

    # 2. Fleet-wide spread - how many turbines affected per fault code
    ax = axes[0, 1]
    fleet_spread = (
        mech.groupby("label")["turbine_id"]
        .nunique()
        .nlargest(n)
        .sort_values()
    )
    colors = ["coral" if v == mech["turbine_id"].nunique() else "steelblue"
              for v in fleet_spread.values]
    fleet_spread.plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Number of turbines affected")
    ax.set_title(f"Fleet Spread - Top {n} Faults (coral = all turbines)")
    ax.axvline(mech["turbine_id"].nunique(), color="coral", lw=1, ls="--")

    # 3. Turbine downtime heatmap - which turbines are worst affected
    ax = axes[1, 0]
    top_codes = (
        mech.groupby("label")["duration_min"].sum()
        .nlargest(12).index.tolist()
    )
    pivot = (
        mech[mech["label"].isin(top_codes)]
        .pivot_table(index="label", columns="turbine_id",
                     values="duration_min", aggfunc="sum", fill_value=0)
        .div(60)
    )
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.3,
                cbar_kws={"label": "Downtime (hrs)", "shrink": 0.7})
    ax.set_title("Downtime (hrs) - Top Faults × Turbine")
    ax.set_xlabel("")
    ax.set_ylabel("")

    # 4. IEC category breakdown by turbine
    ax = axes[1, 1]
    if "IEC category" in mech.columns:
        iec_pivot = (
            mech.groupby(["turbine_id", "IEC category"])["duration_min"]
            .sum().div(60).unstack(fill_value=0)
        )
        iec_pivot.plot(kind="bar", ax=ax, stacked=True,
                       colormap="tab10", edgecolor="white", width=0.8)
        ax.set_xlabel("Turbine")
        ax.set_ylabel("Downtime (hrs)")
        ax.set_title("Mechanical Downtime by IEC Category per Turbine")
        ax.legend(fontsize=7, loc="upper right")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    plt.suptitle("Mechanical Fault Analysis - Penmanshiel 2021", fontsize=14)
    plt.tight_layout()
    fig.savefig(figures_dir / "fault_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_turbine_error_types(error_summary, figures_dir):
    turbine_counts = (
        error_summary.reset_index()
        .groupby("turbine_id")["Message"]
        .nunique()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))
    turbine_counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
    ax.set_ylabel("Number of genuine error types")
    ax.set_xlabel("Turbine")
    ax.set_title("Genuine Error Types per Turbine")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(figures_dir / "genuine_error_types_per_turbine.png", dpi=150, bbox_inches="tight")
    plt.show()

    return turbine_counts


def plot_turbine_error_heatmap(error_summary, figures_dir, value_col="frequency", top_n=15):
    data = error_summary.reset_index()
    if top_n is not None:
        top_messages = (
            data.groupby("Message")[value_col]
            .sum()
            .nlargest(top_n)
            .index
        )
        data = data[data["Message"].isin(top_messages)]

    pivot = data.pivot_table(
        index="Message",
        columns="turbine_id",
        values=value_col,
        aggfunc="sum",
        fill_value=0,
    )

    fig, ax = plt.subplots(figsize=(12, max(6, len(pivot) * 0.35)))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        linewidths=0.3,
        cbar_kws={"label": value_col.replace("_", " ").title(), "shrink": 0.7},
    )
    ax.set_title(f"Turbine x Genuine Error Heatmap ({value_col.replace('_', ' ')})")
    ax.set_xlabel("Turbine")
    ax.set_ylabel("Message")
    plt.tight_layout()
    fig.savefig(figures_dir / f"genuine_error_heatmap_{value_col}.png", dpi=150, bbox_inches="tight")
    plt.show()

    return pivot
