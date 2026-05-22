import re
from pathlib import Path
import pandas as pd


def _find_header_row(filepath):
    # Returns the line number of the first line with 3+ commas (the column header row).
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.lstrip("#").strip().count(",") >= 3:
                return i
    raise ValueError(f"No header found: {filepath}")


def read_scada(filepath):
    # Loads one turbine SCADA CSV into a datetime-indexed DataFrame of 10-min means.
    row = _find_header_row(filepath)
    df = pd.read_csv(filepath, skiprows=row, header=0,
                     na_values=["NaN", "nan", ""], low_memory=False,
                     encoding="utf-8", encoding_errors="replace")
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    ts = df.columns[0]
    df[ts] = pd.to_datetime(df[ts], errors="coerce")
    df = df.set_index(ts).sort_index()
    df.index.name = "timestamp"
    drop = re.compile(r",\s*(Standard deviation|Minimum|Maximum|Min|Max|Std|StdDev)\b", re.I)
    df = df[[c for c in df.columns if not drop.search(c)]]
    return df.apply(pd.to_numeric, errors="coerce")


def read_status(filepath):
    # Loads one turbine status/fault CSV; converts Duration HH:MM:SS to duration_min.
    row = _find_header_row(filepath)
    df = pd.read_csv(filepath, skiprows=row, header=0,
                     na_values=["NaN"], low_memory=False,
                     encoding="utf-8", encoding_errors="replace")
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    for col in ("Timestamp start", "Timestamp end"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "Duration" in df.columns:
        df["duration_min"] = pd.to_timedelta(df["Duration"], errors="coerce").dt.total_seconds() / 60
    return df


def load_farm_scada(base_dir, year):
    # Batch-loads all turbine SCADA CSVs for a given year into one combined DataFrame.
    frames = []
    for fp in sorted(Path(base_dir).glob(f"*SCADA*{year}*/Turbine_Data_Penmanshiel_*.csv")):
        m = re.search(r"Penmanshiel_(\d+)_", fp.name)
        if not m:
            continue
        tid = f"WT{int(m.group(1)):02d}"
        df = read_scada(fp)
        df["turbine_id"] = tid
        frames.append(df)
        print(f"  {tid}  {df.shape[0]:,} rows")
    if not frames:
        raise ValueError(f"No SCADA files found for {year} in {base_dir}")
    return pd.concat(frames)


def load_farm_status(base_dir, year):
    # Batch-loads all turbine status CSVs for a given year into one combined DataFrame.
    frames = []
    for fp in sorted(Path(base_dir).glob(f"*SCADA*{year}*/Status_Penmanshiel_*.csv")):
        m = re.search(r"Penmanshiel_(\d+)_", fp.name)
        if not m:
            continue
        tid = f"WT{int(m.group(1)):02d}"
        df = read_status(fp)
        df["turbine_id"] = tid
        frames.append(df)
    if not frames:
        raise ValueError(f"No status files found for {year} in {base_dir}")
    return pd.concat(frames, ignore_index=True)
