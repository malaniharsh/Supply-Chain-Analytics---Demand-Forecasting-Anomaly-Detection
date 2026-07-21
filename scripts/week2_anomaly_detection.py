import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "supply_chain.db"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

ROLLING_WINDOW = 14
Z_THRESHOLD = 3.0


def flag_zscore(df: pd.DataFrame) -> pd.Series:
    roll_mean = df["units_sold"].rolling(ROLLING_WINDOW, min_periods=5, center=True).mean()
    roll_std = df["units_sold"].rolling(ROLLING_WINDOW, min_periods=5, center=True).std()
    z = (df["units_sold"] - roll_mean) / roll_std.replace(0, np.nan)
    return (z.abs() > Z_THRESHOLD).fillna(False)


def flag_iqr(df: pd.DataFrame) -> pd.Series:
    q1 = df["units_sold"].quantile(0.25)
    q3 = df["units_sold"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (df["units_sold"] < lower) | (df["units_sold"] > upper)


def flag_isolation_forest(df: pd.DataFrame) -> pd.Series:
    features = df[["units_sold", "inventory_level"]].copy()
    model = IsolationForest(
        n_estimators=200, contamination=0.02, random_state=42
    )
    preds = model.fit_predict(features)  # -1 = anomaly, 1 = normal
    return pd.Series(preds == -1, index=df.index)


def contextualize(row: pd.Series) -> str:
    reasons = []
    if row["is_holiday"] == 1:
        reasons.append("holiday period")
    if row["date"].dayofweek >= 5:
        reasons.append("weekend")
    if row["units_sold"] == 0 or row["inventory_level"] <= 5:
        reasons.append("possible stockout")
    if not reasons:
        reasons.append("no obvious calendar explanation — investigate")
    return "; ".join(reasons)


def process_category(df_cat: pd.DataFrame) -> pd.DataFrame:
    df_cat = df_cat.sort_values("date").reset_index(drop=True)
    df_cat["flag_zscore"] = flag_zscore(df_cat)
    df_cat["flag_iqr"] = flag_iqr(df_cat)
    df_cat["flag_isoforest"] = flag_isolation_forest(df_cat)

    vote_count = (
        df_cat["flag_zscore"].astype(int)
        + df_cat["flag_iqr"].astype(int)
        + df_cat["flag_isoforest"].astype(int)
    )
    df_cat["confirmed_anomaly"] = vote_count >= 2
    df_cat["context"] = df_cat.apply(
        lambda r: contextualize(r) if r["confirmed_anomaly"] else "", axis=1
    )
    return df_cat


def plot_anomalies(df_cat: pd.DataFrame, category: str):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(df_cat["date"], df_cat["units_sold"], color="#2563eb", linewidth=1, label="Units Sold")
    anomalies = df_cat[df_cat["confirmed_anomaly"]]
    ax.scatter(anomalies["date"], anomalies["units_sold"], color="#dc2626", s=35, zorder=5, label="Confirmed Anomaly")
    ax.set_title(f"{category} — Daily Units Sold with Detected Anomalies")
    ax.legend()
    plt.tight_layout()
    out_path = OUT_DIR / f"anomalies_{category.replace(' ', '_')}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM cleaned_daily_sales", conn, parse_dates=["date"])

    results = []
    for category, df_cat in df.groupby("category"):
        processed = process_category(df_cat)
        n_flagged = processed["confirmed_anomaly"].sum()
        n_known = processed["is_known_anomaly"].sum()
        overlap = processed.loc[processed["confirmed_anomaly"] & (processed["is_known_anomaly"] == 1)].shape[0]
        print(
            f"{category:16s} | confirmed anomalies: {n_flagged:3d} "
            f"| known injected anomalies: {n_known:3d} "
            f"| overlap (caught): {overlap:3d}"
        )
        out_path = plot_anomalies(processed, category)
        print(f"    -> saved: {out_path.resolve()}")
        results.append(processed)

    result_df = pd.concat(results, ignore_index=True)
    result_df.to_sql("anomaly_flags", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    print(f"\nWeek 2 complete. {result_df['confirmed_anomaly'].sum()} total confirmed anomalies "
          f"saved to table 'anomaly_flags'.")
    saved_files = sorted(OUT_DIR.glob("anomalies_*.png"))
    print(f"\nOutput folder (absolute path): {OUT_DIR.resolve()}")
    print(f"Files now in that folder: {len(saved_files)}")
    for f in saved_files:
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
