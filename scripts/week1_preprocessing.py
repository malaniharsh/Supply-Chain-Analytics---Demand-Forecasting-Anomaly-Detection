import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "supply_chain.db"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def load_raw_data(conn) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM daily_sales", conn, parse_dates=["date"])
    return df


def clean_category(df_cat: pd.DataFrame, category: str) -> pd.DataFrame:
    """Reindex to a full daily calendar, interpolate missing values."""
    df_cat = df_cat.set_index("date").sort_index()

    # Full daily calendar - this exposes any missing dates from raw logs
    full_range = pd.date_range(df_cat.index.min(), df_cat.index.max(), freq="D")
    df_cat = df_cat.reindex(full_range)
    df_cat.index.name = "date"

    # Fill category (constant) then interpolate numeric gaps
    df_cat["category"] = category
    numeric_cols = ["units_sold", "inventory_level", "unit_price", "revenue"]
    df_cat[numeric_cols] = df_cat[numeric_cols].interpolate(method="linear").bfill().ffill()

    # Flags default to 0 where missing
    for flag_col in ["is_holiday", "is_known_anomaly"]:
        df_cat[flag_col] = df_cat[flag_col].fillna(0).astype(int)

    df_cat["units_sold"] = df_cat["units_sold"].round().astype(int)

    return df_cat.reset_index()


def decompose_and_plot(weekly_series: pd.Series, category: str):
    """Decompose a weekly series into trend/seasonal/residual and save a plot."""
    result = seasonal_decompose(weekly_series, model="additive", period=52, extrapolate_trend="freq")

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(result.observed, color="#2563eb")
    axes[0].set_title(f"{category} — Weekly Units Sold: Observed")
    axes[1].plot(result.trend, color="#16a34a")
    axes[1].set_title("Trend")
    axes[2].plot(result.seasonal, color="#d97706")
    axes[2].set_title("Seasonality")
    axes[3].plot(result.resid, color="#dc2626")
    axes[3].set_title("Residual (Noise)")
    plt.tight_layout()

    out_path = OUT_DIR / f"decomposition_{category.replace(' ', '_')}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main():
    conn = sqlite3.connect(DB_PATH)
    raw = load_raw_data(conn)

    print(f"Loaded {len(raw):,} raw rows.")
    print(f"Missing values before cleaning:\n{raw.isna().sum()}\n")

    cleaned_frames = []
    for category, df_cat in raw.groupby("category"):
        cleaned = clean_category(df_cat, category)
        cleaned_frames.append(cleaned)

    cleaned_df = pd.concat(cleaned_frames, ignore_index=True)
    print(f"After reindexing full calendar per category: {len(cleaned_df):,} rows.")
    print(f"Missing values after cleaning:\n{cleaned_df.isna().sum()}\n")

    # Persist cleaned data
    cleaned_df.to_sql("cleaned_daily_sales", conn, if_exists="replace", index=False)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_clean_date_cat ON cleaned_daily_sales(date, category)"
    )
    conn.commit()

    # Weekly resample + decomposition per category
    print("Running seasonal decomposition per category...")
    for category, df_cat in cleaned_df.groupby("category"):
        s = df_cat.set_index("date")["units_sold"].resample("W").sum()
        out_path = decompose_and_plot(s, category)
        print(f"  {category}: saved -> {out_path.resolve()}")

    conn.close()
    print("\nWeek 1 complete. Cleaned data saved to table 'cleaned_daily_sales'.")
    saved_files = sorted(OUT_DIR.glob("decomposition_*.png"))
    print(f"\nOutput folder (absolute path): {OUT_DIR.resolve()}")
    print(f"Files now in that folder: {len(saved_files)}")
    for f in saved_files:
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
