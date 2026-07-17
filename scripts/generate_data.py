import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen", "Grocery", "Beauty"]
DB_PATH = Path(__file__).resolve().parents[1] / "data" / "supply_chain.db"

rng = np.random.default_rng(SEED)


def generate_category_series(category: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Builds a realistic daily sales/inventory series for one product category."""
    n = len(dates)
    t = np.arange(n)

    # Base demand level differs per category
    base_level = {
        "Electronics": 220,
        "Apparel": 180,
        "Home & Kitchen": 150,
        "Grocery": 400,
        "Beauty": 120,
    }[category]

    # Long-term growth trend (slow upward drift)
    trend = base_level + t * rng.uniform(0.01, 0.04)

    # Weekly seasonality (weekends higher for retail)
    weekday = dates.dayofweek
    weekly_season = np.where(weekday >= 5, 1.25, 1.0)

    # Yearly seasonality (holiday bump in Nov/Dec, summer dip in Jun/Jul)
    day_of_year = dates.dayofyear.to_numpy()
    yearly_season = 1 + 0.35 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    month_arr = dates.month.to_numpy()
    holiday_bump = np.where((month_arr == 11) | (month_arr == 12), 1.4, 1.0)

    # Random noise
    noise = rng.normal(0, base_level * 0.06, n)

    demand = trend * weekly_season * yearly_season * holiday_bump + noise
    demand = np.clip(demand, 5, None)

    # --- Inject anomalies (~1.5% of days) ---
    anomaly_flags = np.zeros(n, dtype=bool)
    n_anomalies = int(n * 0.015)
    anomaly_idx = rng.choice(n, size=n_anomalies, replace=False)
    for idx in anomaly_idx:
        anomaly_flags[idx] = True
        if rng.random() < 0.5:
            # Viral demand spike
            demand[idx] *= rng.uniform(2.5, 4.0)
        else:
            # Supplier delay / stockout crash
            demand[idx] *= rng.uniform(0.05, 0.25)

    units_sold = np.round(demand).astype(int)

    # Inventory: simple simulation - starts stocked, depletes with sales,
    # gets replenished roughly weekly
    inventory_level = np.zeros(n, dtype=int)
    stock = base_level * 14  # ~2 weeks of starting buffer
    for i in range(n):
        if dates[i].dayofweek == 0:  # Monday restock
            stock += int(base_level * 7 * rng.uniform(0.9, 1.15))
        stock -= units_sold[i]
        stock = max(stock, 0)
        inventory_level[i] = stock

    unit_price = {
        "Electronics": 85.0,
        "Apparel": 32.0,
        "Home & Kitchen": 45.0,
        "Grocery": 8.5,
        "Beauty": 22.0,
    }[category]

    revenue = np.round(units_sold * unit_price * rng.uniform(0.95, 1.05, n), 2)

    is_holiday = dates.month.to_numpy() == 12

    df = pd.DataFrame(
        {
            "date": dates,
            "category": category,
            "units_sold": units_sold,
            "inventory_level": inventory_level,
            "unit_price": unit_price,
            "revenue": revenue,
            "is_holiday": is_holiday.astype(int),
            "is_known_anomaly": anomaly_flags.astype(int),
        }
    )

    # --- Introduce messiness for Week 1 cleaning practice ---
    # A few missing dates (simulate gaps in logging)
    missing_idx = rng.choice(n, size=int(n * 0.01), replace=False)
    df.loc[missing_idx, "units_sold"] = np.nan

    return df


def main():
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    all_rows = []
    for cat in CATEGORIES:
        all_rows.append(generate_category_series(cat, dates))

    full_df = pd.concat(all_rows, ignore_index=True)

    # Randomly drop a handful of whole rows (missing dates in raw logs)
    drop_frac = 0.003
    drop_n = int(len(full_df) * drop_frac)
    drop_idx = rng.choice(full_df.index, size=drop_n, replace=False)
    full_df = full_df.drop(index=drop_idx).reset_index(drop=True)

    full_df["date"] = full_df["date"].dt.strftime("%Y-%m-%d")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    full_df.to_sql("daily_sales", conn, if_exists="replace", index=False)

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_date_category ON daily_sales(date, category)"
    )
    conn.commit()
    conn.close()

    print(f"Generated {len(full_df):,} rows across {len(CATEGORIES)} categories.")
    print(f"Database written to: {DB_PATH}")
    print(f"Date range: {full_df['date'].min()} to {full_df['date'].max()}")


if __name__ == "__main__":
    main()
