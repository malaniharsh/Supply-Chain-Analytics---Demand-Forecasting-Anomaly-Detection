import sqlite3
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "supply_chain.db"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

TEST_DAYS = 90
FORECAST_HORIZON = 90
MA_WINDOW = 14


def baseline_moving_average_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    """Naive baseline: repeat the last MA_WINDOW-day average for every future day."""
    avg = train.tail(MA_WINDOW).mean()
    return np.full(horizon, avg)


def evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return {"MAPE": round(mape, 2), "RMSE": round(rmse, 2)}


def fit_sarima_forecast(train: pd.Series, horizon: int):
    """Weekly-seasonal SARIMA model. Order kept modest for speed/stability."""
    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    forecast = fitted.get_forecast(steps=horizon)
    mean_forecast = forecast.predicted_mean
    conf_int = forecast.conf_int(alpha=0.20)  # 80% CI
    return mean_forecast, conf_int, fitted


def process_category(df_cat: pd.DataFrame, category: str, conn) -> dict:
    s = df_cat.set_index("date")["units_sold"].asfreq("D")
    s = s.interpolate()

    train, test = s.iloc[: -TEST_DAYS], s.iloc[-TEST_DAYS:]

    # --- Baseline ---
    baseline_pred = baseline_moving_average_forecast(train, len(test))
    baseline_scores = evaluate(test.values, baseline_pred)

    # --- SARIMA ---
    sarima_test_pred, _, _ = fit_sarima_forecast(train, len(test))
    sarima_scores = evaluate(test.values, sarima_test_pred.values)

    # --- Plot: test-period forecast vs actual ---
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(train.index[-60:], train.values[-60:], color="#94a3b8", label="Train (last 60d)")
    ax.plot(test.index, test.values, color="#2563eb", label="Actual")
    ax.plot(test.index, baseline_pred, color="#d97706", linestyle="--", label="Baseline (MA)")
    ax.plot(test.index, sarima_test_pred.values, color="#16a34a", label="SARIMA Forecast")
    ax.set_title(f"{category} — Forecast vs Actual (last {TEST_DAYS} days, held out)")
    ax.legend()
    plt.tight_layout()
    backtest_path = OUT_DIR / f"forecast_backtest_{category.replace(' ', '_')}.png"
    fig.savefig(backtest_path, dpi=120)
    plt.close(fig)
    print(f"    -> saved: {backtest_path.resolve()}")

    # --- Refit SARIMA on FULL series to forecast the next 90 real future days ---
    future_mean, future_ci, _ = fit_sarima_forecast(s, FORECAST_HORIZON)
    future_index = pd.date_range(s.index.max() + pd.Timedelta(days=1), periods=FORECAST_HORIZON, freq="D")

    future_df = pd.DataFrame(
        {
            "date": future_index,
            "category": category,
            "forecast_units": future_mean.values,
            "lower_ci": future_ci.iloc[:, 0].values,
            "upper_ci": future_ci.iloc[:, 1].values,
        }
    )
    future_df.to_sql("forecast_results", conn, if_exists="append", index=False)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(s.index[-90:], s.values[-90:], color="#2563eb", label="Recent Actual")
    ax.plot(future_df["date"], future_df["forecast_units"], color="#16a34a", label="90-Day Forecast")
    ax.fill_between(future_df["date"], future_df["lower_ci"], future_df["upper_ci"], color="#16a34a", alpha=0.15, label="80% CI")
    ax.set_title(f"{category} — Next 90-Day Demand Forecast")
    ax.legend()
    plt.tight_layout()
    future_path = OUT_DIR / f"forecast_future_{category.replace(' ', '_')}.png"
    fig.savefig(future_path, dpi=120)
    plt.close(fig)
    print(f"    -> saved: {future_path.resolve()}")

    return {
        "category": category,
        "baseline_MAPE": baseline_scores["MAPE"],
        "baseline_RMSE": baseline_scores["RMSE"],
        "sarima_MAPE": sarima_scores["MAPE"],
        "sarima_RMSE": sarima_scores["RMSE"],
    }


def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM cleaned_daily_sales", conn, parse_dates=["date"])

    # Clear old forecast table so re-runs don't duplicate rows
    conn.execute("DROP TABLE IF EXISTS forecast_results")
    conn.commit()

    scoreboard = []
    for category, df_cat in df.groupby("category"):
        print(f"Fitting models for {category}...")
        scores = process_category(df_cat, category, conn)
        scoreboard.append(scores)

    score_df = pd.DataFrame(scoreboard)
    score_df.to_sql("model_scores", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    print("\nModel evaluation (lower is better):")
    print(score_df.to_string(index=False))
    print("\nWeek 3 complete. Forecasts saved to table 'forecast_results', "
          "scores saved to 'model_scores'.")
    saved_files = sorted(OUT_DIR.glob("forecast_*.png"))
    print(f"\nOutput folder (absolute path): {OUT_DIR.resolve()}")
    print(f"Files now in that folder: {len(saved_files)}")
    for f in saved_files:
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
