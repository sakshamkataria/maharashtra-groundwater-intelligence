"""Reproduce the chronological validation and final groundwater model."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Maharashtra_Groundwater_Cleaned_1996_2020.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "previous_gwl", "gap_days", "month_sin", "month_cos", "Latitude", "Longitude"
]


def build_lagged_records(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["observation_datetime"] = pd.to_datetime(data["observation_datetime"], errors="coerce")
    data["gwl_m_bgl"] = pd.to_numeric(data["gwl_m_bgl"], errors="coerce")
    data["year"] = data["observation_datetime"].dt.year
    data["month"] = data["observation_datetime"].dt.month

    # Safety check: never use suspected 99.99 values as real measurements.
    if "gwl_m_bgl_raw" in data.columns:
        data.loc[pd.to_numeric(data["gwl_m_bgl_raw"], errors="coerce").eq(99.99), "gwl_m_bgl"] = np.nan
    else:
        data.loc[data["gwl_m_bgl"].eq(99.99), "gwl_m_bgl"] = np.nan

    if "Monitoring_Series_ID" not in data.columns:
        data["Monitoring_Series_ID"] = (
            data["Station"].fillna("Unknown").astype(str)
            + "|" + data["District LGD Code"].astype(str)
            + "|" + data["Latitude"].map(lambda x: f"{x:.8f}")
            + "|" + data["Longitude"].map(lambda x: f"{x:.8f}")
        )

    data = data.dropna(subset=["gwl_m_bgl", "observation_datetime"]).sort_values(
        ["Monitoring_Series_ID", "observation_datetime"]
    ).copy()
    grouped = data.groupby("Monitoring_Series_ID", sort=False)
    data["previous_gwl"] = grouped["gwl_m_bgl"].shift(1)
    data["previous_date"] = grouped["observation_datetime"].shift(1)
    data["gap_days"] = (data["observation_datetime"] - data["previous_date"]).dt.days
    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)
    data = data.dropna(subset=["previous_gwl", "gap_days"])
    data = data[(data["gap_days"] > 0) & (data["gap_days"] <= 550)].copy()
    return data


def regression_metrics(actual, predicted):
    return {
        "mae_m": float(mean_absolute_error(actual, predicted)),
        "rmse_m": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, low_memory=False)
    lagged = build_lagged_records(data)
    train = lagged[lagged["year"] <= 2016]
    test = lagged[lagged["year"] >= 2017]

    if train.empty or test.empty:
        raise ValueError("Chronological train/test split produced an empty partition.")

    X_train, y_train = train[FEATURES], train["gwl_m_bgl"]
    X_test, y_test = test[FEATURES], test["gwl_m_bgl"]

    # Baseline: use the previous measurement as the next measurement estimate.
    baseline_pred = X_test["previous_gwl"].to_numpy()
    baseline_scores = regression_metrics(y_test, baseline_pred)

    # Compare a linear baseline with a modest Random Forest.
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    with threadpool_limits(limits=2):
        ridge.fit(X_train, y_train)
        ridge_pred = ridge.predict(X_test)
    ridge_scores = regression_metrics(y_test, ridge_pred)

    random_forest = RandomForestRegressor(
        n_estimators=40,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=2,
        random_state=42,
    )
    with threadpool_limits(limits=2):
        random_forest.fit(X_train, y_train)
        rf_pred = random_forest.predict(X_test)
    rf_scores = regression_metrics(y_test, rf_pred)

    # Refit the selected model on all eligible historical records for the app.
    final_model = RandomForestRegressor(
        n_estimators=40,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=2,
        random_state=42,
    )
    with threadpool_limits(limits=2):
        final_model.fit(lagged[FEATURES], lagged["gwl_m_bgl"])

    joblib.dump(final_model, MODEL_DIR / "groundwater_rf_model.joblib")

    results = {
        "model": "Random Forest Regressor",
        "features": FEATURES,
        "train_period": "1996-2016",
        "test_period": "2017-2020",
        "train_samples": int(len(train)),
        "test_samples": int(len(test)),
        "baseline_previous_observation": baseline_scores,
        "ridge_regression": ridge_scores,
        "random_forest": rf_scores,
        "mae_m": rf_scores["mae_m"],
        "rmse_m": rf_scores["rmse_m"],
        "r2": rf_scores["r2"],
        "interpretation": (
            "Retrospective one-step-ahead estimate of the next recorded observation. "
            "Not a current or operational groundwater forecast."
        ),
    }
    with open(MODEL_DIR / "model_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("Model training and validation complete.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
