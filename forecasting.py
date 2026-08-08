from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


DEFAULT_HORIZONS = {
    "15 minutes": 1,
    "30 minutes": 2,
    "1 hour": 4,
    "2 hours": 8,
}
TARGET_OPTIONS = ["Total Demand", "Sales Count", "Redemption Count"]
MODEL_OPTIONS = [
    "Naive",
    "Moving Average",
    "Linear Regression",
    "Random Forest",
    "Gradient Boosting",
]
if XGBOOST_AVAILABLE:
    MODEL_OPTIONS.append("XGBoost")

LAGS = [1, 2, 4, 8, 12, 24, 96]
ROLLING_WINDOWS = [4, 8, 16, 96]


@dataclass
class PreparedDataset:
    frame: pd.DataFrame
    summary: dict[str, Any]
    feature_columns: list[str]
    target: str


def load_and_prepare(path: str | Path, target: str = "Total Demand") -> PreparedDataset:
    """Read the raw CSV and produce a strictly ordered, 15-minute time series."""
    raw = pd.read_csv(path)
    required = {"Timestamp", "Sales Count", "Redemption Count"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if target not in TARGET_OPTIONS:
        raise ValueError(f"Unsupported target: {target}")

    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce")
    raw["Sales Count"] = pd.to_numeric(raw["Sales Count"], errors="coerce")
    raw["Redemption Count"] = pd.to_numeric(raw["Redemption Count"], errors="coerce")
    raw = raw.dropna(subset=["Timestamp", "Sales Count", "Redemption Count"])
    raw = raw.sort_values("Timestamp")
    duplicate_count = int(raw["Timestamp"].duplicated().sum())

    base = (
        raw.groupby("Timestamp")[["Sales Count", "Redemption Count"]]
        .sum()
        .sort_index()
    )
    full_index = pd.date_range(base.index.min(), base.index.max(), freq="15min")
    expected_intervals = len(full_index)
    series = base.reindex(full_index)
    series.index.name = "Timestamp"
    series["was_observed"] = series[["Sales Count", "Redemption Count"]].notna().all(axis=1)
    series["is_interpolated"] = False

    missing_before = series[["Sales Count", "Redemption Count"]].isna().any(axis=1)
    interpolated = series[["Sales Count", "Redemption Count"]].interpolate(
        method="time",
        limit=4,
        limit_area="inside",
    )
    interpolated_mask = missing_before & interpolated.notna().all(axis=1)
    series[["Sales Count", "Redemption Count"]] = interpolated
    series.loc[interpolated_mask, "is_interpolated"] = True
    series = series.dropna(subset=["Sales Count", "Redemption Count"]).copy()
    series["Total Demand"] = series["Sales Count"] + series["Redemption Count"]
    series["is_weekend"] = (series.index.dayofweek >= 5).astype(int)
    series["hour"] = series.index.hour + series.index.minute / 60
    series["day_of_week"] = series.index.dayofweek
    series["month"] = series.index.month

    feature_columns = _feature_columns(series, target)
    summary = {
        "original_rows": int(len(raw)),
        "prepared_rows": int(len(series)),
        "duplicates_removed": duplicate_count,
        "expected_intervals": expected_intervals,
        "missing_intervals": int(missing_before.sum()),
        "interpolated_intervals": int(interpolated_mask.sum()),
        "masked_long_gaps": int(missing_before.sum() - interpolated_mask.sum()),
        "start": series.index.min(),
        "end": series.index.max(),
        "span_days": int((series.index.max() - series.index.min()).days),
        "median_target": float(series[target].median()),
        "max_target": float(series[target].max()),
    }
    return PreparedDataset(series, summary, feature_columns, target)


def _feature_columns(frame: pd.DataFrame, target: str) -> list[str]:
    columns = [f"lag_{lag}" for lag in LAGS]
    columns += [
        f"rolling_mean_{window}" for window in ROLLING_WINDOWS
    ] + [f"rolling_std_{window}" for window in ROLLING_WINDOWS]
    columns += [f"rolling_max_{window}" for window in ROLLING_WINDOWS]
    columns += [
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_interpolated",
    ]
    return columns


def make_supervised(
    dataset: PreparedDataset,
    target: str,
    horizon_steps: int,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Create a leakage-safe direct-forecast table for one horizon."""
    data = dataset.frame.copy()
    features = _make_feature_frame(data, target)
    y = data[target].shift(-horizon_steps).rename("actual")
    valid = features.notna().all(axis=1) & y.notna()
    return features.loc[valid], y.loc[valid], list(features.columns)


def _make_feature_frame(data: pd.DataFrame, target: str) -> pd.DataFrame:
    source = data[target].shift(1)
    features = pd.DataFrame(index=data.index)
    for lag in LAGS:
        features[f"lag_{lag}"] = data[target].shift(lag)
    for window in ROLLING_WINDOWS:
        features[f"rolling_mean_{window}"] = source.rolling(window).mean()
        features[f"rolling_std_{window}"] = source.rolling(window).std()
        features[f"rolling_max_{window}"] = source.rolling(window).max()

    hour = data.index.hour + data.index.minute / 60
    dow = data.index.dayofweek
    features["hour"] = hour
    features["day_of_week"] = dow
    features["month"] = data.index.month
    features["is_weekend"] = (dow >= 5).astype(int)
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    features["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    features["is_interpolated"] = data["is_interpolated"].astype(int)
    return features


def _build_model(model_name: str, seed: int = 42):
    if model_name == "Linear Regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=70,
            max_depth=18,
            min_samples_leaf=2,
            max_features=0.75,
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "Gradient Boosting":
        return GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            loss="huber",
            random_state=seed,
        )
    if model_name == "XGBoost" and XGBOOST_AVAILABLE:
        return XGBRegressor(
            n_estimators=180,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=4,
        )
    raise ValueError(f"{model_name} is not available.")


def _predictions(
    model_name: str,
    model,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    current_values: pd.Series,
) -> np.ndarray:
    if model_name == "Naive":
        return current_values.to_numpy(dtype=float)
    if model_name == "Moving Average":
        return x_test["rolling_mean_4"].to_numpy(dtype=float)
    return np.maximum(0, model.predict(x_test))


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    nonzero = np.abs(actual) > 1e-9
    mape = (
        float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
        if nonzero.any()
        else 0.0
    )
    peak_threshold = np.quantile(actual, 0.9)
    peak_actual = actual >= peak_threshold
    peak_miss_rate = (
        float(np.mean(predicted[peak_actual] < peak_threshold) * 100)
        if peak_actual.any()
        else 0.0
    )
    residual_std = float(np.std(actual - predicted, ddof=1)) if len(actual) > 1 else 0.0
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE (%)": mape,
        "Peak miss rate (%)": peak_miss_rate,
        "residual_std": residual_std,
        "95% interval width": 2 * 1.96 * residual_std,
    }


def evaluate_models(
    dataset: PreparedDataset,
    model_names: list[str],
    horizons: list[int],
    max_training_rows: int = 60_000,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for horizon in horizons:
        features, y, columns = make_supervised(dataset, dataset.target, horizon)
        split = max(1, int(len(features) * 0.8))
        x_train, x_test = features.iloc[:split], features.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]
        if len(x_train) > max_training_rows:
            x_train = x_train.tail(max_training_rows)
            y_train = y_train.loc[x_train.index]
        current_values = dataset.frame.loc[x_test.index, dataset.target].astype(float)

        for model_name in model_names:
            model = None
            if model_name not in {"Naive", "Moving Average"}:
                model = _build_model(model_name)
                model.fit(x_train[columns], y_train)
            predicted = _predictions(model_name, model, x_test[columns], y_test, current_values)
            result = _metrics(y_test.to_numpy(), predicted)
            result.update(
                {
                    "Model": model_name,
                    "Horizon steps": horizon,
                    "Horizon": _horizon_label(horizon),
                    "n_test": len(y_test),
                }
            )
            results.append(result)
    return results


def _infer_target(dataset: PreparedDataset) -> str:
    return dataset.target


def _horizon_label(steps: int) -> str:
    return {1: "15 minutes", 2: "30 minutes", 4: "1 hour", 8: "2 hours"}.get(
        steps, f"{steps * 15} minutes"
    )


def forecast_next(
    dataset: PreparedDataset,
    model_name: str,
    horizons: list[int],
    max_training_rows: int = 60_000,
) -> pd.DataFrame:
    """Fit direct models on all available history and forecast future intervals."""
    target = _infer_target(dataset)
    rows = []
    for horizon in horizons:
        features, y, columns = make_supervised(dataset, target, horizon)
        if len(features) > max_training_rows:
            features = features.tail(max_training_rows)
            y = y.loc[features.index]
        if model_name == "Naive":
            point = float(dataset.frame[target].iloc[-1])
        elif model_name == "Moving Average":
            latest_features = _make_feature_frame(dataset.frame, target).iloc[[-1]]
            point = float(latest_features["rolling_mean_4"].iloc[0])
        else:
            model = _build_model(model_name)
            model.fit(features[columns], y)
            latest_x = _make_feature_frame(dataset.frame, target).iloc[[-1]][columns]
            point = float(max(0, model.predict(latest_x)[0]))
        residual = _residual_scale(dataset, target, model_name, horizon, max_training_rows)
        timestamp = dataset.frame.index.max() + pd.Timedelta(minutes=15 * horizon)
        rows.append(
            {
                "timestamp": timestamp,
                "horizon_steps": horizon,
                "horizon": _horizon_label(horizon),
                "forecast": point,
                "lower": max(0.0, point - 1.96 * residual),
                "upper": point + 1.96 * residual,
                "interval_width": 2 * 1.96 * residual,
            }
        )
    return pd.DataFrame(rows)


def _residual_scale(
    dataset: PreparedDataset,
    target: str,
    model_name: str,
    horizon: int,
    max_training_rows: int,
) -> float:
    features, y, columns = make_supervised(dataset, target, horizon)
    split = max(1, int(len(features) * 0.8))
    x_train, x_test = features.iloc[:split], features.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    if len(x_train) > max_training_rows:
        x_train = x_train.tail(max_training_rows)
        y_train = y_train.loc[x_train.index]
    if model_name == "Naive":
        prediction = dataset.frame.loc[x_test.index, target].to_numpy(dtype=float)
    elif model_name == "Moving Average":
        prediction = x_test["rolling_mean_4"].to_numpy(dtype=float)
    else:
        model = _build_model(model_name)
        model.fit(x_train[columns], y_train)
        prediction = np.maximum(0, model.predict(x_test[columns]))
    scale = float(np.std(y_test.to_numpy() - prediction, ddof=1))
    return max(scale, float(dataset.frame[target].std() * 0.05), 0.1)


def metric_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    table = pd.DataFrame(results)
    order = [
        "Model",
        "Horizon",
        "Horizon steps",
        "MAE",
        "RMSE",
        "MAPE (%)",
        "Peak miss rate (%)",
        "95% interval width",
        "n_test",
    ]
    return table[order].sort_values(["Horizon steps", "RMSE"]).reset_index(drop=True)