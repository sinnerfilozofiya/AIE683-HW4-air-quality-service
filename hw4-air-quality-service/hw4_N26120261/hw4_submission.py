"""HW4 submission module. The autograder imports exactly these four names.

The grader builds the hourly frame exactly like feed.load_hourly() (clean data) and checks:
make_features (horizon, no look-ahead), build_pipeline (accuracy on a grader time window),
create_app (serving contract) and detect_drift (on grader-generated samples).
"""
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, create_model
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON = 24
PM_LAGS = (0, 1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 168)
ROLL_WINDOWS = (6, 12, 24, 72, 168)
WEATHER = ("DEWP", "TEMP", "PRES", "Iws", "Is", "Ir")
WIND = ("NE", "NW", "SE", "cv")
_NUMERIC = ("pm2.5",) + WEATHER

# A column counts as drifted only when the shift is large, not when a big
# sample makes a tiny difference "significant".
_KS_P = 1e-3
_KS_STAT = 0.10
_PSI = 0.25


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Input: hourly frame as returned by feed.load_hourly() (DatetimeIndex).
    Output: one row per forecast origin t (same DatetimeIndex), numeric feature columns computed from data
    available at time t only, plus a column "target" = pm2.5 at t + 24 h (NaN where unknown)."""
    pm = df["pm2.5"].astype(float)
    features = pd.DataFrame(index=df.index)

    for lag in PM_LAGS:
        features[f"pm_lag_{lag}"] = pm if lag == 0 else pm.shift(lag)
    for window in ROLL_WINDOWS:
        features[f"pm_mean_{window}"] = pm.rolling(window, min_periods=1).mean()
        features[f"pm_std_{window}"] = pm.rolling(window, min_periods=2).std()
    features["pm_delta_1"] = features["pm_lag_0"] - features["pm_lag_1"]
    features["pm_delta_24"] = features["pm_lag_0"] - features["pm_lag_24"]

    for column in WEATHER:
        values = df[column].astype(float)
        features[column] = values
        features[f"{column}_lag_24"] = values.shift(24)

    wind = df["cbwd"].astype(str)
    for direction in WIND:
        features[f"cbwd_{direction}"] = (wind == direction).astype(float)

    # The clock time of the origin and of t+24h is known when the forecast is made.
    # It is taken from the index, not from any later observation.
    origin = df.index
    target_time = origin + pd.Timedelta(hours=HORIZON)
    for prefix, when in (("origin", origin), ("target", target_time)):
        hour = when.hour.astype(float)
        day = when.dayofweek.astype(float)
        month = when.month.astype(float)
        features[f"{prefix}_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        features[f"{prefix}_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        features[f"{prefix}_dow_sin"] = np.sin(2 * np.pi * day / 7.0)
        features[f"{prefix}_dow_cos"] = np.cos(2 * np.pi * day / 7.0)
        features[f"{prefix}_month_sin"] = np.sin(2 * np.pi * month / 12.0)
        features[f"{prefix}_month_cos"] = np.cos(2 * np.pi * month / 12.0)

    features["target"] = pm.shift(-HORIZON)
    return features


def build_pipeline() -> BaseEstimator:
    """Return an UNFITTED regressor for make_features(...) without the "target" column (NaN may occur)."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.08,
        max_iter=160,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=0,
    )


def create_app(model) -> FastAPI:
    """Serve a FITTED model (fitted on a DataFrame, so model.feature_names_in_ exists).

    POST /predict with {"rows": [{<feature>: number or null, ...}, ...]}
    returns {"predictions": [float, ...]} in the same order; invalid requests return HTTP 422."""
    names = [str(name) for name in model.feature_names_in_]
    row_model = create_model(
        "PredictRow",
        __config__=ConfigDict(extra="forbid"),
        **{name: (float | None, ...) for name in names},
    )

    class PredictRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        rows: list[row_model]  # type: ignore[valid-type]

    app = FastAPI()

    @app.post("/predict")
    def predict(body: PredictRequest) -> dict:
        if not body.rows:
            return {"predictions": []}
        frame = pd.DataFrame([row.model_dump() for row in body.rows], columns=names)
        predictions = model.predict(frame)
        return {"predictions": [float(value) for value in predictions]}

    return app


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < 20 or len(current) < 20:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_pct = np.histogram(reference, bins=edges)[0].astype(float)
    cur_pct = np.histogram(current, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_pct / ref_pct.sum(), 1e-4, None)
    cur_pct = np.clip(cur_pct / cur_pct.sum(), 1e-4, None)
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _psi_categories(reference: pd.Series, current: pd.Series) -> float:
    levels = sorted(set(reference.astype(str)) | set(current.astype(str)))
    if not levels:
        return 0.0
    ref_pct = np.array([(reference.astype(str) == level).mean() for level in levels], dtype=float)
    cur_pct = np.array([(current.astype(str) == level).mean() for level in levels], dtype=float)
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)
    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _numeric_drift(reference: pd.Series, current: pd.Series) -> bool:
    ref = reference.to_numpy(dtype=float)
    cur = current.to_numpy(dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return False
    stat, pvalue = stats.ks_2samp(ref, cur, method="asymp")
    return bool((pvalue < _KS_P and stat >= _KS_STAT) or _psi(ref, cur) >= _PSI)


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Both inputs are hourly frames with the columns of feed.load_hourly().
    Return at least {"drift": bool, "features": [names of drifted columns]}."""
    drifted = [column for column in _NUMERIC if _numeric_drift(reference[column], current[column])]
    if _psi_categories(reference["cbwd"], current["cbwd"]) >= _PSI:
        drifted.append("cbwd")
    return {"drift": bool(drifted), "features": drifted}
