from __future__ import annotations

import io
import json
import math
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from stable_baselines3 import PPO

from . import database as db_mod
def _get_session():
    from sqlalchemy.orm import sessionmaker
    sess_cls = getattr(db_mod, "SessionLocal", None) or sessionmaker(bind=db_mod.engine)
    db = sess_cls()
    try:
        yield db
    finally:
        db.close()

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from heat_monitoring_env import HeatMonitoringEnv, NUHI_CITIES, NormalizationStats  # noqa: E402

router = APIRouter(tags=["live-forecast-and-3d"])

CITY_INFO: dict[str, tuple[str, str, float, float]] = {
    "lagos": ("Lagos", "SW", 6.5244, 3.3792),
    "ibadan": ("Ibadan", "SW", 7.3775, 3.9470),
    "abeokuta": ("Abeokuta", "SW", 7.1475, 3.3619),
    "osogbo": ("Osogbo", "SW", 7.7827, 4.5418),
    "ile_ife": ("Ile-Ife", "SW", 7.4824, 4.5603),
    "enugu": ("Enugu", "SE", 6.4584, 7.5464),
    "onitsha": ("Onitsha", "SE", 6.1667, 6.7833),
    "port_harcourt": ("Port Harcourt", "SS", 4.8156, 7.0498),
    "benin_city": ("Benin City", "SS", 6.3350, 5.6037),
    "abuja": ("Abuja", "NC", 9.0765, 7.3986),
    "jos": ("Jos", "NC", 9.8965, 8.8583),
    "kano": ("Kano", "NW", 12.0022, 8.5920),
    "kaduna": ("Kaduna", "NW", 10.5105, 7.4165),
    "maiduguri": ("Maiduguri", "NE", 11.8311, 13.1510),
}


class _LazyPPOMapping(dict):
    """Mapping of policy name -> checkpoint path that loads PPO on first use."""

    def __init__(self, paths: dict[str, Path]) -> None:
        super().__init__(paths)
        self._cache: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        if key not in self._cache:
            self._cache[key] = PPO.load(str(super().__getitem__(key)), device="cpu")
        return self._cache[key]


class TwoLayerLSTM(nn.Module):
    def __init__(self, input_size: int = 86, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LiveModelBundle:
    def __init__(self) -> None:
        lgb_dir = ROOT / "reports/forecasting/lightgbm_corrected"
        self.lgb_summary = json.loads((lgb_dir / "lightgbm_summary.json").read_text(encoding="utf-8"))
        self.lgb_features: list[str] = self.lgb_summary["features"]
        self.lgb_mean = lgb.Booster(model_file=str(lgb_dir / "models/lightgbm_mean.txt"))
        self.lgb_max = lgb.Booster(model_file=str(lgb_dir / "models/lightgbm_max.txt"))

        lstm_dir = ROOT / "reports/forecasting/lstm_benchmark"
        self.lstm_cfg = json.loads((lstm_dir / "lstm_experiment_config.json").read_text(encoding="utf-8"))
        self.lstm_features: list[str] = self.lstm_cfg["feature_columns"]
        self.seq_len: int = int(self.lstm_cfg.get("sequence_length", 30))

        self.lstm_model: TwoLayerLSTM | None = None
        self.lstm_scaler: dict[str, Any] | None = None
        self.lstm_load_error: str | None = None
        scaler_path = lstm_dir / "lstm_live_scaler.json"
        weights_path = lstm_dir / "models/lstm_refit_2010_2021.pt"
        if scaler_path.exists() and weights_path.exists():
            try:
                scaler_doc = json.loads(scaler_path.read_text(encoding="utf-8"))
                # Schema v2 (scripts/reconstruct_lstm_live_scaler.py):
                # x_mean/x_scale cover 72 continuous features + 14 city
                # dummies (training scaled the dummies too), and
                # y_mean/y_scale invert the LSTM's standardized targets.
                expected_x = len(self.lstm_features) + len(NUHI_CITIES)
                if scaler_doc.get("feature_columns") != self.lstm_features:
                    raise ValueError("lstm_live_scaler.json feature_columns do not match lstm_experiment_config.json")
                if scaler_doc.get("city_order") != list(NUHI_CITIES):
                    raise ValueError("lstm_live_scaler.json city_order does not match NUHI_CITIES dummy order")
                if len(scaler_doc.get("x_mean", [])) != expected_x or len(scaler_doc.get("x_scale", [])) != expected_x:
                    raise ValueError(f"lstm_live_scaler.json x_mean/x_scale must have length {expected_x}")
                if len(scaler_doc.get("y_mean", [])) != 2 or len(scaler_doc.get("y_scale", [])) != 2:
                    raise ValueError("lstm_live_scaler.json must provide y_mean/y_scale for both targets")
                if any(float(s) == 0.0 for s in scaler_doc["x_scale"]) or any(float(s) == 0.0 for s in scaler_doc["y_scale"]):
                    raise ValueError("lstm_live_scaler.json contains zero scales")
                model = TwoLayerLSTM(
                    input_size=expected_x,
                    hidden_size=int(self.lstm_cfg.get("hidden_size", 64)),
                    num_layers=int(self.lstm_cfg.get("num_layers", 2)),
                    dropout=float(self.lstm_cfg.get("dropout", 0.2)),
                )
                state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.eval()
                self.lstm_model = model
                self.lstm_scaler = scaler_doc
            except Exception as exc:  # noqa: BLE001 - surfaced honestly by _predict_ensemble_all_cities
                self.lstm_load_error = f"invalid or unloadable LSTM scaler/checkpoint: {exc}"
        else:
            missing_files = [str(p) for p in (scaler_path, weights_path) if not p.exists()]
            self.lstm_load_error = "missing required artifact(s): " + ", ".join(missing_files)

        self.thresh_df = pd.read_csv(ROOT / "reports/rl/city_heat_thresholds_train_p90.csv")
        self.tau_map = dict(zip(self.thresh_df["city_key"], self.thresh_df["heat_threshold_p90"]))

        train_oos = pd.read_csv(ROOT / "reports/forecasting/rl_forecasts/train_oos_forecasts_2015_2021.csv")
        tau_vec = np.array([float(self.tau_map[c]) for c in NUHI_CITIES], dtype=np.float64)
        self.norm_stats = NormalizationStats.fit(
            train_oos["predicted_temperature_2m_mean_next_day"].to_numpy(),
            train_oos["predicted_temperature_2m_max_next_day"].to_numpy(),
            tau_vec,
        )

        # Lazy PPO loading: only the policy actually requested is loaded into
        # memory (important on small cloud instances; eager loading of all
        # ten checkpoints wasted hundreds of MB at startup).
        self.ppo_models: Any = _LazyPPOMapping(
            {zp.stem: zp for zp in sorted((ROOT / "reports/rl/models").glob("*.zip"))}
        )

        ens_path = ROOT / "reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_test_predictions_trainfit.csv"
        if not ens_path.exists():
            ens_path = ROOT / "reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_test_predictions.csv"
        self.hist_ens_df = pd.read_csv(ens_path) if ens_path.exists() else pd.DataFrame()
        self.latest_live_fc_df: pd.DataFrame | None = None
        self.latest_live_at: datetime | None = None
        self.latest_live_quality: dict[str, Any] | None = None
        self.latest_city_frames: dict[str, pd.DataFrame] | None = None

        # Calibration artifact (conformal intervals + Platt heatwave
        # probability + disagreement threshold); optional but now shipped
        # in-repo by scripts/build_calibration_artifact.py.
        self.calibration: dict[str, Any] | None = None
        cal_path = ROOT / "reports/forecasting/calibration/conformal_calibration.json"
        if cal_path.exists():
            try:
                self.calibration = json.loads(cal_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - fall back to legacy heuristic probability
                self.calibration = None
        self.multiday_models: dict[tuple[int, str], Any] = {}
        multiday_dir = ROOT / "reports/forecasting/multiday/models"
        if multiday_dir.exists():
            for horizon in range(2, 8):
                for target in ("mean", "max"):
                    model_path = multiday_dir / f"lightgbm_h{horizon}_{target}.txt"
                    if model_path.exists():
                        self.multiday_models[(horizon, target)] = lgb.Booster(model_file=str(model_path))


def _calibrated_heatwave_prob(p_max: float, tau: float, calibration: dict[str, Any] | None) -> float:
    diff = float(p_max) - float(tau)
    params = (calibration or {}).get("heatwave_probability") or {}
    if params.get("a") is not None and params.get("b") is not None:
        z = float(params["a"]) * diff + float(params["b"])
    else:
        z = 1.4 * diff
    z = max(-30.0, min(30.0, z))
    return round(1.0 / (1.0 + math.exp(-z)), 4)


def _conformal_halfwidth(city_key: str, target: str, level: int, calibration: dict[str, Any] | None) -> float | None:
    if not calibration:
        return None
    conformal = calibration.get("conformal") or {}
    key = f"q{level}_{target}"
    per_city = (conformal.get("per_city") or {}).get(city_key) or {}
    if per_city.get(key) is not None:
        return float(per_city[key])
    pooled = conformal.get("pooled") or {}
    return float(pooled[key]) if pooled.get(key) is not None else None


def _disagreement_threshold(calibration: dict[str, Any] | None) -> float:
    val = ((calibration or {}).get("ensemble_disagreement") or {}).get("high_disagreement_threshold_c")
    return float(val) if val is not None else 0.6748


def _apply_bias_correction(
    fc_df: pd.DataFrame,
    bias_map: dict[str, tuple[float, float]],
    tau_map: dict[str, float],
    calibration: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Subtract rolling verified bias (pred-actual) from ensemble predictions."""
    adjusted = fc_df.copy()
    applied: dict[str, Any] = {}
    for idx, row in adjusted.iterrows():
        city = str(row["city_key"])
        if city not in bias_map:
            continue
        bias_mean, bias_max = bias_map[city]
        new_mean = round(float(row["predicted_temperature_2m_mean_next_day"]) - float(bias_mean), 2)
        new_max = round(max(float(row["predicted_temperature_2m_max_next_day"]) - float(bias_max), new_mean + 0.5), 2)
        adjusted.loc[idx, "predicted_temperature_2m_mean_next_day"] = new_mean
        adjusted.loc[idx, "predicted_temperature_2m_max_next_day"] = new_max
        adjusted.loc[idx, "actual_temperature_2m_max_next_day"] = new_max
        adjusted.loc[idx, "heatwave_prob"] = _calibrated_heatwave_prob(new_max, float(tau_map[city]), calibration)
        for level in (80, 95):
            hw_mean = _conformal_halfwidth(city, "mean", level, calibration)
            hw_max = _conformal_halfwidth(city, "max", level, calibration)
            if hw_mean is not None:
                adjusted.loc[idx, f"pred_mean_lo{level}"] = round(new_mean - hw_mean, 2)
                adjusted.loc[idx, f"pred_mean_hi{level}"] = round(new_mean + hw_mean, 2)
            if hw_max is not None:
                adjusted.loc[idx, f"pred_max_lo{level}"] = round(new_max - hw_max, 2)
                adjusted.loc[idx, f"pred_max_hi{level}"] = round(new_max + hw_max, 2)
        applied[city] = {
            "bias_mean_c": round(float(bias_mean), 4),
            "bias_max_c": round(float(bias_max), 4),
            "correction_mean_c": round(-float(bias_mean), 4),
            "correction_max_c": round(-float(bias_max), 4),
        }
    return adjusted, applied


def _live_quality(city_frames: dict[str, pd.DataFrame], fc_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "source": "open-meteo-forecast-api-causal",
        "wind_speed_unit": "ms",
        "observed_cutoff_date": str(fc_df["observed_cutoff_date"].iloc[0]) if "observed_cutoff_date" in fc_df.columns else None,
        "target_date": str(fc_df["forecast_date"].iloc[0]) if "forecast_date" in fc_df.columns else None,
        "complete_days_per_city": {c: int(len(city_frames[c])) for c in NUHI_CITIES if c in city_frames},
        "min_complete_days": int(min(len(v) for v in city_frames.values())) if city_frames else 0,
        "trailing_window_consecutive_verified": True,
        "sequence_length": 30,
    }


_BUNDLE: LiveModelBundle | None = None


def get_bundle() -> LiveModelBundle:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = LiveModelBundle()
    return _BUNDLE


def _fetch_causal_hourly_open_meteo(force_refresh: bool = False) -> list[dict[str, Any]]:
    import tempfile
    import time
    from urllib.error import HTTPError

    cache_path = Path(tempfile.gettempdir()) / "nuhi_open_meteo_causal_cache.json"
    if not force_refresh and cache_path.exists():
        age_sec = time.time() - cache_path.stat().st_mtime
        if age_sec < 6 * 3600:
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, list) and len(cached) == len(NUHI_CITIES):
                    return cached
            except Exception:
                pass

    lats = ",".join(str(CITY_INFO[c][2]) for c in NUHI_CITIES)
    lons = ",".join(str(CITY_INFO[c][3]) for c in NUHI_CITIES)
    params = urllib.parse.urlencode(
        {
            "latitude": lats,
            "longitude": lons,
            "hourly": ",".join(
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "dew_point_2m",
                    "precipitation",
                    "pressure_msl",
                    "cloud_cover",
                    "wind_speed_10m",
                    "wind_direction_10m",
                    "shortwave_radiation",
                ]
            ),
            "past_days": 64,
            "forecast_days": 0,
            "timezone": "Africa/Lagos",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NUHI-Research-Service/0.3"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            blocks = [payload] if isinstance(payload, dict) else payload
            try:
                cache_path.write_text(json.dumps(blocks), encoding="utf-8")
            except Exception:
                pass
            return blocks
        except HTTPError as exc:
            last_err = exc
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = min(15.0, float(retry_after)) if retry_after and retry_after.isdigit() else (2.5 * (attempt + 1))
                time.sleep(wait_s)
            else:
                time.sleep(1.0 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo unreachable after 3 attempts: {last_err}")


def _engineer_city_daily(city_key: str, hourly_block: dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(hourly_block["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.dropna().sort_values("time").reset_index(drop=True)
    df["date"] = df["time"].dt.floor("D")

    rad = np.deg2rad(df["wind_direction_10m"].to_numpy(dtype=np.float64))
    df["_wind_sin"] = np.sin(rad)
    df["_wind_cos"] = np.cos(rad)

    daily = (
        df.groupby("date", sort=True)
        .agg(
            hourly_observations=("time", "count"),
            temperature_2m_mean=("temperature_2m", "mean"),
            temperature_2m_max=("temperature_2m", "max"),
            temperature_2m_min=("temperature_2m", "min"),
            relative_humidity_2m_mean=("relative_humidity_2m", "mean"),
            relative_humidity_2m_max=("relative_humidity_2m", "max"),
            dew_point_2m_mean=("dew_point_2m", "mean"),
            precipitation_sum=("precipitation", "sum"),
            pressure_msl_mean=("pressure_msl", "mean"),
            cloud_cover_mean=("cloud_cover", "mean"),
            wind_speed_10m_mean=("wind_speed_10m", "mean"),
            wind_speed_10m_max=("wind_speed_10m", "max"),
            shortwave_radiation_mean=("shortwave_radiation", "mean"),
            shortwave_radiation_hourly_sum=("shortwave_radiation", "sum"),
            wind_sin_mean=("_wind_sin", "mean"),
            wind_cos_mean=("_wind_cos", "mean"),
        )
        .reset_index()
    )
    daily = daily[daily["hourly_observations"] == 24].sort_values("date").reset_index(drop=True)
    if len(daily) < 62:
        raise ValueError(f"{city_key}: insufficient complete 24h days ({len(daily)}) from Open-Meteo.")
    # Lag/rolling features are row shifts, so the trailing window used for
    # the 30-day LSTM sequence (and its 30d lag/rolling inputs) must be
    # calendar-consecutive. A dropped incomplete day would silently shift
    # every lag after the gap.
    tail_dates = pd.DatetimeIndex(daily["date"].iloc[-62:])
    if not np.all(np.diff(tail_dates.values).astype("timedelta64[D]") == np.timedelta64(1, "D")):
        raise ValueError(f"{city_key}: non-consecutive daily dates in the trailing 62-day live window.")

    daily["wind_direction_10m_circular_mean"] = (
        np.degrees(np.arctan2(daily["wind_sin_mean"], daily["wind_cos_mean"])) + 360.0
    ) % 360.0
    daily["shortwave_radiation_daily_mj_m2"] = daily["shortwave_radiation_hourly_sum"] * 3600.0 / 1_000_000.0
    daily = daily.drop(columns=["wind_sin_mean", "wind_cos_mean", "shortwave_radiation_hourly_sum"])

    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day_of_year"] = daily["date"].dt.dayofyear
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)
    daily["month_sin"] = np.sin(2.0 * np.pi * daily["month"] / 12.0)
    daily["month_cos"] = np.cos(2.0 * np.pi * daily["month"] / 12.0)
    daily["day_of_year_sin"] = np.sin(2.0 * np.pi * daily["day_of_year"] / 365.25)
    daily["day_of_year_cos"] = np.cos(2.0 * np.pi * daily["day_of_year"] / 365.25)

    for var in [
        "temperature_2m_mean",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_mean",
        "shortwave_radiation_mean",
    ]:
        for lag in [1, 2, 3, 7, 14, 30]:
            daily[f"{var}_lag_{lag}d"] = daily[var].shift(lag)

    for var in ["temperature_2m_mean", "temperature_2m_max", "relative_humidity_2m_mean", "precipitation_sum"]:
        prev = daily[var].shift(1)
        for win in [7, 14, 30]:
            daily[f"{var}_rolling_{win}d_mean"] = prev.rolling(window=win, min_periods=win).mean()

    _, _, lat, lon = CITY_INFO[city_key]
    daily["city_key"] = city_key
    daily["latitude"] = lat
    daily["longitude"] = lon

    daily["target_date"] = daily["date"] + pd.Timedelta(days=1)
    daily["target_month"] = daily["target_date"].dt.month
    daily["target_day_of_year"] = daily["target_date"].dt.dayofyear
    daily["target_day_of_week"] = daily["target_date"].dt.dayofweek
    daily["target_is_weekend"] = (daily["target_day_of_week"] >= 5).astype(int)
    daily["target_month_sin"] = np.sin(2.0 * np.pi * daily["target_month"] / 12.0)
    daily["target_month_cos"] = np.cos(2.0 * np.pi * daily["target_month"] / 12.0)
    daily["target_day_of_year_sin"] = np.sin(2.0 * np.pi * daily["target_day_of_year"] / 365.25)
    daily["target_day_of_year_cos"] = np.cos(2.0 * np.pi * daily["target_day_of_year"] / 365.25)

    daily["oni_c"] = np.nan
    daily["oni_year"] = daily["target_date"].dt.year
    daily["oni_age_days"] = np.nan
    daily["oni_initial_missing"] = 1
    daily["oni_missing"] = 1
    daily["oni_available"] = 0

    return daily


def _predict_ensemble_all_cities(bundle: LiveModelBundle, city_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    latest_rows = [city_frames[c].iloc[[-1]].copy() for c in NUHI_CITIES]
    lgb_df = pd.concat(latest_rows, ignore_index=True)

    cats = bundle.lgb_mean.pandas_categorical[0] if bundle.lgb_mean.pandas_categorical else NUHI_CITIES
    lgb_df["city_key"] = pd.Categorical(lgb_df["city_key"], categories=cats)
    X_lgb = lgb_df[bundle.lgb_features]

    lgb_pred_mean = bundle.lgb_mean.predict(X_lgb)
    lgb_pred_max = bundle.lgb_max.predict(X_lgb)

    if bundle.lstm_model is not None and bundle.lstm_scaler is not None:
        scaler = bundle.lstm_scaler
        x_mean = np.asarray(scaler["x_mean"], dtype=np.float64)
        x_scale = np.asarray(scaler["x_scale"], dtype=np.float64)
        y_mean = np.asarray(scaler["y_mean"], dtype=np.float64)
        y_scale = np.asarray(scaler["y_scale"], dtype=np.float64)
        n_cont = len(bundle.lstm_features)
        city_pos = {city: i for i, city in enumerate(scaler["city_order"])}
        medians = None
        if isinstance(scaler.get("imputer_median"), dict):
            medians = np.array(
                [float(scaler["imputer_median"][f]) for f in bundle.lstm_features], dtype=np.float64
            )
        seqs = []
        for c in NUHI_CITIES:
            tail = city_frames[c].iloc[-bundle.seq_len :].copy()
            if len(tail) != bundle.seq_len:
                raise RuntimeError(f"{c}: incomplete live sequence ({len(tail)} of {bundle.seq_len} days)")
            tail_dates = pd.DatetimeIndex(tail["date"])
            if not np.all(np.diff(tail_dates.values).astype("timedelta64[D]") == np.timedelta64(1, "D")):
                raise RuntimeError(f"{c}: live 30-day sequence dates are not calendar-consecutive")
            cont_raw = tail[bundle.lstm_features].to_numpy(dtype=np.float64)
            cont_raw = np.where(np.isinf(cont_raw), np.nan, cont_raw)
            if np.isnan(cont_raw).any():
                if medians is None:
                    raise RuntimeError(f"{c}: live sequence contains NaN features and no imputer medians are available")
                nan_rows, nan_cols = np.where(np.isnan(cont_raw))
                cont_raw[nan_rows, nan_cols] = medians[nan_cols]
            if not np.isfinite(cont_raw).all():
                raise RuntimeError(f"{c}: live sequence contains non-finite features after imputation")
            cont = (cont_raw - x_mean[:n_cont]) / x_scale[:n_cont]
            # Training standardized the city dummies together with the
            # continuous features, so the one-hot block must be scaled too.
            one_hot = np.zeros((bundle.seq_len, len(NUHI_CITIES)), dtype=np.float64)
            one_hot[:, city_pos[c]] = 1.0
            one_hot = (one_hot - x_mean[n_cont:]) / x_scale[n_cont:]
            seqs.append(np.concatenate([cont, one_hot], axis=1))
        X_seq = torch.tensor(np.stack(seqs, axis=0), dtype=torch.float32)
        with torch.no_grad():
            lstm_out_scaled = bundle.lstm_model(X_seq).numpy().astype(np.float64)
        # The checkpoint predicts standardized targets; invert to degrees C.
        lstm_pred = lstm_out_scaled * y_scale + y_mean
        lstm_pred_mean = lstm_pred[:, 0]
        lstm_pred_max = lstm_pred[:, 1]
        ens_mean = 0.5 * lgb_pred_mean + 0.5 * lstm_pred_mean
        ens_max = 0.5 * lgb_pred_max + 0.5 * lstm_pred_max
        model_tag = "50/50 LightGBM + PyTorch LSTM Ensemble"
    else:
        detail = "50/50 live ensemble unavailable"
        if getattr(bundle, "lstm_load_error", None):
            detail += f"; {bundle.lstm_load_error}"
        else:
            detail += "; LSTM scaler/checkpoint not loaded"
        raise RuntimeError(detail)

    target_date_str = str(lgb_df["target_date"].iloc[0])[:10]
    obs_date_str = str(lgb_df["date"].iloc[0])[:10]

    out_rows = []
    for i, c in enumerate(NUHI_CITIES):
        p_mean = round(float(ens_mean[i]), 2)
        p_max = round(max(float(ens_max[i]), p_mean + 0.5), 2)
        tau = float(bundle.tau_map[c])
        prob = _calibrated_heatwave_prob(p_max, tau, getattr(bundle, "calibration", None))
        out_rows.append(
            {
                "forecast_date": target_date_str,
                "observed_cutoff_date": obs_date_str,
                "city_key": c,
                "city_name": CITY_INFO[c][0],
                "region": CITY_INFO[c][1],
                "predicted_temperature_2m_mean_next_day": p_mean,
                "predicted_temperature_2m_max_next_day": p_max,
                "actual_temperature_2m_max_next_day": p_max,
                "lgb_mean": round(float(lgb_pred_mean[i]), 2),
                "lgb_max": round(float(lgb_pred_max[i]), 2),
                "lstm_mean": round(float(lstm_pred_mean[i]), 2),
                "lstm_max": round(float(lstm_pred_max[i]), 2),
                "threshold_p90_c": round(tau, 2),
                "heatwave_prob": prob,
                "model_tag": model_tag,
                **{
                    f"pred_mean_{bound}{level}": (
                        round(p_mean - hw, 2) if bound == "lo" else round(p_mean + hw, 2)
                    )
                    for level in (80, 95)
                    for hw in [_conformal_halfwidth(c, "mean", level, getattr(bundle, "calibration", None))]
                    if hw is not None
                    for bound in ("lo", "hi")
                },
                **{
                    f"pred_max_{bound}{level}": (
                        round(p_max - hw, 2) if bound == "lo" else round(p_max + hw, 2)
                    )
                    for level in (80, 95)
                    for hw in [_conformal_halfwidth(c, "max", level, getattr(bundle, "calibration", None))]
                    if hw is not None
                    for bound in ("lo", "hi")
                },
            }
        )
    return pd.DataFrame(out_rows)


def _predict_multiday_lightgbm(
    bundle: LiveModelBundle, city_frames: dict[str, pd.DataFrame], horizons: range = range(2, 8)
) -> pd.DataFrame:
    """Direct h-day LightGBM forecasts (models trained per horizon; see
    scripts/train_multiday_lightgbm.py). Features are origin-known; only
    the target-calendar features are shifted to each horizon date."""
    missing = [
        f"h{h}_{t}" for h in horizons for t in ("mean", "max") if (h, t) not in bundle.multiday_models
    ]
    if missing:
        raise RuntimeError(
            "Direct multi-horizon LightGBM models unavailable; missing: " + ", ".join(missing)
        )
    latest_rows = [city_frames[c].iloc[[-1]].copy() for c in NUHI_CITIES]
    base_df = pd.concat(latest_rows, ignore_index=True)
    cats = bundle.lgb_mean.pandas_categorical[0] if bundle.lgb_mean.pandas_categorical else NUHI_CITIES
    out_rows: list[dict[str, Any]] = []
    for horizon in horizons:
        df_h = base_df.copy()
        target_dates = pd.to_datetime(df_h["date"]) + pd.Timedelta(days=int(horizon))
        df_h["target_date"] = target_dates
        df_h["target_month"] = target_dates.dt.month
        df_h["target_day_of_year"] = target_dates.dt.dayofyear
        df_h["target_day_of_week"] = target_dates.dt.dayofweek
        df_h["target_is_weekend"] = (target_dates.dt.dayofweek >= 5).astype(int)
        df_h["target_month_sin"] = np.sin(2.0 * np.pi * df_h["target_month"] / 12.0)
        df_h["target_month_cos"] = np.cos(2.0 * np.pi * df_h["target_month"] / 12.0)
        df_h["target_day_of_year_sin"] = np.sin(2.0 * np.pi * df_h["target_day_of_year"] / 365.25)
        df_h["target_day_of_year_cos"] = np.cos(2.0 * np.pi * df_h["target_day_of_year"] / 365.25)
        if "oni_year" in df_h.columns:
            df_h["oni_year"] = target_dates.dt.year
        df_h["city_key"] = pd.Categorical(df_h["city_key"], categories=cats)
        X = df_h[bundle.lgb_features]
        pred_mean = bundle.multiday_models[(horizon, "mean")].predict(X)
        pred_max = bundle.multiday_models[(horizon, "max")].predict(X)
        for i, c in enumerate(NUHI_CITIES):
            p_mean = round(float(pred_mean[i]), 2)
            p_max = round(max(float(pred_max[i]), p_mean + 0.5), 2)
            tau = float(bundle.tau_map[c])
            out_rows.append(
                {
                    "forecast_date": str(target_dates.iloc[i])[:10],
                    "observed_cutoff_date": str(df_h["date"].iloc[i])[:10],
                    "city_key": c,
                    "city_name": CITY_INFO[c][0],
                    "region": CITY_INFO[c][1],
                    "predicted_temperature_2m_mean_next_day": p_mean,
                    "predicted_temperature_2m_max_next_day": p_max,
                    "actual_temperature_2m_max_next_day": p_max,
                    "lgb_mean": p_mean,
                    "lgb_max": p_max,
                    "lstm_mean": np.nan,
                    "lstm_max": np.nan,
                    "threshold_p90_c": round(tau, 2),
                    "heatwave_prob": _calibrated_heatwave_prob(p_max, tau, getattr(bundle, "calibration", None)),
                    "model_tag": f"Direct LightGBM multi-horizon h={horizon}",
                    "horizon_days": int(horizon),
                }
            )
    return pd.DataFrame(out_rows)


def _env_ready_df(df: pd.DataFrame) -> pd.DataFrame:
    return df


def _live_cache_fresh(bundle: Any, max_age_seconds: float = 900) -> bool:
    """True when a cached live forecast exists and is younger than max_age."""
    if getattr(bundle, "latest_live_fc_df", None) is None or getattr(bundle, "latest_live_at", None) is None:
        return False
    age = (datetime.now(timezone.utc) - bundle.latest_live_at).total_seconds()
    return 0 <= age < max_age_seconds


@router.post("/api/v1/pipeline/run-live")
def run_live_tomorrow_forecast(
    total_units: int = 7,
    policy_name: str = "ppo_heat_monitoring_fairness_aware",
    apply_bias_correction: bool = False,
    force_refresh: bool = False,
    db: Any = Depends(_get_session),
) -> dict[str, Any]:
    bundle = get_bundle()
    total_units = max(1, min(28, int(total_units)))
    city_cap = max(2, int(math.ceil(total_units / 4.0)))

    live_stale = False
    stale_reason: str | None = None
    if not force_refresh and _live_cache_fresh(bundle):
        # Reuse the last live forecast (<15 min old) instead of spending
        # another Open-Meteo call (shared-IP hourly quota on cloud hosts).
        fc_df = bundle.latest_live_fc_df.copy()
    else:
        try:
            raw_blocks = _fetch_causal_hourly_open_meteo()
            city_frames = {c: _engineer_city_daily(c, blk) for c, blk in zip(NUHI_CITIES, raw_blocks)}
        except Exception as exc:
            if bundle.latest_live_fc_df is not None:
                fc_df = bundle.latest_live_fc_df.copy()
                live_stale = True
                stale_reason = str(exc)[:300]
            else:
                code = 429 if "429" in str(exc) else 502
                raise HTTPException(status_code=code, detail=f"Causal weather ingestion failed: {exc}") from exc
        else:
            try:
                fc_df = _predict_ensemble_all_cities(bundle, city_frames)
            except RuntimeError as exc:
                if bundle.latest_live_fc_df is not None:
                    fc_df = bundle.latest_live_fc_df.copy()
                    live_stale = True
                    stale_reason = str(exc)[:300]
                else:
                    raise HTTPException(status_code=502, detail=f"Live 50/50 ensemble failed: {exc}") from exc
            else:
                bundle.latest_live_fc_df = fc_df.copy()
                bundle.latest_city_frames = city_frames
                bundle.latest_live_at = datetime.now(timezone.utc)
                bundle.latest_live_quality = _live_quality(city_frames, fc_df)
    component_predictions = {
        str(r["city_key"]): {
            "lgb_mean": float(r["lgb_mean"]),
            "lgb_max": float(r["lgb_max"]),
            "lstm_mean": float(r["lstm_mean"]),
            "lstm_max": float(r["lstm_max"]),
        }
        for _, r in fc_df.iterrows()
    }
    bias_applied: dict[str, Any] = {}
    bias_error: str | None = None
    if apply_bias_correction:
        try:
            from .verification_service import bias_correction_map

            bias_map = bias_correction_map(db, min_samples=2)
            fc_df, bias_applied = _apply_bias_correction(
                fc_df, bias_map, bundle.tau_map, getattr(bundle, "calibration", None)
            )
        except Exception as exc:  # noqa: BLE001 - bias correction is opt-in; never fail the run for it
            bias_error = str(exc)[:300]

    if policy_name not in bundle.ppo_models:
        raise HTTPException(status_code=422, detail=f"Unknown PPO policy: {policy_name}")
    policy_key = policy_name

    env = HeatMonitoringEnv(
        forecast_df=_env_ready_df(fc_df),
        thresholds_df=bundle.thresh_df,
        daily_budget=total_units,
        episode_length=None,
        random_start=False,
        jev_shield=True,
        city_cap=city_cap,
        norm_stats=bundle.norm_stats,
    )
    obs, _ = env.reset(seed=42)
    action, _ = bundle.ppo_models[policy_key].predict(obs, deterministic=True)
    _, _, _, _, info = env.step(action)
    alloc = info["executed_allocation"]

    target_date_str = str(fc_df["forecast_date"].iloc[0])
    obs_date_str = str(fc_df["observed_cutoff_date"].iloc[0])
    target_dt = datetime.fromisoformat(target_date_str)
    now_utc = datetime.now(timezone.utc)

    units_sum = int(np.sum(alloc))
    jev_passed = bool(
        units_sum == total_units
        and int(info.get("post_budget_violation", 0)) == 0
        and int(info.get("post_city_cap_violation", 0)) == 0
        and int(info.get("post_fairness_floor_violation", 0)) == 0
    )
    evidence = {
        "source": "open-meteo-causal-24h-cutoff",
        "observed_cutoff_date": obs_date_str,
        "target_date": target_date_str,
        "forecast_model": str(fc_df["model_tag"].iloc[0]),
        "rl_policy": policy_key,
        "total_units_allocated": units_sum,
        "expected_units": total_units,
        "city_cap": city_cap,
        "jev_intervention": bool(info.get("intervention", False)),
        "raw_ppo_allocated_units": [int(v) for v in info["proposed_allocation"]],
        "jev_corrected_allocated_units": [int(v) for v in alloc],
        "final_verified_allocated_units": [int(v) for v in alloc],
        "total_units": total_units,
        "component_predictions": component_predictions,
        "bias_correction_applied": bias_applied,
        "bias_correction_error": bias_error,
        "live_stale": live_stale,
        "stale_reason": stale_reason,
    }

    # Persistence uses the real schema in app/database.py and is
    # best-effort: if the database is unreachable the completed forecast
    # is still returned, with persistence_status describing the failure
    # and pipeline_run_id = None, instead of failing the whole request.
    run_id: Any = None
    persistence_status = "not_attempted"
    cities_out = []
    for i, row in fc_df.iterrows():
        units = int(alloc[i])
        risk_tier = (
            "HIGH"
            if row["predicted_temperature_2m_max_next_day"] >= row["threshold_p90_c"]
            else ("MODERATE" if row["heatwave_prob"] >= 0.35 else "LOW")
        )
        cities_out.append(
            {
                "city_key": row["city_key"],
                "city_name": row["city_name"],
                "region": row["region"],
                "predicted_mean": float(row["predicted_temperature_2m_mean_next_day"]),
                "predicted_max": float(row["predicted_temperature_2m_max_next_day"]),
                "lgb_mean": float(row["lgb_mean"]),
                "lgb_max": float(row["lgb_max"]),
                "lstm_mean": float(row["lstm_mean"]),
                "lstm_max": float(row["lstm_max"]),
                "threshold_p90_c": float(row["threshold_p90_c"]),
                "heatwave_prob": float(row["heatwave_prob"]),
                "risk_tier": risk_tier,
                "allocated_units": units,
                "pred_mean_lo80": float(row["pred_mean_lo80"]) if "pred_mean_lo80" in row and pd.notna(row["pred_mean_lo80"]) else None,
                "pred_mean_hi80": float(row["pred_mean_hi80"]) if "pred_mean_hi80" in row and pd.notna(row["pred_mean_hi80"]) else None,
                "pred_max_lo80": float(row["pred_max_lo80"]) if "pred_max_lo80" in row and pd.notna(row["pred_max_lo80"]) else None,
                "pred_max_hi80": float(row["pred_max_hi80"]) if "pred_max_hi80" in row and pd.notna(row["pred_max_hi80"]) else None,
            }
        )

    try:
        db_mod.Base.metadata.create_all(bind=db_mod.engine, checkfirst=True)
        horizon_date = datetime.fromisoformat(obs_date_str).date()
        run_obj = db_mod.PipelineRun(
            pipeline_name="live_operational_forecast",
            origin_date=horizon_date,
            forecast_date=target_dt.date(),
            status="success",
            city_count=len(NUHI_CITIES),
            total_units=total_units,
            model_metadata={
                **evidence,
                "forecasting_models": {"mean": "lightgbm_corrected+lstm_50_50", "maximum": "lightgbm_corrected+lstm_50_50"},
                "allocation_model": policy_key,
            },
        )
        db.add(run_obj)
        db.flush()
        run_id = run_obj.id
        high_risk = [
            float(r["predicted_temperature_2m_max_next_day"]) >= float(r["threshold_p90_c"])
            for _, r in fc_df.iterrows()
        ]
        unserved_high = int(sum(1 for j, h in enumerate(high_risk) if h and int(alloc[j]) == 0))
        high_count = int(sum(high_risk))
        decision = db_mod.AllocationDecision(
            pipeline_run_id=run_id,
            total_units=total_units,
            high_risk_city_count=high_count,
            unserved_high_risk_count=unserved_high,
            fairness_penalty=float(0.10 * unserved_high / high_count) if high_count else 0.0,
        )
        db.add(decision)
        db.flush()
        for j, (_, row) in enumerate(fc_df.iterrows()):
            db.add(
                db_mod.CityForecast(
                    pipeline_run_id=run_id,
                    city_key=str(row["city_key"]),
                    predicted_mean=float(row["predicted_temperature_2m_mean_next_day"]),
                    predicted_max=float(row["predicted_temperature_2m_max_next_day"]),
                    forecast_risk=float(row["heatwave_prob"]),
                    risk_threshold=float(row["threshold_p90_c"]),
                )
            )
            db.add(
                db_mod.CityAllocation(
                    allocation_decision_id=decision.id,
                    city_key=str(row["city_key"]),
                    allocated_units=int(alloc[j]),
                    forecast_risk=float(row["heatwave_prob"]),
                )
            )
        db.add(
            db_mod.JevEvaluation(
                pipeline_run_id=run_id,
                model_id="nuhi_deterministic_jev_projection",
                api_version="v1",
                evaluation_mode="deterministic_projection",
                request_timestamp=now_utc,
                request_payload={"state": {}, "evidence": evidence},
                structured_output={
                    "verdict": "PASS" if jev_passed else "FAIL",
                    "raw_ppo_allocation": evidence["raw_ppo_allocated_units"],
                    "final_verified_allocation": evidence["final_verified_allocated_units"],
                },
                verification_summary={
                    "jev_passed": jev_passed,
                    "total_units": total_units,
                    "post_budget_violation": int(info.get("post_budget_violation", 0)),
                    "post_city_cap_violation": int(info.get("post_city_cap_violation", 0)),
                    "post_fairness_floor_violation": int(info.get("post_fairness_floor_violation", 0)),
                    "ppo_allocation_unchanged": not bool(info.get("intervention", False)),
                },
                api_status="PASS" if jev_passed else "FAIL",
                failure_details=None if jev_passed else "Deterministic JEV projection did not pass all post-checks.",
            )
        )
        db.commit()
        persistence_status = "saved"
    except Exception as exc:  # noqa: BLE001 - forecast response must not depend on DB availability
        persistence_status = f"persistence_error: {exc}"[:300]
        run_id = None
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass

    return {
        "pipeline_run_id": run_id,
        "persistence_status": persistence_status,
        "bias_correction_applied": bias_applied,
        "live_stale": live_stale,
        "data_quality": bundle.latest_live_quality,
        "observed_cutoff_date": obs_date_str,
        "target_date": target_date_str,
        "model_tag": str(fc_df["model_tag"].iloc[0]),
        "rl_policy": policy_key,
        "total_units": total_units,
        "city_cap": city_cap,
        "jev_verdict": "PASS" if jev_passed else "FAIL",
        "jev_intervention": bool(info.get("intervention", False)),
        "raw_ppo_allocated_units": [int(v) for v in info["proposed_allocation"]],
        "jev_corrected_allocated_units": [int(v) for v in alloc],
        "final_verified_allocated_units": [int(v) for v in alloc],
        "jev_audit": {
            key: (int(info[key]) if key in info and isinstance(info[key], (np.integer, int, float)) else info.get(key))
            for key in (
                "floor_target", "pre_budget_violation", "post_budget_violation",
                "pre_city_cap_violation", "post_city_cap_violation",
                "pre_fairness_floor_violation", "post_fairness_floor_violation",
                "intervention", "l1_drift",
            )
        },
        "cities": sorted(cities_out, key=lambda r: r["predicted_max"], reverse=True),
    }


@router.get("/sim", response_class=HTMLResponse)
def serve_3d_webgl_simulator() -> HTMLResponse:
    bundle = get_bundle()
    sim_path = ROOT / "sim.html"
    if not sim_path.exists():
        raise HTTPException(status_code=404, detail="sim.html not found in repository root.")

    raw_html = sim_path.read_text(encoding="utf-8")
    model_names = list(bundle.ppo_models.keys())
    options_html = "\n".join(
        f'<option value="{m}" {"selected" if m == "ppo_heat_monitoring_fairness_aware" else ""}>{m}</option>'
        for m in model_names
    )
    options_html_cmp = '<option value="">No comparison</option>\n' + "\n".join(
        f'<option value="{m}">{m}</option>' for m in model_names
    )

    unified_hud = f"""
<!-- LEFT PANEL: LIVE TOMORROW FORECAST & CITY ALLOCATION -->
<div id="nuhi-forecast-hud" style="position:fixed;top:54px;left:14px;z-index:9999;width:365px;max-height:calc(100vh - 72px);overflow-y:auto;background:rgba(10,15,28,0.94);backdrop-filter:blur(12px);border:1px solid rgba(56,189,248,0.45);border-radius:14px;padding:13px 15px;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.65);">
  <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px;">
    <div>
      <div style="font-weight:700;color:#38bdf8;letter-spacing:0.03em;font-size:11px;text-transform:uppercase;">Tomorrow's Forecast & Allocation</div>
      <div id="fc-date-sub" style="font-size:10px;color:#94a3b8;">Loading causal Open-Meteo data...</div>
    </div>
    <span id="fc-jev-badge" style="background:rgba(16,185,129,0.2);color:#6ee7b7;padding:3px 8px;border-radius:999px;font-size:10px;font-weight:700;">JEV: PASS</span>
    <button id="fc-collapse-btn" type="button" title="Hide forecast panel" style="background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:7px;width:28px;height:28px;font-size:13px;font-weight:700;cursor:pointer;flex-shrink:0;">&#9662;</button>
  </div>
  <div id="fc-panel-body">
  <div style="display:flex;gap:6px;margin-bottom:10px;">
    <select id="fc-city-select" style="flex:1;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:7px;padding:5px 8px;font-size:12px;font-weight:600;"></select>
    <button id="fc-refresh-btn" type="button" title="Re-fetch live causal observations" style="background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:7px;padding:5px 9px;font-size:11px;font-weight:600;cursor:pointer;">Live</button>
  </div>

  <!-- Selected City Hero Readout -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:10px;">
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">Predicted T_mean</div>
      <div id="hero-tmean" style="font-size:18px;font-weight:700;color:#f8fafc;">--.-°C</div>
    </div>
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">Predicted T_max</div>
      <div id="hero-tmax" style="font-size:18px;font-weight:700;color:#fb923c;">--.-°C</div>
    </div>
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">PPO Allocation (JEV)</div>
      <div id="hero-units" style="font-size:15px;font-weight:700;color:#34d399;">- units</div>
    </div>
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">P90 Threshold / Risk</div>
      <div id="hero-risk" style="font-size:12px;font-weight:700;color:#e2e8f0;margin-top:2px;">--.-°C | --</div>
    </div>
  </div>
  <div id="hero-range" style="font-size:10px;color:#94a3b8;margin:-4px 0 5px 0;">80% interval: --</div>
  <div id="hero-why" style="font-size:10px;color:#cbd5e1;background:rgba(15,23,42,0.9);border:1px solid #1e293b;border-radius:8px;padding:6px 8px;margin-bottom:9px;">Select a city to see why it received this allocation.</div>

  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
    <span style="font-size:10px;font-weight:700;color:#94a3b8;text-transform:uppercase;">All 14 Cities (Click Row to Inspect)</span>
    <span id="fc-model-tag" style="font-size:10px;color:#64748b;">50/50 LGBM+LSTM</span>
  </div>

  <div style="max-height:220px;overflow-y:auto;border:1px solid #1e293b;border-radius:8px;">
    <table style="width:100%;border-collapse:collapse;text-align:left;font-size:11px;">
      <thead style="position:sticky;top:0;background:#0f172a;color:#94a3b8;">
        <tr>
          <th style="padding:5px 7px;">City</th>
          <th style="padding:5px 6px;">T_mean</th>
          <th style="padding:5px 6px;">T_max</th>
          <th style="padding:5px 6px;">Units</th>
        </tr>
      </thead>
      <tbody id="fc-all-cities-tbody"></tbody>
    </table>
  </div>
  <button id="fc-export-btn" type="button" style="margin-top:8px;width:100%;background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:7px;padding:6px 9px;font-size:11px;font-weight:600;cursor:pointer;">Export authoritative run (JSON)</button>
  </div>
</div>

<!-- RIGHT PANEL: 3D SIMULATION & RL POLICY CONTROLS -->
<div id="gym-live-hud" style="position:fixed;top:54px;right:14px;z-index:9999;width:320px;background:rgba(10,15,28,0.94);backdrop-filter:blur(12px);border:1px solid rgba(52,211,153,0.45);border-radius:14px;padding:12px 14px;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.65);">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
    <div style="font-weight:700;color:#34d399;letter-spacing:0.03em;font-size:11px;text-transform:uppercase;">3D Policy & Safety Controls</div>
    <span id="gym-status-pill" style="background:rgba(16,185,129,0.2);color:#6ee7b7;padding:2px 7px;border-radius:999px;font-size:10px;font-weight:600;">ACTIVE</span>
    <button id="gym-collapse-btn" type="button" title="Hide policy panel" style="background:#1e293b;color:#34d399;border:1px solid #334155;border-radius:7px;width:28px;height:28px;font-size:13px;font-weight:700;cursor:pointer;flex-shrink:0;">&#9662;</button>
  </div>
  <div id="gym-panel-body">
  <div style="margin-bottom:7px;">
    <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Trained PPO Policy ({len(model_names)} Loaded)</label>
    <select id="gym-policy" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
      {options_html}
    </select>
  </div>

  <div style="margin-bottom:7px;">
    <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Compare vs Policy (optional, same forecasts)</label>
    <select id="gym-compare" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
      {options_html_cmp}
    </select>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">
    <div>
      <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Forecast Mode</label>
      <select id="gym-fc" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
        <option value="live_tomorrow" selected>Live Tomorrow (Causal)</option>
        <option value="live_multiday">Live 7-Day (h1 Ensemble + h2-7 Direct LGBM)</option>
        <option value="ensemble">50/50 LGBM+LSTM (Test)</option>
        <option value="lightgbm">LightGBM Corrected</option>
        <option value="lstm">PyTorch LSTM (Refit)</option>
      </select>
    </div>
    <div>
      <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">JEV Safety Shield</label>
      <select id="gym-jev" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
        <option value="true" selected>JEV Enforced</option>
        <option value="false">Off (Unshielded)</option>
      </select>
    </div>
  </div>

  <div style="margin-bottom:7px;">
    <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
      <span style="color:#94a3b8;">Daily Unit Budget (B)</span>
      <strong id="gym-budget-val" style="color:#38bdf8;">7 units/day</strong>
    </div>
    <input id="gym-budget" type="range" min="3" max="14" step="1" value="7" style="width:100%;accent-color:#38bdf8;cursor:pointer;" />
    <div style="font-size:10px;color:#64748b;margin-top:2px;">7 = trained Paper-1 benchmark budget. Other values are sensitivity runs (policy not retrained; JEV still enforced).</div>
  </div>

  <div style="margin-bottom:9px;">
    <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
      <span style="color:#94a3b8;">Heatwave Anomaly Shock</span>
      <strong id="gym-shock-val" style="color:#fb923c;">+0.0 °C</strong>
    </div>
    <input id="gym-shock" type="range" min="0" max="4" step="0.5" value="0" style="width:100%;accent-color:#fb923c;cursor:pointer;" />
  </div>

  <div style="background:rgba(15,23,42,0.9);border:1px solid #1e293b;border-radius:8px;padding:7px 9px;display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;font-size:11px;">
    <div><span style="color:#64748b;">Reward R:</span> <strong id="m-reward" style="color:#34d399;">--</strong></div>
    <div><span style="color:#64748b;">Daily Gini:</span> <strong id="m-gini">--</strong></div>
    <div><span style="color:#64748b;">JEV Overrides:</span> <strong id="m-int" style="color:#fbbf24;">--</strong></div>
    <div><span style="color:#64748b;">City Units:</span> <strong id="m-range">--</strong></div>
  </div>
  <div id="cmp-line" style="margin-top:6px;font-size:11px;color:#94a3b8;">No policy comparison run.</div>
  </div>
</div>

<script>
(function() {{
  function hideCsvPrompts() {{
    document.querySelectorAll("button, label, div, span").forEach(el => {{
      if (el.children.length === 0 && /upload.*csv|drop.*csv/i.test(el.textContent || "")) {{
        const box = el.closest("button, label") || el;
        box.style.display = "none";
      }}
    }});
  }}

  const elPolicy   = document.getElementById("gym-policy");
  const elFc       = document.getElementById("gym-fc");
  const elJev      = document.getElementById("gym-jev");
  const elBudget   = document.getElementById("gym-budget");
  const elShock    = document.getElementById("gym-shock");
  const lblB       = document.getElementById("gym-budget-val");
  const lblS       = document.getElementById("gym-shock-val");
  const pill       = document.getElementById("gym-status-pill");
  const elCitySel  = document.getElementById("fc-city-select");
  const elRefresh  = document.getElementById("fc-refresh-btn");
  const elCompare  = document.getElementById("gym-compare");
  const elExport   = document.getElementById("fc-export-btn");
  const elCollapse = document.getElementById("fc-collapse-btn");
  const fcBody     = document.getElementById("fc-panel-body");

  function setForecastCollapsed(collapsed) {{
    if (!fcBody || !elCollapse) return;
    fcBody.style.display = collapsed ? "none" : "";
    elCollapse.innerHTML = collapsed ? "&#9656;" : "&#9662;";
    elCollapse.title = collapsed ? "Show forecast panel" : "Hide forecast panel";
    try {{ localStorage.setItem("nuhi_fc_collapsed", collapsed ? "1" : "0"); }} catch (e) {{}}
  }}
  if (elCollapse) elCollapse.addEventListener("click", () => setForecastCollapsed(fcBody.style.display !== "none"));

  const elGymCollapse = document.getElementById("gym-collapse-btn");
  const gymBody       = document.getElementById("gym-panel-body");
  function setGymCollapsed(collapsed) {{
    if (!gymBody || !elGymCollapse) return;
    gymBody.style.display = collapsed ? "none" : "";
    elGymCollapse.innerHTML = collapsed ? "&#9656;" : "&#9662;";
    elGymCollapse.title = collapsed ? "Show policy panel" : "Hide policy panel";
    try {{ localStorage.setItem("nuhi_gym_collapsed", collapsed ? "1" : "0"); }} catch (e) {{}}
  }}
  if (elGymCollapse) elGymCollapse.addEventListener("click", () => setGymCollapsed(gymBody.style.display !== "none"));

  let latestCities = [];
  let latestPayload = null;
  let selectedCity = "lagos";

  function renderSelectedCityCard() {{
    if (!latestCities.length) return;
    const item = latestCities.find(c => c.city_key === selectedCity) || latestCities[0];
    selectedCity = item.city_key;
    if (elCitySel.value !== selectedCity) elCitySel.value = selectedCity;

    document.getElementById("hero-tmean").textContent = `${{item.predicted_mean.toFixed(2)}}°C`;
    document.getElementById("hero-tmax").textContent  = `${{item.predicted_max.toFixed(2)}}°C`;
    document.getElementById("hero-units").textContent = `${{item.allocated_units}} unit${{item.allocated_units === 1 ? "" : "s"}}`;
    document.getElementById("hero-risk").textContent  = `${{item.threshold_p90_c.toFixed(1)}}°C | ${{item.risk_tier}}`;
    const rangeEl = document.getElementById("hero-range");
    if (rangeEl) {{
      rangeEl.textContent = (item.pred_max_lo80 !== null && item.pred_max_lo80 !== undefined)
        ? `80% interval: Tmax ${{item.pred_max_lo80.toFixed(1)}}-${{item.pred_max_hi80.toFixed(1)}}°C · Tmean ${{item.pred_mean_lo80.toFixed(1)}}-${{item.pred_mean_hi80.toFixed(1)}}°C`
        : "80% interval: n/a at this horizon";
    }}
    const whyEl = document.getElementById("hero-why");
    if (whyEl) {{
      let why = item.explanation || "";
      if (item.models_disagree_high) why += ` Ensemble models disagree (spread ${{item.ensemble_spread_max_c}}°C).`;
      whyEl.textContent = why;
    }}

    const tbody = document.getElementById("fc-all-cities-tbody");
    tbody.innerHTML = latestCities.map(c => {{
      const active = c.city_key === selectedCity;
      return `<tr data-city="${{c.city_key}}" style="cursor:pointer;border-bottom:1px solid #1e293b;background:${{active ? "rgba(56,189,248,0.18)" : "transparent"}};">
        <td style="padding:5px 7px;font-weight:${{active ? "700" : "500"}};color:${{active ? "#38bdf8" : "#e2e8f0"}};">${{c.city_name}}</td>
        <td style="padding:5px 6px;">${{c.predicted_mean.toFixed(1)}}°C</td>
        <td style="padding:5px 6px;color:#fb923c;font-weight:600;">${{c.predicted_max.toFixed(1)}}°C</td>
        <td style="padding:5px 6px;color:#34d399;font-weight:700;">${{c.allocated_units}}</td>
      </tr>`;
    }}).join("");

    tbody.querySelectorAll("tr").forEach(tr => {{
      tr.addEventListener("click", () => {{
        selectedCity = tr.getAttribute("data-city");
        renderSelectedCityCard();
      }});
    }});
    if (window.NUHI3D && window.NUHI3D.selectCityByKey) {{
      window.NUHI3D.selectCityByKey(selectedCity);
    }}
  }}

  async function runLiveStep(forceRefresh = false) {{
    pill.textContent = "RUNNING MODEL...";
    pill.style.color = "#fbbf24";
    const payload = {{
      policy: elPolicy.value,
      forecast_source: elFc.value,
      budget: parseInt(elBudget.value, 10),
      heat_shock_c: parseFloat(elShock.value),
      jev_shield: elJev.value === "true",
      force_refresh: Boolean(forceRefresh),
      compare_policy: elCompare && elCompare.value ? elCompare.value : null
    }};
    try {{
      const q = new URLSearchParams({{ policy: payload.policy, source: payload.forecast_source, budget: String(payload.budget), shock: String(payload.heat_shock_c), jev: String(payload.jev_shield), compare: payload.compare_policy || "" }});
      history.replaceState(null, "", `#${{q.toString()}}`);
    }} catch (e) {{}}
    lblB.textContent = `${{payload.budget}} units/day`;
    lblS.textContent = `+${{payload.heat_shock_c.toFixed(1)}} °C`;

    try {{
      const res = await fetch("/api/simulate", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const data = await res.json().catch(() => ({{}}));
      if (!res.ok) throw new Error((data && data.detail) || `API ${{res.status}}`);
      latestPayload = data;
      const m = data.metrics || {{}};
      document.getElementById("m-reward").textContent = typeof m.mean_r_base === "number" ? m.mean_r_base.toFixed(4) : "--";
      document.getElementById("m-gini").textContent   = typeof m.mean_gini === "number" ? m.mean_gini.toFixed(4) : "--";
      document.getElementById("m-int").textContent    = typeof m.intervention_rate === "number" ? `${{m.intervention_rate.toFixed(1)}}%` : "--";
      document.getElementById("m-range").textContent  = (m.min_city_units !== undefined && m.max_city_units !== undefined) ? `${{m.min_city_units}}-${{m.max_city_units}}` : "--";

      if (data.cities && data.cities.length) {{
        latestCities = data.cities;
        if (!elCitySel.options.length) {{
          elCitySel.innerHTML = latestCities.map(c =>
            `<option value="${{c.city_key}}" ${{c.city_key === selectedCity ? "selected" : ""}}>${{c.city_name}} (${{c.region}})</option>`
          ).join("");
        }}
        document.getElementById("fc-date-sub").textContent = `${{data.mode || ""}} | Target: ${{data.target_date}} | Obs Cutoff: ${{data.observed_cutoff_date}}${{data.live_stale ? " | STALE CACHE" : ""}}`;
        document.getElementById("fc-model-tag").textContent = data.model_tag || "50/50 LGBM+LSTM";
        const badge = document.getElementById("fc-jev-badge");
        badge.textContent = `JEV: ${{data.jev_verdict || "PASS"}}`;
        badge.style.color = data.jev_verdict === "PASS" ? "#6ee7b7" : "#fca5a5";
        renderSelectedCityCard();
      }}

      // Authoritative 3D sync: the API state (days/cities) drives the
      // WebGL scene directly via the sim.html bridge - no CSV round-trip.
      const applyTo3D = (d) => window.NUHI3D && typeof window.NUHI3D.applyAuthoritativeState === "function"
        ? window.NUHI3D.applyAuthoritativeState(d) : false;
      if (!applyTo3D(data)) {{
        setTimeout(() => {{ applyTo3D(data); }}, 1200);
      }}
      const cmpEl = document.getElementById("cmp-line");
      if (cmpEl) {{
        if (data.comparison) {{
          const cm = data.comparison.metrics || {{}};
          let diffCities = 0;
          const a1 = data.final_verified_allocated_units || [];
          const a2 = data.comparison.final_verified_allocated_units || [];
          for (let i = 0; i < Math.min(a1.length, a2.length); i++) if (a1[i] !== a2[i]) diffCities++;
          cmpEl.textContent = `vs ${{data.comparison.policy}}: ΔR ${{(cm.mean_r_base - m.mean_r_base).toFixed(4)}} · ΔGini ${{(cm.mean_gini - m.mean_gini).toFixed(4)}} · allocations differ in ${{diffCities}} cities`;
        }} else {{
          cmpEl.textContent = "No policy comparison run.";
        }}
      }}
      pill.textContent = data.live_stale ? "STALE CACHE SYNCED" : (data.mode === "LIVE FORECAST" ? "LIVE MODEL SYNCED" : (data.mode === "LIVE MULTIDAY FORECAST" ? "MULTIDAY SYNCED" : "REPLAY SYNCED"));
      pill.style.color = "#6ee7b7";
    }} catch (err) {{
      pill.textContent = "ERROR";
      pill.style.color = "#fca5a5";
      document.getElementById("fc-date-sub").textContent = `Sync failed: ${{err.message}}`;
      const badge = document.getElementById("fc-jev-badge");
      badge.textContent = "JEV: ERROR";
      badge.style.color = "#fca5a5";
      console.error(err);
    }}
  }}

  elCitySel.addEventListener("change", () => {{
    selectedCity = elCitySel.value;
    renderSelectedCityCard();
  }});
  elRefresh.addEventListener("click", () => runLiveStep(true));
  [elPolicy, elFc, elJev, elBudget, elShock, elCompare].forEach(el => {{ if (el) el.addEventListener("change", () => runLiveStep(false)); }});
  elBudget.addEventListener("input", () => {{ lblB.textContent = `${{elBudget.value}} units/day`; }});
  elShock.addEventListener("input", () => {{ lblS.textContent = `+${{parseFloat(elShock.value).toFixed(1)}} °C`; }});
  if (elExport) elExport.addEventListener("click", () => {{
    if (!latestPayload) return;
    const blob = new Blob([JSON.stringify(latestPayload, null, 2)], {{ type: "application/json" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `nuhi_run_${{latestPayload.target_date || "latest"}}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  }});

  function applyHashScenario() {{
    try {{
      const q = new URLSearchParams(location.hash.replace(/^#/, ""));
      const setSel = (el, val) => {{ if (el && val && [...el.options].some(o => o.value === val)) el.value = val; }};
      setSel(elPolicy, q.get("policy"));
      setSel(elFc, q.get("source"));
      setSel(elJev, q.get("jev"));
      setSel(elCompare, q.get("compare"));
      if (q.get("budget")) {{ elBudget.value = q.get("budget"); lblB.textContent = `${{elBudget.value}} units/day`; }}
      if (q.get("shock")) {{ elShock.value = q.get("shock"); lblS.textContent = `+${{parseFloat(elShock.value).toFixed(1)}} °C`; }}
    }} catch (e) {{}}
  }}

  window.addEventListener("DOMContentLoaded", () => {{
    hideCsvPrompts();
    try {{ if (localStorage.getItem("nuhi_fc_collapsed") === "1") setForecastCollapsed(true); }} catch (e) {{}}
    try {{ if (localStorage.getItem("nuhi_gym_collapsed") === "1") setGymCollapsed(true); }} catch (e) {{}}
    applyHashScenario();
    setTimeout(() => runLiveStep(false), 200);
  }});
}})();
</script>
</body>
"""
    return HTMLResponse(content=raw_html.replace("</body>", unified_hud, 1))


@router.post("/api/simulate")
async def simulate_3d_webgl(request: Request) -> dict[str, Any]:
    bundle = get_bundle()
    params = await request.json()
    policy_name = params.get("policy", "ppo_heat_monitoring_fairness_aware")
    forecast_source = params.get("forecast_source", "live_tomorrow")
    budget = max(1, min(28, int(params.get("budget", 7))))
    heat_shock_c = float(np.clip(float(params.get("heat_shock_c", 0.0)), -2.0, 6.0))
    jev_shield = bool(params.get("jev_shield", True))
    force_refresh = bool(params.get("force_refresh", False))
    city_cap = max(2, int(math.ceil(budget / 4.0)))

    compare_policy = params.get("compare_policy") or None
    allowed_sources = {"live_tomorrow", "live_multiday", "ensemble", "lightgbm", "lstm"}
    if forecast_source not in allowed_sources:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown forecast_source: {forecast_source}. Expected one of {sorted(allowed_sources)}.",
        )

    # Exactly one authoritative state is computed per request. Historical
    # modes never touch the live Open-Meteo pipeline, and live mode never
    # reads the historical replay frames.
    live_df: pd.DataFrame | None = None
    df: pd.DataFrame | None = None
    live_stale = False
    live_stale_reason: str | None = None
    if forecast_source in ("live_tomorrow", "live_multiday"):
        if bundle.latest_live_fc_df is None or force_refresh:
            try:
                raw_blocks = _fetch_causal_hourly_open_meteo()
                city_frames = {c: _engineer_city_daily(c, blk) for c, blk in zip(NUHI_CITIES, raw_blocks)}
                bundle.latest_live_fc_df = _predict_ensemble_all_cities(bundle, city_frames)
                bundle.latest_city_frames = city_frames
                bundle.latest_live_at = datetime.now(timezone.utc)
                bundle.latest_live_quality = _live_quality(city_frames, bundle.latest_live_fc_df)
            except Exception as exc:
                if bundle.latest_live_fc_df is not None:
                    # UI resilience: serve the last good live state, labelled stale.
                    live_stale = True
                    live_stale_reason = str(exc)[:300]
                else:
                    raise HTTPException(
                        status_code=502, detail=f"Live forecast failed: {exc}"
                    ) from exc
        live_df = bundle.latest_live_fc_df.copy()
        if forecast_source == "live_tomorrow":
            fc_df = live_df.copy()
        else:
            if bundle.latest_city_frames is None:
                raise HTTPException(
                    status_code=502, detail="Live multi-day forecast requires freshly engineered city frames."
                )
            try:
                multiday_df = _predict_multiday_lightgbm(bundle, bundle.latest_city_frames)
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=f"Live multi-day forecast failed: {exc}") from exc
            h1_df = live_df.copy()
            h1_df["horizon_days"] = 1
            fc_df = pd.concat([h1_df, multiday_df], ignore_index=True)
    else:
        df = bundle.hist_ens_df.copy()
        if df.empty:
            raise HTTPException(status_code=503, detail="Historical ensemble forecast artifact is unavailable.")

        def _pick_series(candidates: list[str], label: str) -> pd.Series:
            for col in candidates:
                if col in df.columns:
                    return df[col]
            raise HTTPException(
                status_code=503,
                detail=f"Historical {forecast_source} {label} column missing. Tried {candidates}; available: {list(df.columns)}",
            )

        if forecast_source == "lightgbm":
            pmean = _pick_series(["lightgbm_mean", "lgb_mean", "lightgbm_mean_lgbm"], "mean")
            pmax = _pick_series(["lightgbm_max", "lgb_max", "lightgbm_max_lgbm"], "max")
        elif forecast_source == "lstm":
            pmean = _pick_series(
                ["target_temperature_2m_mean_next_day_predicted_lstm", "lstm_mean", "predicted_mean_lstm"], "mean"
            )
            pmax = _pick_series(
                ["target_temperature_2m_max_next_day_predicted_lstm", "lstm_max", "predicted_max_lstm"], "max"
            )
        else:
            pmean = _pick_series(["mean_ensemble"], "mean")
            pmax = _pick_series(["max_ensemble"], "max")
        actual_max = _pick_series(
            ["target_temperature_2m_max_next_day", "target_temperature_2m_max_next_day_actual_lstm"], "actual max"
        )
        fc_df = pd.DataFrame(
            {
                "forecast_date": df["target_date"],
                "city_key": df["city_key"],
                "predicted_temperature_2m_max_next_day": pmax,
                "predicted_temperature_2m_mean_next_day": pmean,
                "actual_temperature_2m_max_next_day": actual_max,
            }
        )

    if policy_name not in bundle.ppo_models:
        raise HTTPException(status_code=422, detail=f"Unknown PPO policy: {policy_name}")
    if compare_policy is not None and compare_policy not in bundle.ppo_models:
        raise HTTPException(status_code=422, detail=f"Unknown compare policy: {compare_policy}")
    policy_key = policy_name

    def _run_rollout(rollout_policy: str) -> dict[str, Any]:
        env = HeatMonitoringEnv(
            forecast_df=_env_ready_df(fc_df),
            thresholds_df=bundle.thresh_df,
            daily_budget=budget,
            episode_length=None,
            random_start=False,
            jev_shield=jev_shield,
            city_cap=city_cap,
            norm_stats=bundle.norm_stats,
        )
        if abs(heat_shock_c) > 1e-6:
            env.pred_max = env.pred_max + heat_shock_c
            env.actual_max = env.actual_max + heat_shock_c
            env.pred_mean = env.pred_mean + 0.75 * heat_shock_c
        obs, _ = env.reset(seed=42)
        rows_r: list[dict[str, Any]] = []
        rewards_r: list[float] = []
        ginis_r: list[float] = []
        interventions_r: list[Any] = []
        drifts_r: list[Any] = []
        days_r: list[dict[str, Any]] = []
        last_alloc_r = np.zeros(len(NUHI_CITIES), dtype=np.int64)
        max_steps = 1 if forecast_source == "live_tomorrow" else env.total_days
        info_r: dict[str, Any] = {}
        for t in range(max_steps):
            action, _ = bundle.ppo_models[rollout_policy].predict(obs, deterministic=True)
            obs, _, terminated, truncated, info_r = env.step(action)
            alloc_r = info_r["executed_allocation"]
            last_alloc_r = alloc_r
            rewards_r.append(info_r["base_reward"])
            x = np.sort(np.asarray(alloc_r, dtype=np.float64))
            s = float(np.sum(x))
            ginis_r.append(
                float((2.0 * np.sum(np.arange(1, len(x) + 1) * x)) / (len(x) * s) - (len(x) + 1.0) / len(x))
                if s > 0
                else 0.0
            )
            interventions_r.append(info_r["intervention"])
            drifts_r.append(info_r["l1_drift"])
            days_r.append(
                {
                    "date": str(info_r["date"]),
                    "predicted_max_by_city": {
                        city: round(float(env.pred_max[t, i]), 2) for i, city in enumerate(NUHI_CITIES)
                    },
                    "predicted_mean_by_city": {
                        city: round(float(env.pred_mean[t, i]), 2) for i, city in enumerate(NUHI_CITIES)
                    },
                    "allocated_units_by_city": {
                        city: int(alloc_r[i]) for i, city in enumerate(NUHI_CITIES)
                    },
                }
            )
            for i, city in enumerate(NUHI_CITIES):
                rows_r.append(
                    {
                        "date": info_r["date"],
                        "city": city,
                        "pred_tmax": round(float(env.pred_max[t, i]), 2),
                        "allocated_units": int(alloc_r[i]),
                    }
                )
            if terminated or truncated:
                break
        return {
            "last_alloc": np.asarray(last_alloc_r, dtype=np.int64),
            "info": info_r,
            "rewards": rewards_r,
            "ginis": ginis_r,
            "interventions": interventions_r,
            "drifts": drifts_r,
            "days": days_r,
            "rows": rows_r,
        }

    def _rollout_metrics(result: dict[str, Any], rollout_policy: str) -> dict[str, Any]:
        alloc_r = result["last_alloc"]
        return {
            "mean_r_base": float(np.mean(result["rewards"])) if result["rewards"] else 0.0,
            "mean_gini": float(np.mean(result["ginis"])) if result["ginis"] else 0.0,
            "intervention_rate": float(100.0 * np.mean([float(v) for v in result["interventions"]]))
            if result["interventions"]
            else 0.0,
            "mean_l1_drift": float(np.mean(result["drifts"])) if result["drifts"] else 0.0,
            "min_city_units": int(alloc_r.min()) if len(alloc_r) else 0,
            "max_city_units": int(alloc_r.max()) if len(alloc_r) else 0,
            "days": int(len(result["rewards"])),
            "policy": rollout_policy,
            "forecast_source": forecast_source,
        }

    primary = _run_rollout(policy_key)
    info = primary["info"]
    rows = primary["rows"]
    rewards = primary["rewards"]
    interventions = primary["interventions"]
    drifts = primary["drifts"]
    days_payload = primary["days"]

    comparison: dict[str, Any] | None = None
    if compare_policy and compare_policy != policy_key:
        comp = _run_rollout(compare_policy)
        comp_alloc = comp["last_alloc"]
        comp_info = comp["info"]
        comp_ok = bool(
            int(np.sum(comp_alloc)) == budget
            and int(comp_info.get("post_budget_violation", 0)) == 0
            and int(comp_info.get("post_city_cap_violation", 0)) == 0
            and int(comp_info.get("post_fairness_floor_violation", 0)) == 0
        )
        comparison = {
            "policy": compare_policy,
            "jev_verdict": "PASS" if comp_ok else "FAIL",
            "final_verified_allocated_units": [int(v) for v in comp_alloc],
            "metrics": _rollout_metrics(comp, compare_policy),
        }

    # The authoritative allocation is the final step of the selected env
    # above - live and historical states are never mixed in one response.
    selected_alloc = np.asarray(primary["last_alloc"], dtype=np.int64)

    jev_ok = bool(
        int(np.sum(selected_alloc)) == budget
        and int(info.get("post_budget_violation", 0)) == 0
        and int(info.get("post_city_cap_violation", 0)) == 0
        and int(info.get("post_fairness_floor_violation", 0)) == 0
    )

    def _component_breakdown(city: str) -> dict[str, Any]:
        def _f(value: Any) -> float | None:
            try:
                fval = float(value)
            except Exception:  # noqa: BLE001
                return None
            return None if math.isnan(fval) else round(fval, 2)

        if forecast_source == "live_tomorrow":
            assert live_df is not None
            r = live_df[live_df["city_key"] == city].iloc[0]
            return {"lgb_mean": _f(r.get("lgb_mean")), "lgb_max": _f(r.get("lgb_max")),
                    "lstm_mean": _f(r.get("lstm_mean")), "lstm_max": _f(r.get("lstm_max"))}
        if forecast_source == "live_multiday":
            r = fc_df[fc_df["city_key"] == city].iloc[-1]
            return {"lgb_mean": _f(r.get("lgb_mean")), "lgb_max": _f(r.get("lgb_max")),
                    "lstm_mean": _f(r.get("lstm_mean")), "lstm_max": _f(r.get("lstm_max"))}
        assert df is not None
        r = df[df["city_key"] == city].iloc[-1]

        def _pick(candidates: list[str]) -> float | None:
            for col in candidates:
                if col in r.index:
                    return _f(r[col])
            return None

        return {
            "lgb_mean": _pick(["lightgbm_mean", "lgb_mean", "lightgbm_mean_lgbm"]),
            "lgb_max": _pick(["lightgbm_max", "lgb_max", "lightgbm_max_lgbm"]),
            "lstm_mean": _pick(["target_temperature_2m_mean_next_day_predicted_lstm", "lstm_mean"]),
            "lstm_max": _pick(["target_temperature_2m_max_next_day_predicted_lstm", "lstm_max"]),
        }

    cities_list = []
    cum_after_arr = np.asarray(info["cumulative_allocation"], dtype=np.int64)
    floor_target_val = int(info.get("floor_target", 0))
    for i, city in enumerate(NUHI_CITIES):
        if forecast_source in ("live_tomorrow", "live_multiday"):
            row = fc_df[fc_df["city_key"] == city].iloc[-1]
        else:
            row = fc_df[fc_df["city_key"] == city].iloc[-1]
        # Use the env values actually stepped (includes any heat shock) so
        # cities[], days[] and rows[] describe one identical state.
        p_mean = round(float(days_payload[-1]["predicted_mean_by_city"][city]), 2)
        p_max = round(float(days_payload[-1]["predicted_max_by_city"][city]), 2)
        tau = float(row["threshold_p90_c"] if "threshold_p90_c" in row else bundle.tau_map[city])
        prob = _calibrated_heatwave_prob(p_max, tau, getattr(bundle, "calibration", None))
        risk = "HIGH" if p_max >= tau else ("MODERATE" if prob >= 0.35 else "LOW")
        city_meta = CITY_INFO[city]
        breakdown = _component_breakdown(city)
        spread_max = (
            round(abs(breakdown["lgb_max"] - breakdown["lstm_max"]), 2)
            if breakdown["lgb_max"] is not None and breakdown["lstm_max"] is not None
            else None
        )
        disagreement_high = bool(
            spread_max is not None and spread_max > _disagreement_threshold(getattr(bundle, "calibration", None))
        )
        # Conformal intervals are calibrated for 1-day-ahead forecasts only.
        intervals: dict[str, Any] = {
            "pred_mean_lo80": None, "pred_mean_hi80": None, "pred_max_lo80": None, "pred_max_hi80": None,
            "pred_mean_lo95": None, "pred_mean_hi95": None, "pred_max_lo95": None, "pred_max_hi95": None,
        }
        if forecast_source != "live_multiday":
            for level in (80, 95):
                hw_mean = _conformal_halfwidth(city, "mean", level, getattr(bundle, "calibration", None))
                hw_max = _conformal_halfwidth(city, "max", level, getattr(bundle, "calibration", None))
                if hw_mean is not None:
                    intervals[f"pred_mean_lo{level}"] = round(p_mean - hw_mean, 2)
                    intervals[f"pred_mean_hi{level}"] = round(p_mean + hw_mean, 2)
                if hw_max is not None:
                    intervals[f"pred_max_lo{level}"] = round(p_max - hw_max, 2)
                    intervals[f"pred_max_hi{level}"] = round(p_max + hw_max, 2)
        raw_u = int(info["proposed_allocation"][i])
        corr_u = int(selected_alloc[i])
        cum_after = int(cum_after_arr[i])
        cum_before = cum_after - corr_u
        moved = corr_u - raw_u
        if moved > 0:
            explanation = (
                f"JEV moved +{moved} unit(s) to this city: cumulative {cum_before} -> {cum_after} "
                f"against fairness floor {floor_target_val}."
            )
        elif moved < 0:
            explanation = (
                f"JEV removed {-moved} unit(s) from this city: cumulative {cum_before} -> {cum_after} "
                f"was above fairness floor {floor_target_val}."
            )
        elif corr_u > 0:
            explanation = "Selected by PPO; no JEV correction needed for this city."
        elif floor_target_val > 0 and cum_before >= floor_target_val:
            explanation = (
                f"Not selected today; cumulative {cum_before} units already meets the fairness floor {floor_target_val}."
            )
        else:
            explanation = "Not selected by PPO for this day."
        cities_list.append({
            "city_key": city,
            "city_name": city_meta[0],
            "region": city_meta[1],
            "predicted_mean": p_mean,
            "predicted_max": p_max,
            "threshold_p90_c": round(tau, 2),
            "heatwave_prob": prob,
            "risk_tier": risk,
            "raw_ppo_allocation": raw_u,
            "jev_corrected_allocation": corr_u,
            "allocated_units": corr_u,
            "cumulative_before_units": cum_before,
            "cumulative_after_units": cum_after,
            "floor_target": floor_target_val,
            "units_vs_floor_after": cum_after - floor_target_val,
            "jev_moved_units": moved,
            "explanation": explanation,
            "horizon_days": int(row["horizon_days"]) if "horizon_days" in row and pd.notna(row.get("horizon_days")) else 1,
            "ensemble_spread_max_c": spread_max,
            "models_disagree_high": disagreement_high,
            **breakdown,
            **intervals,
        })
    cities_list.sort(key=lambda x: x["predicted_max"], reverse=True)

    cum = info["cumulative_allocation"]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    csv_text = buf.getvalue()
    target_date = str(info["date"])
    if forecast_source == "live_multiday":
        assert live_df is not None
        observed_cutoff = str(live_df["observed_cutoff_date"].iloc[0])
        model_tag = "Live 7-day: h1 50/50 ensemble + h2-7 direct LightGBM"
        mode = "LIVE MULTIDAY FORECAST"
    elif forecast_source == "live_tomorrow":
        assert live_df is not None
        observed_cutoff = str(live_df["observed_cutoff_date"].iloc[0])
        model_tag = str(live_df["model_tag"].iloc[0])
        mode = "LIVE FORECAST"
    else:
        observed_cutoff = (
            pd.Timestamp(target_date) - pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")
        model_tag = f"Historical model replay: {forecast_source} (2024-2025 test forecasts)"
        mode = "HISTORICAL RESEARCH REPLAY"
    source_label = f"{mode} · {model_tag} · {policy_key} · target {target_date}"

    metrics = _rollout_metrics(primary, policy_key)

    return {
        "mode": mode,
        "source_label": source_label,
        "target_date": target_date,
        "observed_cutoff_date": observed_cutoff,
        "model_tag": model_tag,
        "rl_policy": policy_key,
        "budget": budget,
        "budget_warning": (
            None
            if budget == 7
            else "PPO policies were trained and benchmarked at B=7 units/day (Paper 1); "
            "this run is a budget-sensitivity experiment. JEV budget/cap/floor constraints are still enforced."
        ),
        "city_cap": city_cap,
        "city_order": list(NUHI_CITIES),
        "jev_verdict": "PASS" if jev_ok else "FAIL",
        "jev_intervention": bool(info.get("intervention", False)),
        "raw_ppo_allocated_units": [int(v) for v in info["proposed_allocation"]],
        "jev_corrected_allocated_units": [int(v) for v in selected_alloc],
        "final_verified_allocated_units": [int(v) for v in selected_alloc],
        "cumulative_allocated_units": [int(v) for v in cum],
        "jev_audit": {
            key: int(info[key]) if key in info and isinstance(info[key], (np.integer, int, float)) else info.get(key)
            for key in (
                "floor_target", "pre_budget_violation", "post_budget_violation",
                "pre_city_cap_violation", "post_city_cap_violation",
                "pre_fairness_floor_violation", "post_fairness_floor_violation",
                "intervention", "l1_drift",
            )
        },
        "metrics": metrics,
        "comparison": comparison,
        "live_stale": live_stale,
        "live_stale_reason": live_stale_reason,
        "data_quality": bundle.latest_live_quality if forecast_source.startswith("live") else None,
        "cities": cities_list,
        "days": days_payload,
        "csv": csv_text,
    }
