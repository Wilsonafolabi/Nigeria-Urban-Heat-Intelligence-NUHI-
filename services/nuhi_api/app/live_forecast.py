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
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session
from stable_baselines3 import PPO

from . import database as db_mod
from .database import get_db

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


def _discover_orm_models() -> dict[str, Any]:
    found: dict[str, Any] = {}
    candidates: list[Any] = []
    for attr_name in dir(db_mod):
        obj = getattr(db_mod, attr_name)
        if isinstance(obj, type) and sa_inspect(obj, raiseerr=False) is not None:
            candidates.append(obj)
    base = getattr(db_mod, "Base", None)
    if base is not None and hasattr(base, "registry"):
        for mapper in base.registry.mappers:
            if mapper.class_ not in candidates:
                candidates.append(mapper.class_)
    for cls in candidates:
        key = f"{cls.__name__.lower()}_{getattr(cls, '__tablename__', '').lower()}"
        if "run" in key:
            found["run"] = cls
        elif "forecast" in key:
            found["forecast"] = cls
        elif "alloc" in key:
            found["allocation"] = cls
        elif "jev" in key:
            found["jev"] = cls
    return found


ORM_MODELS = _discover_orm_models()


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
        scaler_path = lstm_dir / "lstm_live_scaler.json"
        weights_path = lstm_dir / "models/lstm_refit_2010_2021.pt"
        if scaler_path.exists() and weights_path.exists():
            self.lstm_scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
            model = TwoLayerLSTM(
                input_size=len(self.lstm_features) + len(NUHI_CITIES),
                hidden_size=int(self.lstm_cfg.get("hidden_size", 64)),
                num_layers=int(self.lstm_cfg.get("num_layers", 2)),
                dropout=float(self.lstm_cfg.get("dropout", 0.2)),
            )
            state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self.lstm_model = model

        self.thresh_df = pd.read_csv(ROOT / "reports/rl/city_heat_thresholds_train_p90.csv")
        self.tau_map = dict(zip(self.thresh_df["city_key"], self.thresh_df["heat_threshold_p90"]))

        train_oos = pd.read_csv(ROOT / "reports/forecasting/rl_forecasts/train_oos_forecasts_2015_2021.csv")
        tau_vec = np.array([float(self.tau_map[c]) for c in NUHI_CITIES], dtype=np.float64)
        self.norm_stats = NormalizationStats.fit(
            train_oos["predicted_temperature_2m_mean_next_day"].to_numpy(),
            train_oos["predicted_temperature_2m_max_next_day"].to_numpy(),
            tau_vec,
        )

        self.ppo_models: dict[str, PPO] = {}
        for zp in sorted((ROOT / "reports/rl/models").glob("*.zip")):
            self.ppo_models[zp.stem] = PPO.load(str(zp), device="cpu")

        ens_path = ROOT / "reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_test_predictions_trainfit.csv"
        if not ens_path.exists():
            ens_path = ROOT / "reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_test_predictions.csv"
        self.hist_ens_df = pd.read_csv(ens_path) if ens_path.exists() else pd.DataFrame()
        self.latest_live_fc_df: pd.DataFrame | None = None


_BUNDLE: LiveModelBundle | None = None


def get_bundle() -> LiveModelBundle:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = LiveModelBundle()
    return _BUNDLE


def _fetch_causal_hourly_open_meteo() -> list[dict[str, Any]]:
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
            "past_days": 70,
            "forecast_days": 0,
            "timezone": "Africa/Lagos",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "NUHI-Operational-Forecast/2.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [payload] if isinstance(payload, dict) else payload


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
        means = bundle.lstm_scaler["mean"]
        stds = bundle.lstm_scaler["std"]
        seqs = []
        for idx, c in enumerate(NUHI_CITIES):
            tail = city_frames[c].iloc[-bundle.seq_len :].copy()
            cont = np.column_stack(
                [
                    (tail[f].to_numpy(dtype=np.float32) - float(means[f])) / float(stds[f])
                    for f in bundle.lstm_features
                ]
            )
            one_hot = np.zeros((bundle.seq_len, len(NUHI_CITIES)), dtype=np.float32)
            one_hot[:, idx] = 1.0
            seqs.append(np.concatenate([cont, one_hot], axis=1))
        X_seq = torch.tensor(np.stack(seqs, axis=0), dtype=torch.float32)
        with torch.no_grad():
            lstm_out = bundle.lstm_model(X_seq).numpy()
        lstm_pred_mean = lstm_out[:, 0]
        lstm_pred_max = lstm_out[:, 1]
        ens_mean = 0.5 * lgb_pred_mean + 0.5 * lstm_pred_mean
        ens_max = 0.5 * lgb_pred_max + 0.5 * lstm_pred_max
        model_tag = "50/50 LightGBM + PyTorch LSTM Ensemble"
    else:
        lstm_pred_mean = lgb_pred_mean
        lstm_pred_max = lgb_pred_max
        ens_mean = lgb_pred_mean
        ens_max = lgb_pred_max
        model_tag = "LightGBM Corrected Operational Model"

    target_date_str = str(lgb_df["target_date"].iloc[0])[:10]
    obs_date_str = str(lgb_df["date"].iloc[0])[:10]

    out_rows = []
    for i, c in enumerate(NUHI_CITIES):
        p_mean = round(float(ens_mean[i]), 2)
        p_max = round(max(float(ens_max[i]), p_mean + 0.5), 2)
        tau = float(bundle.tau_map[c])
        prob = round(1.0 / (1.0 + math.exp(-1.4 * (p_max - tau))), 4)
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
            }
        )
    return pd.DataFrame(out_rows)


def _build_orm_instance(model_cls: Any, candidate_fields: dict[str, Any]) -> Any:
    mapper = sa_inspect(model_cls)
    valid_cols = {col.key for col in mapper.column_attrs}
    filtered = {k: v for k, v in candidate_fields.items() if k in valid_cols and v is not None}
    return model_cls(**filtered)


@router.post("/api/v1/pipeline/run-live")
def run_live_tomorrow_forecast(
    total_units: int = 7,
    policy_name: str = "ppo_heat_monitoring_fairness_aware",
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    bundle = get_bundle()
    total_units = max(1, min(28, int(total_units)))
    city_cap = max(2, int(math.ceil(total_units / 4.0)))

    try:
        raw_blocks = _fetch_causal_hourly_open_meteo()
        city_frames = {c: _engineer_city_daily(c, blk) for c, blk in zip(NUHI_CITIES, raw_blocks)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Causal weather ingestion failed: {exc}") from exc

    fc_df = _predict_ensemble_all_cities(bundle, city_frames)
    bundle.latest_live_fc_df = fc_df.copy()

    policy_key = policy_name if policy_name in bundle.ppo_models else "ppo_heat_monitoring_fairness_aware"
    env = HeatMonitoringEnv(
        forecast_df=fc_df,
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
        "jev_l1_drift": int(info.get("l1_drift", 0)),
        "post_budget_violation": int(info.get("post_budget_violation", 0)),
        "post_city_cap_violation": int(info.get("post_city_cap_violation", 0)),
    }

    run_id: Any = int(now_utc.timestamp())
    run_cls = ORM_MODELS.get("run")
    if run_cls is not None:
        run_obj = _build_orm_instance(
            run_cls,
            {
                "run_type": "live_operational_forecast",
                "status": "COMPLETED",
                "model_version": "lgbm_lstm_50_50_ensemble",
                "policy_version": policy_key,
                "data_source": "open-meteo-causal",
                "target_date": target_dt.date(),
                "forecast_date": target_dt.date(),
                "total_units": total_units,
                "created_at": now_utc,
                "completed_at": datetime.now(timezone.utc),
                "metadata_json": evidence,
            },
        )
        db.add(run_obj)
        db.flush()
        run_id = getattr(run_obj, "id", run_id)

    fc_cls = ORM_MODELS.get("forecast")
    alloc_cls = ORM_MODELS.get("allocation")
    cities_out = []
    for i, row in fc_df.iterrows():
        units = int(alloc[i])
        risk_tier = (
            "HIGH"
            if row["predicted_temperature_2m_max_next_day"] >= row["threshold_p90_c"]
            else ("MODERATE" if row["heatwave_prob"] >= 0.35 else "LOW")
        )
        if fc_cls is not None:
            db.add(
                _build_orm_instance(
                    fc_cls,
                    {
                        "pipeline_run_id": run_id,
                        "run_id": run_id,
                        "city_key": row["city_key"],
                        "city": row["city_key"],
                        "target_date": target_dt.date(),
                        "forecast_date": target_dt.date(),
                        "predicted_mean": float(row["predicted_temperature_2m_mean_next_day"]),
                        "predicted_tmean": float(row["predicted_temperature_2m_mean_next_day"]),
                        "predicted_max": float(row["predicted_temperature_2m_max_next_day"]),
                        "predicted_tmax": float(row["predicted_temperature_2m_max_next_day"]),
                        "threshold_c": float(row["threshold_p90_c"]),
                        "heatwave_prob": float(row["heatwave_prob"]),
                        "risk_tier": risk_tier,
                        "created_at": now_utc,
                    },
                )
            )
        if alloc_cls is not None:
            db.add(
                _build_orm_instance(
                    alloc_cls,
                    {
                        "pipeline_run_id": run_id,
                        "run_id": run_id,
                        "city_key": row["city_key"],
                        "city": row["city_key"],
                        "allocated_units": units,
                        "units": units,
                        "total_units": total_units,
                        "created_at": now_utc,
                    },
                )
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
            }
        )

    jev_cls = ORM_MODELS.get("jev")
    if jev_cls is not None:
        db.add(
            _build_orm_instance(
                jev_cls,
                {
                    "pipeline_run_id": run_id,
                    "run_id": run_id,
                    "verdict": "PASS" if jev_passed else "FAIL",
                    "status": "PASS" if jev_passed else "FAIL",
                    "passed": jev_passed,
                    "is_verified": jev_passed,
                    "evidence": evidence,
                    "evidence_json": evidence,
                    "details": evidence,
                    "created_at": now_utc,
                },
            )
        )
    db.commit()

    return {
        "pipeline_run_id": run_id,
        "observed_cutoff_date": obs_date_str,
        "target_date": target_date_str,
        "model_tag": str(fc_df["model_tag"].iloc[0]),
        "rl_policy": policy_key,
        "jev_verdict": "PASS" if jev_passed else "FAIL",
        "jev_intervention": bool(info.get("intervention", False)),
        "total_units": total_units,
        "cities": sorted(cities_out, key=lambda r: r["predicted_max"], reverse=True),
    }


@router.get("/sim", response_class=HTMLResponse)
def serve_3d_webgl_simulator() -> HTMLResponse:
    bundle = get_bundle()
    sim_path = ROOT / "sim.html"
    if not sim_path.exists():
        raise HTTPException(status_code=404, detail="sim.html not found in repository root.")
    from launch_gym_webgl import build_ui_html  # noqa: E402

    html = build_ui_html(sim_path.read_text(encoding="utf-8"), list(bundle.ppo_models.keys()))
    html = html.replace(
        '<option value="ensemble" selected>50/50 LGBM+LSTM</option>',
        '<option value="live_tomorrow">Live Causal Forecast (Tomorrow)</option>\n        <option value="ensemble" selected>50/50 LGBM+LSTM (Test)</option>',
        1,
    )
    return HTMLResponse(content=html)


@router.post("/api/simulate")
async def simulate_3d_webgl(request: Request) -> dict[str, Any]:
    bundle = get_bundle()
    params = await request.json()
    policy_name = params.get("policy", "ppo_heat_monitoring_fairness_aware")
    forecast_source = params.get("forecast_source", "ensemble")
    budget = max(1, min(28, int(params.get("budget", 7))))
    heat_shock_c = float(np.clip(float(params.get("heat_shock_c", 0.0)), -2.0, 6.0))
    jev_shield = bool(params.get("jev_shield", True))
    city_cap = max(2, int(math.ceil(budget / 4.0)))

    if forecast_source == "live_tomorrow":
        if bundle.latest_live_fc_df is None:
            raw_blocks = _fetch_causal_hourly_open_meteo()
            city_frames = {c: _engineer_city_daily(c, blk) for c, blk in zip(NUHI_CITIES, raw_blocks)}
            bundle.latest_live_fc_df = _predict_ensemble_all_cities(bundle, city_frames)
        fc_df = bundle.latest_live_fc_df.copy()
    else:
        df = bundle.hist_ens_df.copy()
        if forecast_source == "lightgbm" and "lgb_max" in df.columns:
            pmax, pmean = df["lgb_max"], df["lgb_mean"]
        elif forecast_source == "lstm" and "lstm_max" in df.columns:
            pmax, pmean = df["lstm_max"], df["lstm_mean"]
        else:
            pmax, pmean = df["max_ensemble"], df["mean_ensemble"]
        fc_df = pd.DataFrame(
            {
                "forecast_date": df["target_date"],
                "city_key": df["city_key"],
                "predicted_temperature_2m_max_next_day": pmax,
                "predicted_temperature_2m_mean_next_day": pmean,
                "actual_temperature_2m_max_next_day": df["target_temperature_2m_max_next_day"],
            }
        )

    policy_key = policy_name if policy_name in bundle.ppo_models else "ppo_heat_monitoring_fairness_aware"
    env = HeatMonitoringEnv(
        forecast_df=fc_df,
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
    rows, rewards, ginis, interventions, drifts = [], [], [], [], []
    for t in range(env.total_days):
        action, _ = bundle.ppo_models[policy_key].predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        alloc = info["executed_allocation"]
        rewards.append(info["base_reward"])
        x = np.sort(np.asarray(alloc, dtype=np.float64))
        s = float(np.sum(x))
        ginis.append(
            float((2.0 * np.sum(np.arange(1, len(x) + 1) * x)) / (len(x) * s) - (len(x) + 1.0) / len(x))
            if s > 0
            else 0.0
        )
        interventions.append(info["intervention"])
        drifts.append(info["l1_drift"])
        for i, city in enumerate(NUHI_CITIES):
            rows.append(
                {
                    "date": info["date"],
                    "city": city,
                    "pred_tmax": round(float(env.pred_max[t, i]), 2),
                    "allocated_units": int(alloc[i]),
                }
            )
        if terminated or truncated:
            break

    cum = info["cumulative_allocation"]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return {
        "metrics": {
            "policy": policy_key,
            "forecast_source": forecast_source,
            "budget": budget,
            "heat_shock_c": round(heat_shock_c, 2),
            "jev_shield": jev_shield,
            "mean_r_base": round(float(np.mean(rewards)), 4),
            "mean_gini": round(float(np.mean(ginis)), 4),
            "intervention_rate": round(float(np.mean(interventions)) * 100.0, 1),
            "mean_l1_drift": round(float(np.mean(drifts)), 3),
            "min_city_units": int(np.min(cum)),
            "max_city_units": int(np.max(cum)),
        },
        "csv": buf.getvalue(),
    }
