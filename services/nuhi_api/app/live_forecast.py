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
    import time
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NUHI-Operational-Forecast/2.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return [payload] if isinstance(payload, dict) else payload
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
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
        missing = []
        lstm_dir = ROOT / "reports" / "forecasting" / "lstm_benchmark"
        if bundle.lstm_scaler is None:
            missing.append(str(lstm_dir / "lstm_live_scaler.json"))
        if bundle.lstm_model is None:
            missing.append(str(lstm_dir / "models" / "lstm_refit_2010_2021.pt"))
        raise RuntimeError("50/50 live ensemble unavailable; missing required artifact(s): " + ", ".join(missing))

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


def _env_ready_df(df: pd.DataFrame) -> pd.DataFrame:
    return df


@router.post("/api/v1/pipeline/run-live")
def run_live_tomorrow_forecast(
    total_units: int = 7,
    policy_name: str = "ppo_heat_monitoring_fairness_aware",
    db: Any = Depends(_get_session),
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
        "raw_ppo_allocated_units": [int(v) for v in info["proposed_allocation"]],
        "jev_corrected_allocated_units": [int(v) for v in alloc],
        "final_verified_allocated_units": [int(v) for v in alloc],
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

    unified_hud = f"""
<!-- LEFT PANEL: LIVE TOMORROW FORECAST & CITY ALLOCATION -->
<div id="nuhi-forecast-hud" style="position:fixed;top:54px;left:14px;z-index:9999;width:365px;max-height:calc(100vh - 72px);overflow-y:auto;background:rgba(10,15,28,0.94);backdrop-filter:blur(12px);border:1px solid rgba(56,189,248,0.45);border-radius:14px;padding:13px 15px;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.65);">
  <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px;">
    <div>
      <div style="font-weight:700;color:#38bdf8;letter-spacing:0.03em;font-size:11px;text-transform:uppercase;">Tomorrow's Forecast & Allocation</div>
      <div id="fc-date-sub" style="font-size:10px;color:#94a3b8;">Loading causal Open-Meteo data...</div>
    </div>
    <span id="fc-jev-badge" style="background:rgba(16,185,129,0.2);color:#6ee7b7;padding:3px 8px;border-radius:999px;font-size:10px;font-weight:700;">JEV: PASS</span>
  </div>

  <div style="display:flex;gap:6px;margin-bottom:10px;">
    <select id="fc-city-select" style="flex:1;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:7px;padding:5px 8px;font-size:12px;font-weight:600;"></select>
    <button id="fc-refresh-btn" type="button" title="Re-fetch live causal observations" style="background:#1e293b;color:#38bdf8;border:1px solid #334155;border-radius:7px;padding:5px 9px;font-size:11px;font-weight:600;cursor:pointer;">? Live</button>
  </div>

  <!-- Selected City Hero Readout -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:10px;">
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">Predicted T_mean</div>
      <div id="hero-tmean" style="font-size:18px;font-weight:700;color:#f8fafc;">--.-?C</div>
    </div>
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">Predicted T_max</div>
      <div id="hero-tmax" style="font-size:18px;font-weight:700;color:#fb923c;">--.-?C</div>
    </div>
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">PPO Allocation (JEV)</div>
      <div id="hero-units" style="font-size:15px;font-weight:700;color:#34d399;">- units</div>
    </div>
    <div style="background:rgba(15,23,42,0.92);border:1px solid #1e293b;border-radius:9px;padding:8px 10px;">
      <div style="font-size:10px;color:#94a3b8;">P90 Threshold / Risk</div>
      <div id="hero-risk" style="font-size:12px;font-weight:700;color:#e2e8f0;margin-top:2px;">--.-?C ? --</div>
    </div>
  </div>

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
</div>

<!-- RIGHT PANEL: 3D SIMULATION & RL POLICY CONTROLS -->
<div id="gym-live-hud" style="position:fixed;top:54px;right:14px;z-index:9999;width:320px;background:rgba(10,15,28,0.94);backdrop-filter:blur(12px);border:1px solid rgba(52,211,153,0.45);border-radius:14px;padding:12px 14px;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.65);">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
    <div style="font-weight:700;color:#34d399;letter-spacing:0.03em;font-size:11px;text-transform:uppercase;">3D Policy & Safety Controls</div>
    <span id="gym-status-pill" style="background:rgba(16,185,129,0.2);color:#6ee7b7;padding:2px 7px;border-radius:999px;font-size:10px;font-weight:600;">ACTIVE</span>
  </div>

  <div style="margin-bottom:7px;">
    <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Trained PPO Policy ({len(model_names)} Loaded)</label>
    <select id="gym-policy" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
      {options_html}
    </select>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">
    <div>
      <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Forecast Mode</label>
      <select id="gym-fc" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
        <option value="live_tomorrow" selected>Live Tomorrow (Causal)</option>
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
  </div>

  <div style="margin-bottom:9px;">
    <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
      <span style="color:#94a3b8;">Heatwave Anomaly Shock</span>
      <strong id="gym-shock-val" style="color:#fb923c;">+0.0 ?C</strong>
    </div>
    <input id="gym-shock" type="range" min="0" max="4" step="0.5" value="0" style="width:100%;accent-color:#fb923c;cursor:pointer;" />
  </div>

  <div style="background:rgba(15,23,42,0.9);border:1px solid #1e293b;border-radius:8px;padding:7px 9px;display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;font-size:11px;">
    <div><span style="color:#64748b;">Reward R:</span> <strong id="m-reward" style="color:#34d399;">--</strong></div>
    <div><span style="color:#64748b;">Daily Gini:</span> <strong id="m-gini">--</strong></div>
    <div><span style="color:#64748b;">JEV Overrides:</span> <strong id="m-int" style="color:#fbbf24;">--</strong></div>
    <div><span style="color:#64748b;">City Units:</span> <strong id="m-range">--</strong></div>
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

  let latestCities = [];
  let selectedCity = "lagos";

  function renderSelectedCityCard() {{
    if (!latestCities.length) return;
    const item = latestCities.find(c => c.city_key === selectedCity) || latestCities[0];
    selectedCity = item.city_key;
    if (elCitySel.value !== selectedCity) elCitySel.value = selectedCity;

    document.getElementById("hero-tmean").textContent = `${{item.predicted_mean.toFixed(2)}}?C`;
    document.getElementById("hero-tmax").textContent  = `${{item.predicted_max.toFixed(2)}}?C`;
    document.getElementById("hero-units").textContent = `${{item.allocated_units}} unit${{item.allocated_units === 1 ? "" : "s"}}`;
    document.getElementById("hero-risk").textContent  = `${{item.threshold_p90_c.toFixed(1)}}?C ? ${{item.risk_tier}}`;

    const tbody = document.getElementById("fc-all-cities-tbody");
    tbody.innerHTML = latestCities.map(c => {{
      const active = c.city_key === selectedCity;
      return `<tr data-city="${{c.city_key}}" style="cursor:pointer;border-bottom:1px solid #1e293b;background:${{active ? "rgba(56,189,248,0.18)" : "transparent"}};">
        <td style="padding:5px 7px;font-weight:${{active ? "700" : "500"}};color:${{active ? "#38bdf8" : "#e2e8f0"}};">${{c.city_name}}</td>
        <td style="padding:5px 6px;">${{c.predicted_mean.toFixed(1)}}?C</td>
        <td style="padding:5px 6px;color:#fb923c;font-weight:600;">${{c.predicted_max.toFixed(1)}}?C</td>
        <td style="padding:5px 6px;color:#34d399;font-weight:700;">${{c.allocated_units}}</td>
      </tr>`;
    }}).join("");

    tbody.querySelectorAll("tr").forEach(tr => {{
      tr.addEventListener("click", () => {{
        selectedCity = tr.getAttribute("data-city");
        renderSelectedCityCard();
      }});
    }});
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
      force_refresh: Boolean(forceRefresh)
    }};
    lblB.textContent = `${{payload.budget}} units/day`;
    lblS.textContent = `+${{payload.heat_shock_c.toFixed(1)}} ?C`;

    try {{
      const res = await fetch("/api/simulate", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const data = await res.json();
      const m = data.metrics;
      document.getElementById("m-reward").textContent = m.mean_r_base.toFixed(4);
      document.getElementById("m-gini").textContent   = m.mean_gini.toFixed(4);
      document.getElementById("m-int").textContent    = `${{m.intervention_rate.toFixed(1)}}%`;
      document.getElementById("m-range").textContent  = `${{m.min_city_units}}?${{m.max_city_units}}`;

      if (data.cities && data.cities.length) {{
        latestCities = data.cities;
        if (!elCitySel.options.length) {{
          elCitySel.innerHTML = latestCities.map(c =>
            `<option value="${{c.city_key}}" ${{c.city_key === selectedCity ? "selected" : ""}}>${{c.city_name}} (${{c.region}})</option>`
          ).join("");
        }}
        document.getElementById("fc-date-sub").textContent = `Target: ${{data.target_date}} ? Obs Cutoff: ${{data.observed_cutoff_date}}`;
        document.getElementById("fc-model-tag").textContent = data.model_tag || "50/50 LGBM+LSTM";
        const badge = document.getElementById("fc-jev-badge");
        badge.textContent = `JEV: ${{data.jev_verdict || "PASS"}}`;
        badge.style.color = data.jev_verdict === "PASS" ? "#6ee7b7" : "#fca5a5";
        renderSelectedCityCard();
      }}

      const input = document.getElementById("csv-file-input");
      if (input && data.csv) {{
        const file = new File([data.csv], `${{m.policy}}_${{m.forecast_source}}.csv`, {{ type: "text/csv" }});
        const dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        input.dispatchEvent(new Event("change", {{ bubbles: true }}));
      }}
      pill.textContent = "LIVE MODEL SYNCED";
      pill.style.color = "#6ee7b7";
    }} catch (err) {{
      pill.textContent = "ERROR";
      pill.style.color = "#fca5a5";
      console.error(err);
    }}
  }}

  elCitySel.addEventListener("change", () => {{
    selectedCity = elCitySel.value;
    renderSelectedCityCard();
  }});
  elRefresh.addEventListener("click", () => runLiveStep(true));
  [elPolicy, elFc, elJev, elBudget, elShock].forEach(el => el.addEventListener("change", () => runLiveStep(false)));
  elBudget.addEventListener("input", () => {{ lblB.textContent = `${{elBudget.value}} units/day`; }});
  elShock.addEventListener("input", () => {{ lblS.textContent = `+${{parseFloat(elShock.value).toFixed(1)}} ?C`; }});

  window.addEventListener("DOMContentLoaded", () => {{
    hideCsvPrompts();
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

    if bundle.latest_live_fc_df is None or force_refresh:
        raw_blocks = _fetch_causal_hourly_open_meteo()
        city_frames = {c: _engineer_city_daily(c, blk) for c, blk in zip(NUHI_CITIES, raw_blocks)}
        bundle.latest_live_fc_df = _predict_ensemble_all_cities(bundle, city_frames)

    live_df = bundle.latest_live_fc_df.copy()
    if forecast_source == "live_tomorrow":
        fc_df = live_df.copy()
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

    if policy_name not in bundle.ppo_models:
        raise HTTPException(status_code=422, detail=f"Unknown PPO policy: {policy_name}")
    policy_key = policy_name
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
    rows, rewards, ginis, interventions, drifts = [], [], [], [], []
    last_alloc = np.zeros(len(NUHI_CITIES), dtype=np.int64)
    max_steps = 1 if forecast_source == 'live_tomorrow' else env.total_days
    for t in range(max_steps):
        action, _ = bundle.ppo_models[policy_key].predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        alloc = info["executed_allocation"]
        last_alloc = alloc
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

    # Compute live tomorrow allocation under current policy/budget/shock/JEV settings for the left-panel card
    live_env = HeatMonitoringEnv(
        forecast_df=_env_ready_df(live_df),
        thresholds_df=bundle.thresh_df,
        daily_budget=budget,
        episode_length=None,
        random_start=False,
        jev_shield=jev_shield,
        city_cap=city_cap,
        norm_stats=bundle.norm_stats,
    )
    if abs(heat_shock_c) > 1e-6:
        live_env.pred_max = live_env.pred_max + heat_shock_c
        live_env.actual_max = live_env.actual_max + heat_shock_c
        live_env.pred_mean = live_env.pred_mean + 0.75 * heat_shock_c
    l_obs, _ = live_env.reset(seed=42)
    l_act, _ = bundle.ppo_models[policy_key].predict(l_obs, deterministic=True)
    _, _, _, _, l_info = live_env.step(l_act)
    live_alloc = l_info["executed_allocation"] if forecast_source != "live_tomorrow" else last_alloc

    selected_alloc = np.asarray(last_alloc, dtype=np.int64);

    jev_ok = bool(
        int(np.sum(selected_alloc)) == budget
        and int(info.get("post_budget_violation", 0)) == 0
        and int(info.get("post_city_cap_violation", 0)) == 0
        and int(info.get("post_fairness_floor_violation", 0)) == 0
    )

    cities_list = []
    for i, city in enumerate(NUHI_CITIES):
        if forecast_source == "live_tomorrow":
            row = live_df[live_df["city_key"] == city].iloc[0]
        else:
            row = fc_df[fc_df["city_key"] == city].iloc[-1]
        p_mean = round(float(row["predicted_temperature_2m_mean_next_day"]), 2)
        p_max = round(float(row["predicted_temperature_2m_max_next_day"]), 2)
        tau = float(row["threshold_p90_c"] if "threshold_p90_c" in row else bundle.tau_map[city])
        prob = round(1.0 / (1.0 + math.exp(-1.4 * (p_max - tau))), 4)
        risk = "HIGH" if p_max >= tau else ("MODERATE" if prob >= 0.35 else "LOW")
        city_meta = CITY_INFO[city]
        cities_list.append({
            "city_key": city,
            "city_name": city_meta[0],
            "region": city_meta[1],
            "predicted_mean": p_mean,
            "predicted_max": p_max,
            "threshold_p90_c": round(tau, 2),
            "heatwave_prob": prob,
            "risk_tier": risk,
            "raw_ppo_allocation": int(info["proposed_allocation"][i]),
            "jev_corrected_allocation": int(info["executed_allocation"][i]),
            "allocated_units": int(selected_alloc[i]),
        })
    cities_list.sort(key=lambda x: x["predicted_max"], reverse=True)

    cum = info["cumulative_allocation"]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    target_date = str(info["date"])
    if forecast_source == "live_tomorrow":
        observed_cutoff = str(live_df["observed_cutoff_date"].iloc[0])
        model_tag = str(live_df["model_tag"].iloc[0])
        mode = "LIVE FORECAST"
    else:
        observed_cutoff = (
            pd.Timestamp(target_date) - pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")
        model_tag = f"Historical model replay: {forecast_source}"
        mode = "HISTORICAL RESEARCH REPLAY"

    return {
        "mode": mode,
        "target_date": target_date,
        "observed_cutoff_date": observed_cutoff,
        "model_tag": model_tag,
        "rl_policy": policy_key,
        "jev_verdict": "PASS" if jev_ok else "FAIL",
        "jev_intervention": bool(info.get("intervention", False)),
        "raw_ppo_allocated_units": [int(v) for v in info["proposed_allocation"]],
        "jev_corrected_allocated_units": [int(v) for v in info["executed_allocation"]],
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
        "cities": cities_list,
    }
