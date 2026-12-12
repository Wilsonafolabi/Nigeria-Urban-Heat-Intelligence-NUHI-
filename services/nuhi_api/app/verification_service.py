"""Forecast verification loop: compare persisted forecasts with later observations.

A live run is persisted with its per-city ensemble (and, for newer runs,
LightGBM/LSTM component) predictions. Once the target date has passed,
verify_pipeline_run() fetches observed daily mean/max temperatures from
the Open-Meteo ERA5 archive, computes errors, and persists them in
forecast_verifications. Rolling bias summaries from verified runs feed the
optional, explicit bias correction in the live pipeline.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from typing import Any, Callable

from sqlalchemy.orm import Session

from .database import CityForecast, ForecastVerification, PipelineRun
from .live_forecast import CITY_INFO

ActualsFetcher = Callable[[date], dict[str, tuple[float, float]]]


def fetch_actuals_archive(target_date: date) -> dict[str, tuple[float, float]]:
    """Observed daily (mean, max) 2m temperature per city from Open-Meteo ERA5 archive."""
    date_str = target_date.isoformat()
    actuals: dict[str, tuple[float, float]] = {}
    for city_key, (_, _, lat, lon) in CITY_INFO.items():
        params = urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": date_str,
                "end_date": date_str,
                "hourly": "temperature_2m",
                "models": "era5",
                "cell_selection": "nearest",
                "timezone": "Africa/Lagos",
                "temperature_unit": "celsius",
            }
        )
        url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
        payload = None
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "NUHI-Forecast-Verification/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if isinstance(payload, dict) and payload.get("error"):
                    raise RuntimeError(str(payload.get("reason")))
                break
            except Exception as exc:  # noqa: BLE001 - retry then surface
                last_err = exc
                time.sleep(min(90, 20 * (attempt + 1)) if "429" in str(exc) else 0.8 * (attempt + 1))
        if payload is None:
            raise RuntimeError(f"{city_key}: ERA5 archive actuals unavailable for {date_str}: {last_err}")
        temps = payload.get("hourly", {}).get("temperature_2m") or []
        clean = [float(v) for v in temps if v is not None]
        if len(clean) != 24:
            raise RuntimeError(
                f"{city_key}: expected 24 hourly observations for {date_str}, got {len(clean)} "
                "(ERA5 archive may not yet cover this date)"
            )
        actuals[city_key] = (round(sum(clean) / len(clean), 4), round(max(clean), 4))
    return actuals


def _component_map(run: PipelineRun) -> dict[str, dict[str, Any]]:
    metadata = run.model_metadata or {}
    comps = metadata.get("component_predictions") or {}
    return comps if isinstance(comps, dict) else {}


def verify_pipeline_run(
    db: Session,
    pipeline_run_id: int,
    actuals_fetcher: ActualsFetcher = fetch_actuals_archive,
) -> dict[str, Any]:
    run = db.query(PipelineRun).filter(PipelineRun.id == pipeline_run_id).first()
    if run is None:
        raise LookupError(f"Pipeline run {pipeline_run_id} was not found.")
    forecasts = (
        db.query(CityForecast)
        .filter(CityForecast.pipeline_run_id == pipeline_run_id)
        .order_by(CityForecast.city_key)
        .all()
    )
    if not forecasts:
        raise ValueError(f"Pipeline run {pipeline_run_id} has no persisted city forecasts to verify.")
    target_date = run.forecast_date
    if isinstance(target_date, datetime):
        target_date = target_date.date()
    actuals = actuals_fetcher(target_date)
    components = _component_map(run)

    db.query(ForecastVerification).filter(
        ForecastVerification.pipeline_run_id == pipeline_run_id
    ).delete(synchronize_session=False)

    rows: list[dict[str, Any]] = []
    for fc in forecasts:
        if fc.city_key not in actuals:
            continue
        actual_mean, actual_max = actuals[fc.city_key]
        comp = components.get(fc.city_key, {})
        row = ForecastVerification(
            pipeline_run_id=pipeline_run_id,
            city_key=fc.city_key,
            target_date=target_date,
            predicted_mean=float(fc.predicted_mean),
            actual_mean=float(actual_mean),
            predicted_max=float(fc.predicted_max),
            actual_max=float(actual_max),
            error_mean=float(fc.predicted_mean) - float(actual_mean),
            error_max=float(fc.predicted_max) - float(actual_max),
            lgb_mean=float(comp["lgb_mean"]) if comp.get("lgb_mean") is not None else None,
            lgb_max=float(comp["lgb_max"]) if comp.get("lgb_max") is not None else None,
            lstm_mean=float(comp["lstm_mean"]) if comp.get("lstm_mean") is not None else None,
            lstm_max=float(comp["lstm_max"]) if comp.get("lstm_max") is not None else None,
            heatwave_prob=float(fc.forecast_risk) if fc.forecast_risk is not None else None,
            source="open-meteo-archive-era5",
        )
        db.add(row)
        rows.append(row)
    db.commit()

    def _mae(key: str) -> float:
        return float(sum(abs(getattr(r, key)) for r in rows) / len(rows)) if rows else 0.0

    def _bias(key: str) -> float:
        return float(sum(getattr(r, key) for r in rows) / len(rows)) if rows else 0.0

    return {
        "pipeline_run_id": pipeline_run_id,
        "target_date": target_date.isoformat() if hasattr(target_date, "isoformat") else str(target_date),
        "source": "open-meteo-archive-era5",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "n_cities_verified": len(rows),
        "mae_mean_c": _mae("error_mean"),
        "mae_max_c": _mae("error_max"),
        "bias_mean_c": _bias("error_mean"),
        "bias_max_c": _bias("error_max"),
        "cities": [
            {
                "city_key": r.city_key,
                "predicted_mean": r.predicted_mean,
                "actual_mean": r.actual_mean,
                "error_mean": r.error_mean,
                "predicted_max": r.predicted_max,
                "actual_max": r.actual_max,
                "error_max": r.error_max,
                "lgb_mean": r.lgb_mean,
                "lgb_max": r.lgb_max,
                "lstm_mean": r.lstm_mean,
                "lstm_max": r.lstm_max,
            }
            for r in rows
        ],
    }


def get_verification(db: Session, pipeline_run_id: int) -> dict[str, Any]:
    run = db.query(PipelineRun).filter(PipelineRun.id == pipeline_run_id).first()
    if run is None:
        raise LookupError(f"Pipeline run {pipeline_run_id} was not found.")
    rows = (
        db.query(ForecastVerification)
        .filter(ForecastVerification.pipeline_run_id == pipeline_run_id)
        .order_by(ForecastVerification.city_key)
        .all()
    )
    if not rows:
        return {"pipeline_run_id": pipeline_run_id, "verified": False, "cities": []}
    summary = verify_summary_from_rows(rows)
    return {
        "pipeline_run_id": pipeline_run_id,
        "verified": True,
        "target_date": rows[0].target_date.isoformat() if hasattr(rows[0].target_date, "isoformat") else str(rows[0].target_date),
        "source": rows[0].source,
        **summary,
        "cities": [
            {
                "city_key": r.city_key,
                "predicted_mean": r.predicted_mean,
                "actual_mean": r.actual_mean,
                "error_mean": r.error_mean,
                "predicted_max": r.predicted_max,
                "actual_max": r.actual_max,
                "error_max": r.error_max,
            }
            for r in rows
        ],
    }


def verify_summary_from_rows(rows: list[ForecastVerification]) -> dict[str, Any]:
    n = len(rows)
    return {
        "n_cities_verified": n,
        "mae_mean_c": float(sum(abs(r.error_mean) for r in rows) / n) if n else 0.0,
        "mae_max_c": float(sum(abs(r.error_max) for r in rows) / n) if n else 0.0,
        "bias_mean_c": float(sum(r.error_mean for r in rows) / n) if n else 0.0,
        "bias_max_c": float(sum(r.error_max for r in rows) / n) if n else 0.0,
    }


def bias_summary(db: Session) -> dict[str, Any]:
    rows = db.query(ForecastVerification).order_by(ForecastVerification.city_key).all()
    by_city: dict[str, list[ForecastVerification]] = {}
    for r in rows:
        by_city.setdefault(r.city_key, []).append(r)
    cities = {}
    for city, city_rows in sorted(by_city.items()):
        cities[city] = {
            "n_verified": len(city_rows),
            "bias_mean_c": float(sum(r.error_mean for r in city_rows) / len(city_rows)),
            "bias_max_c": float(sum(r.error_max for r in city_rows) / len(city_rows)),
            "mae_mean_c": float(sum(abs(r.error_mean) for r in city_rows) / len(city_rows)),
            "mae_max_c": float(sum(abs(r.error_max) for r in city_rows) / len(city_rows)),
        }
    return {
        "n_verified_rows": len(rows),
        "n_verified_runs": len({r.pipeline_run_id for r in rows}),
        "cities": cities,
    }


def bias_correction_map(db: Session, min_samples: int = 2) -> dict[str, tuple[float, float]]:
    """Per-city (mean_error_mean, mean_error_max) for cities with enough verified runs."""
    summary = bias_summary(db)["cities"]
    return {
        city: (vals["bias_mean_c"], vals["bias_max_c"])
        for city, vals in summary.items()
        if vals["n_verified"] >= int(min_samples)
    }
