"""Reconstruct the missing LSTM live scaler (X_scaler / Y_scaler / imputer).

The original scaler was never persisted by NUHI_LSTM_Benchmark.ipynb
(cell 38 saved only the experiment config and feature manifest), and the
processed ERA5 training CSV is not in the repository. This script refits
the *identical* preprocessing protocol on ERA5 hourly data re-fetched
from the Open-Meteo archive with the identical request parameters used
for the original download (see data/metadata/era5_2010_2025/*.json:
models=era5, cell_selection=nearest, timezone=Africa/Lagos,
temperature_unit=celsius, wind_speed_unit=ms, precipitation_unit=mm):

  * daily aggregation identical to scripts/build_daily_dataset.py
  * median imputer fitted on 2010-2019 (by target_date) daily rows
  * 30-day consecutive sequences per city, city dummies in NUHI_CITIES order
  * StandardScaler fitted on flattened training sequences (2010-2019 targets)
  * Y StandardScaler fitted on training next-day mean/max targets

With --verify-validation the reconstructed scaler is additionally proven
against the stored validation predictions
(reports/forecasting/lstm_benchmark/lstm_validation_predictions.csv):
the refit LSTM checkpoint fed with validation sequences scaled by the
reconstructed scaler must reproduce the stored predictions. The diff
statistics are embedded in the output JSON provenance.

Output: reports/forecasting/lstm_benchmark/lstm_live_scaler.json (schema v2)
  x_mean/x_scale : length 86 = 72 continuous features + 14 city dummies
                   (dummy columns in city_order)
  y_mean/y_scale : [target_temperature_2m_mean_next_day,
                    target_temperature_2m_max_next_day]
  mean/std       : backward-compatible per-feature dicts (continuous only)
  imputer_median : per-feature training medians
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

HOURLY_VARS = [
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

TARGETS = [
    "target_temperature_2m_mean_next_day",
    "target_temperature_2m_max_next_day",
]

CONFIG_PATH = ROOT / "reports/forecasting/lstm_benchmark/lstm_experiment_config.json"
DEFAULT_OUTPUT = ROOT / "reports/forecasting/lstm_benchmark/lstm_live_scaler.json"


def _fetch_json(url: str, attempts: int = 12) -> dict:
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NUHI-Scaler-Reconstruction/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(f"Open-Meteo archive error: {payload.get('reason')}")
            return payload
        except Exception as exc:  # noqa: BLE001 - retry network/API failures
            last_err = exc
            if "429" in str(exc):
                retry_after = None
                headers = getattr(exc, "headers", None) or getattr(exc, "hdrs", None)
                if headers is not None:
                    try:
                        retry_after = int(headers.get("Retry-After", ""))
                    except Exception:  # noqa: BLE001
                        retry_after = None
                time.sleep(min(retry_after, 120) if retry_after else min(90, 20 * (attempt + 1)))
            else:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo archive unreachable after {attempts} attempts: {last_err}")


def fetch_hourly(city_key: str, start: str, end: str, cache_dir: Path, force: bool = False) -> pd.DataFrame:
    """Fetch (or load cached) ERA5 hourly rows for one city / inclusive date range."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{city_key}_{start}_{end}.csv.gz"
    if cache_path.exists() and not force:
        return pd.read_csv(cache_path, parse_dates=["time"])

    _, _, lat, lon = CITY_INFO[city_key]
    params = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(HOURLY_VARS),
            "models": "era5",
            "cell_selection": "nearest",
            "timezone": "Africa/Lagos",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
        }
    )
    payload = _fetch_json(f"https://archive-api.open-meteo.com/v1/archive?{params}")
    hourly = pd.DataFrame(payload["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    expected = len(pd.date_range(start, end, freq="D")) * 24
    if len(hourly) != expected:
        raise ValueError(f"{city_key} {start}..{end}: expected {expected} hourly rows, got {len(hourly)}")
    if hourly[HOURLY_VARS].isna().any().any():
        raise ValueError(f"{city_key} {start}..{end}: NaN values in ERA5 hourly payload")
    hourly = hourly.sort_values("time").reset_index(drop=True)
    hourly.to_csv(cache_path, index=False, compression="gzip")
    return hourly


def yearly_chunks(start: str, end: str) -> list[tuple[str, str]]:
    chunks = []
    cur = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while cur <= end_ts:
        chunk_end = min(pd.Timestamp(year=cur.year, month=12, day=31), end_ts)
        chunks.append((cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        cur = chunk_end + pd.Timedelta(days=1)
    return chunks


def fetch_city_daily(city_key: str, start: str, end: str, cache_dir: Path, force: bool = False) -> pd.DataFrame:
    frames = [
        fetch_hourly(city_key, s, e, cache_dir / "hourly", force=force)
        for s, e in yearly_chunks(start, end)
    ]
    hourly = pd.concat(frames, ignore_index=True).sort_values("time").reset_index(drop=True)
    if hourly["time"].duplicated().any():
        raise ValueError(f"{city_key}: duplicate hourly timestamps in {start}..{end}")
    return aggregate_daily(hourly, city_key)


def aggregate_daily(hourly: pd.DataFrame, city_key: str) -> pd.DataFrame:
    """Identical to scripts/build_daily_dataset.py::aggregate_daily (minus inserts)."""
    hourly = hourly.copy()
    hourly["date"] = hourly["time"].dt.floor("D")
    radians = np.deg2rad(hourly["wind_direction_10m"])
    hourly["_wind_sin"] = np.sin(radians)
    hourly["_wind_cos"] = np.cos(radians)

    daily = (
        hourly.groupby("date", sort=True)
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
    daily["wind_direction_10m_circular_mean"] = (
        np.degrees(np.arctan2(daily["wind_sin_mean"], daily["wind_cos_mean"])) + 360
    ) % 360
    daily = daily.drop(columns=["wind_sin_mean", "wind_cos_mean"])
    daily["shortwave_radiation_daily_mj_m2"] = (
        daily["shortwave_radiation_hourly_sum"] * 3600 / 1_000_000
    )
    daily = daily.drop(columns=["shortwave_radiation_hourly_sum"])
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)

    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day_of_year"] = daily["date"].dt.dayofyear
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["is_weekend"] = (daily["date"].dt.dayofweek >= 5).astype(int)
    daily["month_sin"] = np.sin(2 * np.pi * daily["month"] / 12)
    daily["month_cos"] = np.cos(2 * np.pi * daily["month"] / 12)
    daily["day_of_year_sin"] = np.sin(2 * np.pi * daily["day_of_year"] / 365.25)
    daily["day_of_year_cos"] = np.cos(2 * np.pi * daily["day_of_year"] / 365.25)

    daily["target_temperature_2m_mean_next_day"] = daily["temperature_2m_mean"].shift(-1)
    daily["target_temperature_2m_max_next_day"] = daily["temperature_2m_max"].shift(-1)

    for variable in [
        "temperature_2m_mean",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_mean",
        "shortwave_radiation_mean",
    ]:
        for lag in [1, 2, 3, 7, 14, 30]:
            daily[f"{variable}_lag_{lag}d"] = daily[variable].shift(lag)

    for variable in [
        "temperature_2m_mean",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "precipitation_sum",
    ]:
        previous_days = daily[variable].shift(1)
        for window in [7, 14, 30]:
            daily[f"{variable}_rolling_{window}d_mean"] = previous_days.rolling(
                window=window, min_periods=window
            ).mean()

    daily["city_key"] = city_key
    return daily


def build_city_matrix(daily: pd.DataFrame, feature_columns: list[str], city_order: list[str], medians: np.ndarray) -> np.ndarray:
    """Imputed continuous features + city dummies (train order), float32."""
    cont = daily[feature_columns].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    nan_mask = np.isnan(cont)
    if nan_mask.any():
        idx = np.where(nan_mask)[1]
        cont[np.arange(cont.shape[0])[:, None].repeat(cont.shape[1], axis=1)[nan_mask], idx] = medians[idx]
    dummies = np.zeros((len(daily), len(city_order)), dtype=np.float64)
    dummies[:, city_order.index(daily["city_key"].iloc[0])] = 1.0
    return np.concatenate([cont, dummies], axis=1).astype(np.float32)


def sequence_origins(daily: pd.DataFrame, seq_len: int = 30) -> list[int]:
    """End-row positions whose 30-day window has consecutive calendar dates."""
    dates = pd.DatetimeIndex(daily["date"])
    diffs = np.diff(dates.values).astype("timedelta64[D]")
    origins = []
    for end in range(seq_len - 1, len(daily)):
        window = diffs[end - seq_len + 1 : end]
        if len(window) == seq_len - 1 and np.all(window == np.timedelta64(1, "D")):
            origins.append(end)
    return origins


def fit_scalers(daily_by_city: dict[str, pd.DataFrame], feature_columns: list[str],
                city_order: list[str], config: dict) -> dict:
    # Median imputer fitted on daily rows whose target_date is in 2010-2019.
    train_frames = []
    for city in city_order:
        d = daily_by_city[city].copy()
        d["target_date"] = d["date"] + pd.Timedelta(days=1)
        train_frames.append(d[d["target_date"].dt.year.between(2010, 2019)])
    train_rows = pd.concat(train_frames, ignore_index=True)
    medians = train_rows[feature_columns].median(skipna=True).to_numpy(dtype=np.float64)
    if np.isnan(medians).any():
        raise ValueError("Feature with all-NaN training values; cannot impute.")

    n_features = len(feature_columns) + len(city_order)
    sum_x = np.zeros(n_features, dtype=np.float64)
    sumsq_x = np.zeros(n_features, dtype=np.float64)
    count_x = 0
    y_values: list[np.ndarray] = []
    n_sequences = 0
    seq_len = int(config.get("sequence_length", 30))

    for city in city_order:
        daily = daily_by_city[city]
        matrix = build_city_matrix(daily, feature_columns, city_order, medians)
        targets = daily[TARGETS].to_numpy(dtype=np.float64)
        target_dates = pd.DatetimeIndex(daily["date"]) + pd.Timedelta(days=1)
        for end in sequence_origins(daily, seq_len):
            if not (2010 <= target_dates[end].year <= 2019):
                continue
            if not np.isfinite(targets[end]).all():
                continue
            window = matrix[end - seq_len + 1 : end + 1].astype(np.float64)
            sum_x += window.sum(axis=0)
            sumsq_x += np.square(window).sum(axis=0)
            count_x += seq_len
            y_values.append(targets[end])
            n_sequences += 1

    x_mean = sum_x / count_x
    x_var = sumsq_x / count_x - np.square(x_mean)
    x_var = np.maximum(x_var, 0.0)
    x_scale = np.sqrt(x_var)
    x_scale[x_scale == 0.0] = 1.0  # sklearn StandardScaler zero-variance handling

    y_arr = np.vstack(y_values)
    y_mean = y_arr.mean(axis=0)
    y_scale = y_arr.std(axis=0)  # population std, matches sklearn
    y_scale[y_scale == 0.0] = 1.0

    return {
        "medians": medians,
        "x_mean": x_mean,
        "x_scale": x_scale,
        "y_mean": y_mean,
        "y_scale": y_scale,
        "n_train_sequences": n_sequences,
        "n_train_flattened_rows": count_x,
        "n_train_daily_rows": int(len(train_rows)),
    }


def verify_against_validation(scaler: dict, feature_columns: list[str], city_order: list[str],
                              config: dict, cache_dir: Path, force: bool = False) -> dict:
    import torch
    import torch.nn as nn

    class TwoLayerLSTM(nn.Module):
        def __init__(self, input_size=86, hidden_size=64, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0, batch_first=True,
            )
            self.fc = nn.Linear(hidden_size, 2)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    model = TwoLayerLSTM(
        input_size=len(feature_columns) + len(city_order),
        hidden_size=int(config.get("hidden_size", 64)),
        num_layers=int(config.get("num_layers", 2)),
        dropout=float(config.get("dropout", 0.2)),
    )
    weights = ROOT / "reports/forecasting/lstm_benchmark/models/lstm_refit_2010_2021.pt"
    model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True))
    model.eval()

    seq_len = int(config.get("sequence_length", 30))
    x_mean, x_scale = scaler["x_mean"], scaler["x_scale"]
    y_mean, y_scale = scaler["y_mean"], scaler["y_scale"]

    pred_rows = []
    for city in city_order:
        daily = fetch_city_daily(city, "2021-10-01", "2023-12-31", cache_dir, force=force)
        matrix = build_city_matrix(daily, feature_columns, city_order, scaler["medians"]).astype(np.float64)
        scaled = (matrix - x_mean) / x_scale
        target_dates = pd.DatetimeIndex(daily["date"]) + pd.Timedelta(days=1)
        origins = [e for e in sequence_origins(daily, seq_len) if target_dates[e].year in (2022, 2023)]
        if not origins:
            raise ValueError(f"{city}: no validation sequences reconstructed")
        windows = np.stack([scaled[e - seq_len + 1 : e + 1] for e in origins]).astype(np.float32)
        with torch.no_grad():
            out = model(torch.tensor(windows)).numpy().astype(np.float64)
        pred = out * y_scale + y_mean
        for j, e in enumerate(origins):
            pred_rows.append({
                "city_key": city,
                "target_date": target_dates[e].strftime("%Y-%m-%d"),
                "reconstructed_mean": float(pred[j, 0]),
                "reconstructed_max": float(pred[j, 1]),
            })

    reconstructed = pd.DataFrame(pred_rows)
    stored_path = ROOT / "reports/forecasting/lstm_benchmark/lstm_validation_predictions.csv"
    stored = pd.read_csv(stored_path)
    merged = reconstructed.merge(
        stored.assign(target_date=pd.to_datetime(stored["target_date"]).dt.strftime("%Y-%m-%d")),
        on=["city_key", "target_date"], how="inner",
    )
    if len(merged) != len(stored):
        raise ValueError(f"Validation merge incomplete: {len(merged)} matched of {len(stored)} stored rows")

    diff_mean = np.abs(merged["reconstructed_mean"] - merged["target_temperature_2m_mean_next_day_predicted"])
    diff_max = np.abs(merged["reconstructed_max"] - merged["target_temperature_2m_max_next_day_predicted"])
    result = {
        "stored_file": "reports/forecasting/lstm_benchmark/lstm_validation_predictions.csv",
        "checkpoint": "reports/forecasting/lstm_benchmark/models/lstm_refit_2010_2021.pt",
        "matched_rows": int(len(merged)),
        "mae_vs_stored_mean_c": float(diff_mean.mean()),
        "mae_vs_stored_max_c": float(diff_max.mean()),
        "max_abs_diff_mean_c": float(diff_mean.max()),
        "max_abs_diff_max_c": float(diff_max.max()),
    }
    print("Validation reproduction:", json.dumps(result, indent=2))
    tolerance = 0.10
    result["pass_at_0.10c_mae"] = bool(result["mae_vs_stored_mean_c"] <= tolerance and result["mae_vs_stored_max_c"] <= tolerance)
    if not result["pass_at_0.10c_mae"]:
        print("WARNING: reconstructed scaler does not reproduce stored validation predictions within 0.10C MAE.", file=sys.stderr)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "raw" / "lstm_scaler_reconstruction_cache")
    parser.add_argument("--verify-validation", action="store_true", help="Also reproduce stored validation predictions and embed proof")
    parser.add_argument("--force-fetch", action="store_true", help="Ignore cached hourly CSVs and refetch")
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    feature_columns: list[str] = config["feature_columns"]
    # Notebook city dummies: pd.get_dummies order = sorted city keys = NUHI_CITIES order.
    city_order = sorted(CITY_INFO.keys())

    daily_by_city: dict[str, pd.DataFrame] = {}
    for city in city_order:
        print(f"[{city}] fetching ERA5 hourly 2010-2019 ...", flush=True)
        daily_by_city[city] = fetch_city_daily(city, "2010-01-01", "2019-12-31", args.cache_dir, force=args.force_fetch)
        print(f"[{city}] daily rows: {len(daily_by_city[city])}", flush=True)

    fitted = fit_scalers(daily_by_city, feature_columns, city_order, config)
    print(f"Train sequences: {fitted['n_train_sequences']}  flattened rows: {fitted['n_train_flattened_rows']}")

    scaler_doc = {
        "format_version": 2,
        "provenance": {
            "status": "reconstructed_exact_protocol",
            "note": (
                "Original StandardScalers were never persisted by NUHI_LSTM_Benchmark.ipynb and the "
                "processed training CSV is absent from the repository. This file refits the identical "
                "protocol (median imputer on 2010-2019 target rows; StandardScaler on flattened "
                "30-day training sequences; Y-scaler on training targets) on ERA5 hourly data "
                "re-fetched from the Open-Meteo archive with the original download parameters "
                "(models=era5, cell_selection=nearest, Africa/Lagos, celsius/ms/mm)."
            ),
            "source": "Open-Meteo archive API (ERA5), identical parameters to data/metadata/era5_2010_2025/*.json",
            "fit_period_target_dates": "2010-2019",
            "sequence_length": int(config.get("sequence_length", 30)),
            "n_train_sequences": fitted["n_train_sequences"],
            "n_train_flattened_rows": fitted["n_train_flattened_rows"],
            "n_train_daily_rows_for_imputer": fitted["n_train_daily_rows"],
            "reconstructed_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": "reports/forecasting/lstm_benchmark/models/lstm_refit_2010_2021.pt",
        },
        "feature_columns": feature_columns,
        "city_order": city_order,
        "target_columns": TARGETS,
        "x_mean": [float(v) for v in fitted["x_mean"]],
        "x_scale": [float(v) for v in fitted["x_scale"]],
        "y_mean": [float(v) for v in fitted["y_mean"]],
        "y_scale": [float(v) for v in fitted["y_scale"]],
        "imputer_median": {f: float(m) for f, m in zip(feature_columns, fitted["medians"])},
        # Backward-compatible views for consumers expecting dicts of continuous features.
        "mean": {f: float(fitted["x_mean"][i]) for i, f in enumerate(feature_columns)},
        "std": {f: float(fitted["x_scale"][i]) for i, f in enumerate(feature_columns)},
    }

    if args.verify_validation:
        verification_scaler = {
            "x_mean": fitted["x_mean"], "x_scale": fitted["x_scale"],
            "y_mean": fitted["y_mean"], "y_scale": fitted["y_scale"],
            "medians": fitted["medians"],
        }
        scaler_doc["provenance"]["validation_reproduction"] = verify_against_validation(
            verification_scaler, feature_columns, city_order, config, args.cache_dir, force=args.force_fetch
        )

    args.output.write_text(json.dumps(scaler_doc, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
