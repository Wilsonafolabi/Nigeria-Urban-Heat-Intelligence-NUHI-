"""Train direct multi-horizon (h=2..7 days) LightGBM forecasters.

Targets are next-day-model style mean/max temperatures at date+h, with
features known at the origin date only (same 88-feature schema as the
corrected 1-day LightGBM; target-calendar features shifted to date+h and
ONI columns set exactly as live inference sets them). Chronological
protocol mirrors the 1-day corrected experiment: internal fit on targets
in 2010-2019, early stopping on 2020-2021, refit on <=2021, validation on
2022-2023. Persistence baselines are reported per horizon.

Outputs: reports/forecasting/multiday/models/lightgbm_h{h}_{mean,max}.txt
         reports/forecasting/multiday/multiday_lightgbm_summary.json

Note: no multi-horizon LSTM is included; h=1 remains the 50/50 ensemble.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_CSV = ROOT / "data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv"
SUMMARY_1D = ROOT / "reports/forecasting/lightgbm_corrected/lightgbm_summary.json"
MODEL_1D = ROOT / "reports/forecasting/lightgbm_corrected/models/lightgbm_mean.txt"
OUT_DIR = ROOT / "reports/forecasting/multiday"
MODEL_DIR = OUT_DIR / "models"


def _target_calendar(target_dates: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target_month": target_dates.dt.month,
            "target_day_of_year": target_dates.dt.dayofyear,
            "target_day_of_week": target_dates.dt.dayofweek,
            "target_is_weekend": (target_dates.dt.dayofweek >= 5).astype(int),
            "target_month_sin": np.sin(2 * np.pi * target_dates.dt.month / 12.0),
            "target_month_cos": np.cos(2 * np.pi * target_dates.dt.month / 12.0),
            "target_day_of_year_sin": np.sin(2 * np.pi * target_dates.dt.dayofyear / 365.25),
            "target_day_of_year_cos": np.cos(2 * np.pi * target_dates.dt.dayofyear / 365.25),
        },
        index=target_dates.index,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-csv", type=Path, default=DAILY_CSV)
    parser.add_argument("--horizons", type=str, default="2,3,4,5,6,7")
    args = parser.parse_args()
    if not args.daily_csv.exists():
        raise FileNotFoundError(f"Daily dataset not found: {args.daily_csv} (run scripts/build_era5_daily_from_archive.py)")
    horizons = [int(h) for h in args.horizons.split(",") if h.strip()]

    summary_1d = json.loads(SUMMARY_1D.read_text(encoding="utf-8"))
    features: list[str] = summary_1d["features"]
    params = dict(summary_1d["parameters"])
    booster_1d = lgb.Booster(model_file=str(MODEL_1D))
    city_categories = (
        booster_1d.pandas_categorical[0] if booster_1d.pandas_categorical else sorted([
            "abeokuta", "abuja", "benin_city", "enugu", "ibadan", "ile_ife", "jos",
            "kaduna", "kano", "lagos", "maiduguri", "onitsha", "osogbo", "port_harcourt",
        ])
    )

    daily = pd.read_csv(args.daily_csv, parse_dates=["date"], low_memory=False)
    daily = daily.sort_values(["city_key", "date"]).reset_index(drop=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "experiment": "NUHI direct multi-horizon LightGBM (h>=2)",
        "features": features,
        "city_categories": list(city_categories),
        "horizons": {},
        "note": "h=1 remains the 50/50 LightGBM+LSTM ensemble; no multi-horizon LSTM checkpoint is included.",
    }

    for horizon in horizons:
        frame = daily.copy()
        grouped = frame.groupby("city_key", sort=False)
        frame["target_date_h"] = frame["date"] + pd.Timedelta(days=horizon)
        frame["target_mean_h"] = grouped["temperature_2m_mean"].shift(-horizon).reset_index(level=0, drop=True)
        frame["target_max_h"] = grouped["temperature_2m_max"].shift(-horizon).reset_index(level=0, drop=True)
        cal = _target_calendar(frame["target_date_h"])
        for col in cal.columns:
            frame[col] = cal[col]
        frame["oni_c"] = np.nan
        frame["oni_year"] = frame["target_date_h"].dt.year
        frame["oni_age_days"] = np.nan
        frame["oni_initial_missing"] = 1
        frame["oni_missing"] = 1
        frame["oni_available"] = 0
        frame["city_key"] = pd.Categorical(frame["city_key"], categories=city_categories)

        frame = frame.dropna(subset=["target_mean_h", "target_max_h"]).reset_index(drop=True)
        usable = frame.dropna(subset=[f for f in features if f not in ("city_key", "oni_c", "oni_age_days")]).reset_index(drop=True)

        horizon_results: dict[str, Any] = {}
        for target_name, target_col in (("mean", "target_mean_h"), ("max", "target_max_h")):
            fit_mask = usable["target_date_h"] < "2020-01-01"
            early_mask = usable["target_date_h"].between("2020-01-01", "2021-12-31")
            val_mask = usable["target_date_h"].between("2022-01-01", "2023-12-31")
            X_fit = usable.loc[fit_mask, features]
            y_fit = usable.loc[fit_mask, target_col]
            X_early = usable.loc[early_mask, features]
            y_early = usable.loc[early_mask, target_col]
            X_val = usable.loc[val_mask, features]
            y_val = usable.loc[val_mask, target_col]

            dtrain = lgb.Dataset(X_fit, label=y_fit, categorical_feature=["city_key"])
            deearly = lgb.Dataset(X_early, label=y_early, categorical_feature=["city_key"], reference=dtrain)
            booster = lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[deearly],
                                callbacks=[lgb.early_stopping(200, verbose=False)])
            best_iter = max(50, int(booster.best_iteration or 200))

            refit_mask = usable["target_date_h"] <= "2021-12-31"
            drefit = lgb.Dataset(usable.loc[refit_mask, features], label=usable.loc[refit_mask, target_col],
                                 categorical_feature=["city_key"])
            final = lgb.train(params, drefit, num_boost_round=best_iter)
            out_path = MODEL_DIR / f"lightgbm_h{horizon}_{target_name}.txt"
            final.save_model(str(out_path), num_iteration=best_iter)

            pred_val = final.predict(X_val, num_iteration=best_iter)
            mae = float(np.mean(np.abs(pred_val - y_val.to_numpy(dtype=float))))
            persist_col = "temperature_2m_mean" if target_name == "mean" else "temperature_2m_max"
            persist_pred = usable.loc[val_mask, persist_col].to_numpy(dtype=float)
            persist_mae = float(np.mean(np.abs(persist_pred - y_val.to_numpy(dtype=float))))
            horizon_results[target_name] = {
                "model_file": str(out_path.relative_to(ROOT)),
                "best_iteration": best_iter,
                "val_rows": int(len(y_val)),
                "val_mae_c": mae,
                "persistence_val_mae_c": persist_mae,
            }
            print(f"h={horizon} {target_name}: iter={best_iter} val_MAE={mae:.4f} persistence_MAE={persist_mae:.4f}", flush=True)
        results["horizons"][str(horizon)] = horizon_results

    summary_path = OUT_DIR / "multiday_lightgbm_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
