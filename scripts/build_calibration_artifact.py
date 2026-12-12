"""Build conformal intervals + calibrated heatwave probability artifact.

Uses the genuine out-of-sample 2022-2023 validation ensemble predictions
(reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_validation.csv):
  * per-city conformal residual quantiles (80% / 95%) for mean and max temp
  * Platt scaling for P(actual_max >= city P90 threshold) on (pred_max - tau);
    honest temporal split evaluation (fit 2022 -> score 2023) vs the legacy
    sigmoid(1.4 * (pred_max - tau)) heuristic, then refit on all validation
    rows for deployment parameters
  * ensemble disagreement (LightGBM vs LSTM) spread quantiles

Output: reports/forecasting/calibration/conformal_calibration.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
ENS_PATH = ROOT / "reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_validation.csv"
THRESH_PATH = ROOT / "reports/rl/city_heat_thresholds_train_p90.csv"
OUT_PATH = ROOT / "reports/forecasting/calibration/conformal_calibration.json"


def _conformal_quantile(abs_resid: np.ndarray, level: float) -> float:
    n = len(abs_resid)
    if n == 0:
        return float("nan")
    q_level = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(abs_resid, q_level, method="higher"))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.square(p - y)))


def main() -> None:
    df = pd.read_csv(ENS_PATH)
    thresh = pd.read_csv(THRESH_PATH)
    tau_map = dict(zip(thresh["city_key"], thresh["heat_threshold_p90"]))
    df["tau"] = df["city_key"].map(tau_map)
    df["target_date"] = pd.to_datetime(df["target_date"])
    df["year"] = df["target_date"].dt.year

    actual_mean_col = next(c for c in ("target_temperature_2m_mean_next_day_actual_lstm", "target_temperature_2m_mean_next_day", "actual_mean_lgbm") if c in df.columns)
    actual_max_col = next(c for c in ("target_temperature_2m_max_next_day_actual_lstm", "target_temperature_2m_max_next_day", "actual_max_lgbm") if c in df.columns)
    df["resid_mean"] = df[actual_mean_col] - df["mean_ensemble"]
    df["resid_max"] = df[actual_max_col] - df["max_ensemble"]
    df["event"] = (df[actual_max_col] >= df["tau"]).astype(int)
    df["x"] = df["max_ensemble"] - df["tau"]

    per_city = {}
    for city, sub in df.groupby("city_key"):
        per_city[str(city)] = {
            "n": int(len(sub)),
            "q80_mean": _conformal_quantile(np.abs(sub["resid_mean"].to_numpy()), 0.80),
            "q95_mean": _conformal_quantile(np.abs(sub["resid_mean"].to_numpy()), 0.95),
            "q80_max": _conformal_quantile(np.abs(sub["resid_max"].to_numpy()), 0.80),
            "q95_max": _conformal_quantile(np.abs(sub["resid_max"].to_numpy()), 0.95),
            "mae_mean": float(np.abs(sub["resid_mean"]).mean()),
            "mae_max": float(np.abs(sub["resid_max"]).mean()),
        }
    pooled = {
        "q80_mean": _conformal_quantile(np.abs(df["resid_mean"].to_numpy()), 0.80),
        "q95_mean": _conformal_quantile(np.abs(df["resid_mean"].to_numpy()), 0.95),
        "q80_max": _conformal_quantile(np.abs(df["resid_max"].to_numpy()), 0.80),
        "q95_max": _conformal_quantile(np.abs(df["resid_max"].to_numpy()), 0.95),
    }

    # Honest temporal split: fit Platt on 2022, score on 2023.
    train = df[df["year"] == 2022]
    test = df[df["year"] == 2023]
    platt_split = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt_split.fit(train[["x"]], train["event"])
    p_platt_test = platt_split.predict_proba(test[["x"]])[:, 1]
    p_legacy_test = _sigmoid(1.4 * test["x"].to_numpy(dtype=float))
    split_eval = {
        "fit_year": 2022,
        "eval_year": 2023,
        "n_eval": int(len(test)),
        "event_rate_eval": float(test["event"].mean()),
        "brier_platt": _brier(p_platt_test, test["event"].to_numpy(dtype=float)),
        "brier_legacy_heuristic": _brier(p_legacy_test, test["event"].to_numpy(dtype=float)),
    }

    # Deployment parameters refit on all validation rows.
    platt_full = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt_full.fit(df[["x"]], df["event"])
    a_val = float(platt_full.coef_[0][0])
    b_val = float(platt_full.intercept_[0])

    # Ensemble disagreement spread (max temp) quantiles.
    spread_col = None
    for cand in ("lightgbm_max_lgbm", "lightgbm_max"):
        if cand in df.columns:
            spread_col = cand
            break
    lstm_max_col = "target_temperature_2m_max_next_day_predicted_lstm"
    spread = np.abs(df[spread_col].to_numpy(dtype=float) - df[lstm_max_col].to_numpy(dtype=float))
    disagreement = {
        "lgb_column": spread_col,
        "lstm_column": lstm_max_col,
        "spread_max_q50_c": float(np.quantile(spread, 0.50)),
        "spread_max_q90_c": float(np.quantile(spread, 0.90)),
        "spread_max_q95_c": float(np.quantile(spread, 0.95)),
        "high_disagreement_threshold_c": float(np.quantile(spread, 0.90)),
    }

    doc = {
        "format_version": 1,
        "source": "reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_validation.csv (2022-2023 OOS)",
        "thresholds_source": "reports/rl/city_heat_thresholds_train_p90.csv",
        "n_validation_rows": int(len(df)),
        "conformal": {"per_city": per_city, "pooled": pooled},
        "heatwave_probability": {
            "model": "Platt scaling: sigmoid(a*(pred_max-tau)+b)",
            "a": a_val,
            "b": b_val,
            "legacy_heuristic": "sigmoid(1.4*(pred_max-tau))",
            "temporal_split_evaluation": split_eval,
            "brier_full_validation_platt_refit_insample": _brier(
                _sigmoid(a_val * df["x"].to_numpy(dtype=float) + b_val), df["event"].to_numpy(dtype=float)
            ),
            "brier_full_validation_legacy": _brier(
                _sigmoid(1.4 * df["x"].to_numpy(dtype=float)), df["event"].to_numpy(dtype=float)
            ),
        },
        "ensemble_disagreement": disagreement,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps({"temporal_split_evaluation": split_eval, "platt_full": {"a": a_val, "b": b_val}, "pooled": pooled, "disagreement": disagreement}, indent=2))
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
