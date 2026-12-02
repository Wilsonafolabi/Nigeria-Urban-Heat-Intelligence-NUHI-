from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
except ImportError:
    print("LightGBM is not installed.")
    print("Install it with: python -m pip install lightgbm")
    sys.exit(1)

ROOT = Path("data/processed/forecasting_ready")
OUT = Path("reports/forecasting/lightgbm")
MODEL_DIR = OUT / "models"

TRAIN_PATH = ROOT / "train.csv"
VAL_PATH = ROOT / "validation.csv"

TARGETS = {
    "mean": "target_temperature_2m_mean_next_day",
    "max": "target_temperature_2m_max_next_day",
}

EXCLUDED = {
    "date",
    "target_date",
    "target_temperature_2m_mean_next_day",
    "target_temperature_2m_max_next_day",
    "oni_c_initial_release_proxy",
    "oni_initial_year",
}

def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = predicted - actual

    denominator = np.sum((actual - actual.mean()) ** 2)

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "R2": (
            float(1 - np.sum(errors ** 2) / denominator)
            if denominator > 0 else None
        ),
        "Bias": float(np.mean(errors)),
    }

def add_target_calendar_features(df):
    result = df.copy()
    dates = pd.to_datetime(result["target_date"], errors="raise")

    day_of_year = dates.dt.dayofyear
    month = dates.dt.month
    day_of_week = dates.dt.dayofweek

    result["target_month"] = month
    result["target_day_of_year"] = day_of_year
    result["target_day_of_week"] = day_of_week
    result["target_is_weekend"] = (day_of_week >= 5).astype("int8")

    result["target_month_sin"] = np.sin(2 * np.pi * month / 12)
    result["target_month_cos"] = np.cos(2 * np.pi * month / 12)

    result["target_day_of_year_sin"] = np.sin(
        2 * np.pi * day_of_year / 365.25
    )
    result["target_day_of_year_cos"] = np.cos(
        2 * np.pi * day_of_year / 365.25
    )

    return result

def prepare_features(train, val):
    train = add_target_calendar_features(train)
    val = add_target_calendar_features(val)

    # Explicitly preserve whether ONI was available.
    if "oni_c" in train.columns:
        train["oni_available"] = train["oni_c"].notna().astype("int8")
        val["oni_available"] = val["oni_c"].notna().astype("int8")

    excluded = EXCLUDED.intersection(train.columns)

    candidates = [
        col for col in train.columns
        if col not in excluded
        and col in val.columns
    ]

    # City identity is the only categorical predictor in this first run.
    if "city_key" not in candidates:
        raise ValueError("city_key is missing from the feature columns.")

    numeric_features = [
        col for col in candidates
        if col != "city_key"
        and pd.api.types.is_numeric_dtype(train[col])
        and pd.api.types.is_numeric_dtype(val[col])
    ]

    # Remove constant numeric features using training data only.
    numeric_features = [
        col for col in numeric_features
        if train[col].nunique(dropna=True) > 1
    ]

    features = ["city_key"] + numeric_features

    X_train = train[features].copy()
    X_val = val[features].copy()

    # Use the same category vocabulary in both datasets.
    categories = sorted(
        set(X_train["city_key"].dropna().astype(str))
        | set(X_val["city_key"].dropna().astype(str))
    )

    X_train["city_key"] = pd.Categorical(
        X_train["city_key"].astype(str),
        categories=categories
    )
    X_val["city_key"] = pd.Categorical(
        X_val["city_key"].astype(str),
        categories=categories
    )

    for col in numeric_features:
        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        X_val[col] = pd.to_numeric(
            X_val[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    return X_train, X_val, features

def main():
    if not TRAIN_PATH.exists() or not VAL_PATH.exists():
        raise FileNotFoundError(
            "Train or validation CSV not found in forecasting_ready."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NUHI LIGHTGBM FORECASTING EXPERIMENT")
    print("=" * 72)
    print("LightGBM version:", lgb.__version__)

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    required = [
        "city_key",
        "target_date",
        "temperature_2m_mean",
        "temperature_2m_max",
        *TARGETS.values(),
    ]

    for name, df in [("training", train), ("validation", val)]:
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    train["target_date"] = pd.to_datetime(train["target_date"])
    val["target_date"] = pd.to_datetime(val["target_date"])

    if train["target_date"].max() >= val["target_date"].min():
        raise ValueError("Training and validation target periods overlap.")

    if train.duplicated(["city_key", "target_date"]).any():
        raise ValueError("Duplicate training city/date rows.")

    if val.duplicated(["city_key", "target_date"]).any():
        raise ValueError("Duplicate validation city/date rows.")

    X_train, X_val, features = prepare_features(train, val)

    print(f"\nTraining rows: {len(train):,}")
    print(f"Validation rows: {len(val):,}")
    print(f"Features: {len(features)}")
    print(f"Cities: {train['city_key'].nunique()}")
    print("Training period:",
          train["target_date"].min().date(), "to",
          train["target_date"].max().date())
    print("Validation period:",
          val["target_date"].min().date(), "to",
          val["target_date"].max().date())

    print("\nFeature columns:")
    print(", ".join(features))

    all_predictions = val[
        ["city_key", "target_date"]
    ].copy()

    overall_rows = []
    city_rows = []
    importance_frames = []
    model_results = {}

    for name, target_col in TARGETS.items():
        print("\n" + "=" * 72)
        print(f"TRAINING TARGET: {name.upper()}")
        print("=" * 72)

        y_train = pd.to_numeric(
            train[target_col], errors="raise"
        ).to_numpy(dtype=float)

        y_val = pd.to_numeric(
            val[target_col], errors="raise"
        ).to_numpy(dtype=float)

        if not np.isfinite(y_train).all():
            raise ValueError(f"Non-finite training target: {target_col}")

        if not np.isfinite(y_val).all():
            raise ValueError(f"Non-finite validation target: {target_col}")

        model = LGBMRegressor(
            objective="regression",
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            categorical_feature=["city_key"],
            callbacks=[
                early_stopping(stopping_rounds=100, verbose=True),
                log_evaluation(period=100),
            ],
        )

        predicted = model.predict(
            X_val,
            num_iteration=model.best_iteration_
        )

        result = metrics(y_val, predicted)

        print("\nValidation metrics:")
        for key, value in result.items():
            print(f"  {key}: {value:.5f}" if value is not None
                  else f"  {key}: unavailable")

        print("Best iteration:", model.best_iteration_)

        overall_rows.append({
            "target": name,
            "model": "LightGBM",
            "observations": len(y_val),
            "best_iteration": model.best_iteration_,
            **result,
        })

        all_predictions[f"actual_{name}"] = y_val
        all_predictions[f"lightgbm_{name}"] = predicted

        # Per-city validation metrics.
        city_data = pd.DataFrame({
            "city_key": val["city_key"].to_numpy(),
            "actual": y_val,
            "predicted": predicted,
        })

        for city, group in city_data.groupby("city_key"):
            city_result = metrics(
                group["actual"], group["predicted"]
            )

            city_rows.append({
                "target": name,
                "city_key": city,
                "model": "LightGBM",
                "observations": len(group),
                **city_result,
            })

        # Save model.
        model_path = MODEL_DIR / f"lightgbm_{name}.txt"
        model.booster_.save_model(str(model_path))

        # Save feature importance.
        importance = pd.DataFrame({
            "target": name,
            "feature": features,
            "importance_gain": model.booster_.feature_importance(
                importance_type="gain"
            ),
            "importance_split": model.booster_.feature_importance(
                importance_type="split"
            ),
        }).sort_values("importance_gain", ascending=False)

        importance_frames.append(importance)
        importance.to_csv(
            OUT / f"lightgbm_{name}_feature_importance.csv",
            index=False
        )

        model_results[name] = {
            "target_column": target_col,
            "best_iteration": model.best_iteration_,
            "model_file": str(model_path),
            "metrics": result,
        }

    overall_df = pd.DataFrame(overall_rows)
    city_df = pd.DataFrame(city_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)

    overall_df.to_csv(
        OUT / "lightgbm_validation_metrics.csv", index=False
    )
    city_df.to_csv(
        OUT / "lightgbm_validation_city_metrics.csv", index=False
    )
    all_predictions.to_csv(
        OUT / "lightgbm_validation_predictions.csv", index=False
    )
    importance_df.to_csv(
        OUT / "lightgbm_feature_importance.csv", index=False
    )

    summary = {
        "experiment": "NUHI LightGBM initial benchmark",
        "evaluation": "validation_only",
        "training_rows": len(train),
        "validation_rows": len(val),
        "training_target_start": str(train["target_date"].min().date()),
        "training_target_end": str(train["target_date"].max().date()),
        "validation_target_start": str(val["target_date"].min().date()),
        "validation_target_end": str(val["target_date"].max().date()),
        "test_data_used": False,
        "feature_count": len(features),
        "features": features,
        "categorical_features": ["city_key"],
        "missing_value_handling": (
            "LightGBM native missing-value handling; "
            "ONI availability indicator added when oni_c exists."
        ),
        "parameters": {
            "n_estimators": 3000,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": 42,
        },
        "models": model_results,
    }

    (OUT / "lightgbm_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("LIGHTGBM VALIDATION RESULTS")
    print("=" * 72)
    print(overall_df.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    print("\nPer-city results:")
    print(city_df.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    print("\nSaved outputs:")
    for path in [
        OUT / "lightgbm_validation_metrics.csv",
        OUT / "lightgbm_validation_city_metrics.csv",
        OUT / "lightgbm_validation_predictions.csv",
        OUT / "lightgbm_feature_importance.csv",
        OUT / "lightgbm_summary.json",
    ]:
        print(" ", path)

    print("\nSaved trained models:")
    for name in TARGETS:
        print(" ", MODEL_DIR / f"lightgbm_{name}.txt")

    print("\nLightGBM training completed.")
    print("The 2024-2025 test dataset was not accessed.")

if __name__ == "__main__":
    main()
