from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path("data/processed/forecasting_ready")
BASELINE_PATH = Path("reports/forecasting/baseline_validation_metrics.csv")

OUT = Path("reports/forecasting/lightgbm_corrected")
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

INTERNAL_CUTOFF = pd.Timestamp("2020-01-01")

PARAMS = {
    "objective": "regression",
    "metric": "l1",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
    "feature_fraction_seed": 42,
    "bagging_seed": 42,
    "data_random_seed": 42,
    "verbosity": -1,
    "num_threads": -1,
}

def calculate_metrics(actual, predicted):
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

    month = dates.dt.month
    day_of_year = dates.dt.day_of_year
    day_of_week = dates.dt.day_of_week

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

    if "oni_c" in train.columns:
        train["oni_available"] = train["oni_c"].notna().astype("int8")
        val["oni_available"] = val["oni_c"].notna().astype("int8")

    excluded = EXCLUDED.intersection(train.columns)

    candidates = [
        col for col in train.columns
        if col not in excluded and col in val.columns
    ]

    if "city_key" not in candidates:
        raise ValueError("city_key is missing.")

    numeric_features = [
        col for col in candidates
        if col != "city_key"
        and pd.api.types.is_numeric_dtype(train[col])
        and pd.api.types.is_numeric_dtype(val[col])
    ]

    numeric_features = [
        col for col in numeric_features
        if train[col].nunique(dropna=True) > 1
    ]

    features = ["city_key"] + numeric_features

    X_train = train[features].copy()
    X_val = val[features].copy()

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
        for frame in [X_train, X_val]:
            frame[col] = pd.to_numeric(
                frame[col], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)

    return X_train, X_val, features

def main():
    if not TRAIN_PATH.exists() or not VAL_PATH.exists():
        raise FileNotFoundError("Training or validation CSV is missing.")

    if not BASELINE_PATH.exists():
        raise FileNotFoundError(
            "Original baseline metrics not found: " + str(BASELINE_PATH)
        )

    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NUHI LIGHTGBM - CORRECTED TEMPORAL VALIDATION")
    print("=" * 72)
    print("LightGBM:", lgb.__version__)

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    required = [
        "city_key", "target_date",
        *TARGETS.values(),
    ]

    for name, frame in [("training", train), ("validation", val)]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} missing columns: {missing}")

    train["target_date"] = pd.to_datetime(train["target_date"])
    val["target_date"] = pd.to_datetime(val["target_date"])

    if train["target_date"].max() >= val["target_date"].min():
        raise ValueError("Training and final validation periods overlap.")

    # Internal chronological split within the original training period.
    fit_mask = train["target_date"] < INTERNAL_CUTOFF
    early_mask = train["target_date"] >= INTERNAL_CUTOFF

    fit_indices = np.flatnonzero(fit_mask.to_numpy())
    early_indices = np.flatnonzero(early_mask.to_numpy())

    if len(fit_indices) == 0 or len(early_indices) == 0:
        raise ValueError("Internal temporal split produced an empty subset.")

    if train.loc[fit_mask, "target_date"].max() >= train.loc[
        early_mask, "target_date"
    ].min():
        raise ValueError("Internal fitting and early-stopping periods overlap.")

    for frame_name, frame in [("training", train), ("validation", val)]:
        if frame.duplicated(["city_key", "target_date"]).any():
            raise ValueError(f"Duplicate city/date rows in {frame_name}.")

        for target_col in TARGETS.values():
            if frame[target_col].isna().any():
                raise ValueError(
                    f"Missing target values in {frame_name}: {target_col}"
                )

    X_train, X_val, features = prepare_features(train, val)

    X_fit = X_train.iloc[fit_indices]
    X_early = X_train.iloc[early_indices]

    print("\nTemporal split:")
    print(
        "Model fitting:",
        train.loc[fit_mask, "target_date"].min().date(),
        "to",
        train.loc[fit_mask, "target_date"].max().date(),
        f"({len(X_fit):,} rows)"
    )
    print(
        "Early stopping:",
        train.loc[early_mask, "target_date"].min().date(),
        "to",
        train.loc[early_mask, "target_date"].max().date(),
        f"({len(X_early):,} rows)"
    )
    print(
        "Final validation:",
        val["target_date"].min().date(),
        "to",
        val["target_date"].max().date(),
        f"({len(val):,} rows)"
    )
    print("Features:", len(features))
    print("Cities:", train["city_key"].nunique())

    all_predictions = val[["city_key", "target_date"]].copy()
    overall_rows = []
    city_rows = []
    importance_frames = []
    model_results = {}

    for name, target_col in TARGETS.items():
        print("\n" + "=" * 72)
        print("TARGET:", name.upper())
        print("=" * 72)

        y = pd.to_numeric(
            train[target_col], errors="raise"
        ).to_numpy(dtype=float)

        y_val = pd.to_numeric(
            val[target_col], errors="raise"
        ).to_numpy(dtype=float)

        if not np.isfinite(y).all() or not np.isfinite(y_val).all():
            raise ValueError(f"Non-finite target values for {name}.")

        # Stage 1: determine iteration count using 2010-2019
        # for fitting and 2020-2021 for early stopping.
        fit_set = lgb.Dataset(
            X_fit,
            label=y[fit_indices],
            categorical_feature=["city_key"],
            free_raw_data=False,
        )

        early_set = lgb.Dataset(
            X_early,
            label=y[early_indices],
            categorical_feature=["city_key"],
            reference=fit_set,
            free_raw_data=False,
        )

        print("\nSelecting boosting rounds using internal data only.")

        selector = lgb.train(
            params=PARAMS,
            train_set=fit_set,
            num_boost_round=3000,
            valid_sets=[early_set],
            valid_names=["internal_early_stopping"],
            callbacks=[
                lgb.early_stopping(100, verbose=True),
                lgb.log_evaluation(100),
            ],
        )

        best_iteration = selector.best_iteration

        if not best_iteration or best_iteration <= 0:
            raise RuntimeError("Could not determine best iteration.")

        print("Selected iteration:", best_iteration)

        # Stage 2: refit on the complete 2010-2021 training period.
        # The selected iteration count is now fixed.
        print("\nRefitting on all original training data.")

        full_train_set = lgb.Dataset(
            X_train,
            label=y,
            categorical_feature=["city_key"],
            free_raw_data=False,
        )

        final_model = lgb.train(
            params=PARAMS,
            train_set=full_train_set,
            num_boost_round=best_iteration,
        )

        # Stage 3: evaluate once on 2022-2023.
        predicted = final_model.predict(
            X_val,
            num_iteration=best_iteration
        )

        result = calculate_metrics(y_val, predicted)

        print("\nFinal validation metrics:")
        for metric_name, value in result.items():
            print(f"  {metric_name}: {value:.5f}" if value is not None
                  else f"  {metric_name}: unavailable")

        print("Fixed boosting rounds:", best_iteration)

        overall_rows.append({
            "target": name,
            "model": "LightGBM_corrected",
            "observations": len(y_val),
            "best_iteration": best_iteration,
            **result,
        })

        all_predictions[f"actual_{name}"] = y_val
        all_predictions[f"lightgbm_{name}"] = predicted

        city_data = pd.DataFrame({
            "city_key": val["city_key"].to_numpy(),
            "actual": y_val,
            "predicted": predicted,
        })

        for city, group in city_data.groupby("city_key"):
            city_result = calculate_metrics(
                group["actual"], group["predicted"]
            )

            city_rows.append({
                "target": name,
                "city_key": city,
                "model": "LightGBM_corrected",
                "observations": len(group),
                **city_result,
            })

        model_path = MODEL_DIR / f"lightgbm_{name}.txt"
        final_model.save_model(str(model_path))

        importance = pd.DataFrame({
            "target": name,
            "feature": features,
            "importance_gain": final_model.feature_importance(
                importance_type="gain"
            ),
            "importance_split": final_model.feature_importance(
                importance_type="split"
            ),
        }).sort_values("importance_gain", ascending=False)

        importance.to_csv(
            OUT / f"lightgbm_{name}_feature_importance.csv",
            index=False,
        )
        importance_frames.append(importance)

        model_results[name] = {
            "target_column": target_col,
            "best_iteration": best_iteration,
            "model_file": str(model_path),
            "metrics": result,
        }

    overall_df = pd.DataFrame(overall_rows)
    city_df = pd.DataFrame(city_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)

    baseline_df = pd.read_csv(BASELINE_PATH)

    comparison_rows = []
    for _, row in overall_df.iterrows():
        target = row["target"]

        for baseline_name in ["persistence", "city_month_climatology"]:
            match = baseline_df[
                (baseline_df["target"] == target)
                & (baseline_df["model"] == baseline_name)
            ]

            if len(match) != 1:
                raise ValueError(
                    f"Could not uniquely find baseline: {target}, {baseline_name}"
                )

            base = match.iloc[0]

            comparison_rows.append({
                "target": target,
                "model": "LightGBM_corrected",
                "baseline": baseline_name,
                "MAE": row["MAE"],
                "baseline_MAE": base["MAE"],
                "MAE_improvement_percent": (
                    (base["MAE"] - row["MAE"]) / base["MAE"] * 100
                ),
                "RMSE": row["RMSE"],
                "baseline_RMSE": base["RMSE"],
                "R2": row["R2"],
                "baseline_R2": base["R2"],
            })

    comparison_df = pd.DataFrame(comparison_rows)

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
    comparison_df.to_csv(
        OUT / "lightgbm_baseline_comparison.csv", index=False
    )

    summary = {
        "experiment": "NUHI corrected LightGBM temporal validation",
        "evaluation": "final_validation_after_internal_early_stopping",
        "training_rows": len(train),
        "internal_fit_rows": len(X_fit),
        "internal_early_stopping_rows": len(X_early),
        "validation_rows": len(val),
        "internal_fit_start": str(
            train.loc[fit_mask, "target_date"].min().date()
        ),
        "internal_fit_end": str(
            train.loc[fit_mask, "target_date"].max().date()
        ),
        "early_stopping_start": str(
            train.loc[early_mask, "target_date"].min().date()
        ),
        "early_stopping_end": str(
            train.loc[early_mask, "target_date"].max().date()
        ),
        "validation_start": str(val["target_date"].min().date()),
        "validation_end": str(val["target_date"].max().date()),
        "test_data_used": False,
        "feature_count": len(features),
        "features": features,
        "categorical_features": ["city_key"],
        "parameters": PARAMS,
        "models": model_results,
        "methodology": [
            "Iteration selection used only the internal 2020-2021 period.",
            "Initial fitting used 2010-2019.",
            "Final model was refitted on all 2010-2021 training data.",
            "Final validation used 2022-2023 only.",
            "The 2024-2025 test dataset was not accessed.",
        ],
    }

    (OUT / "lightgbm_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("CORRECTED LIGHTGBM VALIDATION RESULTS")
    print("=" * 72)
    print(overall_df.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    print("\nComparison with original baselines:")
    print(comparison_df.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    print("\nTop 15 features by gain, per target:")
    for target in TARGETS:
        print(f"\n{target.upper()}")
        print(
            importance_df[importance_df["target"] == target]
            .head(15)[["feature", "importance_gain", "importance_split"]]
            .to_string(index=False, float_format=lambda x: f"{x:.2f}")
        )

    print("\nSaved outputs:")
    for path in [
        OUT / "lightgbm_validation_metrics.csv",
        OUT / "lightgbm_validation_city_metrics.csv",
        OUT / "lightgbm_validation_predictions.csv",
        OUT / "lightgbm_feature_importance.csv",
        OUT / "lightgbm_baseline_comparison.csv",
        OUT / "lightgbm_summary.json",
    ]:
        print(" ", path)

    print("\nCorrected LightGBM experiment completed.")
    print("The 2024-2025 test dataset was not accessed.")

if __name__ == "__main__":
    main()
