
from pathlib import Path
import json

import numpy as np
import pandas as pd
import lightgbm as lgb


ROOT = Path("data/processed/forecasting_ready")
OUT = Path("reports/forecasting/oni_ablation_corrected")
MODEL_DIR = OUT / "models"

TRAIN_PATH = ROOT / "train.csv"
VAL_PATH = ROOT / "validation.csv"

# Used to verify that the Full experiment reproduces the
# feature schema of the original corrected experiment.
ORIGINAL_SUMMARY = Path(
    "reports/forecasting/lightgbm_corrected/lightgbm_summary.json"
)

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

# Exact parameters copied from train_lightgbm_corrected.py.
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

MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 100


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

    result["target_month_sin"] = np.sin(
        2 * np.pi * month / 12
    )
    result["target_month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    result["target_day_of_year_sin"] = np.sin(
        2 * np.pi * day_of_year / 365.25
    )
    result["target_day_of_year_cos"] = np.cos(
        2 * np.pi * day_of_year / 365.25
    )

    return result


def prepare_features(train, val, include_oni):
    train = add_target_calendar_features(train)
    val = add_target_calendar_features(val)

    if include_oni and "oni_c" in train.columns:
        train["oni_available"] = (
            train["oni_c"].notna().astype("int8")
        )
        val["oni_available"] = (
            val["oni_c"].notna().astype("int8")
        )

    # For the No-ONI experiment, remove all ONI-derived
    # columns before candidate feature selection.
    if not include_oni:
        oni_columns = [
            col for col in train.columns
            if "oni" in col.lower()
        ]

        train = train.drop(
            columns=oni_columns,
            errors="ignore"
        )
        val = val.drop(
            columns=oni_columns,
            errors="ignore"
        )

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
        categories=categories,
    )

    X_val["city_key"] = pd.Categorical(
        X_val["city_key"].astype(str),
        categories=categories,
    )

    for col in numeric_features:
        for frame in [X_train, X_val]:
            frame[col] = pd.to_numeric(
                frame[col], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)

    return X_train, X_val, features


def load_original_feature_schema():
    if not ORIGINAL_SUMMARY.exists():
        print(
            "\nWARNING: Original corrected summary not found. "
            "Feature schema cannot be cross-checked."
        )
        return None

    with ORIGINAL_SUMMARY.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    features = summary.get("features")

    if not features:
        print(
            "\nWARNING: Original summary contains no feature list."
        )
        return None

    return features


def run_experiment(
    experiment_name,
    include_oni,
    train,
    val,
    fit_indices,
    early_indices,
    expected_features=None,
):
    print("\n" + "=" * 72)
    print("EXPERIMENT:", experiment_name.upper())
    print("=" * 72)

    X_train, X_val, features = prepare_features(
        train,
        val,
        include_oni=include_oni,
    )

    if expected_features is not None:
        if include_oni:
            if features != expected_features:
                missing = sorted(
                    set(expected_features) - set(features)
                )
                additional = sorted(
                    set(features) - set(expected_features)
                )

                raise ValueError(
                    "Full feature schema differs from the "
                    "original corrected experiment.\n"
                    f"Missing: {missing}\n"
                    f"Additional: {additional}"
                )

            print(
                "PASS: Full feature schema matches the "
                "original corrected experiment."
            )

    if include_oni:
        unexpected = [
            feature for feature in features
            if "oni" in feature.lower()
        ]
        print("ONI features retained:", unexpected)
    else:
        unexpected = [
            feature for feature in features
            if "oni" in feature.lower()
        ]

        if unexpected:
            raise ValueError(
                f"ONI features leaked into No-ONI model: {unexpected}"
            )

        print("PASS: No ONI-derived features remain.")

    print("Feature count:", len(features))
    print("Cities:", train["city_key"].nunique())

    X_fit = X_train.iloc[fit_indices]
    X_early = X_train.iloc[early_indices]

    all_predictions = val[
        ["city_key", "target_date"]
    ].copy()

    metric_rows = []
    importance_frames = []
    model_results = {}

    for name, target_col in TARGETS.items():
        print("\n" + "-" * 60)
        print("Target:", name.upper())
        print("-" * 60)

        y = pd.to_numeric(
            train[target_col],
            errors="raise",
        ).to_numpy(dtype=float)

        y_val = pd.to_numeric(
            val[target_col],
            errors="raise",
        ).to_numpy(dtype=float)

        if not np.isfinite(y).all():
            raise ValueError(
                f"Non-finite training target: {target_col}"
            )

        if not np.isfinite(y_val).all():
            raise ValueError(
                f"Non-finite validation target: {target_col}"
            )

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

        print("Selecting boosting rounds...")

        selector = lgb.train(
            params=PARAMS,
            train_set=fit_set,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[early_set],
            valid_names=["internal_early_stopping"],
            callbacks=[
                lgb.early_stopping(
                    EARLY_STOPPING_ROUNDS,
                    verbose=True,
                ),
                lgb.log_evaluation(100),
            ],
        )

        best_iteration = selector.best_iteration

        if not best_iteration or best_iteration <= 0:
            raise RuntimeError(
                f"Invalid best iteration for {experiment_name}/{name}"
            )

        print("Selected iteration:", best_iteration)
        print("Refitting on complete 2010-2021 training data...")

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

        predicted = final_model.predict(
            X_val,
            num_iteration=best_iteration,
        )

        metrics = calculate_metrics(y_val, predicted)

        print("\nValidation metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.6f}")

        metric_rows.append({
            "experiment": experiment_name,
            "target": name,
            "observations": len(y_val),
            "feature_count": len(features),
            "best_iteration": best_iteration,
            **metrics,
        })

        all_predictions[f"actual_{name}"] = y_val
        all_predictions[f"predicted_{name}"] = predicted

        model_path = (
            MODEL_DIR /
            f"lightgbm_{experiment_name}_{name}.txt"
        )

        final_model.save_model(str(model_path))

        importance = pd.DataFrame({
            "experiment": experiment_name,
            "target": name,
            "feature": features,
            "importance_gain": final_model.feature_importance(
                importance_type="gain"
            ),
            "importance_split": final_model.feature_importance(
                importance_type="split"
            ),
        }).sort_values(
            "importance_gain",
            ascending=False,
        )

        importance.to_csv(
            OUT /
            f"{experiment_name}_{name}_feature_importance.csv",
            index=False,
        )

        importance_frames.append(importance)

        model_results[name] = {
            "target_column": target_col,
            "best_iteration": best_iteration,
            "model_file": str(model_path),
            "metrics": metrics,
        }

    return {
        "metrics": pd.DataFrame(metric_rows),
        "predictions": all_predictions,
        "importance": pd.concat(
            importance_frames,
            ignore_index=True,
        ),
        "features": features,
        "models": model_results,
    }


def main():
    if not TRAIN_PATH.exists() or not VAL_PATH.exists():
        raise FileNotFoundError(
            "Training or validation CSV is missing."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NUHI CONTROLLED ONI ABLATION")
    print("=" * 72)
    print("LightGBM:", lgb.__version__)
    print("Test dataset will not be loaded.")

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    required = [
        "city_key",
        "target_date",
        *TARGETS.values(),
    ]

    for name, frame in [
        ("training", train),
        ("validation", val),
    ]:
        missing = [
            col for col in required
            if col not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{name} data missing columns: {missing}"
            )

        if frame.duplicated(
            ["city_key", "target_date"]
        ).any():
            raise ValueError(
                f"Duplicate city/date rows in {name}."
            )

        for target_col in TARGETS.values():
            if frame[target_col].isna().any():
                raise ValueError(
                    f"Missing target values in {name}: {target_col}"
                )

    train["target_date"] = pd.to_datetime(
        train["target_date"],
        errors="raise",
    )

    val["target_date"] = pd.to_datetime(
        val["target_date"],
        errors="raise",
    )

    if train["target_date"].max() >= val["target_date"].min():
        raise ValueError(
            "Training and final validation periods overlap."
        )

    fit_mask = (
        train["target_date"] < INTERNAL_CUTOFF
    )

    early_mask = (
        train["target_date"] >= INTERNAL_CUTOFF
    )

    fit_indices = np.flatnonzero(
        fit_mask.to_numpy()
    )

    early_indices = np.flatnonzero(
        early_mask.to_numpy()
    )

    if len(fit_indices) == 0 or len(early_indices) == 0:
        raise ValueError(
            "Internal temporal split produced an empty subset."
        )

    if train.loc[fit_mask, "target_date"].max() >= train.loc[
        early_mask, "target_date"
    ].min():
        raise ValueError(
            "Internal fitting and early-stopping periods overlap."
        )

    print("\nTemporal split:")
    print(
        "Fit:",
        train.loc[fit_mask, "target_date"].min().date(),
        "to",
        train.loc[fit_mask, "target_date"].max().date(),
        f"({len(fit_indices):,} rows)",
    )
    print(
        "Early stopping:",
        train.loc[early_mask, "target_date"].min().date(),
        "to",
        train.loc[early_mask, "target_date"].max().date(),
        f"({len(early_indices):,} rows)",
    )
    print(
        "Final validation:",
        val["target_date"].min().date(),
        "to",
        val["target_date"].max().date(),
        f"({len(val):,} rows)",
    )

    expected_features = load_original_feature_schema()

    full = run_experiment(
        experiment_name="full_oni",
        include_oni=True,
        train=train,
        val=val,
        fit_indices=fit_indices,
        early_indices=early_indices,
        expected_features=expected_features,
    )

    no_oni = run_experiment(
        experiment_name="no_oni",
        include_oni=False,
        train=train,
        val=val,
        fit_indices=fit_indices,
        early_indices=early_indices,
    )

    metrics = pd.concat(
        [full["metrics"], no_oni["metrics"]],
        ignore_index=True,
    )

    predictions = full["predictions"].merge(
        no_oni["predictions"],
        on=["city_key", "target_date"],
        suffixes=("_full", "_no_oni"),
        validate="one_to_one",
    )

    importance = pd.concat(
        [full["importance"], no_oni["importance"]],
        ignore_index=True,
    )

    comparison_rows = []

    for target in TARGETS:
        full_row = full["metrics"].loc[
            full["metrics"]["target"] == target
        ].iloc[0]

        no_oni_row = no_oni["metrics"].loc[
            no_oni["metrics"]["target"] == target
        ].iloc[0]

        comparison_rows.append({
            "target": target,
            "full_feature_count": full_row["feature_count"],
            "no_oni_feature_count": no_oni_row["feature_count"],
            "full_best_iteration": full_row["best_iteration"],
            "no_oni_best_iteration": no_oni_row["best_iteration"],
            "full_MAE": full_row["MAE"],
            "no_oni_MAE": no_oni_row["MAE"],
            "MAE_change_no_oni_minus_full": (
                no_oni_row["MAE"] - full_row["MAE"]
            ),
            "MAE_improvement_percent_without_ONI": (
                (full_row["MAE"] - no_oni_row["MAE"])
                / full_row["MAE"] * 100
            ),
            "full_RMSE": full_row["RMSE"],
            "no_oni_RMSE": no_oni_row["RMSE"],
            "full_R2": full_row["R2"],
            "no_oni_R2": no_oni_row["R2"],
            "full_Bias": full_row["Bias"],
            "no_oni_Bias": no_oni_row["Bias"],
        })

    comparison = pd.DataFrame(comparison_rows)

    metrics.to_csv(
        OUT / "oni_ablation_corrected_metrics.csv",
        index=False,
    )

    comparison.to_csv(
        OUT / "oni_ablation_corrected_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        OUT / "oni_ablation_corrected_predictions.csv",
        index=False,
    )

    importance.to_csv(
        OUT / "oni_ablation_corrected_feature_importance.csv",
        index=False,
    )

    summary = {
        "experiment": "NUHI controlled ONI ablation",
        "lightgbm_version": lgb.__version__,
        "test_data_used": False,
        "training_rows": len(train),
        "validation_rows": len(val),
        "internal_fit_rows": len(fit_indices),
        "internal_early_stopping_rows": len(early_indices),
        "fit_period": [
            str(train.loc[fit_mask, "target_date"].min().date()),
            str(train.loc[fit_mask, "target_date"].max().date()),
        ],
        "early_stopping_period": [
            str(train.loc[early_mask, "target_date"].min().date()),
            str(train.loc[early_mask, "target_date"].max().date()),
        ],
        "validation_period": [
            str(val["target_date"].min().date()),
            str(val["target_date"].max().date()),
        ],
        "parameters": PARAMS,
        "max_rounds": MAX_ROUNDS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "full_oni": {
            "feature_count": len(full["features"]),
            "features": full["features"],
            "models": full["models"],
        },
        "no_oni": {
            "feature_count": len(no_oni["features"]),
            "features": no_oni["features"],
            "models": no_oni["models"],
        },
        "comparison": comparison.to_dict(orient="records"),
        "methodology": [
            "Full model uses the original corrected feature preparation.",
            "No-ONI model removes every feature containing 'oni' in its name.",
            "Both experiments use identical LightGBM parameters.",
            "Both use 2010-2019 for fitting and 2020-2021 for early stopping.",
            "Both refit on all 2010-2021 training data.",
            "Both are evaluated on 2022-2023 validation data.",
            "The 2024-2025 test dataset was not loaded or accessed.",
        ],
    }

    with (OUT / "oni_ablation_corrected_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 72)
    print("CONTROLLED ONI ABLATION RESULTS")
    print("=" * 72)

    print(
        metrics.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nFull vs No-ONI comparison:")
    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nFeature counts:")
    print("Full:", len(full["features"]))
    print("No ONI:", len(no_oni["features"]))

    print("\nSaved outputs:")
    for path in [
        OUT / "oni_ablation_corrected_metrics.csv",
        OUT / "oni_ablation_corrected_comparison.csv",
        OUT / "oni_ablation_corrected_predictions.csv",
        OUT / "oni_ablation_corrected_feature_importance.csv",
        OUT / "oni_ablation_corrected_summary.json",
    ]:
        print(" ", path)

    print("\nControlled ONI ablation completed.")
    print("The 2024-2025 test dataset was not accessed.")


if __name__ == "__main__":
    main()
