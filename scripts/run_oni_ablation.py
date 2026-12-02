from pathlib import Path
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(".")
READY = ROOT / "data" / "processed" / "forecasting_ready"
OUT = ROOT / "reports" / "forecasting" / "oni_ablation"
OUT.mkdir(parents=True, exist_ok=True)

MANIFEST_PATH = READY / "feature_manifest.json"
TRAIN_PATH = READY / "train.csv"
VALIDATION_PATH = READY / "validation.csv"

TARGETS = [
    "target_temperature_2m_mean_next_day",
    "target_temperature_2m_max_next_day",
]

ONI_FEATURES = [
    "oni_initial_year",
    "oni_c",
    "oni_year",
    "oni_age_days",
    "oni_initial_missing",
    "oni_missing",
]

# Explicit, reproducible LightGBM configuration.
# For exact comparability, these should match train_lightgbm_corrected.py.
PARAMS = {
    "objective": "regression",
    "metric": "l1",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_data_in_leaf": 30,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbosity": -1,
    "seed": 42,
    "feature_fraction_seed": 42,
    "bagging_seed": 42,
    "num_threads": -1,
}

MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 100
INTERNAL_START = pd.Timestamp("2010-01-01")
INTERNAL_END = pd.Timestamp("2019-12-31")
EARLY_STOP_START = pd.Timestamp("2020-01-01")
EARLY_STOP_END = pd.Timestamp("2021-12-31")
FINAL_TRAIN_END = pd.Timestamp("2021-12-31")
VALIDATION_START = pd.Timestamp("2022-01-01")
VALIDATION_END = pd.Timestamp("2023-12-31")


def load_features():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    features = manifest["features"]

    # Include city identity if the manifest lists only numeric features.
    if "city_key" not in features:
        features = list(features) + ["city_key"]

    # Never allow identifiers, targets, or date metadata into predictors.
    excluded = {
        "date",
        "target_date",
        "region",
        *TARGETS,
    }

    features = [
        c for c in features
        if c not in excluded
    ]

    return features


def prepare_frame(df, features, target):
    required = ["target_date", target]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    available_features = [c for c in features if c in df.columns]

    if "city_key" in df.columns and "city_key" not in available_features:
        available_features.append("city_key")

    if not available_features:
        raise ValueError("No predictor columns were found.")

    frame = df[["target_date", target] + available_features].copy()
    frame["target_date"] = pd.to_datetime(
        frame["target_date"], errors="raise"
    )

    frame = frame.dropna(subset=[target]).copy()

    if "city_key" in frame.columns:
        frame["city_key"] = frame["city_key"].astype("category")

    return frame, available_features


def calculate_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
    }


def run_experiment(train_raw, validation_raw, features, target, variant):
    if variant == "full":
        selected_features = list(features)
    elif variant == "no_oni":
        selected_features = [
            c for c in features
            if c.lower() not in ONI_FEATURES
            and "oni" not in c.lower()
        ]
    else:
        raise ValueError(f"Unknown experiment variant: {variant}")

    train, selected_features = prepare_frame(
        train_raw, selected_features, target
    )
    validation, validation_features = prepare_frame(
        validation_raw, selected_features, target
    )

    if selected_features != validation_features:
        raise RuntimeError("Training and validation features do not match.")

    # Internal chronological fit and early-stopping periods.
    fit_mask = (
        train["target_date"].between(INTERNAL_START, INTERNAL_END)
    )
    stopping_mask = (
        train["target_date"].between(EARLY_STOP_START, EARLY_STOP_END)
    )

    internal_fit = train.loc[fit_mask].copy()
    internal_stop = train.loc[stopping_mask].copy()

    if internal_fit.empty or internal_stop.empty:
        raise RuntimeError("Internal training or early-stopping split is empty.")

    if internal_fit["target_date"].max() >= internal_stop["target_date"].min():
        raise RuntimeError("Internal chronological split overlaps.")

    categorical = (
        ["city_key"] if "city_key" in selected_features else []
    )

    print("\n" + "=" * 75)
    print(f"TARGET: {target}")
    print(f"EXPERIMENT: {variant.upper()}")
    print("=" * 75)
    print(f"Features: {len(selected_features)}")
    print(f"Internal fit rows: {len(internal_fit):,}")
    print(f"Early stopping rows: {len(internal_stop):,}")
    print(f"Final validation rows: {len(validation):,}")

    dfit = lgb.Dataset(
        internal_fit[selected_features],
        label=internal_fit[target],
        categorical_feature=categorical,
        free_raw_data=False,
    )

    dstop = lgb.Dataset(
        internal_stop[selected_features],
        label=internal_stop[target],
        categorical_feature=categorical,
        reference=dfit,
        free_raw_data=False,
    )

    selector = lgb.train(
        PARAMS,
        dfit,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dstop],
        valid_names=["internal_2020_2021"],
        callbacks=[
            lgb.early_stopping(
                EARLY_STOPPING_ROUNDS,
                verbose=False,
            ),
            lgb.log_evaluation(period=0),
        ],
    )

    best_iteration = selector.best_iteration

    if not best_iteration:
        raise RuntimeError(
            f"No best iteration selected for {target} / {variant}."
        )

    print(f"Selected boosting rounds: {best_iteration}")

    # Refit using all training rows through 2021.
    final_train = train[
        train["target_date"] <= FINAL_TRAIN_END
    ].copy()

    if final_train.empty:
        raise RuntimeError("Final training set is empty.")

    if final_train["target_date"].max() > FINAL_TRAIN_END:
        raise RuntimeError("Final training period exceeds 2021.")

    # Confirm the supplied validation data is strictly 2022–2023.
    if not validation["target_date"].between(
        VALIDATION_START, VALIDATION_END
    ).all():
        raise RuntimeError(
            "Validation file contains dates outside 2022–2023."
        )

    dtrain_final = lgb.Dataset(
        final_train[selected_features],
        label=final_train[target],
        categorical_feature=categorical,
        free_raw_data=False,
    )

    final_model = lgb.train(
        PARAMS,
        dtrain_final,
        num_boost_round=best_iteration,
    )

    predictions = final_model.predict(
        validation[selected_features],
        num_threads=-1,
    )

    metrics = calculate_metrics(
        validation[target].to_numpy(),
        predictions,
    )

    result = {
        "target": target,
        "experiment": variant,
        "features": len(selected_features),
        "train_rows": len(final_train),
        "validation_rows": len(validation),
        "best_iteration": best_iteration,
        **metrics,
    }

    prediction_frame = pd.DataFrame({
        "target_date": validation["target_date"].to_numpy(),
        "actual": validation[target].to_numpy(),
        "predicted": predictions,
        "residual": predictions - validation[target].to_numpy(),
        "target": target,
        "experiment": variant,
    })

    safe_target = target.replace("target_", "")
    prediction_frame.to_csv(
        OUT / f"{variant}_{safe_target}_predictions.csv",
        index=False,
    )

    importance = pd.DataFrame({
        "feature": selected_features,
        "gain": final_model.feature_importance(importance_type="gain"),
        "split": final_model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)

    importance.to_csv(
        OUT / f"{variant}_{safe_target}_feature_importance.csv",
        index=False,
    )

    final_model.save_model(
        str(OUT / f"{variant}_{safe_target}.txt")
    )

    print("\nValidation metrics:")
    for key, value in metrics.items():
        print(f"{key.upper()}: {value:.6f}")

    return result


def main():
    print("=" * 75)
    print("NUHI — ONI FEATURE ABLATION EXPERIMENT")
    print("=" * 75)

    for path in [MANIFEST_PATH, TRAIN_PATH, VALIDATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    features = load_features()

    print("\nLoading training and validation data only...")
    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    validation = pd.read_csv(VALIDATION_PATH, low_memory=False)

    # Verify that no test data is loaded or used.
    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print("Test dataset: NOT LOADED")

    results = []

    for target in TARGETS:
        if target not in train.columns or target not in validation.columns:
            raise ValueError(f"Target not found: {target}")

        for variant in ["full", "no_oni"]:
            results.append(
                run_experiment(
                    train,
                    validation,
                    features,
                    target,
                    variant,
                )
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUT / "oni_ablation_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("ONI ABLATION RESULTS")
    print("=" * 75)

    print(
        results_df[
            ["target", "experiment", "features", "best_iteration",
             "mae", "rmse", "r2", "bias"]
        ].to_string(index=False)
    )

    # Calculate the effect of removing ONI.
    comparisons = []

    for target in TARGETS:
        subset = results_df[results_df["target"] == target]
        full = subset[subset["experiment"] == "full"].iloc[0]
        no_oni = subset[subset["experiment"] == "no_oni"].iloc[0]

        mae_change = no_oni["mae"] - full["mae"]
        rmse_change = no_oni["rmse"] - full["rmse"]

        comparisons.append({
            "target": target,
            "full_mae": full["mae"],
            "no_oni_mae": no_oni["mae"],
            "mae_change_no_oni_minus_full": mae_change,
            "mae_change_percent_vs_full": (
                mae_change / full["mae"] * 100
            ),
            "full_rmse": full["rmse"],
            "no_oni_rmse": no_oni["rmse"],
            "rmse_change_no_oni_minus_full": rmse_change,
            "full_r2": full["r2"],
            "no_oni_r2": no_oni["r2"],
        })

    comparison_df = pd.DataFrame(comparisons)
    comparison_df.to_csv(
        OUT / "oni_ablation_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("EFFECT OF REMOVING ONI")
    print("=" * 75)
    print(comparison_df.to_string(index=False))

    summary = {
        "experiment": "ONI feature ablation",
        "training_period": "2010-01-01 to 2021-12-31",
        "internal_fit_period": "2010-01-01 to 2019-12-31",
        "early_stopping_period": "2020-01-01 to 2021-12-31",
        "validation_period": "2022-01-01 to 2023-12-31",
        "test_set_accessed": False,
        "oni_features_removed": ONI_FEATURES,
        "parameters": PARAMS,
        "results": results,
        "comparisons": comparisons,
        "note": (
            "Proxy-aligned ONI features are evaluated through ablation. "
            "The experiment uses the explicit parameters recorded here. "
            "For exact comparability with an earlier corrected run, "
            "match its original LightGBM parameters."
        ),
    }

    (OUT / "oni_ablation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nOutputs saved to:", OUT.resolve())
    print("ONI ABLATION EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
