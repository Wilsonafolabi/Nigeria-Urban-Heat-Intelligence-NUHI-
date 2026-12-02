from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("data/processed/forecasting_ready")
OUT = Path("reports/forecasting")

TRAIN_PATH = ROOT / "train.csv"
VAL_PATH = ROOT / "validation.csv"

TARGETS = {
    "mean": {
        "actual": "target_temperature_2m_mean_next_day",
        "persistence": "temperature_2m_mean",
    },
    "max": {
        "actual": "target_temperature_2m_max_next_day",
        "persistence": "temperature_2m_max",
    },
}

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))

    denominator = np.sum((actual - np.mean(actual)) ** 2)
    r2 = (
        float(1 - np.sum(errors ** 2) / denominator)
        if denominator > 0 else None
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
    }

def main():
    if not TRAIN_PATH.exists() or not VAL_PATH.exists():
        raise FileNotFoundError(
            "Training or validation CSV not found. "
            "Check data/processed/forecasting_ready/"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("NUHI BASELINE FORECAST EVALUATION")
    print("=" * 70)

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    required = [
        "city_key", "target_date",
        "temperature_2m_mean", "temperature_2m_max",
        TARGETS["mean"]["actual"], TARGETS["max"]["actual"],
    ]

    for name, df in [("train", train), ("validation", val)]:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    train["target_date"] = pd.to_datetime(
        train["target_date"], errors="raise"
    )
    val["target_date"] = pd.to_datetime(
        val["target_date"], errors="raise"
    )

    if train["target_date"].max() >= val["target_date"].min():
        raise ValueError("Training and validation target dates overlap.")

    if train.duplicated(["city_key", "target_date"]).any():
        raise ValueError("Duplicate city/target-date rows in training data.")

    if val.duplicated(["city_key", "target_date"]).any():
        raise ValueError("Duplicate city/target-date rows in validation data.")

    for target in TARGETS.values():
        for df_name, df in [("train", train), ("validation", val)]:
            if df[target["actual"]].isna().any():
                raise ValueError(
                    f"Missing target values in {df_name}: {target['actual']}"
                )

    train["target_month"] = train["target_date"].dt.month
    val["target_month"] = val["target_date"].dt.month

    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(val):,}")
    print(f"Training target period: {train['target_date'].min().date()} "
          f"to {train['target_date'].max().date()}")
    print(f"Validation target period: {val['target_date'].min().date()} "
          f"to {val['target_date'].max().date()}")

    # Fit city-specific monthly climatology using training targets only.
    climatology = {}

    for name, spec in TARGETS.items():
        target = spec["actual"]

        climatology[name] = (
            train.groupby(["city_key", "target_month"])[target]
            .mean()
            .to_dict()
        )

    predictions = val[
        ["city_key", "target_date"]
    ].copy()

    metric_rows = []
    city_metric_rows = []
    fallback_counts = {}

    for name, spec in TARGETS.items():
        actual_col = spec["actual"]
        persistence_col = spec["persistence"]

        actual = val[actual_col].to_numpy(dtype=float)

        # Baseline 1: persistence.
        persistence = val[persistence_col].to_numpy(dtype=float)

        if not np.isfinite(persistence).all():
            raise ValueError(
                f"Missing/non-finite persistence values for {name}."
            )

        predictions[f"actual_{name}"] = actual
        predictions[f"persistence_{name}"] = persistence

        # Baseline 2: training-only city-month climatology.
        mapping = climatology[name]

        climate_predictions = []
        fallback_count = 0

        # If a city-month combination is absent in training,
        # fall back to that target month's pooled training average.
        monthly_fallback = (
            train.groupby("target_month")[actual_col].mean().to_dict()
        )

        for city, month in zip(val["city_key"], val["target_month"]):
            key = (city, month)

            if key in mapping:
                climate_predictions.append(mapping[key])
            else:
                climate_predictions.append(monthly_fallback[month])
                fallback_count += 1

        climate_predictions = np.asarray(
            climate_predictions, dtype=float
        )

        if not np.isfinite(climate_predictions).all():
            raise ValueError(f"Non-finite climatology predictions for {name}.")

        predictions[f"climatology_{name}"] = climate_predictions
        fallback_counts[name] = fallback_count

        for model_name, predicted in [
            ("persistence", persistence),
            ("city_month_climatology", climate_predictions),
        ]:
            metrics = calculate_metrics(actual, predicted)

            metric_rows.append({
                "target": name,
                "model": model_name,
                "observations": len(actual),
                **metrics,
            })

        # Per-city evaluation.
        temp = pd.DataFrame({
            "city_key": val["city_key"].to_numpy(),
            "actual": actual,
            "persistence": persistence,
            "climatology": climate_predictions,
        })

        for city, group in temp.groupby("city_key"):
            for model_name, pred_col in [
                ("persistence", "persistence"),
                ("city_month_climatology", "climatology"),
            ]:
                metrics = calculate_metrics(
                    group["actual"], group[pred_col]
                )

                city_metric_rows.append({
                    "target": name,
                    "city_key": city,
                    "model": model_name,
                    "observations": len(group),
                    **metrics,
                })

    metrics_df = pd.DataFrame(metric_rows)
    city_metrics_df = pd.DataFrame(city_metric_rows)

    metrics_path = OUT / "baseline_validation_metrics.csv"
    city_path = OUT / "baseline_validation_city_metrics.csv"
    predictions_path = OUT / "baseline_validation_predictions.csv"
    summary_path = OUT / "baseline_validation_summary.json"

    metrics_df.to_csv(metrics_path, index=False)
    city_metrics_df.to_csv(city_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    summary = {
        "evaluation": "validation_only",
        "training_rows": len(train),
        "validation_rows": len(val),
        "training_target_start": str(train["target_date"].min().date()),
        "training_target_end": str(train["target_date"].max().date()),
        "validation_target_start": str(val["target_date"].min().date()),
        "validation_target_end": str(val["target_date"].max().date()),
        "test_data_used": False,
        "climatology_fallback_counts": fallback_counts,
        "metrics": metric_rows,
        "models": [
            "persistence",
            "city_month_climatology",
        ],
        "notes": [
            "Climatology was fitted using training data only.",
            "Climatology groups observations by city and target calendar month.",
            "Persistence uses the observed forecast-origin daily temperature.",
            "No test-set evaluation was performed.",
        ],
    }

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("VALIDATION BASELINE RESULTS")
    print("=" * 70)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nClimatology fallback counts:")
    print(json.dumps(fallback_counts, indent=2))

    print("\nPer-city metrics:")
    print(city_metrics_df.to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    print("\nSaved outputs:")
    for path in [
        metrics_path, city_path, predictions_path, summary_path
    ]:
        print(f"  {path}")

    print("\nBaseline evaluation completed.")
    print("The 2024-2025 test dataset was not accessed.")

if __name__ == "__main__":
    main()
