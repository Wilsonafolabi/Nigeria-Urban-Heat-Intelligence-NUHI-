from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path(
    "reports/forecasting/oni_ablation_corrected/"
    "oni_ablation_corrected_predictions.csv"
)

OUT = Path(
    "reports/forecasting/oni_ablation_corrected/city_analysis"
)

TARGETS = ["mean", "max"]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual
    denominator = np.sum((actual - actual.mean()) ** 2)

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "R2": (
            1 - np.sum(errors ** 2) / denominator
            if denominator > 0 else np.nan
        ),
        "Bias": np.mean(errors),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = [
        "city_key",
        "actual_mean_full",
        "predicted_mean_full",
        "actual_mean_no_oni",
        "predicted_mean_no_oni",
        "actual_max_full",
        "predicted_max_full",
        "actual_max_no_oni",
        "predicted_max_no_oni",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    rows = []

    for target in TARGETS:
        for city, group in df.groupby("city_key"):

            actual = group[f"actual_{target}_full"].to_numpy()

            full = calculate_metrics(
                actual,
                group[f"predicted_{target}_full"],
            )

            no_oni = calculate_metrics(
                actual,
                group[f"predicted_{target}_no_oni"],
            )

            rows.append({
                "city_key": city,
                "target": target,
                "observations": len(group),

                "full_MAE": full["MAE"],
                "no_oni_MAE": no_oni["MAE"],
                "MAE_improvement_without_ONI": (
                    full["MAE"] - no_oni["MAE"]
                ),

                "full_RMSE": full["RMSE"],
                "no_oni_RMSE": no_oni["RMSE"],
                "RMSE_improvement_without_ONI": (
                    full["RMSE"] - no_oni["RMSE"]
                ),

                "full_R2": full["R2"],
                "no_oni_R2": no_oni["R2"],

                "full_Bias": full["Bias"],
                "no_oni_Bias": no_oni["Bias"],

                "better_model": (
                    "No-ONI"
                    if no_oni["MAE"] < full["MAE"]
                    else "Full-ONI"
                    if full["MAE"] < no_oni["MAE"]
                    else "Equal"
                ),
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT / "city_level_oni_ablation.csv",
        index=False,
    )

    summary = (
        results.groupby("target")
        .agg(
            cities=("city_key", "nunique"),
            no_oni_better=("better_model",
                           lambda x: (x == "No-ONI").sum()),
            full_oni_better=("better_model",
                             lambda x: (x == "Full-ONI").sum()),
            equal=("better_model",
                   lambda x: (x == "Equal").sum()),
            mean_MAE_improvement_without_ONI=(
                "MAE_improvement_without_ONI", "mean"
            ),
            mean_RMSE_improvement_without_ONI=(
                "RMSE_improvement_without_ONI", "mean"
            ),
        )
        .reset_index()
    )

    summary.to_csv(
        OUT / "city_level_oni_ablation_summary.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("CITY-LEVEL ONI ABLATION")
    print("=" * 75)

    for target in TARGETS:
        print(f"\n{target.upper()} TEMPERATURE")
        print(
            results[results["target"] == target]
            .sort_values("MAE_improvement_without_ONI",
                         ascending=False)
            .to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            )
        )

    print("\nOVERALL CITY SUMMARY")
    print(summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}",
    ))

    print("\nSaved:")
    print(OUT / "city_level_oni_ablation.csv")
    print(OUT / "city_level_oni_ablation_summary.csv")


if __name__ == "__main__":
    main()