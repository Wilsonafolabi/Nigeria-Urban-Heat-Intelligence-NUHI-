from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path(
    "reports/forecasting/oni_ablation_corrected/"
    "oni_ablation_corrected_predictions.csv"
)

OUT = Path("reports/forecasting/error_analysis")

TARGETS = ["mean", "max"]

# Standard meteorological quarters.
SEASONS = {
    1: "DJF",
    2: "MAM",
    3: "JJA",
    4: "SON",
}


def calculate_metrics(group, target):
    actual = group[f"actual_{target}_no_oni"].to_numpy(dtype=float)
    predicted = group[f"predicted_{target}_no_oni"].to_numpy(dtype=float)

    errors = predicted - actual

    denominator = np.sum((actual - actual.mean()) ** 2)

    return {
        "observations": len(group),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "Bias": np.mean(errors),
        "R2": (
            1 - np.sum(errors ** 2) / denominator
            if denominator > 0 else np.nan
        ),
    }


def analyse_grouped(df, group_columns, target):
    rows = []

    for keys, group in df.groupby(group_columns, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_columns, keys))
        row["target"] = target
        row.update(calculate_metrics(group, target))
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Predictions file not found: {INPUT}")

    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    required = [
        "city_key",
        "target_date",
        "actual_mean_no_oni",
        "predicted_mean_no_oni",
        "actual_max_no_oni",
        "predicted_max_no_oni",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["target_date"] = pd.to_datetime(df["target_date"])
    df["month"] = df["target_date"].dt.month
    df["month_name"] = df["target_date"].dt.strftime("%B")
    df["year"] = df["target_date"].dt.year
    df["season"] = df["month"].map({
        12: "DJF", 1: "DJF", 2: "DJF",
        3: "MAM", 4: "MAM", 5: "MAM",
        6: "JJA", 7: "JJA", 8: "JJA",
        9: "SON", 10: "SON", 11: "SON",
    })

    # 1. Overall monthly performance across all cities and years.
    monthly = pd.concat(
        [
            analyse_grouped(df, ["month", "month_name"], target)
            for target in TARGETS
        ],
        ignore_index=True,
    )

    monthly.to_csv(OUT / "monthly_forecasting_errors.csv", index=False)

    # 2. Performance by meteorological quarter.
    seasonal = pd.concat(
        [
            analyse_grouped(df, ["season"], target)
            for target in TARGETS
        ],
        ignore_index=True,
    )

    seasonal.to_csv(OUT / "seasonal_forecasting_errors.csv", index=False)

    # 3. Performance by city.
    city = pd.concat(
        [
            analyse_grouped(df, ["city_key"], target)
            for target in TARGETS
        ],
        ignore_index=True,
    )

    city.to_csv(OUT / "city_forecasting_errors.csv", index=False)

    # 4. Performance by city and month.
    city_month = pd.concat(
        [
            analyse_grouped(df, ["city_key", "month", "month_name"], target)
            for target in TARGETS
        ],
        ignore_index=True,
    )

    city_month.to_csv(
        OUT / "city_month_forecasting_errors.csv",
        index=False,
    )

    # 5. Performance by year: check whether errors change over time.
    yearly = pd.concat(
        [
            analyse_grouped(df, ["year"], target)
            for target in TARGETS
        ],
        ignore_index=True,
    )

    yearly.to_csv(OUT / "yearly_forecasting_errors.csv", index=False)

    # 6. Identify the best and worst months for each target.
    extremes = []

    for target in TARGETS:
        subset = monthly[monthly["target"] == target]

        best = subset.loc[subset["MAE"].idxmin()]
        worst = subset.loc[subset["MAE"].idxmax()]

        extremes.append({
            "target": target,
            "best_month": best["month_name"],
            "best_month_MAE": best["MAE"],
            "worst_month": worst["month_name"],
            "worst_month_MAE": worst["MAE"],
        })

    pd.DataFrame(extremes).to_csv(
        OUT / "monthly_error_extremes.csv",
        index=False,
    )

    print("\n========== MONTHLY ERROR ANALYSIS ==========")
    print(
        monthly.sort_values(["target", "month"])[
            ["target", "month_name", "observations", "MAE", "RMSE", "Bias", "R2"]
        ].round(4).to_string(index=False)
    )

    print("\n========== SEASONAL ERROR ANALYSIS ==========")
    print(
        seasonal.sort_values(["target", "season"])[
            ["target", "season", "observations", "MAE", "RMSE", "Bias", "R2"]
        ].round(4).to_string(index=False)
    )

    print("\n========== WORST-PERFORMING CITIES ==========")
    print(
        city.sort_values("MAE", ascending=False)
        .groupby("target")
        .head(5)[
            ["target", "city_key", "MAE", "RMSE", "Bias"]
        ].round(4).to_string(index=False)
    )

    print("\n========== MONTHLY EXTREMES ==========")
    print(pd.DataFrame(extremes).round(4).to_string(index=False))

    print(f"\nReports saved to: {OUT.resolve()}")
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()