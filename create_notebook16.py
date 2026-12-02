import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Notebook 16 — Final Statistical Robustness

Purpose:
- Moving-block bootstrap for final held-out policy comparisons.
- Test-period high-risk monitoring gaps.
- City-level allocation stability.
- Consolidated final experimental results.

This notebook uses existing final-test outputs only.
No model is retrained, no policy is modified, and no test-driven tuning is performed.
"""))

cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "reports" / "rl" / "final_robustness"
TEST = ROOT / "reports" / "rl" / "final_test"

OUT.mkdir(parents=True, exist_ok=True)

daily = pd.read_csv(TEST / "final_test_daily.csv", parse_dates=["date"])
city = pd.read_csv(TEST / "final_test_city_diagnostics.csv")
summary = pd.read_csv(TEST / "final_test_summary.csv")

print("Daily columns:", daily.columns.tolist())
print("City columns:", city.columns.tolist())
print("Summary columns:", summary.columns.tolist())

display(summary)
display(city.head())
"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. Validate the final-test data

The daily panel must contain all four policies and 731 dates.
The reward column is identified explicitly before analysis.
"""))

cells.append(nbf.v4.new_code_cell("""POLICIES = [
    "PPO_fairness_aware",
    "PPO_original",
    "forecast_risk_heuristic",
    "uniform"
]

def find_column(frame, candidates, label):
    for name in candidates:
        if name in frame.columns:
            return name
    raise ValueError(
        f"Cannot identify {label}. Available columns: {frame.columns.tolist()}"
    )

DATE = find_column(daily, ["date", "forecast_date"], "date column")
POLICY = find_column(daily, ["policy"], "policy column")
REWARD = find_column(
    daily, ["mean_reward", "daily_reward", "reward"], "daily reward column"
)

daily[DATE] = pd.to_datetime(daily[DATE])
wide = daily.pivot(index=DATE, columns=POLICY, values=REWARD).sort_index()

missing = set(POLICIES) - set(wide.columns)
assert not missing, f"Missing policies: {missing}"
assert wide.notna().all().all(), "Missing daily policy rewards"

wide = wide[POLICIES]
assert len(wide) == 731, f"Expected 731 dates, got {len(wide)}"

print("Validated dates:", len(wide))
print("Date range:", wide.index.min(), "to", wide.index.max())
print("All four policies have complete daily rewards.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Moving-block bootstrap

Resample consecutive blocks of daily paired rewards.
All policies use the same sampled dates in each replicate.

This preserves short-range temporal structure better than independent daily resampling.
The analysis compares the fairness-aware PPO with each comparator.
"""))

cells.append(nbf.v4.new_code_cell("""N_BOOT = 5000
BLOCK_LENGTHS = [7, 14, 30]
SEED = 42

rng = np.random.default_rng(SEED)
values = wide.to_numpy()
n_days, n_policies = values.shape

comparators = [
    "PPO_original",
    "forecast_risk_heuristic",
    "uniform"
]

def moving_block_indices(n, block_length, rng):
    blocks_needed = int(np.ceil(n / block_length))
    starts = rng.integers(
        0, n - block_length + 1, size=blocks_needed
    )
    indices = np.concatenate([
        np.arange(start, start + block_length)
        for start in starts
    ])
    return indices[:n]

results = []

for block_length in BLOCK_LENGTHS:
    bootstrap_differences = {
        comparator: np.empty(N_BOOT)
        for comparator in comparators
    }

    for b in range(N_BOOT):
        idx = moving_block_indices(n_days, block_length, rng)
        sampled = values[idx]

        means = sampled.mean(axis=0)
        fairness_mean = means[0]

        for comparator in comparators:
            j = POLICIES.index(comparator)
            bootstrap_differences[comparator][b] = (
                fairness_mean - means[j]
            )

    for comparator, differences in bootstrap_differences.items():
        results.append({
            "block_length_days": block_length,
            "comparison": f"PPO_fairness_aware minus {comparator}",
            "observed_mean_difference": (
                wide["PPO_fairness_aware"].mean()
                - wide[comparator].mean()
            ),
            "bootstrap_ci_2_5": np.quantile(differences, 0.025),
            "bootstrap_ci_97_5": np.quantile(differences, 0.975),
            "bootstrap_probability_positive": np.mean(differences > 0),
            "replicates": N_BOOT
        })

block_results = pd.DataFrame(results)
block_results.to_csv(
    OUT / "moving_block_bootstrap.csv", index=False
)

display(block_results)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Test-period monitoring gaps

Use the daily allocation records to quantify how often high-risk cities
receive zero units, where the necessary fields are available.

The analysis does not change the risk definition or allocation policy.
"""))

cells.append(nbf.v4.new_code_cell("""print("Daily fields available for monitoring-gap analysis:")
print(daily.columns.tolist())

risk_col = next(
    (c for c in ["actual_risk", "actual_risk_value"] if c in daily.columns),
    None
)
allocation_col = next(
    (c for c in ["allocation", "allocated_units", "units"] if c in daily.columns),
    None
)
city_col = next(
    (c for c in ["city_key", "city"] if c in daily.columns),
    None
)

gap_results = None

if risk_col and allocation_col and city_col:
    high_risk = daily[risk_col] >= 0.5
    zero_alloc = daily[allocation_col] == 0

    daily["high_risk_zero_allocation"] = high_risk & zero_alloc

    gap_results = (
        daily.groupby("policy")
        .agg(
            city_days=("high_risk_zero_allocation", "size"),
            high_risk_zero_allocation_days=(
                "high_risk_zero_allocation", "sum"
            )
        )
        .reset_index()
    )

    gap_results.to_csv(
        OUT / "high_risk_monitoring_gaps.csv", index=False
    )
    display(gap_results)
else:
    print(
        "The daily export does not contain all required city-level risk "
        "and allocation fields. Use the city diagnostics export for "
        "allocation analysis; do not infer missing daily risk events."
    )
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. City-level allocation stability

Summarise allocation totals, mean daily allocation, and zero-allocation days.
These are descriptive statistics over the held-out test period.
"""))

cells.append(nbf.v4.new_code_cell("""required_city_cols = [
    "policy", "city_key", "total_units",
    "mean_units_per_day", "zero_allocation_days"
]
missing_city_cols = [
    c for c in required_city_cols if c not in city.columns
]
assert not missing_city_cols, f"Missing city fields: {missing_city_cols}"

city_stability = city[required_city_cols].copy()
city_stability["allocation_share"] = (
    city_stability["total_units"]
    / city_stability.groupby("policy")["total_units"].transform("sum")
)

city_stability.to_csv(
    OUT / "city_allocation_stability.csv", index=False
)

display(
    city_stability.sort_values(
        ["policy", "total_units"],
        ascending=[True, False]
    )
)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Final consolidated results

Combine final test policy metrics, moving-block bootstrap comparisons,
and city-level allocation diagnostics.
"""))

cells.append(nbf.v4.new_code_cell("""summary.to_csv(
    OUT / "final_policy_performance.csv", index=False
)

city.to_csv(
    OUT / "final_city_diagnostics.csv", index=False
)

metadata = {
    "notebook": "16_final_statistical_robustness",
    "source_period": "2024-2025 held-out test",
    "test_dates": int(len(wide)),
    "policies": POLICIES,
    "bootstrap_replicates": N_BOOT,
    "block_lengths_days": BLOCK_LENGTHS,
    "seed": SEED,
    "models_retrained": False,
    "policies_modified": False,
    "test_used_for_tuning": False,
    "interpretation": (
        "Moving-block bootstrap provides a temporal-dependence sensitivity "
        "analysis. It does not eliminate all inferential limitations."
    )
}

with open(OUT / "robustness_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Notebook 16 analysis complete.")
print("Outputs:", OUT)
"""))

nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "diactricsenv",
        "language": "python",
        "name": "python3"
    }
}

path = Path("notebook/16_final_statistical_robustness.ipynb")
nbf.write(nb, path)
print(f"Created: {path.resolve()}")
