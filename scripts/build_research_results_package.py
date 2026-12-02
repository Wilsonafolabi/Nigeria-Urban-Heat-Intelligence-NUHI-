from pathlib import Path
import csv
import json
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "research_results_package"
OUT.mkdir(parents=True, exist_ok=True)

def save_csv(name, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row.keys()
    ))
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(rows)

# 1. Forecasting model results
forecast = [
    {"target":"mean_temperature","model":"City-month climatology","split":"validation","MAE":0.8856,"RMSE":1.1330,"R2":0.8152,"bias":-0.2129},
    {"target":"max_temperature","model":"Persistence","split":"validation","MAE":1.2445,"RMSE":1.6931,"R2":0.7532,"bias":-0.0015},
    {"target":"max_temperature","model":"City-month climatology","split":"validation","MAE":1.3656,"RMSE":1.7463,"R2":0.7374,"bias":-0.3468},
    {"target":"mean_temperature","model":"LightGBM with ONI","split":"validation","MAE":0.536621,"RMSE":0.706560,"R2":0.928150,"bias":-0.028317},
    {"target":"mean_temperature","model":"LightGBM without ONI","split":"validation","MAE":0.535655,"RMSE":0.706103,"R2":0.928243,"bias":-0.019789},
    {"target":"max_temperature","model":"LightGBM with ONI","split":"validation","MAE":0.974814,"RMSE":1.306452,"R2":0.853040,"bias":-0.024398},
    {"target":"max_temperature","model":"LightGBM without ONI","split":"validation","MAE":0.970266,"RMSE":1.302198,"R2":0.853996,"bias":-0.022355},
    {"target":"mean_temperature","model":"CatBoost controlled comparison","split":"validation","MAE":0.538025,"RMSE":0.707221,"R2":0.928015,"bias":-0.015028},
    {"target":"max_temperature","model":"CatBoost controlled comparison","split":"validation","MAE":0.970365,"RMSE":1.301781,"R2":0.854089,"bias":-0.011250},
    {"target":"mean_temperature","model":"XGBoost controlled comparison","split":"validation","MAE":0.539589,"RMSE":0.709755,"R2":0.927498,"bias":-0.024280},
    {"target":"max_temperature","model":"XGBoost controlled comparison","split":"validation","MAE":0.976769,"RMSE":1.308261,"R2":0.852633,"bias":-0.035687},
]
save_csv("forecasting_results.csv", forecast)

# 2. RL validation results
rl_validation = [
    {"policy":"PPO","split":"validation_2022_2023","days":730,"mean_reward":0.3170196639,"std_reward":0.227918,"mean_gini":0.683254},
    {"policy":"Forecast-risk heuristic","split":"validation_2022_2023","days":730,"mean_reward":0.276033,"std_reward":0.183983,"mean_gini":0.5},
    {"policy":"Uniform","split":"validation_2022_2023","days":730,"mean_reward":0.188737,"std_reward":0.155363,"mean_gini":0.5},
    {"policy":"Fairness-aware PPO","split":"validation_2022_2023","days":730,"mean_reward":0.324797,"std_reward":0.234699,"mean_gini":0.680319},
]
save_csv("rl_validation_results.csv", rl_validation)

# 3. Final held-out test results
test = [
    {"policy":"Fairness-aware PPO","days":731,"mean_reward":0.2921740466,"std_reward":0.21413886,"median_reward":0.28880757,"mean_gini":0.66133895,"mean_units":7},
    {"policy":"Original PPO","days":731,"mean_reward":0.2832979397,"std_reward":0.20664567,"median_reward":0.28966134,"mean_gini":0.66301404,"mean_units":7},
    {"policy":"Forecast-risk heuristic","days":731,"mean_reward":0.2658105902,"std_reward":0.17302910,"median_reward":0.32877222,"mean_gini":0.5,"mean_units":7},
    {"policy":"Uniform","days":731,"mean_reward":0.1920993930,"std_reward":0.14761999,"median_reward":0.20696668,"mean_gini":0.5,"mean_units":7},
]
save_csv("rl_final_test_results.csv", test)

# 4. Notebook 16 moving-block bootstrap
bootstrap = [
    {"block_days":7,"comparison":"Fairness-aware PPO minus original PPO","difference":0.0088761068,"ci_low":0.0053523960,"ci_high":0.0131138921,"probability_positive":1.0},
    {"block_days":7,"comparison":"Fairness-aware PPO minus heuristic","difference":0.0263634564,"ci_low":0.0041204605,"ci_high":0.0519324934,"probability_positive":0.9916},
    {"block_days":7,"comparison":"Fairness-aware PPO minus uniform","difference":0.1000746536,"ci_low":0.0811717423,"ci_high":0.1222618628,"probability_positive":1.0},
    {"block_days":14,"comparison":"Fairness-aware PPO minus original PPO","difference":0.0088761068,"ci_low":0.0050887063,"ci_high":0.0136116109,"probability_positive":1.0},
    {"block_days":14,"comparison":"Fairness-aware PPO minus heuristic","difference":0.0263634564,"ci_low":-0.0014905612,"ci_high":0.0601244211,"probability_positive":0.968},
    {"block_days":14,"comparison":"Fairness-aware PPO minus uniform","difference":0.1000746536,"ci_low":0.0756068181,"ci_high":0.1299402789,"probability_positive":1.0},
    {"block_days":30,"comparison":"Fairness-aware PPO minus original PPO","difference":0.0088761068,"ci_low":0.0047541128,"ci_high":0.0142800449,"probability_positive":1.0},
    {"block_days":30,"comparison":"Fairness-aware PPO minus heuristic","difference":0.0263634564,"ci_low":-0.0088495758,"ci_high":0.0726017728,"probability_positive":0.9346},
    {"block_days":30,"comparison":"Fairness-aware PPO minus uniform","difference":0.1000746536,"ci_low":0.0703364345,"ci_high":0.1400573078,"probability_positive":1.0},
]
save_csv("moving_block_bootstrap_results.csv", bootstrap)

# 5. Multi-seed and sensitivity robustness
seeds = [
    {"seed":7,"validation_reward":0.352197},
    {"seed":21,"validation_reward":0.313571},
    {"seed":42,"validation_reward":0.317020},
    {"seed":84,"validation_reward":0.320812},
    {"seed":123,"validation_reward":0.322374},
]
save_csv("ppo_seed_robustness.csv", seeds)

sensitivity = [
    {"experiment":"Reward sensitivity","comparisons":27,"ppo_wins":21,"heuristic_wins":6},
    {"experiment":"Budget transfer","budgets":"5, 7, 10","ppo_wins":3,"heuristic_wins":0},
]
save_csv("policy_sensitivity_summary.csv", sensitivity)

# 6. Figures
plt.figure(figsize=(9,5))
selected = [r for r in forecast if r["model"] in ("LightGBM without ONI","CatBoost controlled comparison")]
labels = [f'{r["target"].replace("_temperature","").title()}\n{r["model"].replace(" controlled comparison","")}' for r in selected]
values = [r["MAE"] for r in selected]
plt.bar(labels, values)
plt.ylabel("Validation MAE (°C)")
plt.title("Forecasting model comparison")
plt.tight_layout()
plt.savefig(OUT / "figure_1_forecasting_mae.png", dpi=220)
plt.close()

plt.figure(figsize=(9,5))
plt.bar([r["policy"] for r in test], [r["mean_reward"] for r in test])
plt.ylabel("Mean reward")
plt.title("Final held-out test performance (2024–2025)")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUT / "figure_2_final_policy_performance.png", dpi=220)
plt.close()

plt.figure(figsize=(10,6))
for block in (7,14,30):
    subset = [r for r in bootstrap if r["block_days"] == block]
    x = list(range(len(subset)))
    # Three comparisons are displayed separately for each block.
    for i, r in enumerate(subset):
        plt.errorbar(
            i + (block-7)/100,
            r["difference"],
            yerr=[[r["difference"]-r["ci_low"]],[r["ci_high"]-r["difference"]]],
            fmt="o",
            label=f'{block}-day block' if i == 0 else None
        )
plt.axhline(0, linestyle="--")
plt.xticks([0,1,2],["vs original PPO","vs heuristic","vs uniform"])
plt.ylabel("Mean reward difference (95% CI)")
plt.title("Moving-block bootstrap robustness")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "figure_3_moving_block_bootstrap.png", dpi=220)
plt.close()

metadata = {
    "package":"NUHI consolidated research results",
    "forecast_validation_period":"2022-01-01 to 2023-12-31",
    "final_held_out_test_period":"2024-01-01 to 2025-12-31",
    "test_days":731,
    "test_rows":10234,
    "cities":14,
    "daily_simulated_monitoring_budget":7,
    "test_used_for_model_selection":False,
    "moving_block_bootstrap_replicates":5000,
    "block_lengths_days":[7,14,30],
    "important_qualification":"Fairness-aware PPO confidence intervals versus the heuristic cross zero at 14- and 30-day block lengths."
}
(OUT / "package_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

report = """# NUHI — Consolidated Experimental Results

## 1. Forecasting

The primary forecasting model is the LightGBM model without ONI. On the 2022–2023 validation period, it achieved MAE 0.535655°C and RMSE 0.706103°C for mean temperature, and MAE 0.970266°C and RMSE 1.302198°C for maximum temperature.

The ONI ablation showed very small differences. Removing ONI slightly improved both targets in this experiment. This is not evidence that ENSO is generally irrelevant; it indicates that ONI did not improve this particular forecasting setup.

CatBoost was a close alternative in the controlled comparison. Model comparison results should be interpreted with the documented feature and categorical-encoding differences in mind.

## 2. Reinforcement-learning validation

On 2022–2023 validation, original PPO achieved mean reward 0.317020, compared with 0.276033 for the forecast-risk heuristic and 0.188737 for uniform allocation. Fairness-aware PPO achieved 0.324797 under the validation evaluation.

## 3. Final held-out test

The final test covered 2024–2025 (731 days and 10,234 city-day observations). Fairness-aware PPO achieved mean reward 0.292174, original PPO 0.283298, the forecast-risk heuristic 0.265811, and uniform allocation 0.192099.

The fairness-aware PPO improvement was approximately 3.13% over original PPO, 9.92% over the heuristic, and 52.10% over uniform allocation.

## 4. Temporal robustness

The moving-block bootstrap used 5,000 replicates and block lengths of 7, 14, and 30 days.

The fairness-aware PPO versus original PPO confidence intervals excluded zero at all three block lengths. The same was true against uniform allocation. Against the forecast-risk heuristic, the 7-day interval excluded zero, while the 14-day and 30-day intervals crossed zero. Thus, the advantage over the heuristic is less conclusive when longer temporal dependence is considered.

## 5. Multi-seed and sensitivity findings

Across five PPO seeds, mean validation reward was approximately 0.325195 (standard deviation approximately 0.015478). All five seeds exceeded the heuristic validation reward.

The policy won all three tested budget-transfer settings (5, 7, and 10 units). Under the 27 post-hoc reward sensitivity configurations, PPO won 21 and the heuristic won 6. These sensitivity results are rescoring of the learned policy, not 27 independently retrained policies.

## 6. Allocation limitations

The final test city diagnostics show substantial geographic concentration. Fairness-aware PPO allocated 918 units to Lagos but only 5 to Ile-Ife and 45 to Abuja. Ile-Ife received zero units on 726 of 731 test days. Therefore, the fairness penalty reduced some allocation disparities but did not achieve equitable city coverage.

## 7. Interpretation and scope

The seven-unit daily monitoring budget is a simulation assumption, not a measured operational budget. The study uses ERA5 reanalysis-derived weather data and simulated monitoring allocation; it does not demonstrate deployment with live urban sensors or a real municipal monitoring network.

The city-specific P90 thresholds are research-derived reference thresholds, not public-health alerts. The results establish performance within the study's dataset, environment, reward definition, and simulation assumptions; they should not be interpreted as causal evidence or proof of operational effectiveness.

## 8. Files

- `forecasting_results.csv`
- `rl_validation_results.csv`
- `rl_final_test_results.csv`
- `moving_block_bootstrap_results.csv`
- `ppo_seed_robustness.csv`
- `policy_sensitivity_summary.csv`
- `figure_1_forecasting_mae.png`
- `figure_2_final_policy_performance.png`
- `figure_3_moving_block_bootstrap.png`
- `package_metadata.json`
"""
(OUT / "NUHI_Consolidated_Results.md").write_text(report, encoding="utf-8")

print(f"Results package created: {OUT}")
for p in sorted(OUT.iterdir()):
    print(f"{p.name:42} {p.stat().st_size:>10,} bytes")
