# NUHI — Consolidated Experimental Results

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
