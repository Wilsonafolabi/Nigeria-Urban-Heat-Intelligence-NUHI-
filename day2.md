# NUHI — Day 2 Progress Log

**Date:** 20 November 2026  
**Project:** Nigeria Urban Heat Intelligence (NUHI)

**Research Title:** Reinforcement Learning for Adaptive Urban Heat Monitoring: Integrating Spatial-Temporal Temperature Forecasting and Resource Allocation Across Nigerian Cities.

**Continuation:** Day 2 continues from the corrected LightGBM forecasting experiments documented on Day 1 (19 November 2026).

---

## 1. Starting Point: Corrected LightGBM Forecasting

Day 1 concluded with the corrected LightGBM forecasting experiment.

The temporal evaluation protocol was:

| Stage | Period |
|---|---|
| Initial model fitting | 2010–2019 |
| Early stopping | 2020–2021 |
| Final refitting | 2010–2021 |
| Validation | 2022–2023 |
| Final test | 2024–2025 |

The final test period remained untouched.

The corrected LightGBM results were:

| Target | MAE | RMSE | R² | Bias |
|---|---:|---:|---:|---:|
| Next-day mean temperature | 0.53662 | 0.70656 | 0.92815 | -0.02832 |
| Next-day maximum temperature | 0.97481 | 1.30645 | 0.85304 | -0.02440 |

The next task was to establish whether other forecasting algorithms could achieve comparable or better performance.

## 2. Comparison Against Alternative Forecasting Models

Four additional models were evaluated:

- CatBoost
- XGBoost
- Random Forest
- Extra Trees

A controlled comparison was subsequently implemented to align the input features with the LightGBM forecasting experiment.

The comparison used the same 82 original forecasting features, with categorical city encoding reconstructed for the alternative models.

Target-calendar features were also reconstructed from the forecast date to maintain the correct next-day prediction setup.

### Controlled comparison results

**Next-day maximum temperature**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| LightGBM (No-ONI) | 0.97027 | 1.30220 | 0.853996 |
| CatBoost | 0.97037 | 1.30178 | 0.854089 |
| XGBoost | 0.97677 | 1.30826 | 0.852633 |
| Extra Trees | 0.99746 | 1.32450 | 0.848951 |
| Random Forest | 1.00063 | 1.32938 | 0.847836 |

**Next-day mean temperature**

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| LightGBM (No-ONI) | 0.53566 | 0.70610 | 0.928243 |
| CatBoost | 0.53803 | 0.70722 | 0.928015 |
| XGBoost | 0.53959 | 0.70976 | 0.927498 |
| Extra Trees | 0.55437 | 0.72533 | 0.924282 |
| Random Forest | 0.55793 | 0.73204 | 0.922874 |

### Interpretation

LightGBM remained the primary forecasting model.

CatBoost was highly competitive and achieved a marginally better maximum-temperature RMSE and R², but LightGBM retained the lowest MAE for both targets.

The differences were small, so the comparison does not establish a substantial performance advantage for one model across all metrics.

The selected LightGBM No-ONI models were retained for the subsequent RL forecasting pipeline.

**Output directory:**

`reports/forecasting/controlled_comparison/`

## 3. Forecast Error Analysis

Forecast errors were examined across different temporal and geographical groupings.

The analysis covered:

- Monthly forecasting errors.
- Seasonal forecasting errors.
- City-level errors.
- City-month errors.
- Yearly errors.

### Important findings

Maximum-temperature prediction errors were generally higher during the warmer and wetter parts of the year.

The largest monthly maximum-temperature MAE values included:

| Month | MAE |
|---|---:|
| June | 1.2579 |
| April | 1.1610 |
| August | 1.1404 |
| May | 1.1448 |
| September | 1.1215 |

Maiduguri and Kano were among the cities with the highest maximum-temperature forecasting errors.

The error analysis provides additional context for the forecasting limitations and the geographical variation that the subsequent monitoring-allocation policy must handle.

**Output directory:**

`reports/forecasting/error_analysis/`

## 4. Generating Forecasts for Reinforcement Learning

After the forecasting-model comparison, the selected LightGBM models were used to generate forecasts for the RL environment.

Three forecast datasets were generated:

| Dataset | Rows | Period |
|---|---:|---|
| Training out-of-sample forecasts | 35,784 | 2015–2021 |
| Validation forecasts | 10,220 | 2022–2023 |
| Test forecasts | 10,234 | 2024–2025 |

Training forecasts were generated through expanding-window fitting.

The validation forecasts were generated using the final selected forecasting models.

The test forecasts were generated and saved but were not used in RL training, policy selection or validation.

Actual next-day temperatures were retained for reward calculation after each simulated allocation decision. They were not exposed to the agent as observation features.

**Notebook:** `09_forecast_generation.ipynb`

**Output directory:**

`reports/forecasting/rl_forecasts/`

## 5. Designing the Reinforcement Learning Environment

The project then moved from forecasting into its main research contribution: adaptive allocation of limited urban heat-monitoring resources.

A custom Gymnasium environment was implemented for 14 Nigerian cities:

- Lagos
- Ibadan
- Abeokuta
- Osogbo
- Ile-Ife
- Enugu
- Onitsha
- Port Harcourt
- Benin City
- Abuja
- Jos
- Kano
- Kaduna
- Maiduguri

### Allocation setup

The simulation uses a fixed daily monitoring budget of seven units.

This is an experimental assumption rather than a measured real-world monitoring budget.

The agent produces continuous allocation priorities for all 14 cities. Largest-remainder apportionment converts these priorities into integer allocations summing to exactly seven units.

### Observation design

The observation includes:

- Forecast next-day mean temperature.
- Forecast next-day maximum temperature.
- City-specific P90 temperature threshold.
- Forecast-derived heat risk.
- Previous-day allocation.

City-specific thresholds are calculated from training out-of-sample data and kept fixed during validation.

### Reward design

The heat-risk calculation is:

`risk = clip((temperature - (training_city_P90 - 3°C)) / 6°C, 0, 1)`

The diminishing-return coverage function is:

`coverage = 1 - exp(-allocation / 1.5)`

The reward represents risk-weighted monitoring coverage across the cities.

Actual next-day temperature is used only after the allocation decision to calculate the reward.

**Notebook:** `10_rl_environment_design.ipynb`

## 6. Baseline Allocation Policies

Two baseline policies were implemented:

1. Uniform allocation.
2. Forecast-risk heuristic allocation.

The heuristic assigns monitoring units to the seven cities with the highest forecast risk.

### Validation results

| Policy | Mean reward | Reward SD | Mean allocation Gini |
|---|---:|---:|---:|
| Forecast-risk heuristic | 0.276033 | 0.183983 | 0.500000 |
| Uniform | 0.188737 | 0.155363 | 0.500000 |

Both policies were evaluated across the same 730 validation days.

The forecast-risk heuristic achieved approximately 46.2% higher mean reward than uniform allocation.

This established a non-learning reference point for evaluating the PPO agent.

## 7. PPO Agent Training

A PPO agent was implemented using Stable-Baselines3.

### Training configuration

| Parameter | Value |
|---|---|
| Algorithm | PPO |
| Training timesteps | 150,000 |
| Training data | 2015–2021 OOS forecasts |
| Episode length | 30 days |
| Learning rate | 0.0003 |
| Rollout steps | 1,024 |
| Batch size | 256 |
| Epochs | 10 |
| Gamma | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Policy/value network | [128, 128] |
| Seed | 42 |

The agent was trained using training out-of-sample forecasts only.

The saved model is:

`reports/rl/models/ppo_heat_monitoring.zip`

**Notebook:** `11_ppo_training_validation.ipynb`

## 8. PPO Validation Against Baselines

The trained PPO policy was evaluated on the 2022–2023 validation period.

| Policy | Mean reward | Reward SD | Allocation Gini |
|---|---:|---:|---:|
| PPO | 0.317020 | 0.227918 | 0.683254 |
| Forecast-risk heuristic | 0.276033 | 0.183983 | 0.500000 |
| Uniform | 0.188737 | 0.155363 | 0.500000 |

### Main result

PPO achieved an absolute mean-reward improvement of 0.040986 over the forecast-risk heuristic.

This represents approximately 14.85% relative improvement.

PPO also achieved approximately 67.99% higher mean reward than uniform allocation.

PPO is therefore the leading policy in the initial validation experiment.

However, the higher allocation Gini and reward variability indicate that PPO makes more concentrated and variable allocation decisions. This requires further investigation.

The result is preliminary because only one training seed has been evaluated.

## 9. Current Progress Status

| Component | Status |
|---|---|
| Corrected LightGBM forecasting | Completed |
| ONI ablation | Completed |
| Alternative forecasting models | Completed |
| Controlled model comparison | Completed |
| Forecast error analysis | Completed |
| RL forecast generation | Completed |
| RL environment design | Completed |
| Baseline policy evaluation | Completed |
| PPO training | Completed |
| Initial PPO validation | Completed |
| Multi-seed robustness | Pending |
| Budget sensitivity | Pending |
| Reward sensitivity | Pending |
| City allocation analysis | Pending |
| Policy stability analysis | Pending |
| Final test evaluation | Pending |

## 10. Next Work: Robustness and Sensitivity

The next notebook is:

`12_rl_robustness_sensitivity.ipynb`

It has been prepared but has **not yet been executed**.

Planned experiments:

1. Evaluate PPO across seeds 7, 21, 42, 84 and 123.
2. Examine policy performance under budgets of 5, 7 and 10 units.
3. Examine sensitivity to alternative reward-function parameters.
4. Analyse allocation distribution across the 14 cities.
5. Measure daily allocation changes and policy stability.

The budget experiments evaluate transfer of the existing policy and should not be described as independently trained policies for each budget.

The reward sensitivity experiments are post-hoc rescoring experiments, not PPO retraining under each alternative reward.

The final 2024–2025 test period will remain separate until policy selection and robustness analysis are complete.

## 11. Research Integrity and Limitations

- The seven-unit monitoring budget is a simulation assumption.
- The reward measures simulated risk-weighted monitoring coverage, not actual temperature reduction.
- The experiment does not establish direct public-health improvements.
- ERA5 has approximately 25 km resolution and does not provide street-level sensor observations.
- 2m air temperature is not land-surface temperature.
- The initial PPO result is based on one random seed.
- The final test period has not been used for policy selection.
- Small differences in model metrics should not be overstated.

---

## Day 2 Summary

Day 2 continued from the corrected LightGBM forecasting results established on Day 1.

The work progressed through controlled comparisons with alternative forecasting models, forecasting error analysis, out-of-sample forecast generation, the design of a reinforcement-learning environment, baseline policy evaluation and initial PPO training.

The initial PPO agent achieved the highest validation reward among the three evaluated policies.

The next stage is to investigate whether this improvement is robust across random seeds, budget settings and reward-function assumptions before conducting final test evaluation.

**Next notebook:** `12_rl_robustness_sensitivity.ipynb`

**Notebook 12 status: Prepared — Not yet executed.**
