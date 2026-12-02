# NUHI Paper 1 — Verified 2024–2025 Benchmark & Statistical Evaluation

- **Canonical Test Predictions:** `reports\forecasting\lstm_benchmark\lstm_lightgbm_ensemble_test_predictions_trainfit.csv` (730 days × 14 cities = 10,220 observations)
- **Extreme-Heat Thresholds:** `reports\rl\city_heat_thresholds_train_p90.csv` (strictly training-fitted 90th percentile)
- **Bootstrap Protocol:** Moving-Block Bootstrap (7-day blocks, 2,000 resamples across synchronized 14-city daily vectors)

## Table 1: Overall Next-Day T_max Performance & Block-Bootstrap Significance

| Model | MAE_C | MAE_95CI | RMSE_C | RMSE_95CI | Bias_MBE_C | R2 | Delta_RMSE_vs_Ens | BlockBoot_p_vs_Ens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Persistence (24h Lag) | 1.232 | [1.1549, 1.3193] | 1.6939 | [1.5841, 1.8130] | -0.0007 | 0.7813 | +0.4236 | 0.0000 |
| LightGBM (No-ONI Corrected) | 0.9736 | [0.9258, 1.0294] | 1.2944 | [1.2274, 1.3664] | -0.1086 | 0.8723 | +0.0242 | 0.0000 |
| PyTorch LSTM (2010-2021 Refit) | 0.9593 | [0.9133, 1.0136] | 1.2842 | [1.2202, 1.3555] | 0.0284 | 0.8743 | +0.0140 | 0.0000 |
| 50/50 LightGBM + LSTM Ensemble | 0.9501 | [0.9025, 1.0048] | 1.2703 | [1.2047, 1.3429] | -0.0401 | 0.877 | Ref (0.0000) | - |

## Table 2: Extreme-Heat Tail (T_max >= Train P90) & Operational Alert Skill

| Model | Extreme_Days | Tail_MAE_C | Tail_RMSE_C | Precision | Recall_HitRate | F1_Score | False_Alarm_Ratio | CSI_ThreatScore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Persistence (24h Lag) | 1979 | 0.9418 | 1.2333 | 0.7146 | 0.716 | 0.7153 | 0.2854 | 0.5568 |
| LightGBM (No-ONI Corrected) | 1979 | 0.9175 | 1.1653 | 0.8141 | 0.664 | 0.7314 | 0.1859 | 0.5766 |
| PyTorch LSTM (2010-2021 Refit) | 1979 | 0.8767 | 1.1458 | 0.7828 | 0.6973 | 0.7376 | 0.2172 | 0.5843 |
| 50/50 LightGBM + LSTM Ensemble | 1979 | 0.8822 | 1.1355 | 0.8024 | 0.6892 | 0.7415 | 0.1976 | 0.5892 |

## Table 3: Per-City Generalization Across Nigeria's 14 Cities (50/50 Ensemble)

| City | Zone | Train_P90_Thresh_C | Test_P90_Days | LGBM_RMSE_C | LSTM_RMSE_C | Ensemble_MAE_C | Ensemble_RMSE_C | Ensemble_P90_F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abeokuta | Tropical Rainforest & Coastal (South) | 35.8 | 161 | 1.1715 | 1.1463 | 0.8557 | 1.14 | 0.7285 |
| abuja | Guinea Savanna & Plateau (Central) | 35.85 | 150 | 1.2449 | 1.2432 | 0.9377 | 1.2231 | 0.7388 |
| benin_city | Tropical Rainforest & Coastal (South) | 33.8 | 119 | 1.2023 | 1.2103 | 0.907 | 1.1864 | 0.7586 |
| enugu | Tropical Rainforest & Coastal (South) | 36.6 | 126 | 1.4683 | 1.4979 | 1.0947 | 1.4618 | 0.6296 |
| ibadan | Tropical Rainforest & Coastal (South) | 35.3 | 146 | 1.2042 | 1.2 | 0.8939 | 1.1842 | 0.7483 |
| ile_ife | Tropical Rainforest & Coastal (South) | 35.2 | 160 | 1.3139 | 1.2949 | 0.9811 | 1.2886 | 0.777 |
| jos | Guinea Savanna & Plateau (Central) | 31.2 | 141 | 1.3041 | 1.2651 | 0.9612 | 1.2682 | 0.9053 |
| kaduna | Guinea Savanna & Plateau (Central) | 35.8 | 129 | 1.3197 | 1.2874 | 0.9703 | 1.2857 | 0.8346 |
| kano | Sahel / Sudan Savanna (North) | 38.85 | 116 | 1.5079 | 1.4774 | 1.0796 | 1.4718 | 0.8106 |
| lagos | Tropical Rainforest & Coastal (South) | 30.9 | 208 | 0.695 | 0.7033 | 0.5359 | 0.6843 | 0.7005 |
| maiduguri | Sahel / Sudan Savanna (North) | 40.1 | 97 | 1.4564 | 1.4253 | 1.0399 | 1.4172 | 0.7432 |
| onitsha | Tropical Rainforest & Coastal (South) | 36.6 | 131 | 1.5278 | 1.5032 | 1.1479 | 1.4959 | 0.5974 |
| osogbo | Tropical Rainforest & Coastal (South) | 35.6 | 164 | 1.3482 | 1.3447 | 1.0115 | 1.3284 | 0.7075 |
| port_harcourt | Tropical Rainforest & Coastal (South) | 33.3 | 131 | 1.1336 | 1.1702 | 0.8845 | 1.1313 | 0.6753 |
