# NUHI Reports Audit — 2026-12-12 (thorough check)

Scope: every artifact under `nuhi/reports/` (244 files, 88.1 MB), the
duplicate outer package `../reports/research_results_package/`, and the
numeric claims in `README.md` / paper plans. Headline metrics were
**recomputed from raw prediction CSVs**, not taken from summary files.

## Verified consistent (recomputed, exact)

| Check | Result |
|---|---|
| LSTM validation MAE (mean/max) | recomputed 0.557480 / 0.963079 = stored metrics (diff < 3e-8) |
| LSTM test MAE (mean/max) | recomputed 0.573169 / 0.958775 = stored metrics (diff < 1e-7) |
| Ensemble test MAE (mean/max) | recomputed **0.5542 / 0.9494 °C**; RMSE 0.7212 / 1.2696 °C — matches README and Paper 1 plan text |
| LightGBM corrected validation MAE | recomputed 0.536621 / 0.974814 = `lightgbm_summary.json` exactly |
| P90 thresholds (`rl/city_heat_thresholds_train_p90.csv`) | recomputed q90 of train-OOS actual max per city: **max diff 0.0** for all 14 cities |
| Split audit | train 61,348 rows (targets 2010-01-02…2021-12-31), validation 10,220 (730×14), test 10,234 (731×14), 0 missing targets |
| RL final test (package) | Fairness-aware PPO mean reward 0.292174 > Original PPO 0.283298 > Forecast-risk 0.265811 > Uniform 0.192099 (731 days) |
| Closed-loop JEV summary | Shielded: post-cap violations 0, min city units **182** (= floor F(731)=⌊0.5·7·731/14⌋), intervention rate 35.4%; unshielded min 4 / max 915 units — consistent with the JEV story |
| Threshold/JEV artifacts | `jev_final_validation.json`: budget+cap pass, 56/56 city-policy pairs meet period floor, 584 intervention days |

## Issues found and fixed in this audit

1. **Outer results package was a stale subset.** 
   `../reports/research_results_package/` (outside the nuhi repo) had only
   6 of 11 files and an older `policy_sensitivity_summary.csv` (missing the
   Budget-transfer experiment). **Synced from `nuhi/reports/research_results_package/`** — all 11 files now byte-identical (SHA-256 checked).
   The inner package is the canonical copy.
2. **Missing baseline row.** `forecasting_results.csv` had no
   mean-temperature Persistence row, although
   `forecasting/baseline_validation_summary.json` reports it
   (MAE 0.648079, RMSE 0.859581, R² 0.893658, bias −0.000804, validation).
   Row added to the inner package file before syncing.
3. **Duplicate ensemble test files are identical, not divergent.**
   `lstm_lightgbm_ensemble_test_predictions.csv` and
   `..._trainfit.csv` are byte-identical (SHA-256 `603dfcec1943…`, 1,835,487
   bytes). Harmless, but the plain file is redundant; the bundle prefers
   the trainfit name. Left in place to avoid breaking references.
4. **Stale narrative reports.** `TECHNICAL_AUDIT_2026-12-12.md` describes the
   pre-repair state (scaler absent, dataset absent, silent fallbacks).
   It is a dated snapshot and has been banner-marked as superseded;
   `NUHI_REPAIR_FINAL_REPORT.md` is the current status document.

## Caveats noted (no change made)

- **Paper 2 benchmark artifact is tiny**: `artifacts/paper2_benchmark/`
  covers a single verified run id (7) with 2–6 runs per config. The 100%
  grounding/faithfulness figures for the governed configs should be
  presented with their n.
- **Package `forecasting_results.csv` “LightGBM with ONI” validation MAE**
  (0.536621) matches the *corrected* summary — that model’s 88-feature
  schema includes ONI columns which live inference sets to missing/causal
  values. The without-ONI ablation (0.535655) is the cleaner comparator;
  both are reported in the package.
- **RL model zoo**: 10 PPO zips in `reports/rl/models/` (base, fairness-aware,
  and 4 seeds × aligned-v2). All load; the simulator defaults to
  `ppo_heat_monitoring_fairness_aware`.
- **Split-definition nuance**: `forecast_split_audit.csv` “train” spans
  2010–2021 (refit-inclusive, 61,348 rows), while the LSTM notebook’s
  internal train is 2010–2019 (51,114 rows). Both are documented in their
  respective summaries; not an inconsistency.

## New artifacts added after the original audit

- `forecasting/lstm_benchmark/lstm_live_scaler.json` — restored scaler
  (validation reproduction MAE ≈ 0.00006 °C vs stored predictions).
- `forecasting/calibration/conformal_calibration.json` — per-city conformal
  intervals, Platt heatwave calibration, disagreement thresholds.
- `forecasting/multiday/` — direct h=2–7 LightGBM models + summary
  (validation MAE h7: 0.763 °C mean / 1.206 °C max vs persistence
  1.003 / 1.619 °C).
- `data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv` — rebuilt
  historical dataset (81,816 rows); generated local artifact, rebuildable
  via `scripts/build_era5_daily_from_archive.py`.

## Verdict

The research reports hold up under recomputation: every headline number
in README/paper plans (ensemble test MAE/RMSE, LightGBM validation MAE,
RL final-test rewards, JEV floor 182, thresholds) reproduces exactly from
the underlying CSVs. The only defects were packaging staleness (now
synced) and narrative reports lagging the code (now updated).
