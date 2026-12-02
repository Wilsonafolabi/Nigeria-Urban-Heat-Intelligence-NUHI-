import json
from pathlib import Path

out = Path(r"C:\Users\Administrator\Desktop\Nigeria Urban Heat Intelligence project\nuhi\notebook\15_final_test_evaluation.ipynb")

def md(s):
    return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}

def code(s):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.splitlines(keepends=True)}

cells = [
md("""# Notebook 15 — Final Held-Out Test Evaluation (2024–2025)

## Locked policy selection
- Primary: fairness-aware PPO selected using 2022–2023 validation.
- Comparator: original PPO.
- Baselines: forecast-risk heuristic and uniform allocation.
- Final test: 2024–2025 only.
- No training, tuning, threshold fitting, or policy selection on test data.

All four policies are evaluated using the original risk-weighted coverage reward:
`sum(actual_risk * coverage) / sum(actual_risk)`.

The daily monitoring budget remains a simulation assumption: seven units across fourteen cities.
"""),
code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

SEED = 42
BUDGET = 7
N = 14
SCALE = 1.5

ROOT = Path.cwd()
if not (ROOT / 'reports').exists() and (ROOT.parent / 'reports').exists():
    ROOT = ROOT.parent

FD = ROOT / 'reports/forecasting/rl_forecasts'
RL = ROOT / 'reports/rl'
MODELS = RL / 'models'
OUT = RL / 'final_test'
OUT.mkdir(parents=True, exist_ok=True)

train_raw = pd.read_csv(FD / 'train_oos_forecasts_2015_2021.csv', parse_dates=['forecast_date'])
test_raw = pd.read_csv(FD / 'test_forecasts_2024_2025.csv', parse_dates=['forecast_date'])

def pick(df, opts):
    for x in opts:
        if x in df.columns:
            return x
    raise KeyError(f'Missing {opts}; available columns: {list(df.columns)}')

D = pick(train_raw, ['forecast_date', 'date'])
C = pick(train_raw, ['city_key'])
PM = pick(train_raw, ['predicted_temperature_2m_mean_next_day','prediction_temperature_2m_mean_next_day','pred_temperature_2m_mean_next_day','predicted_mean'])
PX = pick(train_raw, ['predicted_temperature_2m_max_next_day','prediction_temperature_2m_max_next_day','pred_temperature_2m_max_next_day','predicted_max'])
AX = pick(train_raw, ['target_temperature_2m_max_next_day','actual_temperature_2m_max_next_day','temperature_2m_max_next_day'])

def prep(df):
    return pd.DataFrame({
        'date': pd.to_datetime(df[D]),
        'city': df[C].astype(str),
        'pm': pd.to_numeric(df[PM]),
        'px': pd.to_numeric(df[PX]),
        'ax': pd.to_numeric(df[AX])
    }).sort_values(['date','city']).reset_index(drop=True)

train = prep(train_raw)
test = prep(test_raw)
cities = sorted(train.city.unique())

assert len(cities) == N
assert set(test.city.unique()) == set(cities)
assert train.groupby('date').size().eq(N).all()
assert test.groupby('date').size().eq(N).all()
assert test[['pm','px','ax']].notna().all().all()

# Thresholds and normalization are fitted on training OOS only.
threshold = train.groupby('city').ax.quantile(.90).reindex(cities)

def add_risk(df):
    z = df.copy()
    z['thr'] = z.city.map(threshold)
    z['fr'] = np.clip((z.px - (z.thr - 3)) / 6, 0, 1)
    z['ar'] = np.clip((z.ax - (z.thr - 3)) / 6, 0, 1)
    return z.sort_values(['date','city']).reset_index(drop=True)

test = add_risk(test)

MM, MS = train.pm.mean(), train.pm.std() or 1
XM, XS = train.px.mean(), train.px.std() or 1
TM, TS = threshold.mean(), threshold.std() or 1

print('Test rows:', len(test))
print('Test dates:', test.date.min(), 'to', test.date.max())
print('Test days:', test.date.nunique())
print('Cities:', cities)
print('Training-only thresholds and normalization loaded.')
"""),
code("""def allocate(action):
    s = np.maximum(np.nan_to_num(np.asarray(action, dtype=float).reshape(-1)), 0) + 1e-8
    if len(s) != N:
        raise ValueError('Action must have 14 values')
    q = s / s.sum() * BUDGET
    a = np.floor(q).astype(int)
    r = BUDGET - a.sum()
    if r:
        a[np.argsort(-(q-a), kind='stable')[:r]] += 1
    assert a.sum() == BUDGET
    return a

def reward(a, risk):
    cov = 1 - np.exp(-np.asarray(a, dtype=float) / SCALE)
    r = np.asarray(risk, dtype=float)
    return float(np.dot(r, cov) / r.sum()) if r.sum() > 1e-12 else 0.0

def gini(x):
    x = np.sort(np.maximum(np.asarray(x, dtype=float), 0))
    return 0.0 if x.sum() == 0 else float(
        2*np.sum(np.arange(1,len(x)+1)*x)/(len(x)*x.sum())-(len(x)+1)/len(x)
    )

def uniform(i):
    a = np.zeros(N, dtype=int)
    a[(np.arange(BUDGET) + i*BUDGET) % N] = 1
    return a

def heuristic(frame):
    a = np.zeros(N, dtype=int)
    a[np.argsort(-frame.fr.to_numpy(), kind='stable')[:BUDGET]] = 1
    return a

def observation(frame, previous):
    a = np.column_stack([
        (frame.pm.to_numpy()-MM)/MS,
        (frame.px.to_numpy()-XM)/XS,
        (frame.thr.to_numpy()-TM)/TS,
        frame.fr.to_numpy(),
        previous/BUDGET
    ]).astype(np.float32).ravel()
    return np.clip(a, -10, 10)

baseline_path = MODELS / 'ppo_heat_monitoring.zip'
fair_path = MODELS / 'ppo_heat_monitoring_fairness_aware.zip'
assert baseline_path.exists(), f'Missing {baseline_path}'
assert fair_path.exists(), f'Missing {fair_path}'

original_model = PPO.load(str(baseline_path), device='auto')
fair_model = PPO.load(str(fair_path), device='auto')

print('Loaded original PPO and fairness-aware PPO.')
print('Neither model is being retrained.')
"""),
code("""# Chronological one-pass evaluation. Actual temperature is used only
# after each action to calculate the evaluation reward.
rows = []
previous = {
    'PPO_original': np.zeros(N, dtype=np.float32),
    'PPO_fairness_aware': np.zeros(N, dtype=np.float32)
}

for day_index, (date, group) in enumerate(test.groupby('date', sort=True)):
    frame = group.set_index('city').reindex(cities).reset_index()
    actual_risk = frame.ar.to_numpy()

    for policy, model in [
        ('PPO_original', original_model),
        ('PPO_fairness_aware', fair_model)
    ]:
        obs = observation(frame, previous[policy])
        action, _ = model.predict(obs, deterministic=True)
        allocation = allocate(action)
        score = reward(allocation, actual_risk)

        rows.append({
            'date': str(pd.Timestamp(date).date()),
            'policy': policy,
            'reward': score,
            'allocation': allocation.tolist(),
            'units': int(allocation.sum())
        })
        previous[policy] = allocation.astype(np.float32)

    for policy, allocation in [
        ('forecast_risk_heuristic', heuristic(frame)),
        ('uniform', uniform(day_index))
    ]:
        rows.append({
            'date': str(pd.Timestamp(date).date()),
            'policy': policy,
            'reward': reward(allocation, actual_risk),
            'allocation': allocation.tolist(),
            'units': int(allocation.sum())
        })

daily = pd.DataFrame(rows)
daily['allocation_gini'] = daily.allocation.map(gini)

expected_days = test.date.nunique()
assert daily.groupby('policy').size().eq(expected_days).all()
assert daily['units'].eq(BUDGET).all()
assert daily.groupby('policy').date.nunique().eq(expected_days).all()

print('Final test decisions reconstructed:', len(daily))
print('Days per policy:', expected_days)
print('All daily budgets verified:', daily.units.eq(BUDGET).all())
"""),
code("""summary = (
    daily.groupby('policy')
    .agg(
        days=('date','nunique'),
        mean_reward=('reward','mean'),
        std_reward=('reward','std'),
        median_reward=('reward','median'),
        min_reward=('reward','min'),
        max_reward=('reward','max'),
        mean_allocation_gini=('allocation_gini','mean'),
        mean_units=('units','mean')
    )
    .reset_index()
    .sort_values('mean_reward', ascending=False)
)

display(summary)

primary = float(summary.loc[summary.policy=='PPO_fairness_aware','mean_reward'].iloc[0])
original = float(summary.loc[summary.policy=='PPO_original','mean_reward'].iloc[0])
heur = float(summary.loc[summary.policy=='forecast_risk_heuristic','mean_reward'].iloc[0])
uniform_score = float(summary.loc[summary.policy=='uniform','mean_reward'].iloc[0])

print('Fairness-aware PPO vs original PPO:',
      f'{(primary/original-1)*100:.2f}%')
print('Fairness-aware PPO vs heuristic:',
      f'{(primary/heur-1)*100:.2f}%')
print('Fairness-aware PPO vs uniform:',
      f'{(primary/uniform_score-1)*100:.2f}%')
"""),
code("""# Paired daily bootstrap confidence intervals for mean reward differences.
# Resample dates, preserving the four policies' paired daily outcomes.
wide = daily.pivot(index='date', columns='policy', values='reward').sort_index()
rng = np.random.default_rng(SEED)
B = 5000
comparisons = [
    ('PPO_fairness_aware','PPO_original'),
    ('PPO_fairness_aware','forecast_risk_heuristic'),
    ('PPO_fairness_aware','uniform')
]

ci_rows = []
n_days = len(wide)

for left, right in comparisons:
    differences = (wide[left] - wide[right]).to_numpy()
    sampled = rng.integers(0, n_days, size=(B, n_days))
    boot_means = differences[sampled].mean(axis=1)
    ci_rows.append({
        'comparison': f'{left} minus {right}',
        'mean_daily_difference': float(differences.mean()),
        'ci_2_5_pct': float(np.quantile(boot_means, .025)),
        'ci_97_5_pct': float(np.quantile(boot_means, .975)),
        'fraction_days_left_better': float(np.mean(differences > 0))
    })

bootstrap = pd.DataFrame(ci_rows)
display(bootstrap)
"""),
code("""# City-level allocation and risk-weighted coverage.
city_rows = []

for policy, group in daily.groupby('policy'):
    allocations = np.stack(group.allocation.map(np.asarray))
    totals = allocations.sum(axis=0)
    zero_days = (allocations == 0).sum(axis=0)

    for j, city in enumerate(cities):
        city_frame = test[test.city == city].sort_values('date')
        risk = city_frame.ar.to_numpy()
        coverage = 1 - np.exp(-allocations[:,j] / SCALE)
        weighted_coverage = (
            float(np.sum(risk*coverage)/np.sum(risk))
            if np.sum(risk) > 1e-12 else 0.0
        )
        city_rows.append({
            'policy': policy,
            'city_key': city,
            'total_units': int(totals[j]),
            'mean_units_per_day': float(allocations[:,j].mean()),
            'zero_allocation_days': int(zero_days[j]),
            'actual_risk_sum': float(risk.sum()),
            'actual_risk_share': float(risk.sum()/test.ar.sum()),
            'risk_weighted_coverage': weighted_coverage
        })

city_diag = pd.DataFrame(city_rows)
display(city_diag[city_diag.policy.isin([
    'PPO_fairness_aware','PPO_original'
])].sort_values(['policy','risk_weighted_coverage']))

daily.to_csv(OUT/'final_test_daily.csv', index=False)
summary.to_csv(OUT/'final_test_summary.csv', index=False)
bootstrap.to_csv(OUT/'final_test_paired_bootstrap.csv', index=False)
city_diag.to_csv(OUT/'final_test_city_diagnostics.csv', index=False)

winner = str(summary.iloc[0].policy)
metadata = {
    'notebook': '15_final_test_evaluation',
    'test_period': '2024-2025',
    'test_days': int(expected_days),
    'test_rows': int(len(test)),
    'test_cities': cities,
    'primary_policy_selected_on_validation': 'PPO_fairness_aware',
    'comparator_policies': [
        'PPO_original','forecast_risk_heuristic','uniform'
    ],
    'test_winner_by_mean_original_reward': winner,
    'daily_budget_units': BUDGET,
    'budget_is_simulation_assumption': True,
    'risk_threshold_source': '2015-2021 training OOS forecasts only',
    'observation_normalization_source': '2015-2021 training OOS forecasts only',
    'reward': 'sum(actual_risk * coverage) / sum(actual_risk)',
    'models_retrained_on_test': False,
    'test_used_for_policy_selection_or_tuning': False,
    'paired_bootstrap_replicates': B,
    'seed': SEED
}
(OUT/'final_test_metadata.json').write_text(
    json.dumps(metadata, indent=2), encoding='utf-8'
)

print(json.dumps(metadata, indent=2))
print('Final test outputs saved to:', OUT)
print('Notebook 15 complete.')
""")
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python (diactricsenv)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {"name":"python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print('Created:', out)
print('Cells:', len(cells))
