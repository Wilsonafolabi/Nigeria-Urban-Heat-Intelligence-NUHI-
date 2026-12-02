import json
from pathlib import Path

out = Path(r"C:\Users\Administrator\Desktop\Nigeria Urban Heat Intelligence project\nuhi\notebook\14_fairness_aware_ppo.ipynb")

def md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    }

def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True)
    }

cells = [
md("""# Notebook 14 — Fairness-Aware PPO for Urban Heat Monitoring

## Research question
Can a fairness-aware PPO policy reduce the number of forecast-high-risk city-days left without monitoring, while retaining the monitoring effectiveness of the original PPO policy?

### Experimental protocol
- Original PPO checkpoint: seed 42, trained in Notebook 11.
- Fairness-aware PPO: newly trained on 2015–2021 training OOS forecasts.
- Validation: chronological 2022–2023 only.
- Test period 2024–2025 is not loaded.
- Daily monitoring budget: 7 units across 14 cities.
- Forecast high-risk threshold: forecast risk >= 0.5.
- Fairness penalty: 0.10 multiplied by the fraction of forecast-high-risk cities receiving zero units.
- Both policies are compared using the ORIGINAL risk-weighted coverage reward.

The penalty and threshold are simulation design choices, not empirically established public-health standards.
"""),

code("""from pathlib import Path
import json, random
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

SEED = 42
BUDGET = 7
N = 14
SCALE = 1.5
EPISODE = 30
TIMESTEPS = 150_000

HIGH_RISK_THRESHOLD = 0.5
FAIRNESS_PENALTY = 0.10

ROOT = Path.cwd()
if not (ROOT / 'reports').exists() and (ROOT.parent / 'reports').exists():
    ROOT = ROOT.parent

FD = ROOT / 'reports/forecasting/rl_forecasts'
OUT = ROOT / 'reports/rl'
MD = OUT / 'models'
DIAG = OUT / 'fairness_aware'
MD.mkdir(parents=True, exist_ok=True)
DIAG.mkdir(parents=True, exist_ok=True)

train_raw = pd.read_csv(
    FD / 'train_oos_forecasts_2015_2021.csv',
    parse_dates=['forecast_date']
)
val_raw = pd.read_csv(
    FD / 'validation_forecasts_2022_2023.csv',
    parse_dates=['forecast_date']
)

def pick(df, opts):
    for x in opts:
        if x in df.columns:
            return x
    raise KeyError(f'Missing {opts}; available={list(df.columns)}')

D = pick(train_raw, ['forecast_date', 'date'])
C = pick(train_raw, ['city_key'])
PM = pick(train_raw, [
    'predicted_temperature_2m_mean_next_day',
    'prediction_temperature_2m_mean_next_day',
    'pred_temperature_2m_mean_next_day',
    'predicted_mean'
])
PX = pick(train_raw, [
    'predicted_temperature_2m_max_next_day',
    'prediction_temperature_2m_max_next_day',
    'pred_temperature_2m_max_next_day',
    'predicted_max'
])
AX = pick(train_raw, [
    'target_temperature_2m_max_next_day',
    'actual_temperature_2m_max_next_day',
    'temperature_2m_max_next_day'
])

def prep(df):
    return pd.DataFrame({
        'date': pd.to_datetime(df[D]),
        'city': df[C].astype(str),
        'pm': pd.to_numeric(df[PM]),
        'px': pd.to_numeric(df[PX]),
        'ax': pd.to_numeric(df[AX])
    }).sort_values(['date', 'city']).reset_index(drop=True)

train = prep(train_raw)
val = prep(val_raw)
cities = sorted(train.city.unique())

assert len(cities) == N
assert set(val.city.unique()) == set(cities)

for frame in (train, val):
    assert frame.groupby('date').city.nunique().eq(N).all()
    assert frame.groupby('date').size().eq(N).all()
    assert frame[['pm', 'px', 'ax']].notna().all().all()

threshold = train.groupby('city').ax.quantile(.90).reindex(cities)

def add_risk(df):
    z = df.copy()
    z['thr'] = z.city.map(threshold)
    z['fr'] = np.clip((z.px - (z.thr - 3)) / 6, 0, 1)
    z['ar'] = np.clip((z.ax - (z.thr - 3)) / 6, 0, 1)
    return z.sort_values(['date', 'city']).reset_index(drop=True)

train = add_risk(train)
val = add_risk(val)

MM, MS = train.pm.mean(), train.pm.std() or 1
XM, XS = train.px.mean(), train.px.std() or 1
TM, TS = threshold.mean(), threshold.std() or 1

print('Training rows:', len(train))
print('Validation rows:', len(val))
print('Cities:', cities)
print('Validation days:', val.date.nunique())
print('Test data loaded: False')
"""),

code("""def allocate(action):
    s = np.maximum(
        np.nan_to_num(np.asarray(action, dtype=float).reshape(-1)), 0
    ) + 1e-8
    if len(s) != N:
        raise ValueError('Action must have 14 values')
    q = s / s.sum() * BUDGET
    a = np.floor(q).astype(int)
    r = BUDGET - a.sum()
    if r:
        a[np.argsort(-(q - a), kind='stable')[:r]] += 1
    assert a.sum() == BUDGET
    return a

def reward(a, risk):
    cov = 1 - np.exp(-np.asarray(a, dtype=float) / SCALE)
    r = np.asarray(risk, dtype=float)
    return float(np.dot(r, cov) / r.sum()) if r.sum() > 1e-12 else 0.0

def fairness_penalty(a, forecast_risk):
    risk = np.asarray(forecast_risk, dtype=float)
    high = risk >= HIGH_RISK_THRESHOLD
    if not high.any():
        return 0.0, 0, 0
    unserved = high & (np.asarray(a) == 0)
    return (
        FAIRNESS_PENALTY * float(unserved.sum() / high.sum()),
        int(high.sum()),
        int(unserved.sum())
    )

class HeatEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, panel, episode=EPISODE):
        super().__init__()
        self.days = list(panel.date.drop_duplicates())
        self.episode = episode
        self.frames = {
            d: panel[panel.date == d].set_index('city').reindex(cities).reset_index()
            for d in self.days
        }
        self.action_space = spaces.Box(0, 1, shape=(N,), dtype=np.float32)
        self.observation_space = spaces.Box(-10, 10, shape=(N * 5,), dtype=np.float32)

    def obs(self):
        f = self.frames[self.days[self.i]]
        a = np.column_stack([
            (f.pm.to_numpy() - MM) / MS,
            (f.px.to_numpy() - XM) / XS,
            (f.thr.to_numpy() - TM) / TS,
            f.fr.to_numpy(),
            self.prev / BUDGET
        ]).astype(np.float32).ravel()
        return np.clip(a, -10, 10)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.i = int(options.get('start_index', self.np_random.integers(len(self.days))))
        self.end = min(
            len(self.days),
            self.i + int(options.get('episode_length', self.episode))
        )
        self.prev = np.zeros(N, dtype=np.float32)
        return self.obs(), {}

    def step(self, action):
        f = self.frames[self.days[self.i]]
        a = allocate(action)
        original = reward(a, f.ar.to_numpy())
        penalty, high_count, unserved_count = fairness_penalty(a, f.fr.to_numpy())
        info = {
            'date': str(pd.Timestamp(self.days[self.i]).date()),
            'allocation': a.tolist(),
            'units': int(a.sum()),
            'original_reward': original,
            'fairness_penalty': penalty,
            'high_risk_cities': high_count,
            'high_risk_unserved': unserved_count
        }
        self.prev = a.astype(np.float32)
        self.i += 1
        done = self.i >= self.end
        obs = self.obs() if not done else np.zeros(N * 5, dtype=np.float32)
        return obs, original, done, False, info

class FairnessHeatEnv(HeatEnv):
    def step(self, action):
        f = self.frames[self.days[self.i]]
        a = allocate(action)
        original = reward(a, f.ar.to_numpy())
        penalty, high_count, unserved_count = fairness_penalty(a, f.fr.to_numpy())
        adjusted = original - penalty

        info = {
            'date': str(pd.Timestamp(self.days[self.i]).date()),
            'allocation': a.tolist(),
            'units': int(a.sum()),
            'original_reward': original,
            'fairness_penalty': penalty,
            'adjusted_reward': adjusted,
            'high_risk_cities': high_count,
            'high_risk_unserved': unserved_count
        }

        self.prev = a.astype(np.float32)
        self.i += 1
        done = self.i >= self.end
        obs = self.obs() if not done else np.zeros(N * 5, dtype=np.float32)
        return obs, adjusted, done, False, info

# Verify both environments use the same observation and allocation protocol.
base_env = HeatEnv(train)
fair_env = FairnessHeatEnv(train)

o1, _ = base_env.reset(seed=SEED, options={'start_index': 0, 'episode_length': 3})
o2, _ = fair_env.reset(seed=SEED, options={'start_index': 0, 'episode_length': 3})
assert np.allclose(o1, o2)
assert base_env.observation_space.shape == fair_env.observation_space.shape == (N * 5,)

for env in (base_env, fair_env):
    obs, _ = env.reset(seed=SEED, options={'start_index': 0, 'episode_length': 3})
    for _ in range(3):
        obs, r, done, _, info = env.step(env.action_space.sample())
        assert info['units'] == BUDGET
        assert len(info['allocation']) == N

print('Both environments passed smoke tests.')
"""),

code("""# Load the original Notebook 11 checkpoint.
baseline_path = MD / 'ppo_heat_monitoring.zip'
assert baseline_path.exists(), f'Missing original checkpoint: {baseline_path}'

baseline_model = PPO.load(str(baseline_path), device='auto')
print('Loaded original PPO:', baseline_path)

# Train fairness-aware PPO on training OOS forecasts only.
random.seed(SEED)
np.random.seed(SEED)

vec = DummyVecEnv([lambda: Monitor(FairnessHeatEnv(train))])

fair_model = PPO(
    'MlpPolicy',
    vec,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=256,
    n_epochs=10,
    gamma=.99,
    gae_lambda=.95,
    clip_range=.2,
    ent_coef=.01,
    vf_coef=.5,
    policy_kwargs={'net_arch': {'pi': [128, 128], 'vf': [128, 128]}},
    seed=SEED,
    verbose=1,
    device='auto'
)

print('Training device:', fair_model.device)
fair_model.learn(total_timesteps=TIMESTEPS, progress_bar=False)

fair_checkpoint = MD / 'ppo_heat_monitoring_fairness_aware'
fair_model.save(str(fair_checkpoint))
print('Saved fairness-aware PPO:', str(fair_checkpoint) + '.zip')
"""),

code("""def evaluate_model(model, panel, policy_name, fairness_training=False):
    env_class = FairnessHeatEnv if fairness_training else HeatEnv
    env = env_class(panel, episode=len(panel.date.unique()))
    obs, _ = env.reset(
        seed=SEED,
        options={'start_index': 0, 'episode_length': len(env.days)}
    )
    rows = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, env_reward, done, _, info = env.step(action)

        # Always preserve the original task reward for policy comparison.
        original = info['original_reward']
        penalty = info['fairness_penalty']

        rows.append({
            'date': info['date'],
            'policy': policy_name,
            'reward': original,
            'fairness_penalty': penalty,
            'adjusted_reward': original - penalty,
            'allocation': info['allocation'],
            'units': info['units'],
            'high_risk_cities': info['high_risk_cities'],
            'high_risk_unserved': info['high_risk_unserved']
        })

        if done:
            break

    return rows

baseline_rows = evaluate_model(
    baseline_model, val, 'PPO_original', fairness_training=False
)
fair_rows = evaluate_model(
    fair_model, val, 'PPO_fairness_aware', fairness_training=True
)

assert len(baseline_rows) == len(fair_rows) == 730
assert all(x['units'] == BUDGET for x in baseline_rows + fair_rows)

print('Original PPO validation reward:',
      np.mean([x['reward'] for x in baseline_rows]))
print('Fairness-aware PPO validation reward:',
      np.mean([x['reward'] for x in fair_rows]))
print('Fairness-aware PPO high-risk zero allocations:',
      sum(x['high_risk_unserved'] for x in fair_rows))
"""),

code("""def uniform(i):
    a = np.zeros(N, dtype=int)
    a[(np.arange(BUDGET) + i * BUDGET) % N] = 1
    return a

def heuristic(f):
    a = np.zeros(N, dtype=int)
    a[np.argsort(-f.fr.to_numpy(), kind='stable')[:BUDGET]] = 1
    return a

def gini(x):
    x = np.sort(np.maximum(np.asarray(x, dtype=float), 0))
    return (
        0.0 if x.sum() == 0 else
        float(2 * np.sum(np.arange(1, len(x) + 1) * x) /
              (len(x) * x.sum()) - (len(x) + 1) / len(x))
    )

baseline_rows.extend(fair_rows)
other_rows = []

for i, (date, group) in enumerate(val.groupby('date', sort=True)):
    f = group.set_index('city').reindex(cities).reset_index()

    for name, allocation in [
        ('uniform', uniform(i)),
        ('forecast_risk_heuristic', heuristic(f))
    ]:
        penalty, high_count, unserved_count = fairness_penalty(
            allocation, f.fr.to_numpy()
        )
        original = reward(allocation, f.ar.to_numpy())

        other_rows.append({
            'date': str(pd.Timestamp(date).date()),
            'policy': name,
            'reward': original,
            'fairness_penalty': penalty,
            'adjusted_reward': original - penalty,
            'allocation': allocation.tolist(),
            'units': int(allocation.sum()),
            'high_risk_cities': high_count,
            'high_risk_unserved': unserved_count
        })

daily = pd.DataFrame(baseline_rows + other_rows)
daily['allocation_gini'] = daily.allocation.map(gini)

assert daily.groupby('policy').size().eq(730).all()
assert daily['units'].eq(BUDGET).all()

summary = (
    daily.groupby('policy')
    .agg(
        days=('date', 'nunique'),
        mean_original_reward=('reward', 'mean'),
        std_original_reward=('reward', 'std'),
        mean_adjusted_reward=('adjusted_reward', 'mean'),
        mean_fairness_penalty=('fairness_penalty', 'mean'),
        high_risk_zero_allocation_events=('high_risk_unserved', 'sum'),
        mean_high_risk_cities=('high_risk_cities', 'mean'),
        mean_allocation_gini=('allocation_gini', 'mean'),
        mean_units=('units', 'mean')
    )
    .reset_index()
    .sort_values('mean_original_reward', ascending=False)
)

display(summary)
"""),

code("""# City-level allocation and coverage diagnostics.
city_rows = []

for policy, group in daily.groupby('policy'):
    allocations = np.stack(group.allocation.map(np.asarray))
    totals = allocations.sum(axis=0)
    mean_units = allocations.mean(axis=0)
    zero_days = (allocations == 0).sum(axis=0)

    policy_coverage = []
    policy_risk = []

    for city_index, city in enumerate(cities):
        city_panel = val[val.city == city].sort_values('date')
        actual_risk = city_panel.ar.to_numpy()
        forecast_risk = city_panel.fr.to_numpy()
        allocation = allocations[:, city_index]

        coverage = 1 - np.exp(-allocation / SCALE)
        risk_weighted_coverage = (
            float(np.sum(actual_risk * coverage) / np.sum(actual_risk))
            if np.sum(actual_risk) > 1e-12 else 0.0
        )

        high_risk_days = forecast_risk >= HIGH_RISK_THRESHOLD
        high_risk_zero_days = int(
            np.sum(high_risk_days & (allocation == 0))
        )

        city_rows.append({
            'policy': policy,
            'city_key': city,
            'total_units': int(totals[city_index]),
            'mean_units_per_day': float(mean_units[city_index]),
            'zero_allocation_days': int(zero_days[city_index]),
            'actual_risk_sum': float(actual_risk.sum()),
            'actual_risk_share': float(actual_risk.sum() / val.ar.sum()),
            'forecast_high_risk_days': int(high_risk_days.sum()),
            'high_risk_zero_allocation_days': high_risk_zero_days,
            'risk_weighted_coverage': risk_weighted_coverage
        })

city_diag = pd.DataFrame(city_rows)

display(
    city_diag[city_diag.policy.isin([
        'PPO_original', 'PPO_fairness_aware'
    ])].sort_values(['policy', 'risk_weighted_coverage'])
)

# Compact policy comparison: worst-city coverage and allocation inequality.
ppo_city = city_diag[
    city_diag.policy.isin(['PPO_original', 'PPO_fairness_aware'])
]

fairness_summary = (
    ppo_city.groupby('policy')
    .agg(
        worst_city_coverage=('risk_weighted_coverage', 'min'),
        median_city_coverage=('risk_weighted_coverage', 'median'),
        mean_city_coverage=('risk_weighted_coverage', 'mean'),
        worst_city_zero_days=('zero_allocation_days', 'max'),
        total_high_risk_zero_days=('high_risk_zero_allocation_days', 'sum'),
        city_allocation_gini=('mean_units_per_day', gini)
    )
    .reset_index()
)

display(fairness_summary)
"""),

code("""# Save all outputs and experimental metadata.
daily.to_csv(DIAG / 'fairness_aware_validation_daily.csv', index=False)
summary.to_csv(DIAG / 'fairness_aware_validation_summary.csv', index=False)
city_diag.to_csv(DIAG / 'fairness_aware_city_diagnostics.csv', index=False)
fairness_summary.to_csv(DIAG / 'fairness_aware_policy_comparison.csv', index=False)

metadata = {
    'notebook': '14_fairness_aware_ppo',
    'baseline_checkpoint': str(baseline_path),
    'fairness_aware_checkpoint': str(fair_checkpoint) + '.zip',
    'seed': SEED,
    'training_timesteps': TIMESTEPS,
    'training_data': '2015-2021 OOS forecasts',
    'validation_data': '2022-2023 chronological validation',
    'validation_days': 730,
    'test_data_loaded': False,
    'baseline_ppo_retrained': False,
    'fairness_aware_ppo_retrained': True,
    'budget_units_per_day': BUDGET,
    'budget_is_simulation_assumption': True,
    'observation_protocol': 'Notebook 11 five interleaved features per city',
    'original_reward': 'sum(actual_risk * coverage) / sum(actual_risk)',
    'fairness_definition': 'forecast risk >= 0.5 and allocation == 0',
    'forecast_high_risk_threshold': HIGH_RISK_THRESHOLD,
    'fairness_penalty_coefficient': FAIRNESS_PENALTY,
    'fairness_penalty': 'coefficient * fraction of forecast-high-risk cities receiving zero units',
    'evaluation_reward': 'Original risk-weighted coverage reward; penalty reported separately'
}

(DIAG / 'fairness_aware_metadata.json').write_text(
    json.dumps(metadata, indent=2), encoding='utf-8'
)

print(json.dumps(metadata, indent=2))
print('\\nSaved outputs to:', DIAG)
print('Notebook 14 complete. Test period remains untouched.')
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
        "language_info": {"name": "python"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Created:", out)
print("Cells:", len(cells))
