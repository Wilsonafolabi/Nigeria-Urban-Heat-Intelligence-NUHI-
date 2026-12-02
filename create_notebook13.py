import json
from pathlib import Path

cells = []

def markdown(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(True)
    })

def code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True)
    })

markdown("""# 13 — RL Policy Diagnostics and Allocation Fairness

**Purpose:** Investigate why PPO concentrates monitoring resources in particular cities and whether that concentration corresponds to forecast and realised heat risk.

- Reconstruct PPO seed-42 validation decisions using the Notebook 11 observation and reward protocol.
- Compare PPO with the forecast-risk heuristic and uniform allocation.
- Examine city-level forecast risk, realised risk, allocation share and risk coverage.
- Identify high-risk city-days receiving no monitoring units.
- Quantify allocation-risk relationships and policy concentration.

**Data boundary:** training OOS forecasts (2015–2021) are used only to fit city thresholds and observation normalisation. Validation is 2022–2023. The 2024–2025 test data is not loaded.

**No PPO retraining occurs in this notebook.**
""")

code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from stable_baselines3 import PPO

SEED = 42
BUDGET = 7
N = 14
SCALE = 1.5

ROOT = Path.cwd()
if not (ROOT / "reports").exists() and (ROOT.parent / "reports").exists():
    ROOT = ROOT.parent

FD = ROOT / "reports" / "forecasting" / "rl_forecasts"
RD = ROOT / "reports" / "rl"
MODEL_PATH = RD / "models" / "ppo_heat_monitoring.zip"
OUT = RD / "policy_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

assert MODEL_PATH.exists(), f"Missing PPO checkpoint: {MODEL_PATH}"

train_raw = pd.read_csv(
    FD / "train_oos_forecasts_2015_2021.csv",
    parse_dates=["forecast_date"]
)
val_raw = pd.read_csv(
    FD / "validation_forecasts_2022_2023.csv",
    parse_dates=["forecast_date"]
)

def pick(df, options):
    for name in options:
        if name in df.columns:
            return name
    raise KeyError(f"Missing expected column {options}; found {list(df.columns)}")

D = pick(train_raw, ["forecast_date", "date"])
C = pick(train_raw, ["city_key"])
PM = pick(train_raw, [
    "predicted_temperature_2m_mean_next_day",
    "prediction_temperature_2m_mean_next_day",
    "pred_temperature_2m_mean_next_day",
    "predicted_mean"
])
PX = pick(train_raw, [
    "predicted_temperature_2m_max_next_day",
    "prediction_temperature_2m_max_next_day",
    "pred_temperature_2m_max_next_day",
    "predicted_max"
])
AX = pick(train_raw, [
    "target_temperature_2m_max_next_day",
    "actual_temperature_2m_max_next_day",
    "temperature_2m_max_next_day"
])

def prepare(df):
    out = pd.DataFrame({
        "date": pd.to_datetime(df[D]),
        "city": df[C].astype(str),
        "pm": pd.to_numeric(df[PM]),
        "px": pd.to_numeric(df[PX]),
        "ax": pd.to_numeric(df[AX])
    })
    return out.sort_values(["date", "city"]).reset_index(drop=True)

train = prepare(train_raw)
val = prepare(val_raw)
cities = sorted(train.city.unique())

assert len(cities) == N
assert set(val.city.unique()) == set(cities)
assert val.date.min() == pd.Timestamp("2022-01-01")
assert val.date.max() == pd.Timestamp("2023-12-31")

for frame in (train, val):
    assert frame.groupby("date").city.nunique().eq(N).all()
    assert frame.groupby("date").size().eq(N).all()
    assert frame[["pm", "px", "ax"]].notna().all().all()

# Thresholds and normalisation are fitted on training OOS only.
threshold = train.groupby("city").ax.quantile(.90).reindex(cities)

def add_risk(frame):
    z = frame.copy()
    z["thr"] = z.city.map(threshold)
    z["fr"] = np.clip((z.px - (z.thr - 3.0)) / 6.0, 0, 1)
    z["ar"] = np.clip((z.ax - (z.thr - 3.0)) / 6.0, 0, 1)
    return z.sort_values(["date", "city"]).reset_index(drop=True)

train = add_risk(train)
val = add_risk(val)

MM, MS = train.pm.mean(), train.pm.std() or 1
XM, XS = train.px.mean(), train.px.std() or 1
TM, TS = threshold.mean(), threshold.std() or 1

print("Training rows:", len(train))
print("Validation rows:", len(val))
print("Cities:", cities)
print("Validation dates:", val.date.min(), "to", val.date.max())
print("Test data loaded: False")
""")

code("""# Reconstruct the exact Notebook 11 policy observation and allocation protocol.

def allocate(action):
    s = np.maximum(
        np.nan_to_num(np.asarray(action, dtype=float).reshape(-1)), 0
    ) + 1e-8

    if len(s) != N:
        raise ValueError("Expected 14 action values")

    q = s / s.sum() * BUDGET
    a = np.floor(q).astype(int)
    remainder = BUDGET - a.sum()

    if remainder:
        a[np.argsort(-(q - a), kind="stable")[:remainder]] += 1

    assert a.sum() == BUDGET
    return a

def observation(frame, previous):
    # Five interleaved features per city, matching Notebook 11.
    obs = np.column_stack([
        (frame.pm.to_numpy() - MM) / MS,
        (frame.px.to_numpy() - XM) / XS,
        (frame.thr.to_numpy() - TM) / TS,
        frame.fr.to_numpy(),
        previous / BUDGET
    ]).astype(np.float32).ravel()

    return np.clip(obs, -10, 10)

def reward(allocation, actual_risk):
    coverage = 1 - np.exp(-np.asarray(allocation, dtype=float) / SCALE)
    risk_values = np.asarray(actual_risk, dtype=float)
    total_risk = risk_values.sum()

    return (
        float(np.dot(risk_values, coverage) / total_risk)
        if total_risk > 1e-12 else 0.0
    )

def uniform(day_index):
    a = np.zeros(N, dtype=int)
    a[(np.arange(BUDGET) + day_index * BUDGET) % N] = 1
    return a

def heuristic(frame):
    a = np.zeros(N, dtype=int)
    a[np.argsort(-frame.fr.to_numpy(), kind="stable")[:BUDGET]] = 1
    return a

model = PPO.load(str(MODEL_PATH), device="cpu")
print("Loaded PPO checkpoint:", MODEL_PATH)

daily_rows = []
previous = np.zeros(N, dtype=np.float32)

for i, (date, group) in enumerate(val.groupby("date", sort=True)):
    frame = group.set_index("city").reindex(cities).reset_index()

    action, _ = model.predict(
        observation(frame, previous),
        deterministic=True
    )
    ppo_allocation = allocate(action)

    policies = {
        "PPO": ppo_allocation,
        "Forecast-risk heuristic": heuristic(frame),
        "Uniform": uniform(i)
    }

    for policy, allocation in policies.items():
        daily_rows.append({
            "date": pd.Timestamp(date),
            "policy": policy,
            "reward": reward(allocation, frame.ar.to_numpy()),
            "allocation": allocation.tolist(),
            "units": int(allocation.sum())
        })

    previous = ppo_allocation.astype(np.float32)

daily = pd.DataFrame(daily_rows)

assert len(daily) == 730 * 3
assert daily.groupby("policy").size().eq(730).all()
assert daily.groupby("policy").units.eq(BUDGET).all()

print("Reconstructed 730 validation decisions for each policy.")
print("PPO mean reward:", daily.loc[daily.policy == "PPO", "reward"].mean())
""")

code("""# City-level allocation, risk exposure and coverage diagnostics.

def coverage(allocation):
    return 1 - np.exp(-np.asarray(allocation, dtype=float) / SCALE)

city_rows = []

for city_index, city in enumerate(cities):
    city_data = val[val.city == city].sort_values("date")
    ppo_data = daily[daily.policy == "PPO"].sort_values("date")
    heuristic_data = daily[
        daily.policy == "Forecast-risk heuristic"
    ].sort_values("date")

    ppo_alloc = np.vstack(ppo_data.allocation.map(np.asarray))[:, city_index]
    heuristic_alloc = np.vstack(
        heuristic_data.allocation.map(np.asarray)
    )[:, city_index]

    actual_risk = city_data.ar.to_numpy()
    forecast_risk = city_data.fr.to_numpy()

    ppo_coverage = coverage(ppo_alloc)
    heuristic_coverage = coverage(heuristic_alloc)

    risk_total = actual_risk.sum()
    forecast_total = forecast_risk.sum()

    city_rows.append({
        "city": city,
        "mean_forecast_risk": forecast_risk.mean(),
        "mean_actual_risk": actual_risk.mean(),
        "total_actual_risk": risk_total,
        "actual_risk_share": risk_total / max(val.ar.sum(), 1e-12),
        "forecast_risk_share": forecast_total / max(val.fr.sum(), 1e-12),
        "ppo_mean_units_per_day": ppo_alloc.mean(),
        "ppo_total_units": int(ppo_alloc.sum()),
        "ppo_allocation_share": ppo_alloc.sum() / ppo_alloc.sum()
            if ppo_alloc.sum() else 0.0,
        "ppo_zero_allocation_days": int((ppo_alloc == 0).sum()),
        "ppo_high_risk_zero_allocation_days": int(
            ((actual_risk >= 0.5) & (ppo_alloc == 0)).sum()
        ),
        "ppo_risk_weighted_coverage": (
            float(np.dot(actual_risk, ppo_coverage) / risk_total)
            if risk_total > 1e-12 else 0.0
        ),
        "heuristic_mean_units_per_day": heuristic_alloc.mean(),
        "heuristic_risk_weighted_coverage": (
            float(np.dot(actual_risk, heuristic_coverage) / risk_total)
            if risk_total > 1e-12 else 0.0
        )
    })

city_diag = pd.DataFrame(city_rows)

# Correct allocation shares use total units across all cities.
city_diag["ppo_allocation_share"] = (
    city_diag.ppo_total_units / city_diag.ppo_total_units.sum()
)
city_diag["allocation_minus_risk_share"] = (
    city_diag.ppo_allocation_share - city_diag.actual_risk_share
)
city_diag["allocation_to_risk_share_ratio"] = (
    city_diag.ppo_allocation_share /
    city_diag.actual_risk_share.replace(0, np.nan)
)

city_diag = city_diag.sort_values(
    "ppo_mean_units_per_day", ascending=False
).reset_index(drop=True)

display(city_diag.round(4))
""")

code("""# Policy-level risk coverage and concentration.

def gini(values):
    x = np.sort(np.maximum(np.asarray(values, dtype=float), 0))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float(
        2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())
        - (n + 1) / n
    )

policy_rows = []

for policy, frame in daily.groupby("policy"):
    frame = frame.sort_values("date")
    allocations = np.vstack(frame.allocation.map(np.asarray))
    actual_risk = np.vstack([
        val[val.date == date].set_index("city").reindex(cities).ar.to_numpy()
        for date in frame.date
    ])

    cov = 1 - np.exp(-allocations / SCALE)
    weighted_coverage = np.sum(actual_risk * cov) / max(actual_risk.sum(), 1e-12)

    policy_rows.append({
        "policy": policy,
        "mean_reward": frame.reward.mean(),
        "risk_weighted_coverage": weighted_coverage,
        "mean_allocation_gini": np.mean([gini(a) for a in allocations]),
        "mean_cities_receiving_units": (allocations > 0).sum(axis=1).mean(),
        "mean_units_per_day": allocations.sum(axis=1).mean()
    })

policy_diag = pd.DataFrame(policy_rows).sort_values(
    "mean_reward", ascending=False
)

display(policy_diag.round(5))

# Across-city association: do cities with more risk receive more resources?
spearman = spearmanr(
    city_diag.ppo_allocation_share,
    city_diag.actual_risk_share
)
pearson = pearsonr(
    city_diag.ppo_allocation_share,
    city_diag.actual_risk_share
)

print("Spearman allocation-risk correlation:", spearman.statistic)
print("Spearman p-value:", spearman.pvalue)
print("Pearson allocation-risk correlation:", pearson.statistic)
print("Pearson p-value:", pearson.pvalue)

print(
    "Cities with zero PPO units:",
    int((city_diag.ppo_total_units == 0).sum()),
    "of", N
)
print(
    "High-risk city-days with zero PPO allocation:",
    int(city_diag.ppo_high_risk_zero_allocation_days.sum())
)
""")

code("""# Visual diagnostics.

plot_data = city_diag.sort_values("ppo_mean_units_per_day", ascending=False)

plt.figure(figsize=(12, 5))
plt.bar(plot_data.city, plot_data.ppo_mean_units_per_day)
plt.xticks(rotation=55, ha="right")
plt.ylabel("Mean PPO units per day")
plt.title("PPO monitoring allocation by city")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(
    city_diag.actual_risk_share,
    city_diag.ppo_allocation_share
)
for row in city_diag.itertuples():
    plt.annotate(
        row.city,
        (row.actual_risk_share, row.ppo_allocation_share),
        fontsize=8
    )
limits = [
    0,
    max(city_diag.actual_risk_share.max(),
        city_diag.ppo_allocation_share.max()) * 1.05
]
plt.plot(limits, limits, linestyle="--")
plt.xlabel("Share of validation actual heat risk")
plt.ylabel("Share of PPO monitoring units")
plt.title("PPO allocation share versus actual risk share")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
plt.bar(
    plot_data.city,
    plot_data.ppo_risk_weighted_coverage,
    label="PPO"
)
plt.plot(
    plot_data.city,
    plot_data.heuristic_risk_weighted_coverage,
    marker="o",
    label="Forecast-risk heuristic"
)
plt.xticks(rotation=55, ha="right")
plt.ylabel("City risk-weighted coverage")
plt.title("City-level monitoring coverage comparison")
plt.legend()
plt.tight_layout()
plt.show()
""")

code("""# Save diagnostics and metadata. No model or test data is modified.

daily.to_csv(OUT / "policy_diagnostics_daily.csv", index=False)
city_diag.to_csv(OUT / "city_allocation_risk_diagnostics.csv", index=False)
policy_diag.to_csv(OUT / "policy_risk_coverage_summary.csv", index=False)

metadata = {
    "notebook": "13_rl_policy_diagnostics",
    "checkpoint": str(MODEL_PATH),
    "checkpoint_seed": 42,
    "validation_period": "2022-2023",
    "validation_days": 730,
    "training_threshold_source": "2015-2021 OOS forecasts",
    "observation_protocol": "Notebook 11 five interleaved features per city",
    "reward": "sum(actual_risk * coverage) / sum(actual_risk)",
    "budget_units_per_day": BUDGET,
    "budget_is_simulation_assumption": True,
    "ppo_retrained": False,
    "test_data_loaded": False,
    "spearman_allocation_actual_risk": float(spearman.statistic),
    "spearman_p_value": float(spearman.pvalue),
    "cities_receiving_zero_units": int(
        (city_diag.ppo_total_units == 0).sum()
    ),
    "high_risk_city_days_with_zero_allocation": int(
        city_diag.ppo_high_risk_zero_allocation_days.sum()
    )
}

(OUT / "policy_diagnostics_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print(json.dumps(metadata, indent=2))
print("Diagnostics saved to:", OUT)
print("Notebook 13 complete. Test data remains untouched.")
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (diactricsenv)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

path = Path(r"C:\Users\Administrator\Desktop\Nigeria Urban Heat Intelligence project\nuhi\notebook\13_rl_policy_diagnostics.ipynb")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Created: {path}")

