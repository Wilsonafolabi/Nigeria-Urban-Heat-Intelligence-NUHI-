from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from heat_monitoring_env import load_nuhi_env


def gini_coeff(alloc: np.ndarray) -> float:
    x = np.sort(np.asarray(alloc, dtype=np.float64))
    n = len(x)
    s = float(np.sum(x))
    if s <= 0.0:
        return 0.0
    return float((2.0 * np.sum(np.arange(1, n + 1) * x)) / (n * s) - (n + 1.0) / n)


def evaluate_policy(model_path: str, label: str, jev_shield: bool) -> dict:
    env = load_nuhi_env(split="test", base_dir=".", jev_shield=jev_shield)
    model = PPO.load(model_path, device="cpu")

    obs, _ = env.reset(seed=42)
    rewards, ginis, cap_viols, floor_viols, interventions, drifts = [], [], [], [], [], []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        alloc = info["executed_allocation"]
        rewards.append(info["base_reward"])
        ginis.append(gini_coeff(alloc))
        cap_viols.append(info["post_city_cap_violation"])
        floor_viols.append(info["post_fairness_floor_violation"])
        interventions.append(info["intervention"])
        drifts.append(info["l1_drift"])
        done = terminated or truncated

    cum = info["cumulative_allocation"]
    return {
        "policy": label,
        "jev_shield": jev_shield,
        "days": len(rewards),
        "mean_r_base": round(float(np.mean(rewards)), 4),
        "std_r_base": round(float(np.std(rewards)), 4),
        "median_r_base": round(float(np.median(rewards)), 4),
        "mean_gini": round(float(np.mean(ginis)), 4),
        "post_cap_viol_rate": round(float(np.mean(cap_viols)), 4),
        "post_floor_viol_rate": round(float(np.mean(floor_viols)), 4),
        "intervention_rate": round(float(np.mean(interventions)), 4),
        "mean_l1_drift": round(float(np.mean(drifts)), 4),
        "min_city_units": int(np.min(cum)),
        "max_city_units": int(np.max(cum)),
    }


if __name__ == "__main__":
    models = [
        ("reports/rl/models/ppo_heat_monitoring_fairness_aware.zip", "PPO_fairness_aware"),
        ("reports/rl/models/ppo_heat_monitoring.zip", "PPO_original"),
    ]
    rows = []
    for path, name in models:
        rows.append(evaluate_policy(path, name, jev_shield=False))
        rows.append(evaluate_policy(path, name, jev_shield=True))

    df_out = pd.DataFrame(rows)
    out_csv = Path("reports/rl/jev_simulation/closed_loop_jev_test_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)

    print("\n=== Closed-Loop Environment Verification (2024-2025 Held-Out Test) ===")
    print(df_out.to_string(index=False))
    print(f"\nSaved: {out_csv}")
