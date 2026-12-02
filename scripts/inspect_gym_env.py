import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from heat_monitoring_env import NUHI_CITIES, load_nuhi_env

env = load_nuhi_env(split="test", base_dir=".", jev_shield=True)
model = PPO.load("reports/rl/models/ppo_heat_monitoring_fairness_aware.zip", device="cpu")

print(f"Observation Space: {env.observation_space}  (14 cities x 5 features)")
print(f"Action Space:      {env.action_space}  (14 continuous priorities -> B={env.daily_budget} integer units)\n")

obs, _ = env.reset(seed=42)
printed_intervention = False
daily_pre, daily_post, daily_drift, cum_interventions = [], [], [], []
proposed_totals = np.zeros(len(NUHI_CITIES), dtype=int)

for t in range(env.total_days):
    pred_max = env.pred_max[t]
    f_risk = obs[3::5]
    action, _ = model.predict(obs, deterministic=True)
    obs, total_reward, terminated, truncated, info = env.step(action)

    proposed_totals += info["proposed_allocation"]
    daily_pre.append(info["pre_jev_reward"])
    daily_post.append(info["base_reward"])
    daily_drift.append(info["l1_drift"])
    cum_interventions.append((cum_interventions[-1] if cum_interventions else 0) + info["intervention"])

    if t == 0 or (info["intervention"] == 1 and not printed_intervention):
        tag = "DAY 1 (UNMODIFIED)" if t == 0 else f"DAY {t+1} (FIRST JEV SHIELD INTERVENTION)"
        if t > 0:
            printed_intervention = True
        df_step = pd.DataFrame({
            "City": NUHI_CITIES,
            "Pred_Tmax(C)": np.round(pred_max, 2),
            "P90_Thresh(C)": env.tau_p90,
            "Forecast_Risk": np.round(f_risk, 3),
            "PPO_Priority": np.round(action, 3),
            "PPO_Proposed": info["proposed_allocation"],
            "JEV_Executed": info["executed_allocation"],
            "Cum_Units": info["cumulative_allocation"],
            "Floor_Target": info["floor_target"],
        })
        print(f"=== {tag} | Date: {info['date']} | Pre-JEV R={info['pre_jev_reward']:.4f} -> Post-JEV R={info['base_reward']:.4f} | L1 Drift={info['l1_drift']} ===")
        print(df_step.to_string(index=False), "\n")

    if terminated or truncated:
        break

# Plot 3-panel Gymnasium trajectory
fig, axes = plt.subplots(3, 1, figsize=(11, 9), dpi=150)
s_pre = pd.Series(daily_pre).rolling(14, min_periods=1).mean()
s_post = pd.Series(daily_post).rolling(14, min_periods=1).mean()

axes[0].plot(s_pre, label="Unshielded PPO_fairness_aware (14d rolling)", color="#2563eb", lw=1.6)
axes[0].plot(s_post, label="Closed-Loop JEV-Shielded (14d rolling)", color="#059669", lw=1.6)
axes[0].set_ylabel("Risk Coverage Reward")
axes[0].set_title("HeatMonitoringEnv (Gymnasium) — 731-Day Held-Out Test Rollout (2024–2025)")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.25)

axes[1].bar(range(len(daily_drift)), daily_drift, color="#f59e0b", alpha=0.75, width=1.0, label="Daily L1 Projection Drift (units)")
ax2_twin = axes[1].twinx()
ax2_twin.plot(cum_interventions, color="#dc2626", lw=1.5, label="Cumulative JEV Interventions")
axes[1].set_ylabel("Daily L1 Drift")
ax2_twin.set_ylabel("Cumulative Interventions", color="#dc2626")
axes[1].set_xlabel("Test Episode Step (Days 1–731)")
axes[1].grid(alpha=0.25)

x = np.arange(len(NUHI_CITIES))
axes[2].bar(x - 0.18, proposed_totals, width=0.36, label="PPO Proposed Total Units", color="#93c5fd")
axes[2].bar(x + 0.18, info["cumulative_allocation"], width=0.36, label="JEV Executed Total Units", color="#10b981")
axes[2].axhline(info["floor_target"], color="#dc2626", ls="--", lw=1.3, label=f"Cumulative Fairness Floor F(731) = {info['floor_target']}")
axes[2].set_xticks(x)
axes[2].set_xticklabels(NUHI_CITIES, rotation=35, ha="right")
axes[2].set_ylabel("Total Units (731 Days)")
axes[2].legend(loc="upper right")
axes[2].grid(alpha=0.25)

plt.tight_layout()
out_png = "reports/rl/jev_simulation/gym_env_inspection.png"
plt.savefig(out_png)
print(f"Saved visual inspection chart to: {out_png}")
