import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
from stable_baselines3 import PPO
from heat_monitoring_env import NUHI_CITIES, load_nuhi_env

CITY_COORDS = {
    "abeokuta": (3.35, 7.15), "abuja": (7.50, 9.06), "benin_city": (5.60, 6.34),
    "enugu": (7.55, 6.46), "ibadan": (3.90, 7.38), "ile_ife": (4.54, 7.49),
    "jos": (8.86, 9.90), "kaduna": (7.44, 10.51), "kano": (8.59, 12.00),
    "lagos": (3.38, 6.52), "maiduguri": (13.15, 11.83), "onitsha": (6.79, 6.15),
    "osogbo": (4.56, 7.78), "port_harcourt": (7.05, 4.82),
}

lons = np.array([CITY_COORDS[c][0] for c in NUHI_CITIES])
lats = np.array([CITY_COORDS[c][1] for c in NUHI_CITIES])

# 1. Step through the real Python Gymnasium environment + PPO + JEV shield
env = load_nuhi_env(split="test", base_dir=".", jev_shield=True)
model = PPO.load("reports/rl/models/ppo_heat_monitoring_fairness_aware.zip", device="cpu")

obs, _ = env.reset(seed=42)
history = []
for t in range(env.total_days):
    action, _ = model.predict(obs, deterministic=True)
    obs, _, terminated, truncated, info = env.step(action)
    history.append({
        "date": info["date"],
        "tmax": env.pred_max[t].copy(),
        "proposed": info["proposed_allocation"].copy(),
        "executed": info["executed_allocation"].copy(),
        "cum": info["cumulative_allocation"].copy(),
        "floor": info["floor_target"],
        "r_pre": info["pre_jev_reward"],
        "r_post": info["base_reward"],
        "intervened": bool(info["intervention"]),
        "drift": info["l1_drift"],
    })
    if terminated or truncated:
        break

# Build smooth 3D spatial interpolation grid over Nigeria
grid_lon, grid_lat = np.meshgrid(np.linspace(2.8, 13.8, 28), np.linspace(4.4, 12.6, 24))
dist2 = (grid_lon[..., None] - lons) ** 2 + (grid_lat[..., None] - lats) ** 2 + 0.35
weights = 1.0 / (dist2 ** 1.5)
weights /= weights.sum(axis=-1, keepdims=True)

# 2. Build native interactive 3D Matplotlib window
fig = plt.figure(figsize=(12, 8))
fig.canvas.manager.set_window_title("NUHI — Native Python 3D Gymnasium Environment")
ax = fig.add_subplot(111, projection="3d")
plt.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.16)

is_playing = [False]

def draw_day(idx: int) -> None:
    elev, azim = ax.elev, ax.azim
    ax.cla()
    rec = history[idx]
    tmax = rec["tmax"]
    exec_u = rec["executed"]
    prop_u = rec["proposed"]

    # 3D Thermal Surface
    z_surf = np.tensordot(weights, tmax, axes=([2], [0]))
    ax.plot_surface(
        grid_lon, grid_lat, z_surf, cmap="YlOrRd", vmin=28.0, vmax=44.0,
        alpha=0.45, edgecolor="none", antialiased=True
    )

    # 3D City Allocation Towers rising above each city's temperature surface
    for i, city in enumerate(NUHI_CITIES):
        u = int(exec_u[i])
        p = int(prop_u[i])
        z0 = float(tmax[i])
        height = 0.4 + u * 2.2
        changed = u != p
        color = "#dc2626" if changed else ("#059669" if u > 0 else "#64748b")

        ax.plot([lons[i], lons[i]], [lats[i], lats[i]], [z0, z0 + height], color=color, lw=4.5)
        ax.scatter([lons[i]], [lats[i]], [z0 + height], color=color, s=55 + u * 45, depthshade=False)
        tag = f"{city.replace('_', ' ').title()} ({u}u)" if u > 0 else city.replace("_", " ").title()
        ax.text(lons[i], lats[i], z0 + height + 0.35, tag, fontsize=7.5, ha="center", color="#111827")

    shield_txt = f"JEV INTERVENED (L1 Drift={rec['drift']})" if rec["intervened"] else "JEV VERIFIED (No Override)"
    ax.set_title(
        f"NUHI 3D Gymnasium Rollout | Day {idx + 1}/{len(history)} ({rec['date']})\n"
        f"Pre-JEV R={rec['r_pre']:.4f} -> Post-JEV R={rec['r_post']:.4f} | {shield_txt} | Floor={rec['floor']}u",
        fontsize=10.5, fontweight="bold"
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_zlabel("Predicted Tmax (°C) + Unit Towers")
    ax.set_xlim(2.8, 13.8)
    ax.set_ylim(4.4, 12.6)
    ax.set_zlim(27.0, 48.0)
    ax.view_init(elev=elev if elev is not None else 28, azim=azim if azim is not None else -58)
    fig.canvas.draw_idle()

ax_slider = plt.axes([0.16, 0.06, 0.62, 0.03])
day_slider = Slider(ax_slider, "Test Day", 1, len(history), valinit=1, valstep=1)
day_slider.on_changed(lambda val: draw_day(int(val) - 1))

ax_btn = plt.axes([0.82, 0.055, 0.11, 0.04])
play_btn = Button(ax_btn, "Play / Pause")

def toggle_play(_event):
    is_playing[0] = not is_playing[0]

play_btn.on_clicked(toggle_play)

def animate(_frame):
    if is_playing[0]:
        nxt = (int(day_slider.val) % len(history)) + 1
        day_slider.set_val(nxt)

anim = FuncAnimation(fig, animate, interval=180, cache_frame_data=False)
draw_day(0)
plt.show()
