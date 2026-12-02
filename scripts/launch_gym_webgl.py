import io
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from heat_monitoring_env import HeatMonitoringEnv, NUHI_CITIES, NormalizationStats, load_nuhi_env


def gini_coeff(alloc: np.ndarray) -> float:
    x = np.sort(np.asarray(alloc, dtype=np.float64))
    n = len(x)
    s = float(np.sum(x))
    if s <= 0.0:
        return 0.0
    return float((2.0 * np.sum(np.arange(1, n + 1) * x)) / (n * s) - (n + 1.0) / n)


class LiveGymEngine:
    """Loads ALL trained PPO checkpoints and forecasts from your trained LightGBM/LSTM/Ensemble models."""

    def __init__(self) -> None:
        model_dir = Path("reports/rl/models")
        self.models: Dict[str, PPO] = {}
        for zp in sorted(model_dir.glob("*.zip")):
            self.models[zp.stem] = PPO.load(str(zp), device="cpu")

        # Load trained model forecast outputs (Ensemble, LightGBM, LSTM)
        self.thresh_df = pd.read_csv("reports/rl/city_heat_thresholds_train_p90.csv")
        train_df = pd.read_csv("reports/forecasting/rl_forecasts/train_oos_forecasts_2015_2021.csv")
        tau_map = dict(zip(self.thresh_df["city_key"], self.thresh_df["heat_threshold_p90"]))
        tau_vec = np.array([float(tau_map[c]) for c in NUHI_CITIES], dtype=np.float64)
        self.norm_stats = NormalizationStats.fit(
            train_df["predicted_temperature_2m_mean_next_day"].to_numpy(),
            train_df["predicted_temperature_2m_max_next_day"].to_numpy(),
            tau_vec,
        )

        ens_path = Path("reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_test_predictions_trainfit.csv")
        if not ens_path.exists():
            ens_path = Path("reports/forecasting/lstm_benchmark/lstm_lightgbm_ensemble_test_predictions.csv")
        self.ens_df = pd.read_csv(ens_path)

    def _build_forecast_df(self, source: str) -> pd.DataFrame:
        df = self.ens_df.copy()
        if source == "lightgbm" and "lgb_max" in df.columns:
            pmax, pmean = df["lgb_max"], df["lgb_mean"]
        elif source == "lstm" and "lstm_max" in df.columns:
            pmax, pmean = df["lstm_max"], df["lstm_mean"]
        else:
            pmax, pmean = df["max_ensemble"], df["mean_ensemble"]

        return pd.DataFrame({
            "forecast_date": df["target_date"],
            "city_key": df["city_key"],
            "predicted_temperature_2m_max_next_day": pmax,
            "predicted_temperature_2m_mean_next_day": pmean,
            "actual_temperature_2m_max_next_day": df["target_temperature_2m_max_next_day"],
        })

    def simulate(
        self,
        policy_name: str = "ppo_heat_monitoring_fairness_aware",
        forecast_source: str = "ensemble",
        budget: int = 7,
        heat_shock_c: float = 0.0,
        jev_shield: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        policy_key = policy_name if policy_name in self.models else "ppo_heat_monitoring_fairness_aware"
        budget = max(1, min(28, int(budget)))
        heat_shock_c = float(np.clip(heat_shock_c, -2.0, 6.0))
        city_cap = max(2, int(math.ceil(budget / 4.0)))

        fc_df = self._build_forecast_df(forecast_source)
        env = HeatMonitoringEnv(
            forecast_df=fc_df,
            thresholds_df=self.thresh_df,
            daily_budget=budget,
            episode_length=None,
            random_start=False,
            jev_shield=bool(jev_shield),
            city_cap=city_cap,
            norm_stats=self.norm_stats,
        )
        if abs(heat_shock_c) > 1e-6:
            env.pred_max = env.pred_max + heat_shock_c
            env.actual_max = env.actual_max + heat_shock_c
            env.pred_mean = env.pred_mean + 0.75 * heat_shock_c

        model = self.models[policy_key]
        obs, _ = env.reset(seed=42)

        rows = []
        rewards, ginis, interventions, drifts = [], [], [], []
        for t in range(env.total_days):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            alloc = info["executed_allocation"]

            rewards.append(info["base_reward"])
            ginis.append(gini_coeff(alloc))
            interventions.append(info["intervention"])
            drifts.append(info["l1_drift"])

            for i, city in enumerate(NUHI_CITIES):
                rows.append({
                    "date": info["date"],
                    "city": city,
                    "pred_tmax": round(float(env.pred_max[t, i]), 2),
                    "allocated_units": int(alloc[i]),
                })
            if terminated or truncated:
                break

        cum = info["cumulative_allocation"]
        metrics = {
            "policy": policy_key,
            "forecast_source": forecast_source,
            "budget": budget,
            "heat_shock_c": round(heat_shock_c, 2),
            "jev_shield": bool(jev_shield),
            "mean_r_base": round(float(np.mean(rewards)), 4),
            "mean_gini": round(float(np.mean(ginis)), 4),
            "intervention_rate": round(float(np.mean(interventions)) * 100.0, 1),
            "mean_l1_drift": round(float(np.mean(drifts)), 3),
            "min_city_units": int(np.min(cum)),
            "max_city_units": int(np.max(cum)),
        }
        buf = io.StringIO()
        pd.DataFrame(rows).to_csv(buf, index=False)
        return buf.getvalue(), metrics


def build_ui_html(raw_html: str, model_names: list[str]) -> str:
    options_html = "\n".join(
        f'<option value="{m}" {"selected" if m == "ppo_heat_monitoring_fairness_aware" else ""}>{m}</option>'
        for m in model_names
    )
    snippet = f"""
<div id="gym-live-hud" style="position:fixed;top:54px;right:14px;z-index:9999;width:330px;background:rgba(10,15,28,0.94);backdrop-filter:blur(10px);border:1px solid rgba(52,211,153,0.45);border-radius:14px;padding:12px 14px;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.6);">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
    <div style="font-weight:700;color:#34d399;letter-spacing:0.03em;font-size:11px;text-transform:uppercase;">Live Trained Models + JEV Engine</div>
    <span id="gym-status-pill" style="background:rgba(16,185,129,0.2);color:#6ee7b7;padding:2px 7px;border-radius:999px;font-size:10px;font-weight:600;">ACTIVE</span>
  </div>

  <div style="margin-bottom:7px;">
    <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Trained PPO Policy Checkpoint ({len(model_names)} Loaded)</label>
    <select id="gym-policy" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
      {options_html}
    </select>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">
    <div>
      <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">Forecast Model</label>
      <select id="gym-fc" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
        <option value="ensemble" selected>50/50 LGBM+LSTM</option>
        <option value="lightgbm">LightGBM (No-ONI)</option>
        <option value="lstm">PyTorch LSTM (Refit)</option>
      </select>
    </div>
    <div>
      <label style="display:block;font-size:10px;color:#94a3b8;margin-bottom:2px;">JEV Safety Shield</label>
      <select id="gym-jev" style="width:100%;background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 6px;font-size:11px;">
        <option value="true" selected>JEV Enforced</option>
        <option value="false">Off (Unshielded)</option>
      </select>
    </div>
  </div>

  <div style="margin-bottom:7px;">
    <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
      <span style="color:#94a3b8;">Daily Unit Budget (B)</span>
      <strong id="gym-budget-val" style="color:#38bdf8;">7 units/day</strong>
    </div>
    <input id="gym-budget" type="range" min="3" max="14" step="1" value="7" style="width:100%;accent-color:#38bdf8;cursor:pointer;" />
  </div>

  <div style="margin-bottom:9px;">
    <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
      <span style="color:#94a3b8;">Heatwave Anomaly Shock</span>
      <strong id="gym-shock-val" style="color:#fb923c;">+0.0 °C</strong>
    </div>
    <input id="gym-shock" type="range" min="0" max="4" step="0.5" value="0" style="width:100%;accent-color:#fb923c;cursor:pointer;" />
  </div>

  <div style="background:rgba(15,23,42,0.9);border:1px solid #1e293b;border-radius:8px;padding:7px 9px;display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;font-size:11px;">
    <div><span style="color:#64748b;">Reward R:</span> <strong id="m-reward" style="color:#34d399;">0.2744</strong></div>
    <div><span style="color:#64748b;">Daily Gini:</span> <strong id="m-gini">0.6313</strong></div>
    <div><span style="color:#64748b;">JEV Overrides:</span> <strong id="m-int" style="color:#fbbf24;">35.4%</strong></div>
    <div><span style="color:#64748b;">City Units:</span> <strong id="m-range">182–698</strong></div>
  </div>
</div>

<script>
(function() {{
  // Remove CSV upload button & file-drop prompts from the UI
  function hideCsvPrompts() {{
    document.querySelectorAll("button, label, div, span").forEach(el => {{
      if (el.children.length === 0 && /upload.*csv|drop.*csv/i.test(el.textContent || "")) {{
        const box = el.closest("button, label") || el;
        box.style.display = "none";
      }}
    }});
  }}

  const elPolicy = document.getElementById("gym-policy");
  const elFc     = document.getElementById("gym-fc");
  const elJev    = document.getElementById("gym-jev");
  const elBudget = document.getElementById("gym-budget");
  const elShock  = document.getElementById("gym-shock");
  const lblB     = document.getElementById("gym-budget-val");
  const lblS     = document.getElementById("gym-shock-val");
  const pill     = document.getElementById("gym-status-pill");

  async function runLiveStep() {{
    pill.textContent = "RUNNING MODEL...";
    pill.style.color = "#fbbf24";
    const payload = {{
      policy: elPolicy.value,
      forecast_source: elFc.value,
      budget: parseInt(elBudget.value, 10),
      heat_shock_c: parseFloat(elShock.value),
      jev_shield: elJev.value === "true"
    }};
    lblB.textContent = `${{payload.budget}} units/day`;
    lblS.textContent = `+${{payload.heat_shock_c.toFixed(1)}} °C`;

    const res = await fetch("/api/simulate", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(payload)
    }});
    const data = await res.json();
    const m = data.metrics;
    document.getElementById("m-reward").textContent = m.mean_r_base.toFixed(4);
    document.getElementById("m-gini").textContent   = m.mean_gini.toFixed(4);
    document.getElementById("m-int").textContent    = `${{m.intervention_rate.toFixed(1)}}%`;
    document.getElementById("m-range").textContent  = `${{m.min_city_units}}–${{m.max_city_units}}`;

    const input = document.getElementById("csv-file-input");
    if (input) {{
      const file = new File([data.csv], `${{m.policy}}_${{m.forecast_source}}.csv`, {{ type: "text/csv" }});
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new Event("change", {{ bubbles: true }}));
    }}
    pill.textContent = "LIVE MODEL SYNCED";
    pill.style.color = "#6ee7b7";
  }}

  [elPolicy, elFc, elJev, elBudget, elShock].forEach(el => el.addEventListener("change", runLiveStep));
  elBudget.addEventListener("input", () => {{ lblB.textContent = `${{elBudget.value}} units/day`; }});
  elShock.addEventListener("input", () => {{ lblS.textContent = `+${{parseFloat(elShock.value).toFixed(1)}} °C`; }});

  window.addEventListener("DOMContentLoaded", () => {{
    hideCsvPrompts();
    setTimeout(runLiveStep, 250);
  }});
}})();
</script>
</body>
"""
    return raw_html.replace("</body>", snippet)


class LiveGymHandler(BaseHTTPRequestHandler):
    engine: LiveGymEngine = None  # type: ignore
    html_bytes: bytes = b""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(self.html_bytes)

    def do_POST(self) -> None:
        if self.path.startswith("/api/simulate"):
            length = int(self.headers.get("Content-Length", "0"))
            params = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            csv_text, metrics = self.engine.simulate(
                policy_name=params.get("policy", "ppo_heat_monitoring_fairness_aware"),
                forecast_source=params.get("forecast_source", "ensemble"),
                budget=int(params.get("budget", 7)),
                heat_shock_c=float(params.get("heat_shock_c", 0.0)),
                jev_shield=bool(params.get("jev_shield", True)),
            )
            body = json.dumps({"metrics": metrics, "csv": csv_text}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


if __name__ == "__main__":
    engine = LiveGymEngine()
    print(f"Loaded {len(engine.models)} PPO models: {list(engine.models.keys())}")
    raw_html = Path("sim.html").read_text(encoding="utf-8")
    LiveGymHandler.engine = engine
    LiveGymHandler.html_bytes = build_ui_html(raw_html, list(engine.models.keys())).encode("utf-8")

    server = ThreadingHTTPServer(("127.0.0.1", 8765), LiveGymHandler)
    url = "http://127.0.0.1:8765"
    print(f"Live simulation running at {url}")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server.serve_forever()
