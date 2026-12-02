from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

NUHI_CITIES: List[str] = [
    "abeokuta", "abuja", "benin_city", "enugu", "ibadan", "ile_ife", "jos",
    "kaduna", "kano", "lagos", "maiduguri", "onitsha", "osogbo", "port_harcourt",
]


@dataclass
class NormalizationStats:
    mu_mean: float
    std_mean: float
    mu_max: float
    std_max: float
    mu_tau: float
    std_tau: float

    @classmethod
    def fit(cls, pred_mean: np.ndarray, pred_max: np.ndarray, tau_p90: np.ndarray) -> "NormalizationStats":
        return cls(
            mu_mean=float(np.mean(pred_mean)),
            std_mean=float(max(np.std(pred_mean), 1e-6)),
            mu_max=float(np.mean(pred_max)),
            std_max=float(max(np.std(pred_max), 1e-6)),
            mu_tau=float(np.mean(tau_p90)),
            std_tau=float(max(np.std(tau_p90), 1e-6)),
        )


def hamilton_apportionment(priorities: np.ndarray, budget: int) -> np.ndarray:
    """Deterministic largest-remainder (Hamilton) integer apportionment summing to budget."""
    n = len(priorities)
    if budget <= 0:
        return np.zeros(n, dtype=np.int64)
    p_tilde = np.maximum(np.asarray(priorities, dtype=np.float64), 0.0) + 1e-8
    quotas = budget * p_tilde / np.sum(p_tilde)
    floors = np.floor(quotas).astype(np.int64)
    remainder_units = int(budget - np.sum(floors))
    if remainder_units > 0:
        remainders = quotas - floors
        # Deterministic tie-break: higher fractional remainder first, then lower city index
        order = np.lexsort((np.arange(n), -remainders))
        floors[order[:remainder_units]] += 1
    return floors


def apply_jev_projection(
    proposed_alloc: np.ndarray,
    cum_alloc_before: np.ndarray,
    elapsed_day: int,
    budget: int,
    city_cap: int = 2,
    floor_alpha: float = 0.50,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """4-stage causal JEV deterministic integer constraint projection."""
    n = len(proposed_alloc)
    a = np.asarray(proposed_alloc, dtype=np.int64).copy()
    floor_target = int(np.floor((floor_alpha * budget * elapsed_day) / n))

    pre_budget_viol = int(np.sum(a) != budget or np.any(a < 0))
    pre_cap_viol = int(np.any(a > city_cap))
    pre_floor_viol = int(np.any((cum_alloc_before + a) < floor_target))

    # Stage 1: Clip to [0, city_cap]
    a = np.clip(a, 0, city_cap)

    # Stage 2: Trim excess units from cities furthest above cumulative floor
    while int(np.sum(a)) > budget:
        eligible = np.where(a > 0)[0]
        if len(eligible) == 0:
            break
        surplus = (cum_alloc_before[eligible] + a[eligible]) - floor_target
        chosen = eligible[np.lexsort((eligible, -surplus))[0]]
        a[chosen] -= 1

    # Stage 3: Add missing units to eligible cities furthest below cumulative floor
    while int(np.sum(a)) < budget:
        eligible = np.where(a < city_cap)[0]
        if len(eligible) == 0:
            break
        deficit = floor_target - (cum_alloc_before[eligible] + a[eligible])
        chosen = eligible[np.lexsort((eligible, -deficit))[0]]
        a[chosen] += 1

    # Stage 4: Rebalance integer units from surplus cities to deficit cities
    while True:
        cum_now = cum_alloc_before + a
        donors = np.where((a > 0) & (cum_now > floor_target))[0]
        recipients = np.where((a < city_cap) & (cum_now < floor_target))[0]
        if len(donors) == 0 or len(recipients) == 0:
            break
        donor_surplus = cum_now[donors] - floor_target
        recip_deficit = floor_target - cum_now[recipients]
        d_idx = donors[np.lexsort((donors, -donor_surplus))[0]]
        r_idx = recipients[np.lexsort((recipients, -recip_deficit))[0]]
        a[d_idx] -= 1
        a[r_idx] += 1

    l1_drift = int(np.sum(np.abs(a - proposed_alloc)))
    post_budget_viol = int(np.sum(a) != budget or np.any(a < 0))
    post_cap_viol = int(np.any(a > city_cap))
    post_floor_viol = int(np.any((cum_alloc_before + a) < floor_target))

    audit = {
        "floor_target": floor_target,
        "pre_budget_violation": pre_budget_viol,
        "post_budget_violation": post_budget_viol,
        "pre_city_cap_violation": pre_cap_viol,
        "post_city_cap_violation": post_cap_viol,
        "pre_fairness_floor_violation": pre_floor_viol,
        "post_fairness_floor_violation": post_floor_viol,
        "intervention": int(l1_drift > 0),
        "l1_drift": l1_drift,
    }
    return a, audit


class HeatMonitoringEnv(gym.Env):
    """
    NUHI Multi-City Adaptive Urban Heat Resource Allocation MDP.
    Supports both training (random contiguous episodes) and full-horizon evaluation,
    optional closed-loop JEV safety shielding, and operational perturbation stress tests.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        forecast_df: pd.DataFrame,
        thresholds_df: pd.DataFrame,
        cities: Sequence[str] = NUHI_CITIES,
        daily_budget: int = 7,
        margin_c: float = 3.0,
        risk_span_c: float = 6.0,
        saturation_scale: float = 1.5,
        fairness_lambda: float = 0.10,
        high_risk_threshold: float = 0.50,
        episode_length: Optional[int] = 30,
        random_start: bool = True,
        jev_shield: bool = False,
        city_cap: int = 2,
        floor_alpha: float = 0.50,
        norm_stats: Optional[NormalizationStats] = None,
        forecast_noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        budget_schedule: Optional[np.ndarray] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.cities = list(cities)
        self.n_cities = len(self.cities)
        self.daily_budget = int(daily_budget)
        self.margin_c = float(margin_c)
        self.risk_span_c = float(risk_span_c)
        self.saturation_scale = float(saturation_scale)
        self.fairness_lambda = float(fairness_lambda)
        self.high_risk_threshold = float(high_risk_threshold)
        self.episode_length = episode_length
        self.random_start = bool(random_start)
        self.jev_shield = bool(jev_shield)
        self.city_cap = int(city_cap)
        self.floor_alpha = float(floor_alpha)
        self.forecast_noise_std = float(forecast_noise_std)
        self.dropout_prob = float(dropout_prob)
        self.budget_schedule = budget_schedule
        self.render_mode = render_mode

        # Map city thresholds strictly in canonical city order
        thresh_map = dict(zip(thresholds_df["city_key"], thresholds_df["heat_threshold_p90"]))
        self.tau_p90 = np.array([float(thresh_map[c]) for c in self.cities], dtype=np.float64)

        # Pivot forecast dataframe into aligned (T, N) matrices
        df = forecast_df[forecast_df["city_key"].isin(self.cities)].copy()
        date_col = "forecast_date" if "forecast_date" in df.columns else "date"
        df = df.sort_values([date_col, "city_key"])

        pred_mean_col = (
            "predicted_temperature_2m_mean_next_day"
            if "predicted_temperature_2m_mean_next_day" in df.columns
            else "mean_ensemble"
        )
        pred_max_col = (
            "predicted_temperature_2m_max_next_day"
            if "predicted_temperature_2m_max_next_day" in df.columns
            else "max_ensemble"
        )
        act_max_col = (
            "actual_temperature_2m_max_next_day"
            if "actual_temperature_2m_max_next_day" in df.columns
            else "target_temperature_2m_max_next_day"
        )

        p_mean = df.pivot(index=date_col, columns="city_key", values=pred_mean_col)[self.cities]
        p_max = df.pivot(index=date_col, columns="city_key", values=pred_max_col)[self.cities]
        a_max = df.pivot(index=date_col, columns="city_key", values=act_max_col)[self.cities]

        if p_mean.isna().any().any() or p_max.isna().any().any() or a_max.isna().any().any():
            raise ValueError("Missing city-date entries detected in forecast_df.")

        self.dates = p_mean.index.astype(str).to_numpy()
        self.pred_mean = p_mean.to_numpy(dtype=np.float64)
        self.pred_max = p_max.to_numpy(dtype=np.float64)
        self.actual_max = a_max.to_numpy(dtype=np.float64)
        self.total_days = len(self.dates)

        if self.total_days < 2:
            raise ValueError("Dataset must contain at least 2 days.")

        self.norm_stats = norm_stats or NormalizationStats.fit(
            self.pred_mean, self.pred_max, self.tau_p90
        )

        # 70-D state: [scaled_T_mean, scaled_T_max, scaled_tau, forecast_risk, prev_alloc / B] x 14
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(self.n_cities * 5,), dtype=np.float32
        )
        # 14-D continuous priority vector mapped via Hamilton apportionment
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_cities,), dtype=np.float32
        )

        self._start_idx = 0
        self._step_idx = 0
        self._ep_len = self.total_days
        self._prev_alloc = np.zeros(self.n_cities, dtype=np.int64)
        self._cum_alloc = np.zeros(self.n_cities, dtype=np.int64)
        self._current_obs_mean = np.zeros(self.n_cities, dtype=np.float64)
        self._current_obs_max = np.zeros(self.n_cities, dtype=np.float64)

    def _compute_risk(self, tmax: np.ndarray) -> np.ndarray:
        return np.clip((tmax - (self.tau_p90 - self.margin_c)) / self.risk_span_c, 0.0, 1.0)

    def _compute_base_reward(self, actual_risk: np.ndarray, alloc: np.ndarray) -> float:
        denom = float(np.sum(actual_risk))
        if denom <= 1e-12:
            return 0.0
        coverage = 1.0 - np.exp(-alloc.astype(np.float64) / self.saturation_scale)
        return float(np.sum(actual_risk * coverage) / denom)

    def _sample_day_forecasts(self, day_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        pm = self.pred_mean[day_idx].copy()
        px = self.pred_max[day_idx].copy()
        if self.forecast_noise_std > 0.0:
            pm += self.np_random.normal(0.0, self.forecast_noise_std, size=self.n_cities)
            px += self.np_random.normal(0.0, self.forecast_noise_std, size=self.n_cities)
        if self.dropout_prob > 0.0:
            drop_mask = self.np_random.random(self.n_cities) < self.dropout_prob
            pm[drop_mask] = self.norm_stats.mu_mean
            px[drop_mask] = self.tau_p90[drop_mask] - self.margin_c
        return pm, px

    def _build_obs(self, pred_mean_day: np.ndarray, pred_max_day: np.ndarray, budget_today: int) -> np.ndarray:
        r_hat = self._compute_risk(pred_max_day)
        denom_b = max(budget_today, 1)
        features = np.stack(
            [
                (pred_mean_day - self.norm_stats.mu_mean) / self.norm_stats.std_mean,
                (pred_max_day - self.norm_stats.mu_max) / self.norm_stats.std_max,
                (self.tau_p90 - self.norm_stats.mu_tau) / self.norm_stats.std_tau,
                r_hat,
                self._prev_alloc.astype(np.float64) / denom_b,
            ],
            axis=1,
        )
        obs = np.clip(features.reshape(-1), -10.0, 10.0).astype(np.float32)
        return obs

    def _budget_for_step(self, day_idx: int) -> int:
        if self.budget_schedule is not None:
            return int(self.budget_schedule[day_idx])
        return self.daily_budget

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if self.episode_length is None or self.episode_length >= self.total_days:
            self._ep_len = self.total_days
            self._start_idx = 0
        else:
            self._ep_len = int(self.episode_length)
            max_start = self.total_days - self._ep_len
            self._start_idx = int(self.np_random.integers(0, max_start + 1)) if self.random_start else 0

        self._step_idx = 0
        self._prev_alloc = np.zeros(self.n_cities, dtype=np.int64)
        self._cum_alloc = np.zeros(self.n_cities, dtype=np.int64)

        day_idx = self._start_idx
        self._current_obs_mean, self._current_obs_max = self._sample_day_forecasts(day_idx)
        obs = self._build_obs(
            self._current_obs_mean, self._current_obs_max, self._budget_for_step(day_idx)
        )
        info = {"date": str(self.dates[day_idx]), "step": 0, "budget": self._budget_for_step(day_idx)}
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        day_idx = self._start_idx + self._step_idx
        budget_today = self._budget_for_step(day_idx)
        elapsed_day = self._step_idx + 1

        clipped_action = np.clip(np.asarray(action, dtype=np.float32), 0.0, 1.0)
        proposed_alloc = hamilton_apportionment(clipped_action, budget_today)

        actual_risk = self._compute_risk(self.actual_max[day_idx])
        forecast_risk = self._compute_risk(self._current_obs_max)
        pre_jev_reward = self._compute_base_reward(actual_risk, proposed_alloc)

        if self.jev_shield:
            executed_alloc, jev_audit = apply_jev_projection(
                proposed_alloc=proposed_alloc,
                cum_alloc_before=self._cum_alloc,
                elapsed_day=elapsed_day,
                budget=budget_today,
                city_cap=self.city_cap,
                floor_alpha=self.floor_alpha,
            )
        else:
            executed_alloc = proposed_alloc
            jev_audit = {
                "floor_target": int(np.floor((self.floor_alpha * budget_today * elapsed_day) / self.n_cities)),
                "pre_budget_violation": 0,
                "post_budget_violation": 0,
                "pre_city_cap_violation": int(np.any(executed_alloc > self.city_cap)),
                "post_city_cap_violation": int(np.any(executed_alloc > self.city_cap)),
                "pre_fairness_floor_violation": 0,
                "post_fairness_floor_violation": 0,
                "intervention": 0,
                "l1_drift": 0,
            }

        base_reward = self._compute_base_reward(actual_risk, executed_alloc)
        high_risk_mask = forecast_risk >= self.high_risk_threshold
        n_high_risk = int(np.sum(high_risk_mask))
        if n_high_risk > 0:
            unserved_frac = float(np.sum(executed_alloc[high_risk_mask] == 0)) / n_high_risk
            fairness_pen = self.fairness_lambda * unserved_frac
        else:
            fairness_pen = 0.0

        total_reward = base_reward - fairness_pen

        self._prev_alloc = executed_alloc.copy()
        self._cum_alloc += executed_alloc
        self._step_idx += 1
        terminated = self._step_idx >= self._ep_len
        truncated = False

        if not terminated:
            next_day_idx = self._start_idx + self._step_idx
            self._current_obs_mean, self._current_obs_max = self._sample_day_forecasts(next_day_idx)
            obs = self._build_obs(
                self._current_obs_mean, self._current_obs_max, self._budget_for_step(next_day_idx)
            )
        else:
            obs = self._build_obs(self._current_obs_mean, self._current_obs_max, budget_today)

        info: Dict[str, Any] = {
            "date": str(self.dates[day_idx]),
            "step": elapsed_day,
            "budget": budget_today,
            "base_reward": base_reward,
            "pre_jev_reward": pre_jev_reward,
            "fairness_penalty": fairness_pen,
            "proposed_allocation": proposed_alloc.copy(),
            "executed_allocation": executed_alloc.copy(),
            "cumulative_allocation": self._cum_alloc.copy(),
            "jev_shield_active": self.jev_shield,
            **jev_audit,
        }
        return obs, float(total_reward), terminated, truncated, info


def load_nuhi_env(
    split: str = "test",
    base_dir: Union[str, Path] = ".",
    jev_shield: bool = False,
    **kwargs: Any,
) -> HeatMonitoringEnv:
    """Convenience loader fitting normalization stats strictly on 2015-2021 OOS forecasts."""
    root = Path(base_dir)
    thresh_df = pd.read_csv(root / "reports/rl/city_heat_thresholds_train_p90.csv")
    train_df = pd.read_csv(root / "reports/forecasting/rl_forecasts/train_oos_forecasts_2015_2021.csv")

    tau_map = dict(zip(thresh_df["city_key"], thresh_df["heat_threshold_p90"]))
    tau_vec = np.array([float(tau_map[c]) for c in NUHI_CITIES], dtype=np.float64)
    stats = NormalizationStats.fit(
        train_df["predicted_temperature_2m_mean_next_day"].to_numpy(),
        train_df["predicted_temperature_2m_max_next_day"].to_numpy(),
        tau_vec,
    )

    split_files = {
        "train": "reports/forecasting/rl_forecasts/train_oos_forecasts_2015_2021.csv",
        "val": "reports/forecasting/rl_forecasts/validation_forecasts_2022_2023.csv",
        "test": "reports/forecasting/rl_forecasts/test_forecasts_2024_2025.csv",
    }
    if split not in split_files:
        raise ValueError(f"split must be one of {list(split_files)}, got {split!r}")

    eval_df = pd.read_csv(root / split_files[split])
    is_train = split == "train"
    kwargs.setdefault("episode_length", 30 if is_train else None)
    kwargs.setdefault("random_start", is_train)
    return HeatMonitoringEnv(
        forecast_df=eval_df,
        thresholds_df=thresh_df,
        jev_shield=jev_shield,
        norm_stats=stats,
        **kwargs,
    )


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    # 1. Run official Gymnasium API & observation/action space validation
    env_unshielded = load_nuhi_env(split="test", jev_shield=False)
    check_env(env_unshielded, skip_render_check=True)
    print("PASS: Gymnasium check_env passed (unshielded mode).")

    env_shielded = load_nuhi_env(split="test", jev_shield=True)
    check_env(env_shielded, skip_render_check=True)
    print("PASS: Gymnasium check_env passed (closed-loop JEV shield mode).")

    # 2. Run a deterministic 731-day forecast-risk rollout comparing unshielded vs JEV-shielded
    for mode_name, env in [("Unshielded", env_unshielded), ("JEV-Shielded", env_shielded)]:
        obs, _ = env.reset(seed=42)
        rewards, cap_viols, floor_viols, drifts = [], [], [], []
        done = False
        while not done:
            # Extract forecast risk r_hat (every 5th element starting at index 3)
            r_hat = obs[3::5]
            obs, _, terminated, truncated, info = env.step(r_hat)
            rewards.append(info["base_reward"])
            cap_viols.append(info["post_city_cap_violation"])
            floor_viols.append(info["post_fairness_floor_violation"])
            drifts.append(info["l1_drift"])
            done = terminated or truncated

        cum = info["cumulative_allocation"]
        print(
            f"[{mode_name}] Days={len(rewards)} | Mean R_base={np.mean(rewards):.4f} | "
            f"CapViolRate={np.mean(cap_viols):.4f} | FloorViolRate={np.mean(floor_viols):.4f} | "
            f"MeanL1Drift={np.mean(drifts):.4f} | MinCityUnits={cum.min()} | MaxCityUnits={cum.max()}"
        )
