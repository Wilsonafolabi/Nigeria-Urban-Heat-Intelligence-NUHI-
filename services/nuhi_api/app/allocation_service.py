from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FORECAST_DIR = PROJECT_ROOT / "reports" / "forecasting" / "rl_forecasts"
TRAIN_FILE = FORECAST_DIR / "train_oos_forecasts_2015_2021.csv"

MODEL_FILE = (
    PROJECT_ROOT
    / "reports"
    / "rl"
    / "models"
    / "ppo_heat_monitoring_fairness_aware.zip"
)

BUDGET = 7
N_CITIES = 14
SCALE = 1.5
HIGH_RISK_THRESHOLD = 0.5
FAIRNESS_PENALTY = 0.10

EXPECTED_CITIES = [
    "abeokuta",
    "abuja",
    "benin_city",
    "enugu",
    "ibadan",
    "ile_ife",
    "jos",
    "kaduna",
    "kano",
    "lagos",
    "maiduguri",
    "onitsha",
    "osogbo",
    "port_harcourt",
]


def _pick_column(frame, candidates):
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(
        f"Missing expected column. Tried {candidates}. "
        f"Available: {list(frame.columns)}"
    )


class AllocationService:
    def __init__(self):
        self.model = None
        self.cities = None
        self.thresholds = None
        self.MM = self.MS = None
        self.XM = self.XS = None
        self.TM = self.TS = None

    def load(self):
        if not TRAIN_FILE.exists():
            raise FileNotFoundError(f"Training forecast file not found: {TRAIN_FILE}")

        if not MODEL_FILE.exists():
            raise FileNotFoundError(f"PPO checkpoint not found: {MODEL_FILE}")

        raw = pd.read_csv(TRAIN_FILE)

        date_col = _pick_column(raw, ["forecast_date", "date"])
        city_col = _pick_column(raw, ["city_key"])
        mean_col = _pick_column(raw, [
            "predicted_temperature_2m_mean_next_day",
            "prediction_temperature_2m_mean_next_day",
            "pred_temperature_2m_mean_next_day",
            "predicted_mean",
        ])
        max_col = _pick_column(raw, [
            "predicted_temperature_2m_max_next_day",
            "prediction_temperature_2m_max_next_day",
            "pred_temperature_2m_max_next_day",
            "predicted_max",
        ])
        actual_max_col = _pick_column(raw, [
            "target_temperature_2m_max_next_day",
            "actual_temperature_2m_max_next_day",
            "temperature_2m_max_next_day",
        ])

        train = pd.DataFrame({
            "date": pd.to_datetime(raw[date_col]),
            "city": raw[city_col].astype(str),
            "pm": pd.to_numeric(raw[mean_col]),
            "px": pd.to_numeric(raw[max_col]),
            "ax": pd.to_numeric(raw[actual_max_col]),
        }).sort_values(["date", "city"]).reset_index(drop=True)

        self.cities = sorted(train["city"].unique().tolist())

        if self.cities != EXPECTED_CITIES:
            raise ValueError(
                f"Training city order mismatch. "
                f"Expected {EXPECTED_CITIES}; received {self.cities}"
            )

        if train[["pm", "px", "ax"]].isna().any().any():
            raise ValueError("Training forecast data contains missing values.")

        if not train.groupby("date")["city"].nunique().eq(N_CITIES).all():
            raise ValueError("Training data does not contain all 14 cities per date.")

        # Match Notebook 14/15: all statistics are fitted on training OOS only.
        self.thresholds = (
            train.groupby("city")["ax"]
            .quantile(0.90)
            .reindex(self.cities)
        )

        if self.thresholds.isna().any():
            raise ValueError("Could not calculate every city P90 threshold.")

        self.MM = float(train["pm"].mean())
        self.MS = float(train["pm"].std() or 1)

        self.XM = float(train["px"].mean())
        self.XS = float(train["px"].std() or 1)

        self.TM = float(self.thresholds.mean())
        self.TS = float(self.thresholds.std() or 1)

        self.model = PPO.load(str(MODEL_FILE), device="cpu")

        if self.model.observation_space.shape != (N_CITIES * 5,):
            raise ValueError(
                f"Unexpected PPO observation shape: "
                f"{self.model.observation_space.shape}"
            )

        if self.model.action_space.shape != (N_CITIES,):
            raise ValueError(
                f"Unexpected PPO action shape: {self.model.action_space.shape}"
            )

        return {
            "status": "loaded",
            "model": MODEL_FILE.name,
            "cities": len(self.cities),
            "observation_size": N_CITIES * 5,
            "budget_units_per_day": BUDGET,
            "training_rows": len(train),
        }

    @staticmethod
    def allocate(action):
        s = np.maximum(
            np.nan_to_num(np.asarray(action, dtype=float).reshape(-1)),
            0,
        ) + 1e-8

        if len(s) != N_CITIES:
            raise ValueError("PPO action must contain exactly 14 values.")

        q = s / s.sum() * BUDGET
        allocation = np.floor(q).astype(int)

        remainder = BUDGET - allocation.sum()

        if remainder:
            allocation[
                np.argsort(-(q - allocation), kind="stable")[:remainder]
            ] += 1

        if allocation.sum() != BUDGET:
            raise RuntimeError("Allocation budget conservation failed.")

        return allocation

    def optimize(self, forecasts, previous=None):
        if self.model is None:
            raise RuntimeError("Allocation service has not been loaded.")

        if len(forecasts) != N_CITIES:
            raise ValueError("Exactly 14 city forecasts are required.")

        frame = pd.DataFrame(forecasts)

        required = {"city_key", "predicted_mean", "predicted_max"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Forecast entries must contain {required}.")

        frame["city_key"] = frame["city_key"].astype(str)
        frame = frame.set_index("city_key").reindex(self.cities)

        if frame[["predicted_mean", "predicted_max"]].isna().any().any():
            raise ValueError("Missing forecast values or invalid city keys.")

        if previous is None:
            previous = np.zeros(N_CITIES, dtype=np.float32)
        else:
            previous = np.asarray(previous, dtype=np.float32)

        if previous.shape != (N_CITIES,):
            raise ValueError("Previous allocation must contain 14 values.")

        if np.any(previous < 0):
            raise ValueError("Previous allocation cannot contain negative values.")

        if not np.all(np.isfinite(previous)):
            raise ValueError("Previous allocation contains non-finite values.")

        mean_values = frame["predicted_mean"].to_numpy(dtype=float)
        max_values = frame["predicted_max"].to_numpy(dtype=float)
        thresholds = self.thresholds.to_numpy(dtype=float)

        forecast_risk = np.clip(
            (max_values - (thresholds - 3)) / 6,
            0,
            1,
        )

        observation = np.column_stack([
            (mean_values - self.MM) / self.MS,
            (max_values - self.XM) / self.XS,
            (thresholds - self.TM) / self.TS,
            forecast_risk,
            previous / BUDGET,
        ]).astype(np.float32).ravel()

        observation = np.clip(observation, -10, 10)

        action, _ = self.model.predict(
            observation,
            deterministic=True,
        )

        raw_allocation = self.allocate(action)
        city_cap = max(2, int(np.ceil(BUDGET / 4.0)))
        allocation, jev_audit = self.apply_jev(raw_allocation, previous, elapsed_day=1, city_cap=city_cap)

        high_risk = forecast_risk >= HIGH_RISK_THRESHOLD
        high_risk_count = int(high_risk.sum())
        unserved_count = int(
            (high_risk & (allocation == 0)).sum()
        )

        penalty = (
            FAIRNESS_PENALTY * unserved_count / high_risk_count
            if high_risk_count
            else 0.0
        )

        results = []
        for i, city in enumerate(self.cities):
            results.append({
                "city_key": city,
                "predicted_mean": float(mean_values[i]),
                "predicted_max": float(max_values[i]),
                "training_p90_threshold": float(thresholds[i]),
                "forecast_risk": float(forecast_risk[i]),
                "previous_allocation": int(previous[i]),
                "raw_ppo_allocation": int(raw_allocation[i]),
                "jev_corrected_allocation": int(allocation[i]),
                "allocated_units": int(allocation[i]),
                "high_risk": bool(high_risk[i]),
            })

        return {
            "allocation": results,
            "total_units": int(allocation.sum()),
            "budget_units": BUDGET,
            "high_risk_cities": high_risk_count,
            "high_risk_unserved": unserved_count,
            "fairness_penalty": float(penalty),
            "model": MODEL_FILE.name,
            "observation_size": int(observation.size),
            "raw_ppo_allocation": [int(v) for v in raw_allocation],
            "jev_corrected_allocation": [int(v) for v in allocation],
            "final_verified_allocation": [int(v) for v in allocation],
            "jev_audit": jev_audit,
        }

    @staticmethod
    def apply_jev(proposed, cumulative_before=None, elapsed_day=1, city_cap=2):
        """Deterministic JEV projection preserving budget and city cap."""
        a = np.clip(np.asarray(proposed, dtype=np.int64).reshape(-1), 0, city_cap)
        cumulative_before = (
            np.zeros(N_CITIES, dtype=np.int64)
            if cumulative_before is None
            else np.asarray(cumulative_before, dtype=np.int64).reshape(-1)
        )
        if cumulative_before.size != N_CITIES:
            raise ValueError("Cumulative allocation must contain exactly 14 values.")

        original = np.asarray(proposed, dtype=np.int64).reshape(-1)
        pre_budget = int(original.sum() != BUDGET or np.any(original < 0))
        pre_cap = int(np.any(original > city_cap))
        floor_target = int(np.floor((0.50 * BUDGET * elapsed_day) / N_CITIES))

        while int(a.sum()) > BUDGET:
            eligible = np.where(a > 0)[0]
            if not len(eligible):
                break
            surplus = (cumulative_before[eligible] + a[eligible]) - floor_target
            chosen = eligible[np.lexsort((eligible, -surplus))[0]]
            a[chosen] -= 1

        while int(a.sum()) < BUDGET:
            eligible = np.where(a < city_cap)[0]
            if not len(eligible):
                break
            deficit = floor_target - (cumulative_before[eligible] + a[eligible])
            chosen = eligible[np.lexsort((eligible, -deficit))[0]]
            a[chosen] += 1

        post_budget = int(a.sum() != BUDGET or np.any(a < 0))
        post_cap = int(np.any(a > city_cap))
        post_floor = int(np.any((cumulative_before + a) < floor_target))

        return a, {
            "floor_target": floor_target,
            "pre_budget_violation": pre_budget,
            "pre_city_cap_violation": pre_cap,
            "post_budget_violation": post_budget,
            "post_city_cap_violation": post_cap,
            "post_fairness_floor_violation": post_floor,
            "intervention": int(np.any(a != original) or pre_budget or pre_cap),
            "l1_drift": int(np.abs(a - original).sum()),
        }


allocation_service = AllocationService()
