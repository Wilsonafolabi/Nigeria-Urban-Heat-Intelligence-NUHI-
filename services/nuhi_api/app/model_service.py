from pathlib import Path
import os
import re
from typing import Any

import lightgbm as lgb
import pandas as pd


PROJECT_ROOT = Path(
    os.environ.get("NUHI_PROJECT_ROOT", Path(__file__).resolve().parents[3])
).resolve()

MODEL_DIR = (
    PROJECT_ROOT
    / "reports"
    / "forecasting"
    / "oni_ablation_corrected"
    / "models"
)

# Exact categorical values and order stored in the trained LightGBM models.
CITY_CATEGORIES = [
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


class ForecastModelService:
    def __init__(self):
        self.models: dict[str, lgb.Booster] = {}
        self.model_files: dict[str, str] = {}
        self.errors: dict[str, str] = {}

    @staticmethod
    def _target_from_filename(path: Path) -> str | None:
        name = re.sub(r"[^a-z0-9]", "", path.stem.lower())

        if "nooni" not in name and "withoutoni" not in name:
            return None

        if "mean" in name:
            return "mean_temperature"

        if "max" in name:
            return "max_temperature"

        return None

    def load(self) -> None:
        self.models.clear()
        self.model_files.clear()
        self.errors.clear()

        if not MODEL_DIR.exists():
            self.errors["model_directory"] = (
                f"Model directory not found: {MODEL_DIR}"
            )
            return

        candidates = sorted(
            p for p in MODEL_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".txt", ".model"}
        )

        for target in ("mean_temperature", "max_temperature"):
            matching = [
                p for p in candidates
                if self._target_from_filename(p) == target
            ]

            if not matching:
                self.errors[target] = (
                    "No matching No-ONI model file found. "
                    "Expected a filename containing the target "
                    "and 'no_oni' or 'nooni'."
                )
                continue

            # Prefer the most recently modified matching candidate.
            matching.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            selected = matching[0]

            try:
                booster = lgb.Booster(model_file=str(selected))
                names = booster.feature_name()

                if len(names) != 82:
                    raise ValueError(
                        f"Expected 82 features, model contains {len(names)}."
                    )

                stored_categories = (
                    booster.pandas_categorical[0]
                    if booster.pandas_categorical
                    else None
                )
                if stored_categories != CITY_CATEGORIES:
                    raise ValueError(
                        "Model city categories do not match API categories: "
                        f"{stored_categories}"
                    )

                self.models[target] = booster
                self.model_files[target] = str(selected.relative_to(PROJECT_ROOT))

            except Exception as exc:
                self.errors[target] = (
                    f"Could not load {selected.name}: {exc}"
                )

    @property
    def ready(self) -> bool:
        return (
            "mean_temperature" in self.models
            and "max_temperature" in self.models
        )

    def metadata(self) -> dict[str, Any]:
        result = {}
        for target in ("mean_temperature", "max_temperature"):
            booster = self.models.get(target)
            result[target] = {
                "loaded": booster is not None,
                "file": self.model_files.get(target),
                "feature_count": len(booster.feature_name()) if booster else None,
                "error": self.errors.get(target),
            }
        return result

    def predict(self, features: dict[str, Any]) -> dict[str, float]:
        if not self.ready:
            raise RuntimeError("Both forecasting models must be loaded.")

        predictions = {}

        for target, booster in self.models.items():
            expected = booster.feature_name()
            missing = [name for name in expected if name not in features]
            extra = [name for name in features if name not in expected]

            if missing or extra:
                raise ValueError({
                    "missing_features": missing,
                    "unexpected_features": extra,
                    "expected_feature_count": len(expected),
                })

            row = {name: features[name] for name in expected}
            frame = pd.DataFrame([row], columns=expected)

            # city_key was the categorical city identifier in training.
            if "city_key" in frame.columns:
                city = str(frame.loc[0, "city_key"])
                if city not in CITY_CATEGORIES:
                    raise ValueError(
                        f"Unknown city_key '{city}'. "
                        f"Expected one of: {CITY_CATEGORIES}"
                    )
                frame["city_key"] = pd.Categorical(
                    [city], categories=CITY_CATEGORIES
                )

            value = float(booster.predict(frame)[0])
            predictions[target] = value

        return predictions


forecast_service = ForecastModelService()
