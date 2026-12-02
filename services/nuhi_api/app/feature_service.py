from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .model_service import CITY_CATEGORIES, PROJECT_ROOT


DAILY_DATASET = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "era5_daily_2010_2025"
    / "era5_daily_2010_2025.csv"
)


class HistoricalFeatureService:
    def __init__(self):
        self.data: pd.DataFrame | None = None
        self.errors: list[str] = []

    def load(self) -> None:
        self.data = None
        self.errors.clear()

        if not DAILY_DATASET.exists():
            self.errors.append(f"Dataset not found: {DAILY_DATASET}")
            return

        try:
            df = pd.read_csv(
                DAILY_DATASET,
                parse_dates=["date"],
                low_memory=False,
            )

            required = {"city_key", "date"}
            missing = required - set(df.columns)
            if missing:
                raise ValueError(
                    f"Daily dataset missing required columns: {sorted(missing)}"
                )

            df["city_key"] = df["city_key"].astype(str).str.lower()
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()

            if df.duplicated(["city_key", "date"]).any():
                raise ValueError(
                    "Daily dataset contains duplicate city/date records."
                )

            available_cities = set(df["city_key"].unique())
            missing_cities = set(CITY_CATEGORIES) - available_cities
            if missing_cities:
                raise ValueError(
                    f"Dataset missing cities: {sorted(missing_cities)}"
                )

            self.data = df.set_index(["city_key", "date"]).sort_index()

        except Exception as exc:
            self.errors.append(str(exc))
            self.data = None

    @property
    def ready(self) -> bool:
        return self.data is not None

    def metadata(self) -> dict[str, Any]:
        if self.data is None:
            return {
                "loaded": False,
                "path": str(DAILY_DATASET),
                "error": self.errors,
            }

        dates = self.data.index.get_level_values("date")
        cities = self.data.index.get_level_values("city_key")

        return {
            "loaded": True,
            "path": str(DAILY_DATASET.relative_to(PROJECT_ROOT)),
            "rows": len(self.data),
            "cities": int(cities.nunique()),
            "start_date": dates.min().date().isoformat(),
            "end_date": dates.max().date().isoformat(),
        }

    @staticmethod
    def _target_date_features(target_date: date) -> dict[str, Any]:
        month = target_date.month
        day_of_year = target_date.timetuple().tm_yday
        day_of_week = target_date.weekday()

        return {
            "target_month": month,
            "target_day_of_year": day_of_year,
            "target_day_of_week": day_of_week,
            "target_is_weekend": int(day_of_week >= 5),
            "target_month_sin": float(
                np.sin(2 * np.pi * month / 12)
            ),
            "target_month_cos": float(
                np.cos(2 * np.pi * month / 12)
            ),
            "target_day_of_year_sin": float(
                np.sin(2 * np.pi * day_of_year / 365.25)
            ),
            "target_day_of_year_cos": float(
                np.cos(2 * np.pi * day_of_year / 365.25)
            ),
        }

    def build_features(
        self,
        city_key: str,
        origin_date: date,
        expected_features: list[str],
    ) -> dict[str, Any]:

        if self.data is None:
            raise RuntimeError("Historical feature dataset is not loaded.")

        city_key = city_key.strip().lower()

        if city_key not in CITY_CATEGORIES:
            raise ValueError(
                f"Unknown city_key '{city_key}'. "
                f"Expected one of: {CITY_CATEGORIES}"
            )

        origin_timestamp = pd.Timestamp(origin_date)

        try:
            row = self.data.loc[(city_key, origin_timestamp)]
        except KeyError as exc:
            raise ValueError(
                f"No historical record found for {city_key} "
                f"on {origin_date.isoformat()}."
            ) from exc

        if isinstance(row, pd.DataFrame):
            raise ValueError(
                f"Multiple records found for {city_key} on {origin_date}."
            )

        values = row.to_dict()
        values["city_key"] = city_key

        target_date = origin_date + timedelta(days=1)
        values.update(self._target_date_features(target_date))

        missing = [
            name for name in expected_features
            if name not in values
        ]
        if missing:
            raise ValueError({
                "message": "Historical dataset cannot build the model feature vector.",
                "missing_features": missing,
            })

        features = {
            name: values[name]
            for name in expected_features
        }

        invalid = [
            name for name, value in features.items()
            if pd.isna(value)
        ]
        if invalid:
            raise ValueError({
                "message": (
                    "Some model features are unavailable for this "
                    "city and origin date. This commonly occurs near "
                    "the beginning of the historical dataset because "
                    "lag and rolling windows need prior observations."
                ),
                "invalid_features": invalid,
            })

        # Convert NumPy scalar values to ordinary Python values.
        for name, value in features.items():
            if isinstance(value, np.generic):
                features[name] = value.item()

        return features


feature_service = HistoricalFeatureService()
