from pathlib import Path
import pandas as pd

path = Path(
    "data/processed/era5_daily_2010_2025_oni/"
    "era5_daily_2010_2025_oni.csv"
)

df = pd.read_csv(path)
df["date"] = pd.to_datetime(df["date"])
df["stable_available_from"] = pd.to_datetime(
    df["stable_available_from"]
)

checks = {}

checks["total_rows_correct"] = len(df) == 81816
checks["14_cities"] = df["city_key"].nunique() == 14
checks["unique_city_date"] = not df.duplicated(
    ["city_key", "date"]
).any()

city_counts = df.groupby("city_key").size()
checks["equal_city_day_counts"] = (
    city_counts.nunique() == 1
    and city_counts.iloc[0] == 5844
)

available = df["oni_c"].notna()

checks["no_future_oni"] = (
    df.loc[available, "stable_available_from"]
    .le(df.loc[available, "date"])
    .all()
)

checks["nonnegative_oni_age"] = (
    df.loc[available, "oni_age_days"].ge(0).all()
)

checks["no_missing_age_when_oni_exists"] = (
    df.loc[available, "oni_age_days"].notna().all()
)

checks["same_oni_across_cities"] = (
    df.groupby("date")["oni_c"].nunique(dropna=True).le(1).all()
)

checks["first_stable_date"] = (
    df.loc[available, "date"].min()
    == pd.Timestamp("2010-05-06")
)

print("=" * 55)
print("NUHI — ONI ALIGNMENT AUDIT")
print("=" * 55)

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("\nRecords per city:")
print(city_counts.to_string())

print("\nONI availability:")
print(f"Available: {available.sum():,}")
print(f"Missing: {(~available).sum():,}")

print("\nOverall result:")
if all(checks.values()):
    print("ONI ALIGNMENT AUDIT PASSED")
else:
    print("ONI ALIGNMENT AUDIT FAILED — investigate failed checks.")
    raise SystemExit(1)
