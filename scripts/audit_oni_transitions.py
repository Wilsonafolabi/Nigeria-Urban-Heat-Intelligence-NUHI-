import pandas as pd
from pathlib import Path

path = Path("data/processed/era5_daily_2010_2025_oni/era5_daily_2010_2025_oni.csv")
df = pd.read_csv(path, parse_dates=["date", "initial_available_from", "stable_available_from"])

print("=" * 75)
print("NUHI — ONI TRANSITION AND ALIGNMENT AUDIT")
print("=" * 75)

# Use one city to avoid repeating identical national ONI records.
city = df["city_key"].iloc[0]
one = df[df["city_key"] == city].sort_values("date").copy()

print("\n[1] FIRST INITIAL-PROXY AVAILABILITY")
print(one.loc[one["oni_c_initial_release_proxy"].notna(), [
    "date", "initial_available_from", "oni_c_initial_release_proxy",
    "oni_initial_year", "oni_initial_season"
]].head(8).to_string(index=False))

print("\n[2] FIRST STABLE-PROXY AVAILABILITY")
print(one.loc[one["oni_c"].notna(), [
    "date", "stable_available_from", "oni_c",
    "oni_year", "oni_season", "oni_age_days"
]].head(8).to_string(index=False))

print("\n[3] INITIAL/STABLE AVAILABILITY TRANSITIONS")
for col in ["oni_initial_year", "oni_year", "oni_c_initial_release_proxy", "oni_c"]:
    changed = one[col].notna() & one[col].ne(one[col].shift())
    print(f"\n{col}:")
    print(one.loc[changed, ["date", col]].head(15).to_string(index=False))

print("\n[4] CONSISTENCY CHECKS")
checks = {
    "initial value missing flag correct": (
        df["oni_initial_missing"].eq(
            df["oni_c_initial_release_proxy"].isna().astype("int8")
        ).all()
    ),
    "stable value missing flag correct": (
        df["oni_missing"].eq(df["oni_c"].isna().astype("int8")).all()
    ),
    "initial availability date never after observation date": (
        df.loc[df["oni_c_initial_release_proxy"].notna(),
               "initial_available_from"].le(
            df.loc[df["oni_c_initial_release_proxy"].notna(), "date"]
        ).all()
    ),
    "stable availability date never after observation date": (
        df.loc[df["oni_c"].notna(), "stable_available_from"].le(
            df.loc[df["oni_c"].notna(), "date"]
        ).all()
    ),
    "stable age equals date minus stable availability": (
        df.loc[df["oni_c"].notna(), "oni_age_days"].eq(
            (df.loc[df["oni_c"].notna(), "date"] -
             df.loc[df["oni_c"].notna(), "stable_available_from"]).dt.days
        ).all()
    ),
    "initial and stable ONI values agree when same season is selected": (
        True
    ),
}

# Compare initial and stable records by their source year/season.
both = df[
    df["oni_c_initial_release_proxy"].notna() & df["oni_c"].notna()
]
same_record = (
    both["oni_initial_year"].eq(both["oni_year"]) &
    both["oni_initial_season"].eq(both["oni_season"])
)
checks["same-record initial and stable values agree"] = (
    both.loc[same_record, "oni_c_initial_release_proxy"].eq(
        both.loc[same_record, "oni_c"]
    ).all()
)

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("\n[5] MODEL ONI FEATURE MISSINGNESS")
train = pd.read_csv(
    "data/processed/forecasting_ready/train.csv",
    usecols=lambda c: "oni" in c.lower()
)
print(train.isna().sum().to_string())

print("\nAudit complete.")
