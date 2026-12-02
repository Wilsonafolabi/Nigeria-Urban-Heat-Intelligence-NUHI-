# NUHI Exploratory Data Analysis Report

## 1. Dataset overview
- Input: `data\processed\era5_daily_2010_2025_oni\era5_daily_2010_2025_oni.csv`
- Rows: 81,816
- Columns: 95
- Cities: 14
- Geopolitical zones found: NC, NE, NW, SE, SS, SW
- Date range: 2010-01-01 to 2025-12-31
- Duplicate city/date rows: 0

## 2. City temperature profiles
See `tables/city_temperature_profiles.csv` and charts `01_city_mean_temperature.png` and `02_city_mean_daily_maximum.png`.

## 3. Seasonal and monthly patterns
Monthly and seasonal summaries are provided in the corresponding CSV tables. Seasons are grouped as DJF, MAM, JJA and SON.

## 4. Geographical comparison
See `tables/geopolitical_zone_temperature.csv` and `tables/zone_city_temperature_comparison.csv`. Zone comparisons are descriptive and do not establish causality.

## 5. ENSO comparison
Daily ONI values were grouped using thresholds of ONI >= +0.5, ONI <= -0.5, and values between these thresholds. These are exploratory threshold categories, not official NOAA episode declarations. See the ENSO summary tables and chart.

## 6. Weather relationships
Pearson correlations are in `tables/weather_correlation_matrix.csv`. Correlation describes linear association and must not be interpreted as evidence of causation.

## 7. Distributions and outlier screening
Temperature distributions and city-specific IQR screening are saved in the tables folder. Flagged values are retained; they are not automatically treated as erroneous observations.

## 8. Next-day forecast targets
- Missing next-day mean targets: 14
- Missing next-day maximum targets: 14
Target distributions are available in `tables/next_day_target_distributions.csv`.

## 9. Chronological evaluation design
- Training: 2010-01-01 to 2021-12-31
- Validation: 2022-01-01 to 2023-12-31
- Test: 2024-01-01 to 2025-12-31
No random row-level split is used. The city-specific 95th percentile daily maximum temperature thresholds were calculated using the training period only and saved in `tables/training_only_city_heat_thresholds.csv`.

## 10. Important interpretation limitations
- ERA5 is reanalysis data, not direct ground-station observation.
- The spatial resolution does not support street-level temperature claims.
- ENSO comparisons are descriptive and do not establish ENSO causation.
- IQR outlier flags identify unusual values for review; they do not prove measurement or data errors.
- The 95th percentile thresholds are statistical research thresholds, not public-health warning thresholds.
- ONI alignment uses the availability proxies documented in the alignment stage; these are not exact historical real-time data vintages.

## 11. Structural checks
- Expected rows: 81,816
- Actual rows: 81,816
- Expected cities: 14
- Actual cities: 14
- Duplicate city/date rows: 0
- Target missing counts: {'target_temperature_2m_mean_next_day': 14, 'target_temperature_2m_max_next_day': 14}

## 12. Generated outputs
- `charts/`: EDA visualisations
- `tables/`: CSV summaries and diagnostic tables
- `detected_columns.json`: detected dataset schema
- `chronological_split_definition.json`: fixed evaluation dates