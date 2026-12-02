from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "paper1"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

AGRO_ZONES = {
    "kano": "Sahel / Sudan Savanna (North)",
    "maiduguri": "Sahel / Sudan Savanna (North)",
    "abuja": "Guinea Savanna & Plateau (Central)",
    "kaduna": "Guinea Savanna & Plateau (Central)",
    "jos": "Guinea Savanna & Plateau (Central)",
    "lagos": "Tropical Rainforest & Coastal (South)",
    "ibadan": "Tropical Rainforest & Coastal (South)",
    "abeokuta": "Tropical Rainforest & Coastal (South)",
    "ile_ife": "Tropical Rainforest & Coastal (South)",
    "osogbo": "Tropical Rainforest & Coastal (South)",
    "benin_city": "Tropical Rainforest & Coastal (South)",
    "onitsha": "Tropical Rainforest & Coastal (South)",
    "enugu": "Tropical Rainforest & Coastal (South)",
    "port_harcourt": "Tropical Rainforest & Coastal (South)",
}

CITY_COORDS = {
    "abeokuta": (7.16, 3.35),
    "abuja": (9.06, 7.49),
    "benin_city": (6.34, 5.63),
    "enugu": (6.44, 7.50),
    "ibadan": (7.38, 3.95),
    "ile_ife": (7.48, 4.56),
    "jos": (9.90, 8.86),
    "kaduna": (10.52, 7.44),
    "kano": (12.00, 8.52),
    "lagos": (6.45, 3.39),
    "maiduguri": (11.83, 13.15),
    "onitsha": (6.15, 6.79),
    "osogbo": (7.77, 4.56),
    "port_harcourt": (4.82, 7.01),
}


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def find_col_matching(df: pd.DataFrame, must_have: list[str], exclude: list[str] | None = None) -> str | None:
    exclude = exclude or []
    for c in df.columns:
        cl = c.lower()
        if all(k in cl for k in must_have) and not any(x in cl for x in exclude):
            return c
    return None


def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def moving_block_bootstrap(
    y_true_mat: np.ndarray,
    y_pred_mat: np.ndarray,
    ref_pred_mat: np.ndarray | None = None,
    block_len: int = 7,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_days = y_true_mat.shape[0]
    n_blocks = int(np.ceil(n_days / block_len))
    max_start = max(1, n_days - block_len + 1)

    daily_mse = np.mean((y_true_mat - y_pred_mat) ** 2, axis=1)
    daily_mae = np.mean(np.abs(y_true_mat - y_pred_mat), axis=1)

    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n_days]

    boot_rmse = np.sqrt(np.mean(daily_mse[idx], axis=1))
    boot_mae = np.mean(daily_mae[idx], axis=1)

    out = {
        "rmse_ci_low": float(np.percentile(boot_rmse, 2.5)),
        "rmse_ci_high": float(np.percentile(boot_rmse, 97.5)),
        "mae_ci_low": float(np.percentile(boot_mae, 2.5)),
        "mae_ci_high": float(np.percentile(boot_mae, 97.5)),
        "delta_rmse_vs_ens": np.nan,
        "p_value_vs_ens": np.nan,
    }

    if ref_pred_mat is not None:
        ref_daily_mse = np.mean((y_true_mat - ref_pred_mat) ** 2, axis=1)
        ref_boot_rmse = np.sqrt(np.mean(ref_daily_mse[idx], axis=1))
        diff = boot_rmse - ref_boot_rmse
        p_val = 2.0 * min(float(np.mean(diff <= 0.0)), float(np.mean(diff >= 0.0)))
        out["delta_rmse_vs_ens"] = float(np.sqrt(np.mean(daily_mse)) - np.sqrt(np.mean(ref_daily_mse)))
        out["p_value_vs_ens"] = min(1.0, p_val)

    return out


def generate_figures(
    eval_df: pd.DataFrame,
    overall_df: pd.DataFrame,
    p90_df: pd.DataFrame,
    city_df: pd.DataFrame,
    date_col: str,
    tmax_true_col: str,
    lgb_col: str | None,
    lstm_col: str | None,
    ens_col: str,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Fig 1: Spatial Distribution of 14 Nigerian Cities & Training P90 Heat Thresholds
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=300)
    zone_colors = {
        "Sahel / Sudan Savanna (North)": "#dc2626",
        "Guinea Savanna & Plateau (Central)": "#d97706",
        "Tropical Rainforest & Coastal (South)": "#0284c7",
    }
    for zone, zgrp in city_df.groupby("Zone"):
        lats = [CITY_COORDS[c][0] for c in zgrp["City"]]
        lons = [CITY_COORDS[c][1] for c in zgrp["City"]]
        sizes = (zgrp["Train_P90_Thresh_C"] - 26.0) * 35.0
        ax.scatter(lons, lats, s=sizes, c=zone_colors[zone], alpha=0.85, edgecolors="#0f172a", linewidth=1.1, label=zone, zorder=4)
        for _, r in zgrp.iterrows():
            lat, lon = CITY_COORDS[r["City"]]
            label = f"{r['City'].replace('_', ' ').title()} ({r['Train_P90_Thresh_C']:.1f}°C)"
            ax.annotate(label, (lon, lat), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("NUHI 14-City Network: Agro-Ecological Zones & Training P90 Heat Thresholds", fontweight="bold", pad=10)
    ax.set_xlim(2.5, 14.3)
    ax.set_ylim(4.0, 13.0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_agro_zones_p90_map.png", dpi=300)
    plt.close(fig)

    # Fig 2: Model Comparison with 7-Day Block-Bootstrap 95% CIs
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=300)
    models = overall_df["Model"].tolist()
    rmses = overall_df["RMSE_C"].to_numpy()
    ci_lows = [float(s.strip("[]").split(",")[0]) for s in overall_df["RMSE_95CI"]]
    ci_highs = [float(s.strip("[]").split(",")[1]) for s in overall_df["RMSE_95CI"]]
    yerr = np.vstack([rmses - np.array(ci_lows), np.array(ci_highs) - rmses])
    colors = [
        "#94a3b8" if "Persistence" in m
        else ("#059669" if "Ensemble" in m else ("#6366f1" if "Full-ONI" in m else "#2563eb"))
        for m in models
    ]

    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, rmses, xerr=yerr, color=colors, edgecolor="#0f172a", height=0.55, capsize=4, error_kw={"elinewidth": 1.3})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("Next-Day T_max Test RMSE (°C) with 95% Block-Bootstrap CI")
    ax.set_title("2024–2025 Holdout Benchmark Across All 14 Nigerian Cities (n = 10,220)", fontweight="bold", pad=10)
    ax.set_xlim(0, max(ci_highs) * 1.20)
    for bar, val in zip(bars, rmses):
        ax.text(val + 0.09, bar.get_y() + bar.get_height() / 2, f"{val:.4f} °C", va="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_model_rmse_bootstrap_ci.png", dpi=300)
    plt.close(fig)

    # Fig 3: Per-City RMSE Comparison (LightGBM vs LSTM vs 50/50 Ensemble)
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
    cdf = city_df.sort_values("Ensemble_RMSE_C").reset_index(drop=True)
    x = np.arange(len(cdf))
    w = 0.27
    if "LGBM_RMSE_C" in cdf.columns:
        ax.bar(x - w, cdf["LGBM_RMSE_C"], width=w, label="LightGBM (No-ONI)", color="#3b82f6")
    if "LSTM_RMSE_C" in cdf.columns:
        ax.bar(x, cdf["LSTM_RMSE_C"], width=w, label="PyTorch LSTM (Refit)", color="#f59e0b")
    ax.bar(x + w, cdf["Ensemble_RMSE_C"], width=w, label="50/50 LGBM + LSTM Ensemble", color="#10b981", edgecolor="#064e3b")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").title() for c in cdf["City"]], rotation=32, ha="right")
    ax.set_ylabel("Next-Day T_max RMSE (°C)")
    ax.set_title("Spatial Generalization: Per-City Test RMSE Across Nigeria's 14 Cities", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_per_city_rmse_comparison.png", dpi=300)
    plt.close(fig)

    # Fig 4: Extreme-Heat Tail (P90) Alert Skill (Precision, Recall, F1, CSI)
    fig, ax = plt.subplots(figsize=(8.8, 4.5), dpi=300)
    metrics_cols = ["Precision", "Recall_HitRate", "F1_Score", "CSI_ThreatScore"]
    metric_labels = ["Precision", "Recall (Hit Rate)", "F1-Score", "CSI (Threat Score)"]
    x = np.arange(len(metrics_cols))
    n_m = len(p90_df)
    width = 0.78 / max(1, n_m)
    palette = ["#94a3b8", "#6366f1", "#3b82f6", "#f59e0b", "#10b981"]
    for idx, (_, row) in enumerate(p90_df.iterrows()):
        vals = [row[c] for c in metrics_cols]
        offset = (idx - (n_m - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.92, label=row["Model"], color=palette[idx % len(palette)])
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Skill Score (0 to 1)")
    ax.set_title("Operational Extreme-Heat Alert Skill (Days >= Training P90 Threshold)", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_extreme_p90_alert_skill.png", dpi=300)
    plt.close(fig)

    # Fig 5: Monthly Residual Bias Trajectory (LightGBM vs LSTM vs 50/50 Ensemble)
    fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=300)
    tmp = eval_df.copy()
    tmp["ym"] = pd.to_datetime(tmp[date_col]).dt.to_period("M").astype(str)
    months = sorted(tmp["ym"].unique())
    if lgb_col and lgb_col in tmp.columns:
        b_lgb = tmp.groupby("ym").apply(lambda g: float(np.mean(g[lgb_col] - g[tmax_true_col])), include_groups=False).reindex(months)
        ax.plot(months, b_lgb, marker="o", markersize=4, linewidth=1.6, color="#3b82f6", label="LightGBM (No-ONI)")
    if lstm_col and lstm_col in tmp.columns:
        b_lstm = tmp.groupby("ym").apply(lambda g: float(np.mean(g[lstm_col] - g[tmax_true_col])), include_groups=False).reindex(months)
        ax.plot(months, b_lstm, marker="s", markersize=4, linewidth=1.6, color="#f59e0b", label="PyTorch LSTM (Refit)")
    b_ens = tmp.groupby("ym").apply(lambda g: float(np.mean(g[ens_col] - g[tmax_true_col])), include_groups=False).reindex(months)
    ax.plot(months, b_ens, marker="^", markersize=5, linewidth=2.2, color="#10b981", label="50/50 Ensemble (Bias-Balanced)")
    ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0)
    ax.set_xticks(months[::2])
    ax.set_xticklabels(months[::2], rotation=35, ha="right")
    ax.set_ylabel("Mean Bias Error: Pred - Actual (°C)")
    ax.set_title("Seasonal Error Compensation: Monthly Residual Bias (2024–2025)", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_monthly_bias_compensation.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ens_path = ROOT / "reports" / "forecasting" / "lstm_benchmark" / "lstm_lightgbm_ensemble_test_predictions_trainfit.csv"
    if not ens_path.exists():
        ens_path = ROOT / "reports" / "forecasting" / "lstm_benchmark" / "lstm_lightgbm_ensemble_test_predictions.csv"

    thresh_path = ROOT / "reports" / "rl" / "city_heat_thresholds_train_p90.csv"
    df = pd.read_csv(ens_path)
    thresh_df = pd.read_csv(thresh_path)

    date_col = pick_col(df, ["target_date", "forecast_date", "date"])
    city_col = pick_col(df, ["city_key", "city"])
    tmax_true_col = pick_col(df, ["target_temperature_2m_max_next_day", "actual_temperature_2m_max_next_day"])
    ens_max_col = pick_col(df, ["max_ensemble", "ensemble_max", "pred_max_ensemble"]) or find_col_matching(df, ["max", "ens"], exclude=["actual", "error"])
    lgb_max_col = pick_col(df, ["lightgbm_max", "lgb_max", "pred_max_lgb"]) or find_col_matching(df, ["max", "lgb"], exclude=["ens", "full", "actual", "error"])
    lstm_max_col = pick_col(df, ["target_temperature_2m_max_next_day_predicted_lstm", "lstm_max", "pred_max_lstm"]) or find_col_matching(df, ["max", "lstm", "pred"], exclude=["ens", "actual", "error"])

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([city_col, date_col]).reset_index(drop=True)
    df = df.merge(thresh_df[["city_key", "heat_threshold_p90"]], left_on=city_col, right_on="city_key", how="left")

    if lstm_max_col is None and lgb_max_col and ens_max_col:
        df["lstm_reconstructed_max"] = 2.0 * df[ens_max_col] - df[lgb_max_col]
        lstm_max_col = "lstm_reconstructed_max"

    oni_col = None
    oni_dir = ROOT / "reports" / "forecasting" / "oni_ablation_corrected"
    if oni_dir.exists():
        for p in sorted(oni_dir.rglob("*.csv")):
            try:
                odf = pd.read_csv(p)
                od_col = pick_col(odf, ["target_date", "forecast_date", "date"])
                oc_col = pick_col(odf, ["city_key", "city"])
                op_col = find_col_matching(odf, ["full", "max"], exclude=["actual", "error"])
                if od_col and oc_col and op_col:
                    odf[od_col] = pd.to_datetime(odf[od_col])
                    df = df.merge(
                        odf[[od_col, oc_col, op_col]].rename(columns={od_col: date_col, oc_col: city_col, op_col: "lgb_full_oni_max"}),
                        on=[date_col, city_col],
                        how="left",
                    )
                    if df["lgb_full_oni_max"].notna().sum() > 0:
                        oni_col = "lgb_full_oni_max"
                    break
            except Exception:
                pass

    val_path = ROOT / "reports" / "forecasting" / "lstm_benchmark" / "lstm_lightgbm_ensemble_validation.csv"
    seed_2023 = {}
    if val_path.exists():
        vdf = pd.read_csv(val_path)
        v_date = pick_col(vdf, ["target_date", "forecast_date", "date"])
        v_city = pick_col(vdf, ["city_key", "city"])
        v_tmax = pick_col(vdf, ["target_temperature_2m_max_next_day", "actual_temperature_2m_max_next_day"])
        if v_date and v_city and v_tmax:
            vdf[v_date] = pd.to_datetime(vdf[v_date])
            last_day = vdf[vdf[v_date] == pd.Timestamp("2023-12-31")]
            seed_2023 = dict(zip(last_day[v_city], last_day[v_tmax]))

    df["persistence_max"] = df.groupby(city_col)[tmax_true_col].shift(1)
    if seed_2023:
        first_mask = df[date_col] == df[date_col].min()
        df.loc[first_mask, "persistence_max"] = df.loc[first_mask, city_col].map(seed_2023)

    eval_df = df.dropna(subset=["persistence_max"]).copy()
    eval_df["zone"] = eval_df[city_col].map(AGRO_ZONES)
    eval_df["season"] = np.where(
        eval_df[date_col].dt.month.isin([11, 12, 1, 2, 3]),
        "Dry / Harmattan (Nov-Mar)",
        "Wet / Monsoon (Apr-Oct)",
    )

    candidate_models = [("Persistence (24h Lag)", "persistence_max")]
    if oni_col:
        candidate_models.append(("LightGBM (Full-ONI Ablation)", oni_col))
    if lgb_max_col:
        candidate_models.append(("LightGBM (No-ONI Corrected)", lgb_max_col))
    if lstm_max_col:
        candidate_models.append(("PyTorch LSTM (2010-2021 Refit)", lstm_max_col))
    candidate_models.append(("50/50 LightGBM + LSTM Ensemble", ens_max_col))

    cities = sorted(eval_df[city_col].unique())
    dates = sorted(eval_df[date_col].unique())
    n_days, n_cities = len(dates), len(cities)

    print("=== PAPER 1 DATA PROVENANCE AUDIT ===")
    print(f"Matched cols: true='{tmax_true_col}', lgb='{lgb_max_col}', lstm='{lstm_max_col}', ens='{ens_max_col}'")
    print(f"Test span:    {dates[0].date()} to {dates[-1].date()} ({n_days} days x {n_cities} cities = {len(eval_df):,} rows)\n")

    piv_true = eval_df.pivot(index=date_col, columns=city_col, values=tmax_true_col).reindex(index=dates, columns=cities).to_numpy()
    piv_ens = eval_df.pivot(index=date_col, columns=city_col, values=ens_max_col).reindex(index=dates, columns=cities).to_numpy()

    overall_rows = []
    for label, col in candidate_models:
        if not col or col not in eval_df.columns:
            continue
        y_true = eval_df[tmax_true_col].to_numpy(dtype=float)
        y_pred = eval_df[col].to_numpy(dtype=float)
        piv_pred = eval_df.pivot(index=date_col, columns=city_col, values=col).reindex(index=dates, columns=cities).to_numpy()

        ref = None if col == ens_max_col else piv_ens
        boot = moving_block_bootstrap(piv_true, piv_pred, ref_pred_mat=ref, block_len=7, n_boot=2000)

        overall_rows.append({
            "Model": label,
            "MAE_C": round(float(np.mean(np.abs(y_true - y_pred))), 4),
            "MAE_95CI": f"[{boot['mae_ci_low']:.4f}, {boot['mae_ci_high']:.4f}]",
            "RMSE_C": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 4),
            "RMSE_95CI": f"[{boot['rmse_ci_low']:.4f}, {boot['rmse_ci_high']:.4f}]",
            "Bias_MBE_C": round(float(np.mean(y_pred - y_true)), 4),
            "R2": round(r2_score_np(y_true, y_pred), 4),
            "Delta_RMSE_vs_Ens": "Ref (0.0000)" if col == ens_max_col else f"{boot['delta_rmse_vs_ens']:+.4f}",
            "BlockBoot_p_vs_Ens": "-" if col == ens_max_col else f"{boot['p_value_vs_ens']:.4f}",
        })

    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(OUT_DIR / "paper1_overall_bootstrap_metrics.csv", index=False)

    p90_rows = []
    tau = eval_df["heat_threshold_p90"].to_numpy(dtype=float)
    y_true = eval_df[tmax_true_col].to_numpy(dtype=float)
    actual_event = y_true >= tau

    for label, col in candidate_models:
        if not col or col not in eval_df.columns:
            continue
        y_pred = eval_df[col].to_numpy(dtype=float)
        pred_event = y_pred >= tau

        tail_err = y_pred[actual_event] - y_true[actual_event]
        tp = int(np.sum(pred_event & actual_event))
        fp = int(np.sum(pred_event & ~actual_event))
        fn = int(np.sum(~pred_event & actual_event))

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        far = fp / (tp + fp) if (tp + fp) else 0.0
        csi = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0

        p90_rows.append({
            "Model": label,
            "Extreme_Days": int(np.sum(actual_event)),
            "Tail_MAE_C": round(float(np.mean(np.abs(tail_err))), 4),
            "Tail_RMSE_C": round(float(np.sqrt(np.mean(tail_err ** 2))), 4),
            "Precision": round(prec, 4),
            "Recall_HitRate": round(rec, 4),
            "F1_Score": round(f1, 4),
            "False_Alarm_Ratio": round(far, 4),
            "CSI_ThreatScore": round(csi, 4),
        })

    p90_df = pd.DataFrame(p90_rows)
    p90_df.to_csv(OUT_DIR / "paper1_extreme_p90_alert_metrics.csv", index=False)

    zs_rows = []
    for (zone, season), grp in eval_df.groupby(["zone", "season"], sort=True):
        yt = grp[tmax_true_col].to_numpy(dtype=float)
        th = grp["heat_threshold_p90"].to_numpy(dtype=float)
        ev_true = yt >= th
        for label, col in candidate_models:
            if not col or col not in grp.columns:
                continue
            yp = grp[col].to_numpy(dtype=float)
            ev_pred = yp >= th
            tp = int(np.sum(ev_pred & ev_true))
            fp = int(np.sum(ev_pred & ~ev_true))
            fn = int(np.sum(~ev_pred & ev_true))
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            zs_rows.append({
                "Agro_Ecological_Zone": zone,
                "Season": season,
                "Rows": len(grp),
                "Model": label,
                "MAE_C": round(float(np.mean(np.abs(yt - yp))), 4),
                "RMSE_C": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 4),
                "P90_Alert_F1": round(f1, 4),
            })

    zs_df = pd.DataFrame(zs_rows)
    zs_df.to_csv(OUT_DIR / "paper1_zone_season_breakdown.csv", index=False)

    city_rows = []
    for city, grp in eval_df.groupby(city_col, sort=True):
        yt = grp[tmax_true_col].to_numpy(dtype=float)
        th = float(grp["heat_threshold_p90"].iloc[0])
        ev_true = yt >= th
        yp_ens = grp[ens_max_col].to_numpy(dtype=float)
        ev_ens = yp_ens >= th
        tp = int(np.sum(ev_ens & ev_true))
        fp = int(np.sum(ev_ens & ~ev_true))
        fn = int(np.sum(~ev_ens & ev_true))
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

        row = {
            "City": city,
            "Zone": AGRO_ZONES[city],
            "Train_P90_Thresh_C": round(th, 2),
            "Test_P90_Days": int(np.sum(ev_true)),
        }
        if lgb_max_col and lgb_max_col in grp.columns:
            row["LGBM_RMSE_C"] = round(float(np.sqrt(np.mean((yt - grp[lgb_max_col]) ** 2))), 4)
        if lstm_max_col and lstm_max_col in grp.columns:
            row["LSTM_RMSE_C"] = round(float(np.sqrt(np.mean((yt - grp[lstm_max_col]) ** 2))), 4)
        row["Ensemble_MAE_C"] = round(float(np.mean(np.abs(yt - yp_ens))), 4)
        row["Ensemble_RMSE_C"] = round(float(np.sqrt(np.mean((yt - yp_ens) ** 2))), 4)
        row["Ensemble_P90_F1"] = round(f1, 4)
        city_rows.append(row)

    city_df = pd.DataFrame(city_rows)
    city_df.to_csv(OUT_DIR / "paper1_city_breakdown.csv", index=False)

    generate_figures(eval_df, overall_df, p90_df, city_df, date_col, tmax_true_col, lgb_max_col, lstm_max_col, ens_max_col)

    md_lines = [
        "# NUHI Paper 1 — Verified 2024–2025 Benchmark & Statistical Evaluation\n\n",
        f"- **Canonical Test Predictions:** `{ens_path.relative_to(ROOT)}` ({n_days} days × {n_cities} cities = {len(eval_df):,} observations)\n",
        f"- **Extreme-Heat Thresholds:** `{thresh_path.relative_to(ROOT)}` (strictly training-fitted 90th percentile)\n",
        "- **Bootstrap Protocol:** Moving-Block Bootstrap (7-day blocks, 2,000 resamples across synchronized 14-city daily vectors)\n\n",
        "## Table 1: Overall Next-Day T_max Performance & Block-Bootstrap Significance\n\n",
        df_to_markdown_table(overall_df),
        "\n\n## Table 2: Extreme-Heat Tail (T_max >= Train P90) & Operational Alert Skill\n\n",
        df_to_markdown_table(p90_df),
        "\n\n## Table 3: Per-City Generalization Across Nigeria's 14 Cities (50/50 Ensemble)\n\n",
        df_to_markdown_table(city_df),
        "\n",
    ]
    (OUT_DIR / "PAPER1_VERIFIED_RESULTS.md").write_text("".join(md_lines), encoding="utf-8")

    print("=== TABLE 1: OVERALL T_MAX METRICS + 7-DAY BLOCK BOOTSTRAP (95% CI) ===")
    print(overall_df.to_string(index=False))
    print("\n=== TABLE 2: EXTREME-HEAT TAIL (P90) & OPERATIONAL HEAT-ALERT SKILL ===")
    print(p90_df.to_string(index=False))
    print("\n=== TABLE 3: PER-CITY GENERALIZATION (50/50 ENSEMBLE) ===")
    print(city_df.to_string(index=False))
    print("\n=== GENERATED 300-DPI PUBLICATION FIGURES ===")
    for fig_p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {fig_p.relative_to(ROOT)} ({fig_p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
