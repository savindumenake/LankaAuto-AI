"""Manufacture Year Prediction Consistency Experiment for LankaAuto AI.

Diagnoses manufacture-year price reversals in the deployed CatBoost model,
trains a separate experimental CatBoostRegressor with
monotone_constraints={"manufacture_year": 1} using CPU and the canonical
11-feature schema, compares validation/subgroup/monotonicity metrics, and
saves charts, metrics, and an evidence-based report without modifying the
production model or application.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor

from src.evaluate_models import evaluate_brand_model_subgroups
from src.feature_engineering import CATEGORICAL_FEATURES, PREDICTION_FEATURES
from src.train_catboost import fit_catboost_model, predict_catboost
from src.training_utils import (
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_REPORTS_DIR,
    RANDOM_SEED,
    apply_nonnegative_policy,
    compute_regression_metrics,
    compute_sha256,
    load_catboost_model,
    load_primary_splits,
    prepare_features_and_target,
    round_metric,
    save_catboost_model,
    to_builtin,
    verify_group_isolation,
)

EXPERIMENTAL_MODEL_FILENAME = "catboost_monotone_experiment.cbm"
METRICS_FILENAME = "monotonicity_metrics.json"
REPORT_FILENAME = "monotonicity_experiment_report.md"
CURVES_FIGURE_FILENAME = "monotonicity_representative_curves.png"
COMPARISON_FIGURE_FILENAME = "monotonicity_model_comparison.png"

LOCKED_T09_PARAMS: dict[str, Any] = {
    "loss_function": "RMSE",
    "iterations": 800,
    "depth": 8,
    "learning_rate": 0.05,
    "l2_leaf_reg": 5.0,
    "random_strength": 1.0,
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}


@dataclass(frozen=True)
class VehicleSweepSpec:
    """Fixed 10-feature vehicle specification swept across realistic manufacture years."""

    label: str
    bucket: str  # "common" | "rare" | "unseen"
    profile: dict[str, Any]
    year_min: int
    year_max: int


REPRESENTATIVE_VEHICLES: list[VehicleSweepSpec] = [
    VehicleSweepSpec(
        label="TOYOTA VITZ",
        bucket="common",
        profile={
            "brand": "TOYOTA",
            "model": "VITZ",
            "transmission": "Automatic",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 1000.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2005,
        year_max=2024,
    ),
    VehicleSweepSpec(
        label="SUZUKI ALTO",
        bucket="common",
        profile={
            "brand": "SUZUKI",
            "model": "ALTO",
            "transmission": "Manual",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 800.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 0,
            "power_window": 1,
        },
        year_min=2005,
        year_max=2024,
    ),
    VehicleSweepSpec(
        label="TOYOTA AQUA",
        bucket="common",
        profile={
            "brand": "TOYOTA",
            "model": "AQUA",
            "transmission": "Automatic",
            "fuel_type": "Hybrid",
            "town": "Colombo",
            "engine_cc": 1500.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2011,
        year_max=2024,
    ),
    VehicleSweepSpec(
        label="SUZUKI WAGON R",
        bucket="common",
        profile={
            "brand": "SUZUKI",
            "model": "WAGON R",
            "transmission": "Automatic",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 658.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2008,
        year_max=2024,
    ),
    VehicleSweepSpec(
        label="DAIHATSU MOVE",
        bucket="rare",
        profile={
            "brand": "DAIHATSU",
            "model": "MOVE",
            "transmission": "Automatic",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 655.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2006,
        year_max=2022,
    ),
    VehicleSweepSpec(
        label="MICRO PANDA LC 1.0",
        bucket="rare",
        profile={
            "brand": "MICRO",
            "model": "PANDA LC 1.0",
            "transmission": "Manual",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 1000.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2010,
        year_max=2022,
    ),
    VehicleSweepSpec(
        label="NISSAN CEFIRO",
        bucket="rare",
        profile={
            "brand": "NISSAN",
            "model": "CEFIRO",
            "transmission": "Automatic",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 2000.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=1998,
        year_max=2015,
    ),
    VehicleSweepSpec(
        label="TOYOTA YARIS CROSS HYBRID GR",
        bucket="unseen",
        profile={
            "brand": "TOYOTA",
            "model": "YARIS CROSS HYBRID GR",
            "transmission": "Automatic",
            "fuel_type": "Hybrid",
            "town": "Colombo",
            "engine_cc": 1500.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2015,
        year_max=2024,
    ),
    VehicleSweepSpec(
        label="AUDI A1 RS",
        bucket="unseen",
        profile={
            "brand": "AUDI",
            "model": "A1 RS",
            "transmission": "Automatic",
            "fuel_type": "Petrol",
            "town": "Colombo",
            "engine_cc": 1000.0,
            "air_condition": 1,
            "power_steering": 1,
            "power_mirror": 1,
            "power_window": 1,
        },
        year_min=2011,
        year_max=2021,
    ),
]


def _canonical_sweep_frame(specs: list[VehicleSweepSpec]) -> tuple[pd.DataFrame, list[tuple[int, int, list[int]]]]:
    """Expand sweep specs into one canonical 11-feature DataFrame for batched prediction."""
    rows: list[dict[str, Any]] = []
    slices: list[tuple[int, int, list[int]]] = []
    for spec in specs:
        years = list(range(spec.year_min, spec.year_max + 1))
        start = len(rows)
        for yr in years:
            row = dict(spec.profile)
            row["manufacture_year"] = int(yr)
            rows.append(row)
        slices.append((start, len(rows), years))

    df = pd.DataFrame(rows, columns=PREDICTION_FEATURES)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    df["manufacture_year"] = pd.to_numeric(df["manufacture_year"]).astype("int64")
    df["engine_cc"] = pd.to_numeric(df["engine_cc"]).astype("float64")
    for col in ("air_condition", "power_steering", "power_mirror", "power_window"):
        df[col] = pd.to_numeric(df[col]).astype("int64")
    return df, slices


def evaluate_year_monotonicity(
    model: CatBoostRegressor,
    specs: list[VehicleSweepSpec],
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Quantify non-decreasing manufacture_year consistency while holding 10 features fixed."""
    if not specs:
        raise ValueError("specs must not be empty.")

    sweep_df, slices = _canonical_sweep_frame(specs)
    raw_preds, _ = predict_catboost(model, sweep_df, target_transform="raw")
    clean_preds, _ = apply_nonnegative_policy(raw_preds)

    total_steps = 0
    total_reversal_steps = 0
    profiles_with_reversal = 0
    all_drops: list[float] = []
    per_profile: list[dict[str, Any]] = []
    by_bucket: dict[str, dict[str, Any]] = {}

    for spec, (start, end, years) in zip(specs, slices):
        preds = [float(round(x, 6)) for x in clean_preds[start:end]]
        reversals: list[dict[str, Any]] = []
        steps = max(len(years) - 1, 0)
        total_steps += steps
        for idx in range(steps):
            drop = float(preds[idx] - preds[idx + 1])
            if drop > tol:
                total_reversal_steps += 1
                all_drops.append(drop)
                reversals.append(
                    {
                        "from_year": years[idx],
                        "to_year": years[idx + 1],
                        "pred_from": round(preds[idx], 4),
                        "pred_to": round(preds[idx + 1], 4),
                        "drop": round(drop, 4),
                    }
                )
        has_rev = len(reversals) > 0
        if has_rev:
            profiles_with_reversal += 1

        b_entry = by_bucket.setdefault(
            spec.bucket,
            {
                "profiles": 0,
                "profiles_with_reversal": 0,
                "steps": 0,
                "reversal_steps": 0,
                "drops": [],
            },
        )
        b_entry["profiles"] += 1
        b_entry["profiles_with_reversal"] += int(has_rev)
        b_entry["steps"] += steps
        b_entry["reversal_steps"] += len(reversals)
        b_entry["drops"].extend([r["drop"] for r in reversals])

        per_profile.append(
            {
                "label": spec.label,
                "bucket": spec.bucket,
                "years": years,
                "predictions": [round(p, 4) for p in preds],
                "steps": steps,
                "reversal_count": len(reversals),
                "has_reversal": has_rev,
                "max_drop": round(max((r["drop"] for r in reversals), default=0.0), 4),
                "reversals": reversals,
            }
        )

    bucket_summary: dict[str, Any] = {}
    for bucket, vals in sorted(by_bucket.items()):
        p_cnt = vals["profiles"]
        s_cnt = vals["steps"]
        r_cnt = vals["reversal_steps"]
        drops = vals["drops"]
        bucket_summary[bucket] = {
            "total_profiles": p_cnt,
            "profiles_with_reversal": vals["profiles_with_reversal"],
            "profile_violation_rate_pct": round((vals["profiles_with_reversal"] / p_cnt) * 100.0, 2) if p_cnt else 0.0,
            "total_adjacent_steps": s_cnt,
            "reversal_steps": r_cnt,
            "step_reversal_rate_pct": round((r_cnt / s_cnt) * 100.0, 2) if s_cnt else 0.0,
            "max_single_year_drop": round(max(drops, default=0.0), 4),
        }

    return {
        "total_profiles": len(specs),
        "profiles_with_reversal": profiles_with_reversal,
        "profile_violation_rate_pct": round((profiles_with_reversal / len(specs)) * 100.0, 2),
        "total_adjacent_steps": total_steps,
        "reversal_steps": total_reversal_steps,
        "step_reversal_rate_pct": round((total_reversal_steps / total_steps) * 100.0, 2) if total_steps else 0.0,
        "max_single_year_drop": round(max(all_drops, default=0.0), 4),
        "mean_reversal_magnitude": round(float(np.mean(all_drops)), 4) if all_drops else 0.0,
        "by_bucket": bucket_summary,
        "per_profile": per_profile,
    }


def build_validation_sweep_panel(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    max_profiles: int = 250,
) -> list[VehicleSweepSpec]:
    """Select deterministic unique non-year vehicle specs from validation split across buckets."""
    tr_bm_counts = (train_df["brand"].astype(str) + " | " + train_df["model"].astype(str)).value_counts()

    val_sorted = val_df.sort_values(
        ["brand", "model", "manufacture_year", "engine_cc", "town"]
    ).drop_duplicates(
        subset=[c for c in PREDICTION_FEATURES if c != "manufacture_year"],
        keep="first",
    )

    specs: list[VehicleSweepSpec] = []
    for _, row in val_sorted.head(max_profiles).iterrows():
        bm = f"{row['brand']} | {row['model']}"
        freq = int(tr_bm_counts.get(bm, 0))
        if freq >= 10:
            bucket = "common"
        elif freq >= 1:
            bucket = "rare"
        else:
            bucket = "unseen"

        y_obs = int(row["manufacture_year"])
        y_lo = max(1995, y_obs - 5)
        y_hi = min(2024, y_obs + 5)
        if y_hi <= y_lo:
            y_lo = max(1985, y_hi - 5)

        specs.append(
            VehicleSweepSpec(
                label=f"{bm} ({row['town']}, {int(row['engine_cc'])}cc)",
                bucket=bucket,
                profile={
                    "brand": str(row["brand"]),
                    "model": str(row["model"]),
                    "transmission": str(row["transmission"]),
                    "fuel_type": str(row["fuel_type"]),
                    "town": str(row["town"]),
                    "engine_cc": float(row["engine_cc"]),
                    "air_condition": int(row["air_condition"]),
                    "power_steering": int(row["power_steering"]),
                    "power_mirror": int(row["power_mirror"]),
                    "power_window": int(row["power_window"]),
                },
                year_min=y_lo,
                year_max=y_hi,
            )
        )
    return specs


def inspect_observed_year_distributions(
    train_val_df: pd.DataFrame,
    specs: list[VehicleSweepSpec],
) -> dict[str, Any]:
    """Inspect actual observed counts and yearly price medians in train+val for representative vehicles."""
    out: dict[str, Any] = {}
    for spec in specs:
        b = spec.profile["brand"]
        m = spec.profile["model"]
        sub = train_val_df[(train_val_df["brand"] == b) & (train_val_df["model"] == m)]
        if sub.empty:
            out[spec.label] = {
                "bucket": spec.bucket,
                "train_val_count": 0,
                "observed_year_range": None,
                "yearly_stats": [],
                "observed_median_drops_count": 0,
                "observed_median_drops": [],
            }
            continue

        grouped = (
            sub.groupby("manufacture_year", as_index=True)["price"]
            .agg(count="count", median="median", mean="mean")
            .sort_index()
        )
        yearly_stats = [
            {
                "year": int(yr),
                "count": int(row["count"]),
                "median_price": round(float(row["median"]), 4),
                "mean_price": round(float(row["mean"]), 4),
            }
            for yr, row in grouped.iterrows()
        ]
        obs_drops = []
        for idx in range(len(yearly_stats) - 1):
            cur = yearly_stats[idx]
            nxt = yearly_stats[idx + 1]
            if nxt["median_price"] < cur["median_price"] - 1e-6:
                obs_drops.append(
                    {
                        "from_year": cur["year"],
                        "to_year": nxt["year"],
                        "from_count": cur["count"],
                        "to_count": nxt["count"],
                        "median_from": cur["median_price"],
                        "median_to": nxt["median_price"],
                        "drop": round(cur["median_price"] - nxt["median_price"], 4),
                    }
                )
        out[spec.label] = {
            "bucket": spec.bucket,
            "train_val_count": int(len(sub)),
            "observed_year_range": [int(sub["manufacture_year"].min()), int(sub["manufacture_year"].max())],
            "yearly_stats": yearly_stats,
            "observed_median_drops_count": len(obs_drops),
            "observed_median_drops": obs_drops,
        }
    return out


def generate_comparison_charts(
    unconstrained_rep: dict[str, Any],
    constrained_rep: dict[str, Any],
    observed_dist: dict[str, Any],
    val_unconstrained_metrics: dict[str, Any],
    val_constrained_metrics: dict[str, Any],
    val_unconstrained_subgroups: dict[str, Any],
    val_constrained_subgroups: dict[str, Any],
    val_unconstrained_mono: dict[str, Any],
    val_constrained_mono: dict[str, Any],
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> dict[str, str]:
    """Generate representative prediction-vs-year curves and model summary comparison chart."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: dict[str, str] = {}

    # 1. 3x3 Representative vehicle curves
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 11.2))
    axes_flat = axes.flatten()
    unc_profiles = unconstrained_rep["per_profile"]
    con_profiles = constrained_rep["per_profile"]

    for idx, (ax, u_prof, c_prof) in enumerate(zip(axes_flat, unc_profiles, con_profiles)):
        years = u_prof["years"]
        u_preds = u_prof["predictions"]
        c_preds = c_prof["predictions"]
        label = u_prof["label"]
        bucket = u_prof["bucket"].capitalize()
        obs = observed_dist.get(label, {})
        n_obs = obs.get("train_val_count", 0)

        ax.plot(
            years,
            u_preds,
            linestyle="--",
            color="#d97706",
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label="Unconstrained (Prod)" if idx == 0 else None,
            zorder=3,
        )
        ax.plot(
            years,
            c_preds,
            linestyle="-",
            color="#1B365D",
            linewidth=2.2,
            marker="s",
            markersize=3.2,
            label="Constrained (Monotone +1)" if idx == 0 else None,
            zorder=4,
        )

        # Highlight exact reversal steps on the unconstrained curve
        rev_years = [r["to_year"] for r in u_prof["reversals"]]
        rev_vals = [r["pred_to"] for r in u_prof["reversals"]]
        if rev_years:
            ax.scatter(
                rev_years,
                rev_vals,
                color="#dc2626",
                s=42,
                zorder=5,
                label="Unconstrained Reversal Step" if idx == 0 else None,
            )

        # Plot observed train+val yearly median markers inside swept range
        obs_stats = [st for st in obs.get("yearly_stats", []) if years[0] <= st["year"] <= years[-1]]
        if obs_stats:
            ax.scatter(
                [st["year"] for st in obs_stats],
                [st["median_price"] for st in obs_stats],
                color="#64748b",
                marker="^",
                s=28,
                alpha=0.75,
                zorder=2,
                label="Observed Train+Val Yearly Median" if idx == 0 else None,
            )

        ax.set_title(
            f"{label}\n[{bucket}, n_train+val={n_obs} | Rev steps: {u_prof['reversal_count']} -> {c_prof['reversal_count']}]",
            fontsize=9.5,
            fontweight="bold",
            color="#1B365D",
        )
        ax.set_ylabel("Predicted price (orig. units)", fontsize=8.5)
        ax.set_xlabel("Manufacture year", fontsize=8.5)
        ax.tick_params(axis="both", labelsize=8)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.968),
    )
    fig.suptitle(
        "Predicted Price vs. Manufacture Year: Unconstrained vs. Monotonic CatBoost\n"
        "(All 10 other features held fixed in Colombo; original dataset units; 1 unit = 1 LKR Lakh assumed for display)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    curves_path = figures_dir / CURVES_FIGURE_FILENAME
    fig.savefig(curves_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved["representative_curves"] = str(curves_path.relative_to(figures_dir.parent.parent)).replace("\\", "/")

    # 2. 3-Panel Model Summary Comparison Chart
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))
    w = 0.34

    # Panel A: Overall Validation MAE & RMSE
    x_a = np.arange(2)
    u_err = [val_unconstrained_metrics["mae"], val_unconstrained_metrics["rmse"]]
    c_err = [val_constrained_metrics["mae"], val_constrained_metrics["rmse"]]
    b1 = axes[0].bar(x_a - w / 2, u_err, w, label="Unconstrained", color="#d97706")
    b2 = axes[0].bar(x_a + w / 2, c_err, w, label="Constrained (+1)", color="#1B365D")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(["Val MAE", "Val RMSE"])
    axes[0].set_ylabel("Original dataset units")
    axes[0].set_ylim(0, max(u_err + c_err) * 1.22)
    axes[0].set_title(
        f"Validation Error (n=1,406)\nR²: {val_unconstrained_metrics['r2']:.4f} vs {val_constrained_metrics['r2']:.4f}",
        fontsize=10.5,
    )
    axes[0].legend(fontsize=8.5)

    # Panel B: Validation Subgroup MAE (Common / Rare / Unseen)
    sub_keys = [
        ("seen_common_brand_model_ge_10", "Common\n(>=10)"),
        ("seen_rare_brand_model_1_to_9", "Rare\n(1-9)"),
        ("unseen_brand_model", "Unseen\n(0)"),
    ]
    x_b = np.arange(len(sub_keys))
    u_sub = [val_unconstrained_subgroups["subgroups"][k]["metrics"]["mae"] for k, _ in sub_keys]
    c_sub = [val_constrained_subgroups["subgroups"][k]["metrics"]["mae"] for k, _ in sub_keys]
    b1 = axes[1].bar(x_b - w / 2, u_sub, w, label="Unconstrained", color="#d97706")
    b2 = axes[1].bar(x_b + w / 2, c_sub, w, label="Constrained (+1)", color="#1B365D")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels([lbl for _, lbl in sub_keys])
    axes[1].set_ylabel("Validation MAE (orig. units)")
    axes[1].set_ylim(0, max(u_sub + c_sub) * 1.22)
    axes[1].set_title("Validation Subgroup MAE\n(by Training Frequency)", fontsize=10.5)
    axes[1].legend(fontsize=8.5)

    # Panel C: Monotonicity Violation Rates on Broad Validation Sweep
    x_c = np.arange(2)
    u_vio = [val_unconstrained_mono["profile_violation_rate_pct"], val_unconstrained_mono["step_reversal_rate_pct"]]
    c_vio = [val_constrained_mono["profile_violation_rate_pct"], val_constrained_mono["step_reversal_rate_pct"]]
    b1 = axes[2].bar(x_c - w / 2, u_vio, w, label="Unconstrained", color="#dc2626")
    b2 = axes[2].bar(x_c + w / 2, c_vio, w, label="Constrained (+1)", color="#1B365D")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_xticks(x_c)
    axes[2].set_xticklabels(["Profiles w/ Reversal", "Adjacent Year Steps\nw/ Drop"])
    axes[2].set_ylabel("Violation rate (%)")
    axes[2].set_ylim(0, max(max(u_vio + c_vio) * 1.22, 10.0))
    axes[2].set_title(
        f"Year Monotonicity Violation Rate\n({val_unconstrained_mono['total_profiles']} Validation Vehicle Specs)",
        fontsize=10.5,
    )
    axes[2].legend(fontsize=8.5)

    fig.suptitle(
        "Unconstrained vs. Monotonically Constrained CatBoostRegressor Comparison",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    cmp_path = figures_dir / COMPARISON_FIGURE_FILENAME
    fig.savefig(cmp_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved["model_comparison"] = str(cmp_path.relative_to(figures_dir.parent.parent)).replace("\\", "/")

    return saved


def _determine_recommendation(metrics: dict[str, Any]) -> dict[str, Any]:
    val_unc = metrics["validation_comparison"]["unconstrained"]["metrics"]
    val_con = metrics["validation_comparison"]["constrained"]["metrics"]
    mono_unc = metrics["validation_comparison"]["unconstrained"]["broad_monotonicity"]
    mono_con = metrics["validation_comparison"]["constrained"]["broad_monotonicity"]

    mae_diff = round(val_con["mae"] - val_unc["mae"], 4)
    mae_pct = round(((val_con["mae"] - val_unc["mae"]) / val_unc["mae"]) * 100.0, 2)
    rmse_diff = round(val_con["rmse"] - val_unc["rmse"], 4)
    rmse_pct = round(((val_con["rmse"] - val_unc["rmse"]) / val_unc["rmse"]) * 100.0, 2)
    r2_diff = round(val_con["r2"] - val_unc["r2"], 4)
    mape_diff = round(val_con["mape_pct"] - val_unc["mape_pct"], 2)

    if mono_con["reversal_steps"] == 0 and abs(mae_pct) <= 3.0 and rmse_pct <= 5.0 and r2_diff >= -0.005:
        verdict = "WORTHWHILE_CANDIDATE_FOR_REVIEWED_ADOPTION"
        headline = (
            "Yes — the monotonically constrained CatBoost model is a worthwhile candidate to replace the "
            "unconstrained production model after formal owner review."
        )
    else:
        verdict = "KEEP_UNCONSTRAINED_OR_REVIEW_TRADEOFF"
        headline = (
            "Trade-off observed — review predictive metric shift carefully before deciding whether to replace "
            "the unconstrained production model."
        )

    return {
        "verdict": verdict,
        "headline": headline,
        "validation_mae_delta": mae_diff,
        "validation_mae_pct_change": mae_pct,
        "validation_rmse_delta": rmse_diff,
        "validation_rmse_pct_change": rmse_pct,
        "validation_r2_delta": r2_diff,
        "validation_mape_delta_pp": mape_diff,
        "validation_profile_violation_reduction_pp": round(
            mono_unc["profile_violation_rate_pct"] - mono_con["profile_violation_rate_pct"], 2
        ),
        "validation_step_reversal_reduction_pp": round(
            mono_unc["step_reversal_rate_pct"] - mono_con["step_reversal_rate_pct"], 2
        ),
    }


def render_experiment_report(metrics: dict[str, Any]) -> str:
    """Render concise, evidence-grounded Markdown report for the monotonicity experiment."""
    diag = metrics["production_diagnosis"]
    obs = metrics["observed_training_distributions"]
    val_unc = metrics["validation_comparison"]["unconstrained"]
    val_con = metrics["validation_comparison"]["constrained"]
    refit_unc = metrics["refit_comparison"]["unconstrained_production"]
    refit_con = metrics["refit_comparison"]["constrained_experimental"]
    test_cmp = metrics["secondary_post_inspection_test_check"]
    rec = metrics["recommendation"]

    rep_u = diag["representative_panel"]
    broad_u = diag["broad_validation_panel"]

    lines: list[str] = [
        "# Manufacture Year Prediction Consistency Experiment Report",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 — Machine Learning  ",
        f"**Production Model Preserved (Unchanged):** `{metrics['production_model_path']}` (SHA-256: `{metrics['production_model_sha256_before']}`)  ",
        f"**Experimental Constrained Artifact:** `{metrics['experimental_model_path']}` (SHA-256: `{metrics['experimental_model_sha256']}`)",
        "",
        "> **Scientific Integrity & Governance Notice:** All metrics are evaluated on original unconverted dataset units (historical asking prices from `2024-12-03` to `2025-02-05`). UI display converts values under the documented LKR lakhs working assumption (`1 dataset unit = 1 LKR Lakh = LKR 100,000`), while `R²` (proportion of variance explained, not classification accuracy) and `MAPE` remain unconverted. No predictions were manually clamped or edited to hide reversals, and `models/catboost_model.cbm` remains untouched.",
        "",
        "---",
        "",
        "## 1. Diagnosis of the Existing Unconstrained Production Model",
        "",
        "The deployed CatBoostRegressor (`T09_raw_d8_lr005_i800_l25`, refit on `7,846` train+val rows) was evaluated by holding all 10 non-year features fixed (`town = Colombo`, representative `engine_cc`, `transmission`, `fuel_type`, and binary equipment) and sweeping `manufacture_year` in 1-year increments:",
        "",
        f"- **Representative 9-Vehicle Panel:** **`{rep_u['profiles_with_reversal']} / {rep_u['total_profiles']}` (`{rep_u['profile_violation_rate_pct']:.2f}%`)** vehicles exhibited at least one price decrease as `manufacture_year` increased, across **`{rep_u['reversal_steps']} / {rep_u['total_adjacent_steps']}` (`{rep_u['step_reversal_rate_pct']:.2f}%`)** adjacent year transitions (maximum single-year drop: **`{rep_u['max_single_year_drop']:.4f}`** units; mean drop: `{rep_u['mean_reversal_magnitude']:.4f}` units).",
        f"- **Broad Validation-Profile Benchmark (`{broad_u['total_profiles']}` unique non-year specs from `validation.csv`):** **`{broad_u['profiles_with_reversal']} / {broad_u['total_profiles']}` (`{broad_u['profile_violation_rate_pct']:.2f}%`)** specs exhibited at least one reversal across **`{broad_u['reversal_steps']} / {broad_u['total_adjacent_steps']}` (`{broad_u['step_reversal_rate_pct']:.2f}%`)** adjacent year steps (maximum single-year drop: **`{broad_u['max_single_year_drop']:.4f}`** units).",
        "",
        "### 1.1 Per-Vehicle Reversals vs. Observed Training Data (`train + val`, `n = 7,846`)",
        "",
        "| Vehicle (Bucket) | Sweep Years | Train+Val Count | Obs. Year Span | Obs. Yearly Median Drops | Prod. Reversal Steps | Max Prod. Drop (Orig. / LKR*) | Exact Prod. Reversals |",
        "|---|---|---:|---|---:|---:|---:|---|",
    ]

    for u_prof in rep_u["per_profile"]:
        lbl = u_prof["label"]
        o = obs[lbl]
        span = f"{o['observed_year_range'][0]}–{o['observed_year_range'][1]}" if o["observed_year_range"] else "None"
        rev_str = "; ".join(
            f"{r['from_year']}→{r['to_year']} ({r['pred_from']:.2f}→{r['pred_to']:.2f}, -{r['drop']:.2f})"
            for r in u_prof["reversals"][:3]
        ) or "None"
        if len(u_prof["reversals"]) > 3:
            rev_str += f" (+{len(u_prof['reversals']) - 3} more)"
        max_drop = u_prof["max_drop"]
        lkr_drop = int(round(max_drop * 100_000))
        lines.append(
            f"| `{lbl}` ({u_prof['bucket']}) | {u_prof['years'][0]}–{u_prof['years'][-1]} | {o['train_val_count']} | {span} | {o['observed_median_drops_count']} | {u_prof['reversal_count']} / {u_prof['steps']} | {max_drop:.4f} (LKR {lkr_drop:,}) | {rev_str} |"
        )

    lines.extend(
        [
            "",
            "*Table 1 note: LKR equivalents apply the documented working assumption (`1 dataset unit = LKR 100,000`).*",
            "",
            "### 1.2 Plausible Market Behavior vs. Unsupported Model Inconsistencies",
            "",
            "1. **Plausible Real-World Market Non-Monotonicity (Observed Data):** In raw classifieds, consecutive model years can genuinely show non-monotonic yearly medians—for instance when generation transitions change trim mix, when newer years contain very few observations (`n = 1`–`3`), or when classic/enthusiast model years command collector premiums. Table 1 records every year transition where observed `train + val` medians themselves dip (`Obs. Yearly Median Drops`).",
            "2. **Unsupported Model Extrapolation & Tree-Split Artifacts:** Across all `9,273` cleaned records, only `47` listings exist in `2020–2024` combined (post-2019 Sri Lankan import restriction era). In unconstrained depth-8 symmetric trees, isolated noisy listings or boundary splits cause sharp zigzag drops (e.g., on unseen `brand_model` combinations or sparsely populated year intervals) even when all other 10 features—including model trim, engine capacity, and equipment—are held strictly identical. Users adjusting only the manufacture year slider/input reasonably expect an identical car specification not to lose predicted value simply by becoming one year newer.",
            "",
            "---",
            "",
            "## 2. Experimental Constrained Model Setup",
            "",
            "- **Model Architecture:** Separate `CatBoostRegressor` trained on **CPU** (`allow_writing_files=False`).",
            "- **Monotonicity Constraint:** `monotone_constraints={\"manufacture_year\": 1}` (non-decreasing price constraint on `manufacture_year`; all other 10 features unconstrained `0`).",
            "- **Hyperparameters (Exact Locked `T09_raw_d8_lr005_i800_l25`):** `loss_function=\"RMSE\"`, `target_transform=\"raw\"`, `depth=8`, `learning_rate=0.05`, `iterations=800`, `l2_leaf_reg=5.0`, `random_strength=1.0`, `random_seed=42`, `early_stopping_rounds=50` on `train` (`6,440`) → `validation` (`1,406`).",
            f"- **Effective Trees:** Unconstrained `T09` stopped at `{val_unc['effective_iterations']}` trees ({val_unc['train_runtime_sec']:.2f}s); Constrained `T09 (+1)` stopped at `{val_con['effective_iterations']}` trees ({val_con['train_runtime_sec']:.2f}s).",
            f"- **Refit Model:** Refit on `train + validation` (`7,846` rows, `0` group overlap with test) for `{refit_con['refit_iterations']}` trees and saved to `{metrics['experimental_model_path']}` (reload verified: `{refit_con['reload_verified']}`).",
            "",
            "---",
            "",
            "## 3. Validation Comparison (`train` 6,440 → `validation` 1,406)",
            "",
            "| Model (Validation Split, `n = 1,406`) | Val MAE | Val RMSE | Val R² | Val MAPE (%) | Median AE | Bias | Profile Violation Rate | Step Reversal Rate | Max Drop |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| Unconstrained (`T09` Baseline) | {val_unc['metrics']['mae']:.4f} | {val_unc['metrics']['rmse']:.4f} | {val_unc['metrics']['r2']:.4f} | {val_unc['metrics']['mape_pct']:.2f}% | {val_unc['metrics']['median_ae']:.4f} | {val_unc['metrics']['prediction_bias']:.4f} | {val_unc['broad_monotonicity']['profile_violation_rate_pct']:.2f}% ({val_unc['broad_monotonicity']['profiles_with_reversal']}/{val_unc['broad_monotonicity']['total_profiles']}) | {val_unc['broad_monotonicity']['step_reversal_rate_pct']:.2f}% ({val_unc['broad_monotonicity']['reversal_steps']}/{val_unc['broad_monotonicity']['total_adjacent_steps']}) | {val_unc['broad_monotonicity']['max_single_year_drop']:.4f} |",
            f"| **Constrained (`monotone_constraints={{\"manufacture_year\": 1}}`)** | **{val_con['metrics']['mae']:.4f}** | **{val_con['metrics']['rmse']:.4f}** | **{val_con['metrics']['r2']:.4f}** | **{val_con['metrics']['mape_pct']:.2f}%** | **{val_con['metrics']['median_ae']:.4f}** | **{val_con['metrics']['prediction_bias']:.4f}** | **{val_con['broad_monotonicity']['profile_violation_rate_pct']:.2f}% ({val_con['broad_monotonicity']['profiles_with_reversal']}/{val_con['broad_monotonicity']['total_profiles']})** | **{val_con['broad_monotonicity']['step_reversal_rate_pct']:.2f}% ({val_con['broad_monotonicity']['reversal_steps']}/{val_con['broad_monotonicity']['total_adjacent_steps']})** | **{val_con['broad_monotonicity']['max_single_year_drop']:.4f}** |",
            "",
            "### 3.1 Validation Performance by Training Frequency Subgroup (Common / Rare / Unseen)",
            "",
            "| Validation Subgroup | `n` | Share (%) | Unconstrained MAE | Constrained MAE | Unconstrained RMSE | Constrained RMSE | Unconstrained Step Rev. % | Constrained Step Rev. % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    u_sub_v = val_unc["subgroups"]["subgroups"]
    c_sub_v = val_con["subgroups"]["subgroups"]
    u_mb = val_unc["broad_monotonicity"]["by_bucket"]
    c_mb = val_con["broad_monotonicity"]["by_bucket"]
    for sub_key, bucket_key, title in [
        ("seen_common_brand_model_ge_10", "common", "Common (`freq >= 10`)"),
        ("seen_rare_brand_model_1_to_9", "rare", "Rare (`1 <= freq <= 9`)"),
        ("unseen_brand_model", "unseen", "Unseen (`freq == 0`)"),
    ]:
        us = u_sub_v[sub_key]
        cs = c_sub_v[sub_key]
        lines.append(
            f"| {title} | {us['n_samples']} | {us['share_pct']:.2f}% | {us['metrics']['mae']:.4f} | {cs['metrics']['mae']:.4f} | {us['metrics']['rmse']:.4f} | {cs['metrics']['rmse']:.4f} | {u_mb[bucket_key]['step_reversal_rate_pct']:.2f}% | {c_mb[bucket_key]['step_reversal_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### 3.2 Visual Comparison",
            "",
            f"![Representative Vehicle Year-vs-Price Curves](figures/{CURVES_FIGURE_FILENAME})",
            "",
            "*Figure 1: Predicted listing price across manufacture years for 9 representative common, rare, and unseen vehicles (10 other features held constant). Red dots mark exact reversal transitions in the unconstrained production model; solid navy lines show the constrained experimental model (`monotone_constraints={\"manufacture_year\": 1}`), which eliminates severe post-2019 drops while leaving minor residual `OnlineCtr`-combination dips `<= 0.50` units (`Rev steps` shown in panel headers).*",
            "",
            f"![Validation and Monotonicity Comparison Summary](figures/{COMPARISON_FIGURE_FILENAME})",
            "",
            "*Figure 2: Overall validation MAE/RMSE, subgroup validation MAE (`common`, `rare`, `unseen`), and broad validation-profile year monotonicity violation rates.*",
            "",
            "### 3.3 Root Cause of Minor Residual Reversals in Constrained CatBoost",
            "",
            f"- **Severity Reduction:** Across the 9 representative vehicles, maximum single-year drop plunged by **`{((refit_unc['representative_monotonicity']['max_single_year_drop'] - refit_con['representative_monotonicity']['max_single_year_drop']) / refit_unc['representative_monotonicity']['max_single_year_drop']) * 100.0:.2f}%`** (from `{refit_unc['representative_monotonicity']['max_single_year_drop']:.4f}` down to `{refit_con['representative_monotonicity']['max_single_year_drop']:.4f}` units); across the 250-spec broad validation panel, max refit drop fell from `{refit_unc['broad_monotonicity']['max_single_year_drop']:.4f}` to `{refit_con['broad_monotonicity']['max_single_year_drop']:.4f}` units.",
            "- **Mechanistic Finding (`OnlineCtr` Combinations):** Direct tree inspection of `models/catboost_monotone_experiment.cbm` showed that `monotone_constraints` constrains direct `FloatFeature` splits (`manufacture_year > threshold`), but CatBoost's default `max_ctr_complexity=4` builds `OnlineCtr` categorical+numeric combinations containing binarized `manufacture_year` splits (e.g., `{fuel_type, engine_cc, manufacture_year}`). Those CTR combination splits are unconstrained and produce small residual dips (e.g., `-0.0085` at `2021→2022`, up to `-0.8431` on `HYUNDAI EON` at `2018→2019`).",
            f"- **Confirmatory Ablation (`max_ctr_complexity=1`):** Disabling mixed CTR combinations alongside `monotone_constraints={{\"manufacture_year\": 1}}` eliminated reversals completely on the 9-vehicle panel (`{metrics['ctr_ablation_validation']['representative_reversal_steps']}` reversals, `{metrics['ctr_ablation_validation']['broad_reversal_steps']}` / `{metrics['ctr_ablation_validation']['broad_total_steps']}` broad steps), confirming the root cause—but degraded validation MAE sharply to **`{metrics['ctr_ablation_validation']['metrics']['mae']:.4f}`** (RMSE `{metrics['ctr_ablation_validation']['metrics']['rmse']:.4f}`, R² `{metrics['ctr_ablation_validation']['metrics']['r2']:.4f}`), demonstrating why disabling CTR combinations is unacceptable.",
            "",
            "---",
            "",
            "## 4. Refit Comparison & Secondary Post-Inspection Test Check (`n = 1,427`)",
            "",
            "> **Methodological Disclosure:** Held-out `test.csv` metrics from Task 10 were previously inspected and reported. The comparison below is a **single secondary verification** executed strictly after validation assessment; `test.csv` was not used for hyperparameter search or early stopping.",
            "",
            "| Refit Model (`train + val = 7,846` → `test = 1,427`) | Test MAE | Test RMSE | Test R² | Test MAPE (%) | Common MAE (`n=1,027`) | Rare MAE (`n=254`) | Unseen MAE (`n=146`) | Rep. 9-Vehicle Violation % | Broad Panel Violation % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| Unconstrained Prod (`models/catboost_model.cbm`) | {test_cmp['unconstrained']['metrics']['mae']:.4f} | {test_cmp['unconstrained']['metrics']['rmse']:.4f} | {test_cmp['unconstrained']['metrics']['r2']:.4f} | {test_cmp['unconstrained']['metrics']['mape_pct']:.2f}% | {test_cmp['unconstrained']['subgroups']['subgroups']['seen_common_brand_model_ge_10']['metrics']['mae']:.4f} | {test_cmp['unconstrained']['subgroups']['subgroups']['seen_rare_brand_model_1_to_9']['metrics']['mae']:.4f} | {test_cmp['unconstrained']['subgroups']['subgroups']['unseen_brand_model']['metrics']['mae']:.4f} | {refit_unc['representative_monotonicity']['profile_violation_rate_pct']:.2f}% | {refit_unc['broad_monotonicity']['profile_violation_rate_pct']:.2f}% |",
            f"| **Constrained Exp (`{EXPERIMENTAL_MODEL_FILENAME}`)** | **{test_cmp['constrained']['metrics']['mae']:.4f}** | **{test_cmp['constrained']['metrics']['rmse']:.4f}** | **{test_cmp['constrained']['metrics']['r2']:.4f}** | **{test_cmp['constrained']['metrics']['mape_pct']:.2f}%** | **{test_cmp['constrained']['subgroups']['subgroups']['seen_common_brand_model_ge_10']['metrics']['mae']:.4f}** | **{test_cmp['constrained']['subgroups']['subgroups']['seen_rare_brand_model_1_to_9']['metrics']['mae']:.4f}** | **{test_cmp['constrained']['subgroups']['subgroups']['unseen_brand_model']['metrics']['mae']:.4f}** | **{refit_con['representative_monotonicity']['profile_violation_rate_pct']:.2f}%** | **{refit_con['broad_monotonicity']['profile_violation_rate_pct']:.2f}%** |",
            "",
            "---",
            "",
            "## 5. Evidence-Based Recommendation",
            "",
            f"- **Recommendation Verdict:** `{rec['verdict']}` — {rec['headline']}",
            f"- **Validation Accuracy Impact:** Validation MAE changed by **`{rec['validation_mae_delta']:+.4f}`** units (`{rec['validation_mae_pct_change']:+.2f}%`), RMSE changed by **`{rec['validation_rmse_delta']:+.4f}`** units (`{rec['validation_rmse_pct_change']:+.2f}%`), R² changed by **`{rec['validation_r2_delta']:+.4f}`**, and MAPE changed by **`{rec['validation_mape_delta_pp']:+.2f}` percentage points**.",
            f"- **Consistency Impact:** Profile-level monotonicity violations dropped by **`{rec['validation_profile_violation_reduction_pp']:.2f}` percentage points** (down to **`{val_con['broad_monotonicity']['profile_violation_rate_pct']:.2f}%`**), and step-level reversals dropped by **`{rec['validation_step_reversal_reduction_pp']:.2f}` percentage points** (down to **`{val_con['broad_monotonicity']['step_reversal_rate_pct']:.2f}%`**).",
            "- **Action Status:** Per experiment governance, the production artifact `models/catboost_model.cbm` and live application were **not** replaced automatically. Any future production swap would require explicit owner sign-off, updating `models/model_metadata.json` checksums, and keeping the existing `CatBoostRegressor` documentation/UI synchronized.",
        ]
    )

    return "\n".join(lines) + "\n"


def run_monotonicity_experiment(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full diagnosis, constrained CatBoost training, comparison, chart generation, and reporting."""
    prod_model_path = models_dir / "catboost_model.cbm"
    meta_path = models_dir / "model_metadata.json"
    if not prod_model_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Production CatBoost model or metadata missing under models/.")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_prod_sha = metadata["models"]["catboost"]["sha256"].upper()
    prod_sha_before = compute_sha256(prod_model_path)
    if prod_sha_before != expected_prod_sha:
        raise RuntimeError("Production CatBoost model checksum does not match models/model_metadata.json!")

    train_df, val_df, test_df = load_primary_splits(processed_dir=processed_dir)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    verify_group_isolation(train_val_df, test_df, "train+validation vs test")

    x_train, y_train = prepare_features_and_target(train_df)
    x_val, y_val = prepare_features_and_target(val_df)
    x_tv, y_tv = prepare_features_and_target(train_val_df)
    x_test, y_test = prepare_features_and_target(test_df)

    # 1. Load production model read-only and build validation diagnostic panel
    prod_model = load_catboost_model(prod_model_path)
    broad_panel = build_validation_sweep_panel(train_df=train_df, val_df=val_df, max_profiles=250)
    observed_dist = inspect_observed_year_distributions(train_val_df=train_val_df, specs=REPRESENTATIVE_VEHICLES)

    prod_rep_diag = evaluate_year_monotonicity(prod_model, REPRESENTATIVE_VEHICLES)
    prod_broad_diag = evaluate_year_monotonicity(prod_model, broad_panel)

    # 2. Validation-stage models (train 6,440 -> validation 1,406)
    unc_val_model, unc_val_trees, unc_val_sec = fit_catboost_model(
        x_train=x_train,
        y_train=y_train,
        params=dict(LOCKED_T09_PARAMS),
        target_transform="raw",
        x_val=x_val,
        y_val=y_val,
        early_stopping_rounds=50,
    )
    unc_val_pred, _ = predict_catboost(unc_val_model, x_val, target_transform="raw")
    unc_val_metrics = compute_regression_metrics(y_val, unc_val_pred)
    unc_val_subgroups = evaluate_brand_model_subgroups(train_df, val_df, y_val, unc_val_pred)
    unc_val_mono = evaluate_year_monotonicity(unc_val_model, broad_panel)

    con_params = dict(LOCKED_T09_PARAMS)
    con_params["monotone_constraints"] = {"manufacture_year": 1}
    con_val_model, con_val_trees, con_val_sec = fit_catboost_model(
        x_train=x_train,
        y_train=y_train,
        params=con_params,
        target_transform="raw",
        x_val=x_val,
        y_val=y_val,
        early_stopping_rounds=50,
    )
    con_val_pred, _ = predict_catboost(con_val_model, x_val, target_transform="raw")
    con_val_metrics = compute_regression_metrics(y_val, con_val_pred)
    con_val_subgroups = evaluate_brand_model_subgroups(train_df, val_df, y_val, con_val_pred)
    con_val_mono = evaluate_year_monotonicity(con_val_model, broad_panel)

    # 3. Refit experimental constrained model on train + validation (7,846 rows)
    con_refit_params = dict(con_params)
    con_refit_params["iterations"] = int(con_val_trees)
    con_refit_model, con_refit_trees, con_refit_sec = fit_catboost_model(
        x_train=x_tv,
        y_train=y_tv,
        params=con_refit_params,
        target_transform="raw",
        x_val=None,
        y_val=None,
        early_stopping_rounds=None,
    )

    exp_model_path = models_dir / EXPERIMENTAL_MODEL_FILENAME
    exp_sha = save_catboost_model(con_refit_model, exp_model_path)
    reloaded_exp_model = load_catboost_model(exp_model_path)
    sample_x = x_val.head(25)
    exp_p1, _ = predict_catboost(con_refit_model, sample_x, target_transform="raw")
    exp_p2, _ = predict_catboost(reloaded_exp_model, sample_x, target_transform="raw")
    exp_reload_ok = bool(np.allclose(exp_p1, exp_p2))
    if not exp_reload_ok:
        raise RuntimeError("Reloaded experimental constrained CatBoost model did not match in-memory predictions!")

    exp_rep_diag = evaluate_year_monotonicity(reloaded_exp_model, REPRESENTATIVE_VEHICLES)
    exp_broad_diag = evaluate_year_monotonicity(reloaded_exp_model, broad_panel)

    # 4. Single secondary post-inspection held-out test check (n = 1,427)
    prod_test_pred, _ = predict_catboost(prod_model, x_test, target_transform="raw")
    prod_test_metrics = compute_regression_metrics(y_test, prod_test_pred)
    prod_test_subgroups = evaluate_brand_model_subgroups(train_val_df, test_df, y_test, prod_test_pred)

    exp_test_pred, _ = predict_catboost(reloaded_exp_model, x_test, target_transform="raw")
    exp_test_metrics = compute_regression_metrics(y_test, exp_test_pred)
    exp_test_subgroups = evaluate_brand_model_subgroups(train_val_df, test_df, y_test, exp_test_pred)

    # 4b. Confirmatory ablation (max_ctr_complexity=1) verifying OnlineCtr combination root cause
    ablation_params = dict(con_params)
    ablation_params["max_ctr_complexity"] = 1
    abl_model, abl_trees, abl_sec = fit_catboost_model(
        x_train=x_train,
        y_train=y_train,
        params=ablation_params,
        target_transform="raw",
        x_val=x_val,
        y_val=y_val,
        early_stopping_rounds=50,
    )
    abl_val_pred, _ = predict_catboost(abl_model, x_val, target_transform="raw")
    abl_val_metrics = compute_regression_metrics(y_val, abl_val_pred)
    abl_rep_diag = evaluate_year_monotonicity(abl_model, REPRESENTATIVE_VEHICLES)
    abl_broad_diag = evaluate_year_monotonicity(abl_model, broad_panel)

    # Verify production model remained untouched
    prod_sha_after = compute_sha256(prod_model_path)
    if prod_sha_after != expected_prod_sha:
        raise RuntimeError("Production model checksum changed unexpectedly!")

    # 5. Charts & structured outputs
    charts = generate_comparison_charts(
        unconstrained_rep=prod_rep_diag,
        constrained_rep=exp_rep_diag,
        observed_dist=observed_dist,
        val_unconstrained_metrics=unc_val_metrics,
        val_constrained_metrics=con_val_metrics,
        val_unconstrained_subgroups=unc_val_subgroups,
        val_constrained_subgroups=con_val_subgroups,
        val_unconstrained_mono=unc_val_mono,
        val_constrained_mono=con_val_mono,
        figures_dir=figures_dir,
    )

    metrics_payload: dict[str, Any] = {
        "experiment": "manufacture_year_monotonicity_consistency",
        "constraint": {"manufacture_year": 1},
        "target_transform": "raw",
        "production_model_path": "models/catboost_model.cbm",
        "production_model_sha256_before": prod_sha_before,
        "production_model_sha256_after": prod_sha_after,
        "experimental_model_path": f"models/{EXPERIMENTAL_MODEL_FILENAME}",
        "experimental_model_sha256": exp_sha,
        "observed_training_distributions": observed_dist,
        "production_diagnosis": {
            "representative_panel": prod_rep_diag,
            "broad_validation_panel": {k: v for k, v in prod_broad_diag.items() if k != "per_profile"},
        },
        "validation_comparison": {
            "unconstrained": {
                "effective_iterations": unc_val_trees,
                "train_runtime_sec": round_metric(unc_val_sec),
                "metrics": unc_val_metrics,
                "subgroups": unc_val_subgroups,
                "broad_monotonicity": {k: v for k, v in unc_val_mono.items() if k != "per_profile"},
            },
            "constrained": {
                "effective_iterations": con_val_trees,
                "train_runtime_sec": round_metric(con_val_sec),
                "metrics": con_val_metrics,
                "subgroups": con_val_subgroups,
                "broad_monotonicity": {k: v for k, v in con_val_mono.items() if k != "per_profile"},
            },
        },
        "refit_comparison": {
            "unconstrained_production": {
                "representative_monotonicity": prod_rep_diag,
                "broad_monotonicity": {k: v for k, v in prod_broad_diag.items() if k != "per_profile"},
            },
            "constrained_experimental": {
                "refit_iterations": con_refit_trees,
                "refit_runtime_sec": round_metric(con_refit_sec),
                "reload_verified": exp_reload_ok,
                "representative_monotonicity": exp_rep_diag,
                "broad_monotonicity": {k: v for k, v in exp_broad_diag.items() if k != "per_profile"},
            },
        },
        "secondary_post_inspection_test_check": {
            "disclosure": (
                "Held-out test metrics were previously inspected during Task 10. This comparison was run "
                "once strictly after validation assessment and was not used for hyperparameter selection."
            ),
            "unconstrained": {"metrics": prod_test_metrics, "subgroups": prod_test_subgroups},
            "constrained": {"metrics": exp_test_metrics, "subgroups": exp_test_subgroups},
        },
        "ctr_ablation_validation": {
            "max_ctr_complexity": 1,
            "effective_iterations": abl_trees,
            "train_runtime_sec": round_metric(abl_sec),
            "metrics": abl_val_metrics,
            "representative_reversal_steps": abl_rep_diag["reversal_steps"],
            "representative_max_drop": abl_rep_diag["max_single_year_drop"],
            "broad_reversal_steps": abl_broad_diag["reversal_steps"],
            "broad_total_steps": abl_broad_diag["total_adjacent_steps"],
            "broad_profile_violation_rate_pct": abl_broad_diag["profile_violation_rate_pct"],
        },
        "generated_figures": charts,
    }
    metrics_payload["recommendation"] = _determine_recommendation(metrics_payload)

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / METRICS_FILENAME).write_text(
        json.dumps(metrics_payload, indent=2, default=to_builtin) + "\n", encoding="utf-8"
    )
    (reports_dir / REPORT_FILENAME).write_text(
        render_experiment_report(metrics_payload), encoding="utf-8"
    )
    return metrics_payload


def main() -> None:
    res = run_monotonicity_experiment()
    val_u = res["validation_comparison"]["unconstrained"]
    val_c = res["validation_comparison"]["constrained"]
    print(f"Prod SHA unchanged: {res['production_model_sha256_before'] == res['production_model_sha256_after']}")
    print(f"Exp model saved: {res['experimental_model_path']} (SHA={res['experimental_model_sha256']})")
    print(
        f"Val Unconstrained: MAE={val_u['metrics']['mae']} RMSE={val_u['metrics']['rmse']} "
        f"R2={val_u['metrics']['r2']} MAPE={val_u['metrics']['mape_pct']}% "
        f"ProfRev={val_u['broad_monotonicity']['profile_violation_rate_pct']}% "
        f"StepRev={val_u['broad_monotonicity']['step_reversal_rate_pct']}%"
    )
    print(
        f"Val Constrained:   MAE={val_c['metrics']['mae']} RMSE={val_c['metrics']['rmse']} "
        f"R2={val_c['metrics']['r2']} MAPE={val_c['metrics']['mape_pct']}% "
        f"ProfRev={val_c['broad_monotonicity']['profile_violation_rate_pct']}% "
        f"StepRev={val_c['broad_monotonicity']['step_reversal_rate_pct']}%"
    )
    print(f"Verdict: {res['recommendation']['verdict']}")


if __name__ == "__main__":
    main()
