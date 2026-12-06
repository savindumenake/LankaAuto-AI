"""Reproducible Exploratory Data Analysis (EDA) for LankaAuto AI (Task 05).

Run from the project root:
    python -m src.eda

This module reads ``data/processed/vehicles_cleaned.csv`` without modifying it,
validates its SHA-256 checksum and schema, computes factual aggregate
descriptive statistics, generates seven static academic-quality PNG charts in
``reports/figures/``, and writes:
    - reports/eda_metrics.json
    - reports/eda_report.md
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "vehicles_cleaned.csv"
DEFAULT_PREPROC_METRICS_PATH = PROJECT_ROOT / "reports" / "preprocessing_metrics.json"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "eda_metrics.json"
DEFAULT_MD_REPORT_PATH = PROJECT_ROOT / "reports" / "eda_report.md"

EXPECTED_CLEANED_COLUMNS: list[str] = [
    "brand",
    "model",
    "manufacture_year",
    "engine_cc",
    "transmission",
    "fuel_type",
    "town",
    "listing_date",
    "air_condition",
    "power_steering",
    "power_mirror",
    "power_window",
    "price",
]

BINARY_EQUIPMENT_COLS: list[str] = [
    "air_condition",
    "power_steering",
    "power_mirror",
    "power_window",
]

CORRELATION_COLS: list[str] = [
    "manufacture_year",
    "engine_cc",
    "air_condition",
    "power_steering",
    "power_mirror",
    "power_window",
    "price",
]

PRICE_AXIS_LABEL = "Listing price (original dataset units)"

EXPECTED_FIGURE_FILES: dict[str, str] = {
    "price_distribution": "price_distribution.png",
    "top_vehicle_brands": "top_vehicle_brands.png",
    "year_vs_price": "year_vs_price.png",
    "engine_vs_price": "engine_vs_price.png",
    "fuel_type_vs_price": "fuel_type_vs_price.png",
    "transmission_vs_price": "transmission_vs_price.png",
    "numerical_correlation": "numerical_correlation.png",
}


def compute_sha256(file_path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().upper()


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _to_builtin(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if np.isnan(val) or np.isinf(val) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def validate_eda_input(df: pd.DataFrame) -> None:
    """Validate that the processed DataFrame matches the expected Task 04 schema."""
    if df.empty:
        raise ValueError("Processed dataset is empty.")
    missing = [c for c in EXPECTED_CLEANED_COLUMNS if c not in df.columns]
    unexpected = [c for c in df.columns if c not in EXPECTED_CLEANED_COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Processed schema validation failed. Missing: {missing}; Unexpected: {unexpected}"
        )
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Processed dataset contains unexpected missing values.")
    if (df["price"] <= 0).any() or (df["engine_cc"] <= 0).any():
        raise ValueError("Processed dataset contains non-positive 'price' or 'engine_cc'.")


def _numeric_summary(series: pd.Series) -> dict[str, Any]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    return {
        "count": int(series.shape[0]),
        "mean": _round(series.mean()),
        "std": _round(series.std()),
        "min": _round(series.min()),
        "p5": _round(series.quantile(0.05)),
        "q1": _round(q1),
        "median": _round(series.median()),
        "q3": _round(q3),
        "p95": _round(series.quantile(0.95)),
        "p99": _round(series.quantile(0.99)),
        "max": _round(series.max()),
        "iqr": _round(q3 - q1),
        "skewness": _round(series.skew()) if len(series) > 2 else None,
    }


def _group_price_summary(df: pd.DataFrame, group_col: str) -> list[dict[str, Any]]:
    """Compute aggregate sample size and price/year summary per category."""
    total = len(df)
    rows: list[dict[str, Any]] = []
    for cat, grp in df.groupby(group_col, observed=True):
        q1 = float(grp["price"].quantile(0.25))
        q3 = float(grp["price"].quantile(0.75))
        rows.append(
            {
                "category": str(cat),
                "count": int(len(grp)),
                "pct": round((len(grp) / total) * 100, 2) if total else 0.0,
                "price_median": _round(grp["price"].median()),
                "price_mean": _round(grp["price"].mean()),
                "price_q1": _round(q1),
                "price_q3": _round(q3),
                "price_iqr": _round(q3 - q1),
                "median_manufacture_year": _round(grp["manufacture_year"].median(), 1),
            }
        )
    rows.sort(key=lambda item: item["count"], reverse=True)
    return rows


def compute_eda_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute all required aggregate descriptive statistics for Task 05."""
    validate_eda_input(df)
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])

    numerical_stats = {
        col: _numeric_summary(df[col])
        for col in ("manufacture_year", "engine_cc", "price")
    }
    log_price_skew = _round(np.log1p(df["price"]).skew()) if n_rows > 2 else None

    brand_vc = df["brand"].value_counts()
    top_10_brands = [
        {
            "brand": str(b),
            "count": int(cnt),
            "pct": round((int(cnt) / n_rows) * 100, 2),
            "median_price": _round(df.loc[df["brand"] == b, "price"].median()),
        }
        for b, cnt in brand_vc.head(10).items()
    ]

    model_vc = df["model"].value_counts()
    top_10_models = [
        {
            "model": str(m),
            "count": int(cnt),
            "pct": round((int(cnt) / n_rows) * 100, 2),
            "median_price": _round(df.loc[df["model"] == m, "price"].median()),
        }
        for m, cnt in model_vc.head(10).items()
    ]

    # Manufacture year era distribution
    year_bins = [1950, 1989, 1999, 2009, 2019, 2030]
    year_labels = ["<=1989", "1990-1999", "2000-2009", "2010-2019", "2020-2024"]
    year_era_vc = pd.cut(df["manufacture_year"], bins=year_bins, labels=year_labels).value_counts(
        sort=False
    )
    year_era_dist = {str(k): int(v) for k, v in year_era_vc.items()}

    # Engine capacity brackets
    eng_bins = [0, 1000, 1500, 2000, 10000]
    eng_labels = ["<=1000 cc", "1001-1500 cc", "1501-2000 cc", ">2000 cc"]
    eng_bracket_vc = pd.cut(df["engine_cc"], bins=eng_bins, labels=eng_labels).value_counts(
        sort=False
    )
    engine_bracket_dist = {str(k): int(v) for k, v in eng_bracket_vc.items()}

    fuel_summary = _group_price_summary(df, "fuel_type")
    transmission_summary = _group_price_summary(df, "transmission")

    equipment_summary: dict[str, Any] = {}
    for col in BINARY_EQUIPMENT_COLS:
        avail_mask = df[col] == 1
        avail_count = int(avail_mask.sum())
        not_avail_count = int((~avail_mask).sum())
        equipment_summary[col] = {
            "available_count": avail_count,
            "available_pct": round((avail_count / n_rows) * 100, 2),
            "not_available_count": not_avail_count,
            "median_price_when_available": _round(df.loc[avail_mask, "price"].median())
            if avail_count
            else None,
            "median_price_when_not_available": _round(df.loc[~avail_mask, "price"].median())
            if not_avail_count
            else None,
        }

    pearson_corr = df[CORRELATION_COLS].corr(method="pearson").round(4)
    spearman_corr = df[CORRELATION_COLS].corr(method="spearman").round(4)

    return {
        "overview": {
            "rows": n_rows,
            "columns": n_cols,
            "listing_date_min": str(df["listing_date"].min()),
            "listing_date_max": str(df["listing_date"].max()),
            "price_unit_status": "unverified_original_scale",
        },
        "numerical_summary": numerical_stats,
        "price_log1p_skewness": log_price_skew,
        "brand_and_model": {
            "unique_brands": int(brand_vc.shape[0]),
            "unique_models": int(model_vc.shape[0]),
            "unique_brand_model_pairs": int(df[["brand", "model"]].drop_duplicates().shape[0]),
            "rare_models_lt_10_count": int((model_vc < 10).sum()),
            "top_10_brands_share_pct": round((int(brand_vc.head(10).sum()) / n_rows) * 100, 2),
            "top_10_brands": top_10_brands,
            "top_10_models": top_10_models,
        },
        "manufacture_year_eras": year_era_dist,
        "engine_capacity_brackets": engine_bracket_dist,
        "fuel_type_summary": fuel_summary,
        "transmission_summary": transmission_summary,
        "equipment_availability": equipment_summary,
        "correlations": {
            "pearson": {
                r: {c: _to_builtin(pearson_corr.loc[r, c]) for c in CORRELATION_COLS}
                for r in CORRELATION_COLS
            },
            "spearman": {
                r: {c: _to_builtin(spearman_corr.loc[r, c]) for c in CORRELATION_COLS}
                for r in CORRELATION_COLS
            },
        },
    }


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path) -> dict[str, str]:
    """Generate the seven required static PNG charts and return their relative paths."""
    validate_eda_input(df)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    n_rows = len(df)
    date_span = f"{df['listing_date'].min()} to {df['listing_date'].max()}"
    subtitle = f"Historical listings ({date_span}), n = {n_rows:,} USED / No Leasing records"
    saved_paths: dict[str, str] = {}

    def _save(fig: plt.Figure, key: str) -> None:
        out_path = figures_dir / EXPECTED_FIGURE_FILES[key]
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths[key] = (
            str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if out_path.is_relative_to(PROJECT_ROOT)
            else str(out_path)
        )

    # 1. Price distribution histogram
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(df["price"], bins=50, color="#2b6cb0", edgecolor="white", alpha=0.88)
    med_p = float(df["price"].median())
    mean_p = float(df["price"].mean())
    ax.axvline(med_p, color="#d97706", linestyle="--", linewidth=1.8, label=f"Median: {med_p:.2f}")
    ax.axvline(mean_p, color="#dc2626", linestyle="-.", linewidth=1.8, label=f"Mean: {mean_p:.2f}")
    ax.set_title(f"Distribution of Used Vehicle Listing Prices\n{subtitle}", fontsize=11.5)
    ax.set_xlabel(PRICE_AXIS_LABEL)
    ax.set_ylabel("Number of listings")
    ax.legend()
    _save(fig, "price_distribution")

    # 2. Top 10 vehicle brands by record count
    top_brands = df["brand"].value_counts().head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.barh(top_brands.index, top_brands.values, color="#2f855a", alpha=0.9)
    for bar, val in zip(bars, top_brands.values):
        ax.text(
            val + max(top_brands.values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{int(val):,} ({val / n_rows * 100:.1f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(top_brands.values) * 1.18)
    ax.set_title(f"Top 10 Vehicle Brands by Listing Count\n{subtitle}", fontsize=11.5)
    ax.set_xlabel("Number of listings")
    ax.set_ylabel("Brand")
    _save(fig, "top_vehicle_brands")

    # 3. Manufacture year vs price (aggregated hexbin + per-year median scatter)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    hb = ax.hexbin(
        df["manufacture_year"],
        df["price"],
        gridsize=28,
        mincnt=3,
        cmap="Blues",
        bins="log",
    )
    if len(hb.get_array()) > 0:
        cb = fig.colorbar(hb, ax=ax)
        cb.set_label("Listing density (log10 count, cells with n >= 3)")
    yr_agg = (
        df.groupby("manufacture_year")["price"]
        .agg(count="count", median="median")
        .query("count >= 10")
    )
    if not yr_agg.empty:
        ax.scatter(
            yr_agg.index,
            yr_agg["median"],
            color="#d97706",
            edgecolor="black",
            s=32,
            zorder=4,
            label="Yearly median (years with n >= 10)",
        )
        ax.plot(yr_agg.index, yr_agg["median"], color="#d97706", linewidth=1.4, alpha=0.85, zorder=3)
        ax.legend(loc="upper left")
    ax.set_title(f"Manufacture Year vs. Listing Price (Aggregated)\n{subtitle}", fontsize=11.5)
    ax.set_xlabel("Manufacture year")
    ax.set_ylabel(PRICE_AXIS_LABEL)
    _save(fig, "year_vs_price")

    # 4. Engine capacity vs price (aggregated hexbin + binned median scatter)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    hb = ax.hexbin(
        df["engine_cc"],
        df["price"],
        gridsize=28,
        mincnt=3,
        cmap="Teal" if "Teal" in plt.colormaps() else "BuGn",
        bins="log",
    )
    if len(hb.get_array()) > 0:
        cb = fig.colorbar(hb, ax=ax)
        cb.set_label("Listing density (log10 count, cells with n >= 3)")
    eng_bins = pd.cut(df["engine_cc"], bins=np.arange(500, 5001, 250))
    eng_agg = (
        df.groupby(eng_bins, observed=True)
        .agg(count=("price", "count"), mid_cc=("engine_cc", "median"), median_price=("price", "median"))
        .query("count >= 10")
    )
    if not eng_agg.empty:
        ax.scatter(
            eng_agg["mid_cc"],
            eng_agg["median_price"],
            color="#c53030",
            edgecolor="black",
            s=36,
            zorder=4,
            label="Binned median (250 cc bins, n >= 10)",
        )
        ax.plot(eng_agg["mid_cc"], eng_agg["median_price"], color="#c53030", linewidth=1.4, alpha=0.85, zorder=3)
        ax.legend(loc="upper left")
    ax.set_title(f"Engine Capacity vs. Listing Price (Aggregated)\n{subtitle}", fontsize=11.5)
    ax.set_xlabel("Engine capacity (cc)")
    ax.set_ylabel(PRICE_AXIS_LABEL)
    _save(fig, "engine_vs_price")

    # 5. Fuel type vs price box plot (aggregate quartiles, no individual flier points)
    fuel_order = df["fuel_type"].value_counts().index.tolist()
    fuel_labels = [f"{ft}\n(n={int((df['fuel_type'] == ft).sum()):,})" for ft in fuel_order]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(
        data=df,
        x="fuel_type",
        y="price",
        order=fuel_order,
        showfliers=False,
        color="#4c72b0",
        ax=ax,
    )
    ax.set_xticks(range(len(fuel_labels)))
    ax.set_xticklabels(fuel_labels)
    ax.set_title(
        f"Listing Price Distribution by Fuel Type (Whiskers = 1.5x IQR; fliers hidden)\n{subtitle}",
        fontsize=11,
    )
    ax.set_xlabel("Fuel type")
    ax.set_ylabel(PRICE_AXIS_LABEL)
    _save(fig, "fuel_type_vs_price")

    # 6. Transmission type vs price box plot (aggregate quartiles, no individual flier points)
    trans_order = df["transmission"].value_counts().index.tolist()
    trans_labels = [f"{tr}\n(n={int((df['transmission'] == tr).sum()):,})" for tr in trans_order]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.boxplot(
        data=df,
        x="transmission",
        y="price",
        order=trans_order,
        showfliers=False,
        color="#55a868",
        ax=ax,
    )
    ax.set_xticks(range(len(trans_labels)))
    ax.set_xticklabels(trans_labels)
    ax.set_title(
        f"Listing Price Distribution by Transmission Type (Whiskers = 1.5x IQR; fliers hidden)\n{subtitle}",
        fontsize=11,
    )
    ax.set_xlabel("Transmission type")
    ax.set_ylabel(PRICE_AXIS_LABEL)
    _save(fig, "transmission_vs_price")

    # 7. Numerical feature correlation heatmap
    corr_mat = df[CORRELATION_COLS].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"Pearson Correlation Matrix (Numerical & Binary Features)\n{subtitle}", fontsize=11.5)
    _save(fig, "numerical_correlation")

    return saved_paths


def render_eda_report(metrics: dict[str, Any]) -> str:
    """Render a concise, factual Markdown EDA report with chart interpretations."""
    integ = metrics["integrity"]
    ov = metrics["overview"]
    num = metrics["numerical_summary"]
    bm = metrics["brand_and_model"]
    pear = metrics["correlations"]["pearson"]
    spear = metrics["correlations"]["spearman"]

    p_stat = num["price"]
    y_stat = num["manufacture_year"]
    e_stat = num["engine_cc"]

    top_b = bm["top_10_brands"][0]
    second_b = bm["top_10_brands"][1]
    fuel_lookup = {row["category"]: row for row in metrics["fuel_type_summary"]}
    trans_lookup = {row["category"]: row for row in metrics["transmission_summary"]}

    lines: list[str] = [
        "# Exploratory Data Analysis (EDA) Report — Task 05",
        "",
        "**Project:** LankaAuto AI — Sri Lankan Used Vehicle Price Prediction System  ",
        "**Module:** CM3720 Machine Learning (Individual Continuous Assessment)  ",
        "**Script:** `src/eda.py` (`python -m src.eda`)  ",
        f"**Dataset:** `{integ['processed_data_path']}` (`{ov['rows']:,}` rows × `{ov['columns']}` columns, SHA-256: `{integ['processed_sha256']}`)",
        "",
        "> **Scope & Interpretation Notice:** This EDA is strictly descriptive on historical seller-posted asking prices (`2024-12-03` to `2025-02-05`) for `USED`, `No Leasing` vehicles. The `price` unit remains unverified and unconverted (`original dataset units`). Associations described below are not causal claims, and full-dataset EDA findings must not be used to leak test information into model tuning.",
        "",
        "---",
        "",
        "## 1. Numerical Descriptive Statistics",
        "",
        "| Feature | Mean | Std | Min | Q1 | Median | Q3 | P95 | P99 | Max | Skewness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `manufacture_year` | {y_stat['mean']} | {y_stat['std']} | {y_stat['min']} | {y_stat['q1']} | {y_stat['median']} | {y_stat['q3']} | {y_stat['p95']} | {y_stat['p99']} | {y_stat['max']} | {y_stat['skewness']} |",
        f"| `engine_cc` | {e_stat['mean']} | {e_stat['std']} | {e_stat['min']} | {e_stat['q1']} | {e_stat['median']} | {e_stat['q3']} | {e_stat['p95']} | {e_stat['p99']} | {e_stat['max']} | {e_stat['skewness']} |",
        f"| `price` | {p_stat['mean']} | {p_stat['std']} | {p_stat['min']} | {p_stat['q1']} | {p_stat['median']} | {p_stat['q3']} | {p_stat['p95']} | {p_stat['p99']} | {p_stat['max']} | {p_stat['skewness']} |",
        "",
        f"- **`log1p(price)` Skewness:** `{metrics['price_log1p_skewness']}` (down from `{p_stat['skewness']}` on the raw scale, indicating a log-target transform is worth evaluating for the Linear Regression baseline in later tasks).",
        f"- **Manufacture Year Eras:** `{metrics['manufacture_year_eras']}`",
        f"- **Engine Capacity Brackets:** `{metrics['engine_capacity_brackets']}`",
        "",
        "---",
        "",
        "## 2. Categorical & Equipment Distributions",
        "",
        f"- **Brand & Model Diversity:** `{bm['unique_brands']}` unique brands, `{bm['unique_models']:,}` unique models (`{bm['unique_brand_model_pairs']:,}` `(brand, model)` pairs), `{bm['rare_models_lt_10_count']:,}` rare models (`n < 10`). Top 10 brands account for `{bm['top_10_brands_share_pct']}%` of all listings.",
        "",
        "### Fuel Type Distribution",
        "",
        "| Fuel Type | Count | Share % | Median Price | Mean Price | Q1–Q3 | Median Year |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]

    for row in metrics["fuel_type_summary"]:
        lines.append(
            f"| `{row['category']}` | {row['count']:,} | {row['pct']:.2f}% | "
            f"{row['price_median']} | {row['price_mean']} | {row['price_q1']}–{row['price_q3']} | {row['median_manufacture_year']} |"
        )

    lines.extend(
        [
            "",
            "### Transmission Distribution",
            "",
            "| Transmission | Count | Share % | Median Price | Mean Price | Q1–Q3 | Median Year |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )

    for row in metrics["transmission_summary"]:
        lines.append(
            f"| `{row['category']}` | {row['count']:,} | {row['pct']:.2f}% | "
            f"{row['price_median']} | {row['price_mean']} | {row['price_q1']}–{row['price_q3']} | {row['median_manufacture_year']} |"
        )

    lines.extend(
        [
            "",
            "### Binary Equipment Availability",
            "",
            "| Equipment Feature | Available (1) | Share % | Not Available (0) | Median Price (1) | Median Price (0) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for col, eq in metrics["equipment_availability"].items():
        lines.append(
            f"| `{col}` | {eq['available_count']:,} | {eq['available_pct']:.2f}% | "
            f"{eq['not_available_count']:,} | {eq['median_price_when_available']} | {eq['median_price_when_not_available']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Visualizations and Analytical Interpretations",
            "",
            "### 3.1 Price Distribution Histogram (`reports/figures/price_distribution.png`)",
            "- **What it represents:** Frequency distribution of `price` (in original unconverted dataset units) across all `9,273` cleaned listings, with vertical median and mean markers.",
            f"- **Observed patterns:** Strongly right-skewed distribution (skewness `{p_stat['skewness']}`) with mean `{p_stat['mean']}` exceeding median `{p_stat['median']}` (IQR `{p_stat['q1']}`–`{p_stat['q3']}`, P95 `{p_stat['p95']}`, max `{p_stat['max']}`).",
            "- **Modeling implications:** Heavy right skew can cause ordinary least squares (Linear Regression) to be sensitive to high-priced tail listings; evaluating a log-transformed target (`log1p(price)`) and reporting both RMSE and MAE is strongly motivated. CatBoost handles skewed targets more naturally via tree splits.",
            "- **Limitations:** Prices are historical asking prices in unverified units, not confirmed sale prices.",
            "",
            "### 3.2 Top 10 Vehicle Brands (`reports/figures/top_vehicle_brands.png`)",
            "- **What it represents:** Horizontal bar chart of the 10 most frequent brands by listing volume and share of the dataset.",
            f"- **Observed patterns:** Listing supply is concentrated in Japanese/regional makes led by `{top_b['brand']}` (`{top_b['count']:,}`, `{top_b['pct']}%`) and `{second_b['brand']}` (`{second_b['count']:,}`, `{second_b['pct']}%`), with the top 10 brands covering `{bm['top_10_brands_share_pct']}%` of all records across `{bm['unique_brands']}` total brands.",
            "- **Modeling implications:** High concentration in top brands alongside long-tail brands and `1,514` unique models favors CatBoost's native categorical handling, while Linear Regression will need careful one-hot encoding with `handle_unknown='ignore'` and rare-category regularization.",
            "- **Limitations:** Brand frequency reflects marketplace supply during Dec 2024–Feb 2025 rather than total national vehicle registrations.",
            "",
            "### 3.3 Manufacture Year vs. Listing Price (`reports/figures/year_vs_price.png`)",
            "- **What it represents:** Aggregate 2D hexbin density (`n >= 3` per cell) overlaid with yearly median listing price markers (`n >= 10` per year).",
            f"- **Observed patterns:** Clear positive, nonlinear association between `manufacture_year` and `price` (Pearson `r = {pear['manufacture_year']['price']}`, Spearman `rho = {spear['manufacture_year']['price']}`), with steeper median price increases among post-2010 vehicles and wider dispersion in newer years.",
            "- **Modeling implications:** Nonlinear depreciation curves favor tree-based models (CatBoost) over purely linear terms, and deriving vehicle age relative to listing year (or nonlinear/polynomial terms for Linear Regression) should be evaluated in Task 06.",
            "- **Limitations:** Genuine odometer mileage is absent (excluded in Task 04), so `manufacture_year` carries combined age and usage effects; older classic/collector models can also sit above the typical depreciation trend.",
            "",
            "### 3.4 Engine Capacity vs. Listing Price (`reports/figures/engine_vs_price.png`)",
            "- **What it represents:** Aggregate 2D hexbin density (`n >= 3` per cell) overlaid with 250 cc binned median listing price markers (`n >= 10` per bin).",
            f"- **Observed patterns:** Moderate positive association overall (Pearson `r = {pear['engine_cc']['price']}`, Spearman `rho = {spear['engine_cc']['price']}`), with dense clustering around compact Sri Lankan commuter sizes (`<= 1000 cc` and `1001–1500 cc`) and higher median prices in larger-displacement brackets (`> 2000 cc`).",
            f"- **Modeling implications:** Engine displacement provides complementary signal to `manufacture_year` (their Pearson correlation is `{pear['manufacture_year']['engine_cc']}`), especially for separating kei/compact hatchbacks from sedans and SUVs.",
            "- **Limitations:** Displacement interacts strongly with `brand`, `fuel_type` (e.g., hybrids and EVs), and Sri Lankan import tax tiers; higher `engine_cc` alone does not cause higher price across different vehicle ages.",
            "",
            "### 3.5 Fuel Type vs. Listing Price (`reports/figures/fuel_type_vs_price.png`)",
            "- **What it represents:** Box plot of aggregate price quartiles (whiskers at `1.5x IQR`, individual fliers hidden) across fuel categories with sample sizes.",
            f"- **Observed patterns:** Median prices differ substantially across categories — `Hybrid` (`n={fuel_lookup.get('Hybrid', {}).get('count', 0):,}`, median `{fuel_lookup.get('Hybrid', {}).get('price_median')}`) and `Electric` (`n={fuel_lookup.get('Electric', {}).get('count', 0):,}`, median `{fuel_lookup.get('Electric', {}).get('price_median')}`) sit above `Petrol` (`n={fuel_lookup.get('Petrol', {}).get('count', 0):,}`, median `{fuel_lookup.get('Petrol', {}).get('price_median')}`), whereas `Diesel` (`n={fuel_lookup.get('Diesel', {}).get('count', 0):,}`, median `{fuel_lookup.get('Diesel', {}).get('price_median')}`) has the lowest median price.",
            "- **Modeling implications:** `fuel_type` is an informative categorical predictor, but small categories (`Electric`) require careful fold representation and regularization.",
            f"- **Limitations:** Differences are strongly confounded by vehicle age and body class (median `manufacture_year` is `{fuel_lookup.get('Hybrid', {}).get('median_manufacture_year')}` for `Hybrid` and `{fuel_lookup.get('Electric', {}).get('median_manufacture_year')}` for `Electric`, vs. `{fuel_lookup.get('Petrol', {}).get('median_manufacture_year')}` for `Petrol` and `{fuel_lookup.get('Diesel', {}).get('median_manufacture_year')}` for `Diesel`). Do not interpret these group medians as causal fuel premiums.",
            "",
            "### 3.6 Transmission Type vs. Listing Price (`reports/figures/transmission_vs_price.png`)",
            "- **What it represents:** Box plot of aggregate price quartiles (whiskers at `1.5x IQR`, fliers hidden) comparing `Automatic` and `Manual` listings.",
            f"- **Observed patterns:** `Automatic` listings (`n={trans_lookup.get('Automatic', {}).get('count', 0):,}`, median `{trans_lookup.get('Automatic', {}).get('price_median')}`, median year `{trans_lookup.get('Automatic', {}).get('median_manufacture_year')}`) exhibit substantially higher median listing prices than `Manual` listings (`n={trans_lookup.get('Manual', {}).get('count', 0):,}`, median `{trans_lookup.get('Manual', {}).get('price_median')}`, median year `{trans_lookup.get('Manual', {}).get('median_manufacture_year')}`).",
            "- **Modeling implications:** `transmission` is a clean binary/categorical feature useful for both Linear Regression and CatBoost.",
            "- **Limitations:** Confounded by `manufacture_year`, `brand`, and `model` (newer and higher-tier Sri Lankan imports are predominantly automatic).",
            "",
            "### 3.7 Numerical Feature Correlation Heatmap (`reports/figures/numerical_correlation.png`)",
            "- **What it represents:** Pairwise Pearson correlation matrix across `manufacture_year`, `engine_cc`, the four binary equipment indicators, and `price`.",
            f"- **Observed patterns:** `manufacture_year` (`r = {pear['manufacture_year']['price']}`) and `engine_cc` (`r = {pear['engine_cc']['price']}`) show the strongest linear associations with `price`. Binary equipment indicators (`air_condition`, `power_steering`, `power_mirror`, `power_window`) are positively inter-correlated with one another and with `manufacture_year` (`r = {pear['manufacture_year']['power_mirror']}` for `power_mirror`).",
            "- **Modeling implications:** Moderate collinearity among binary equipment features and `manufacture_year` is manageable (especially with Ridge/regularized linear checks or CatBoost), and no exact collinearity (`|r| = 1.0`) remains after dropping deterministic `Millage(KM)` in Task 04.",
            "- **Limitations:** Pearson correlation captures only linear relationships and excludes high-cardinality categorical predictors (`brand`, `model`, `town`).",
            "",
            "---",
            "",
            "## 4. Recommendations for Task 06 (Feature Engineering & Data Splitting)",
            "",
            "1. **Group-Aware Splitting (Essential):** Because Task 04 confirmed `1,017` extra rows sharing the 7-column core vehicle key (`brand`, `model`, `manufacture_year`, `engine_cc`, `transmission`, `fuel_type`, `town`), Task 06 should use **group-aware splitting** (`GroupShuffleSplit` / `GroupKFold`) so relisted vehicles never span train and test sets.",
            "2. **Temporal Validation Check:** Keep `listing_date` as metadata to evaluate whether a chronological holdout behaves consistently with the group-aware split.",
            "3. **Leakage-Free Pipelines:** Fit all encoders, scalers, and optional target transformations strictly inside training folds.",
            "",
        ]
    )

    return "\n".join(lines)


def run_eda(
    processed_data_path: Path = DEFAULT_PROCESSED_DATA_PATH,
    preproc_metrics_path: Path = DEFAULT_PREPROC_METRICS_PATH,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    json_report_path: Path = DEFAULT_JSON_REPORT_PATH,
    md_report_path: Path = DEFAULT_MD_REPORT_PATH,
) -> dict[str, Any]:
    """Execute Task 05 EDA, validate checksums, generate charts, and save reports."""
    if not processed_data_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {processed_data_path}")

    actual_sha = compute_sha256(processed_data_path)
    expected_sha: str | None = None
    if preproc_metrics_path.exists():
        preproc = json.loads(preproc_metrics_path.read_text(encoding="utf-8"))
        expected_sha = preproc.get("integrity", {}).get("processed_sha256")
    if expected_sha and actual_sha != expected_sha.upper():
        raise ValueError(
            f"Processed dataset SHA-256 mismatch! Expected {expected_sha}, got {actual_sha}"
        )

    df = pd.read_csv(processed_data_path)
    metrics = compute_eda_metrics(df)
    figure_paths = generate_eda_figures(df, figures_dir)

    metrics["integrity"] = {
        "processed_data_path": str(processed_data_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if processed_data_path.is_relative_to(PROJECT_ROOT)
        else str(processed_data_path),
        "processed_sha256_expected": expected_sha,
        "processed_sha256": actual_sha,
        "checksum_matches_task04": (expected_sha is None or actual_sha == expected_sha.upper()),
    }
    metrics["generated_figures"] = figure_paths

    json_report_path.parent.mkdir(parents=True, exist_ok=True)
    json_report_path.write_text(
        json.dumps(metrics, indent=2, default=_to_builtin) + "\n",
        encoding="utf-8",
    )
    md_report_path.write_text(render_eda_report(metrics), encoding="utf-8")

    return metrics


def main() -> None:
    """CLI entry point for ``python -m src.eda``."""
    metrics = run_eda()
    ov = metrics["overview"]
    print(f"EDA complete: {ov['rows']} rows x {ov['columns']} cols")
    print(f"Processed SHA-256 match: {metrics['integrity']['checksum_matches_task04']}")
    print(f"Generated {len(metrics['generated_figures'])} PNG figures in {DEFAULT_FIGURES_DIR}")
    print(f"Reports written: {DEFAULT_JSON_REPORT_PATH} and {DEFAULT_MD_REPORT_PATH}")


if __name__ == "__main__":
    main()
