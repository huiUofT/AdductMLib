#!/usr/bin/env python
"""Analyze paired matrix effects between full-pool and subpool adduct tables."""

from __future__ import annotations

import argparse
import math
import os
import zipfile
from collections.abc import Iterable
from pathlib import Path
from statistics import mean, stdev
from xml.sax.saxutils import escape

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "data/matrics_effects/matplotlib_cache"),
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ADDUCTS = ["MH", "MNa", "MK", "MMeOH", "MNH4"]
RATIO_ADDUCTS = ["MNa", "MK", "MMeOH", "MNH4"]
KEY_COLUMNS = ["desalted_inchi_key", "SMILES", "subpool"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-pool",
        default="data/matrics_effects/raw/EASMSV1_P01_rt_adduct.csv",
        help="CSV measured with all compounds mixed together.",
    )
    parser.add_argument(
        "--subpool",
        default="data/matrics_effects/raw/EASMSV1_P01_rt_sub_adduct.csv",
        help="CSV measured with compounds split into subpools.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/matrics_effects/results",
        help="Directory for CSV/XLSX outputs.",
    )
    parser.add_argument(
        "--fig-dir",
        default="data/matrics_effects/figures",
        help="Directory for PNG/SVG figures.",
    )
    return parser.parse_args()


def as_numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def load_paired(full_path: Path, subpool_path: Path) -> pd.DataFrame:
    full = as_numeric(pd.read_csv(full_path), ADDUCTS)
    sub = as_numeric(pd.read_csv(subpool_path), ADDUCTS)

    required = set(KEY_COLUMNS + ADDUCTS)
    missing_full = sorted(required - set(full.columns))
    missing_sub = sorted(required - set(sub.columns))
    if missing_full:
        raise ValueError(f"{full_path} is missing columns: {missing_full}")
    if missing_sub:
        raise ValueError(f"{subpool_path} is missing columns: {missing_sub}")

    meta_cols = [
        "desalted_inchi_key",
        "SMILES",
        "subpool",
        "LOGP",
        "formula",
        "MONOISOTOPIC_MASS",
        "rt",
        "Actual.MZ",
    ]
    meta_cols = [col for col in meta_cols if col in full.columns]
    paired = full[meta_cols + ADDUCTS].merge(
        sub[["desalted_inchi_key"] + ADDUCTS],
        on="desalted_inchi_key",
        suffixes=("_full", "_subpool"),
        validate="one_to_one",
    )
    if len(paired) != len(full) or len(paired) != len(sub):
        raise ValueError(
            f"Expected one-to-one paired rows, got full={len(full)}, subpool={len(sub)}, paired={len(paired)}"
        )

    for adduct in ADDUCTS:
        full_col = f"{adduct}_full"
        sub_col = f"{adduct}_subpool"
        paired[f"{adduct}_log2_subpool_over_full"] = np.log2(
            (paired[sub_col].astype(float) + 1.0) / (paired[full_col].astype(float) + 1.0)
        )
        paired[f"{adduct}_detected_full"] = paired[full_col] > 0
        paired[f"{adduct}_detected_subpool"] = paired[sub_col] > 0
        paired[f"{adduct}_detection_status"] = np.select(
            [
                paired[f"{adduct}_detected_full"] & paired[f"{adduct}_detected_subpool"],
                paired[f"{adduct}_detected_full"] & ~paired[f"{adduct}_detected_subpool"],
                ~paired[f"{adduct}_detected_full"] & paired[f"{adduct}_detected_subpool"],
            ],
            ["both", "full_only", "subpool_only"],
            default="neither",
        )

    for adduct in RATIO_ADDUCTS:
        full_ratio = np.full(len(paired), np.nan)
        sub_ratio = np.full(len(paired), np.nan)
        full_mask = (paired[f"{adduct}_full"] > 0) & (paired["MH_full"] > 0)
        sub_mask = (paired[f"{adduct}_subpool"] > 0) & (paired["MH_subpool"] > 0)
        full_ratio[full_mask.to_numpy()] = np.log10(
            (paired.loc[full_mask, f"{adduct}_full"] / paired.loc[full_mask, "MH_full"]).to_numpy()
        )
        sub_ratio[sub_mask.to_numpy()] = np.log10(
            (paired.loc[sub_mask, f"{adduct}_subpool"] / paired.loc[sub_mask, "MH_subpool"]).to_numpy()
        )
        paired[f"log10_{adduct}_over_MH_full"] = full_ratio
        paired[f"log10_{adduct}_over_MH_subpool"] = sub_ratio
        paired[f"delta_log10_{adduct}_over_MH"] = sub_ratio - full_ratio

    return paired


def wilcoxon_or_nan(values: pd.Series) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    clean = clean[clean != 0]
    if len(clean) < 1:
        return math.nan, math.nan
    try:
        result = stats.wilcoxon(clean)
    except ValueError:
        return math.nan, math.nan
    return float(result.statistic), float(result.pvalue)


def summarize(paired: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    intensity_rows = []
    detection_rows = []
    ratio_rows = []

    for adduct in ADDUCTS:
        delta = paired[f"{adduct}_log2_subpool_over_full"]
        stat, pvalue = wilcoxon_or_nan(delta)
        full_detected = int((paired[f"{adduct}_full"] > 0).sum())
        sub_detected = int((paired[f"{adduct}_subpool"] > 0).sum())
        intensity_rows.append(
            {
                "adduct": adduct,
                "n_compounds": len(paired),
                "detected_full": full_detected,
                "detected_subpool": sub_detected,
                "detected_subpool_minus_full": sub_detected - full_detected,
                "median_log2_subpool_over_full": float(delta.median()),
                "mean_log2_subpool_over_full": float(delta.mean()),
                "sd_log2_subpool_over_full": float(delta.std(ddof=1)),
                "wilcoxon_statistic_vs_zero": stat,
                "wilcoxon_pvalue_vs_zero": pvalue,
            }
        )

        counts = paired[f"{adduct}_detection_status"].value_counts()
        for status in ["both", "full_only", "subpool_only", "neither"]:
            detection_rows.append(
                {
                    "adduct": adduct,
                    "status": status,
                    "n_compounds": int(counts.get(status, 0)),
                }
            )

    for adduct in RATIO_ADDUCTS:
        delta = paired[f"delta_log10_{adduct}_over_MH"].dropna()
        stat, pvalue = wilcoxon_or_nan(delta)
        ratio_rows.append(
            {
                "ratio": f"{adduct}/MH",
                "n_paired_nonzero": int(len(delta)),
                "median_delta_log10_subpool_minus_full": float(delta.median()) if len(delta) else math.nan,
                "mean_delta_log10_subpool_minus_full": float(delta.mean()) if len(delta) else math.nan,
                "sd_delta_log10_subpool_minus_full": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                "wilcoxon_statistic_vs_zero": stat,
                "wilcoxon_pvalue_vs_zero": pvalue,
            }
        )

    subpool_rows = []
    for subpool, part in paired.groupby("subpool", sort=True):
        row = {"subpool": subpool, "n_compounds": len(part)}
        for adduct in ADDUCTS:
            row[f"{adduct}_median_log2_subpool_over_full"] = float(
                part[f"{adduct}_log2_subpool_over_full"].median()
            )
            row[f"{adduct}_detected_full"] = int((part[f"{adduct}_full"] > 0).sum())
            row[f"{adduct}_detected_subpool"] = int((part[f"{adduct}_subpool"] > 0).sum())
        for adduct in RATIO_ADDUCTS:
            row[f"delta_log10_{adduct}_over_MH_median"] = float(
                part[f"delta_log10_{adduct}_over_MH"].median(skipna=True)
            )
        subpool_rows.append(row)

    return (
        pd.DataFrame(intensity_rows),
        pd.DataFrame(detection_rows),
        pd.DataFrame(ratio_rows),
        pd.DataFrame(subpool_rows),
    )


def savefig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_scatter(paired: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    axes = axes.ravel()
    for idx, adduct in enumerate(ADDUCTS):
        ax = axes[idx]
        x = np.log10(paired[f"{adduct}_full"] + 1.0)
        y = np.log10(paired[f"{adduct}_subpool"] + 1.0)
        ax.scatter(x, y, s=18, alpha=0.65, edgecolors="none", color="#3264a8")
        lim_min = float(min(x.min(), y.min()))
        lim_max = float(max(x.max(), y.max()))
        ax.plot([lim_min, lim_max], [lim_min, lim_max], color="#444444", lw=1, ls="--")
        ax.set_title(adduct)
        ax.set_xlabel("full pool log10(intensity + 1)")
        ax.set_ylabel("subpool log10(intensity + 1)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
    axes[-1].axis("off")
    fig.suptitle("Paired adduct intensity: subpool vs full pool", y=0.995)
    fig.tight_layout()
    savefig(fig, fig_dir, "paired_intensity_scatter")


def plot_log2fc(paired: pd.DataFrame, fig_dir: Path) -> None:
    data = [paired[f"{adduct}_log2_subpool_over_full"].to_numpy() for adduct in ADDUCTS]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    parts = ax.violinplot(data, showmedians=True, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor("#6fa8dc")
        body.set_edgecolor("#2d5f8a")
        body.set_alpha(0.65)
    if "cmedians" in parts:
        parts["cmedians"].set_color("#222222")
        parts["cmedians"].set_linewidth(1.4)
    ax.boxplot(data, widths=0.16, showfliers=False, patch_artist=True, boxprops={"facecolor": "white", "alpha": 0.75})
    ax.axhline(0, color="#333333", lw=1, ls="--")
    ax.set_xticks(range(1, len(ADDUCTS) + 1))
    ax.set_xticklabels(ADDUCTS)
    ax.set_ylabel("log2((subpool intensity + 1) / (full-pool intensity + 1))")
    ax.set_title("Matrix effect on adduct intensity")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    savefig(fig, fig_dir, "log2_subpool_over_full_by_adduct")


def plot_heatmap(paired: pd.DataFrame, fig_dir: Path) -> None:
    heat = paired.groupby("subpool")[[f"{a}_log2_subpool_over_full" for a in ADDUCTS]].median()
    heat.columns = ADDUCTS
    fig, ax = plt.subplots(figsize=(8.5, 7))
    values = heat.to_numpy()
    vmax = np.nanpercentile(np.abs(values), 95)
    vmax = max(float(vmax), 1.0)
    im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(ADDUCTS)))
    ax.set_xticklabels(ADDUCTS)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index)
    ax.set_title("Median log2(subpool/full-pool) by subpool")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("median log2 fold change")
    fig.tight_layout()
    savefig(fig, fig_dir, "subpool_log2fc_heatmap")


def plot_ratio_delta(paired: pd.DataFrame, fig_dir: Path) -> None:
    labels = [f"{a}/MH" for a in RATIO_ADDUCTS]
    data = [paired[f"delta_log10_{a}_over_MH"].dropna().to_numpy() for a in RATIO_ADDUCTS]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.boxplot(data, labels=labels, showfliers=True, patch_artist=True, boxprops={"facecolor": "#b7d7a8"})
    ax.axhline(0, color="#333333", lw=1, ls="--")
    ax.set_ylabel("delta log10(adduct/MH), subpool - full pool")
    ax.set_title("Adduct ratio shift relative to [M+H]+")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    savefig(fig, fig_dir, "adduct_ratio_delta_boxplot")


def plot_detection(detection: pd.DataFrame, fig_dir: Path) -> None:
    pivot = detection.pivot(index="adduct", columns="status", values="n_compounds").loc[ADDUCTS]
    statuses = ["both", "subpool_only", "full_only", "neither"]
    colors = {
        "both": "#4c78a8",
        "subpool_only": "#72b7b2",
        "full_only": "#f58518",
        "neither": "#bab0ac",
    }
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for status in statuses:
        vals = pivot[status].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=status, color=colors[status])
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("number of compounds")
    ax.set_title("Adduct detection status across full pool and subpool")
    ax.legend(frameon=False, ncol=2)
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    savefig(fig, fig_dir, "detection_status_stacked_bar")


def pearson_spearman(x: pd.Series, y: pd.Series) -> tuple[int, float, float, float, float]:
    clean = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 3:
        return len(clean), math.nan, math.nan, math.nan, math.nan
    if clean["x"].nunique() < 2 or clean["y"].nunique() < 2:
        return len(clean), math.nan, math.nan, math.nan, math.nan
    pearson = stats.pearsonr(clean["x"], clean["y"])
    spearman = stats.spearmanr(clean["x"], clean["y"])
    return (
        len(clean),
        float(pearson.statistic),
        float(pearson.pvalue),
        float(spearman.statistic),
        float(spearman.pvalue),
    )


def focused_summaries(paired: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    intensity_rows = []
    for adduct in ADDUCTS:
        x = np.log10(paired[f"{adduct}_full"] + 1.0)
        y = np.log10(paired[f"{adduct}_subpool"] + 1.0)
        n, pr, pp, sr, sp = pearson_spearman(x, y)
        intensity_rows.append(
            {
                "adduct": adduct,
                "value": "log10(intensity + 1)",
                "n_compounds": n,
                "pearson_r": pr,
                "pearson_pvalue": pp,
                "spearman_rho": sr,
                "spearman_pvalue": sp,
                "median_full": float(np.median(x)),
                "median_subpool": float(np.median(y)),
                "median_subpool_minus_full": float(np.median(y - x)),
            }
        )
    intensity_summary = pd.DataFrame(intensity_rows)

    intensity_matrix = pd.DataFrame(index=[f"{a}_full" for a in ADDUCTS], columns=[f"{a}_subpool" for a in ADDUCTS])
    for row_adduct in ADDUCTS:
        for col_adduct in ADDUCTS:
            x = np.log10(paired[f"{row_adduct}_full"] + 1.0)
            y = np.log10(paired[f"{col_adduct}_subpool"] + 1.0)
            _, pr, _, _, _ = pearson_spearman(x, y)
            intensity_matrix.loc[f"{row_adduct}_full", f"{col_adduct}_subpool"] = pr
    intensity_matrix = intensity_matrix.astype(float).reset_index(names="full_pool_feature")

    ratio_rows = []
    ratio_abs_rows = []
    ratio_matrix = pd.DataFrame(
        index=[f"{a}/MH_full" for a in RATIO_ADDUCTS],
        columns=[f"{a}/MH_subpool" for a in RATIO_ADDUCTS],
    )
    for adduct in RATIO_ADDUCTS:
        full_col = f"log10_{adduct}_over_MH_full"
        sub_col = f"log10_{adduct}_over_MH_subpool"
        paired_nonzero = paired[[full_col, sub_col]].replace([np.inf, -np.inf], np.nan).dropna()
        n, pr, pp, sr, sp = pearson_spearman(paired_nonzero[full_col], paired_nonzero[sub_col])
        delta = paired_nonzero[sub_col] - paired_nonzero[full_col]
        stat, pvalue = wilcoxon_or_nan(delta)
        ratio_rows.append(
            {
                "ratio": f"{adduct}/MH",
                "value": "log10(adduct/MH), paired compounds with ratio detected in both conditions",
                "n_paired_nonzero": n,
                "pearson_r": pr,
                "pearson_pvalue": pp,
                "spearman_rho": sr,
                "spearman_pvalue": sp,
                "median_full": float(paired_nonzero[full_col].median()) if len(paired_nonzero) else math.nan,
                "median_subpool": float(paired_nonzero[sub_col].median()) if len(paired_nonzero) else math.nan,
                "median_subpool_minus_full": float(delta.median()) if len(delta) else math.nan,
                "wilcoxon_statistic": stat,
                "wilcoxon_pvalue": pvalue,
            }
        )
        ratio_abs_rows.extend(
            [
                {
                    "ratio": f"{adduct}/MH",
                    "condition": "full_pool",
                    "n_paired_nonzero": len(paired_nonzero),
                    "median_log10_ratio": float(paired_nonzero[full_col].median()) if len(paired_nonzero) else math.nan,
                    "mean_log10_ratio": float(paired_nonzero[full_col].mean()) if len(paired_nonzero) else math.nan,
                    "sd_log10_ratio": float(paired_nonzero[full_col].std(ddof=1)) if len(paired_nonzero) > 1 else 0.0,
                },
                {
                    "ratio": f"{adduct}/MH",
                    "condition": "subpool",
                    "n_paired_nonzero": len(paired_nonzero),
                    "median_log10_ratio": float(paired_nonzero[sub_col].median()) if len(paired_nonzero) else math.nan,
                    "mean_log10_ratio": float(paired_nonzero[sub_col].mean()) if len(paired_nonzero) else math.nan,
                    "sd_log10_ratio": float(paired_nonzero[sub_col].std(ddof=1)) if len(paired_nonzero) > 1 else 0.0,
                },
            ]
        )
    ratio_summary = pd.DataFrame(ratio_rows)
    ratio_absolute = pd.DataFrame(ratio_abs_rows)

    for row_adduct in RATIO_ADDUCTS:
        for col_adduct in RATIO_ADDUCTS:
            x_col = f"log10_{row_adduct}_over_MH_full"
            y_col = f"log10_{col_adduct}_over_MH_subpool"
            n, pr, _, _, _ = pearson_spearman(paired[x_col], paired[y_col])
            ratio_matrix.loc[f"{row_adduct}/MH_full", f"{col_adduct}/MH_subpool"] = pr if n >= 3 else math.nan
    ratio_matrix = ratio_matrix.astype(float).reset_index(names="full_pool_ratio")
    return intensity_summary, intensity_matrix, ratio_summary, ratio_absolute, ratio_matrix


def plot_focused_intensity_scatter(paired: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4))
    axes = axes.ravel()
    for idx, adduct in enumerate(ADDUCTS):
        ax = axes[idx]
        x = np.log10(paired[f"{adduct}_full"] + 1.0)
        y = np.log10(paired[f"{adduct}_subpool"] + 1.0)
        n, pr, _, sr, _ = pearson_spearman(x, y)
        ax.scatter(x, y, s=20, alpha=0.65, color="#33658a", edgecolors="none")
        lim_min = float(min(x.min(), y.min()))
        lim_max = float(max(x.max(), y.max()))
        ax.plot([lim_min, lim_max], [lim_min, lim_max], color="#333333", lw=1, ls="--")
        ax.set_title(f"{adduct}  r={pr:.2f}, rho={sr:.2f}")
        ax.set_xlabel("full pool log10(intensity + 1)")
        ax.set_ylabel("subpool log10(intensity + 1)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.text(0.03, 0.95, f"n={n}", transform=ax.transAxes, va="top", fontsize=9)
    axes[-1].axis("off")
    fig.suptitle("Intensity correlation between full pool and subpool", y=0.995)
    fig.tight_layout()
    savefig(fig, fig_dir, "focused_intensity_correlation_scatter")


def plot_matrix_heatmap(matrix: pd.DataFrame, index_col: str, title: str, cbar_label: str, fig_dir: Path, name: str) -> None:
    labels_y = matrix[index_col].tolist()
    labels_x = [c for c in matrix.columns if c != index_col]
    values = matrix[labels_x].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(values, cmap="viridis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels_x)))
    ax.set_xticklabels(labels_x, rotation=45, ha="right")
    ax.set_yticks(range(len(labels_y)))
    ax.set_yticklabels(labels_y)
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            text = "NA" if np.isnan(value) else f"{value:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="white" if not np.isnan(value) and value < 0.55 else "black", fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    savefig(fig, fig_dir, name)


def plot_focused_ratio_scatter(paired: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 8.2))
    axes = axes.ravel()
    for idx, adduct in enumerate(RATIO_ADDUCTS):
        ax = axes[idx]
        full_col = f"log10_{adduct}_over_MH_full"
        sub_col = f"log10_{adduct}_over_MH_subpool"
        data = paired[[full_col, sub_col]].dropna()
        n, pr, _, sr, _ = pearson_spearman(data[full_col], data[sub_col])
        ax.scatter(data[full_col], data[sub_col], s=22, alpha=0.68, color="#5b8e7d", edgecolors="none")
        if len(data):
            lim_min = float(min(data[full_col].min(), data[sub_col].min()))
            lim_max = float(max(data[full_col].max(), data[sub_col].max()))
            ax.plot([lim_min, lim_max], [lim_min, lim_max], color="#333333", lw=1, ls="--")
        ax.set_title(f"{adduct}/MH  r={pr:.2f}, rho={sr:.2f}")
        ax.set_xlabel(f"full pool log10({adduct}/MH)")
        ax.set_ylabel(f"subpool log10({adduct}/MH)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.text(0.03, 0.95, f"n={n}", transform=ax.transAxes, va="top", fontsize=9)
    fig.suptitle("Ratio correlation between full pool and subpool", y=0.995)
    fig.tight_layout()
    savefig(fig, fig_dir, "focused_ratio_correlation_scatter")


def plot_focused_ratio_absolute(paired: pd.DataFrame, fig_dir: Path) -> None:
    labels = []
    data = []
    positions = []
    colors = []
    for idx, adduct in enumerate(RATIO_ADDUCTS):
        full_col = f"log10_{adduct}_over_MH_full"
        sub_col = f"log10_{adduct}_over_MH_subpool"
        paired_nonzero = paired[[full_col, sub_col]].replace([np.inf, -np.inf], np.nan).dropna()
        labels.extend([f"{adduct}/MH\nfull", f"{adduct}/MH\nsub"])
        data.extend([paired_nonzero[full_col].to_numpy(), paired_nonzero[sub_col].to_numpy()])
        positions.extend([idx * 3 + 1, idx * 3 + 2])
        colors.extend(["#8ecae6", "#ffb703"])

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    box = ax.boxplot(data, positions=positions, widths=0.65, patch_artist=True, showfliers=True)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for median in box["medians"]:
        median.set_color("#222222")
        median.set_linewidth(1.2)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("log10(adduct/MH)")
    ax.set_title("Absolute ratio comparison using paired nonzero compounds")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    savefig(fig, fig_dir, "focused_ratio_absolute_comparison")


def write_minimal_xlsx(path: Path, sheets: list[tuple[str, pd.DataFrame]]) -> None:
    def col_letter(n: int) -> str:
        s = ""
        n += 1
        while n:
            n, rem = divmod(n - 1, 26)
            s = chr(65 + rem) + s
        return s

    def cell_xml(value: object, row: int, col: int) -> str:
        ref = f"{col_letter(col)}{row}"
        if pd.isna(value):
            return f'<c r="{ref}"/>'
        if isinstance(value, (float, np.floating)):
            if math.isnan(float(value)) or math.isinf(float(value)):
                return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'
            return f'<c r="{ref}"><v>{float(value):.12g}</v></c>'
        if isinstance(value, (int, np.integer)):
            return f'<c r="{ref}"><v>{int(value)}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'

    def sheet_xml(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        out = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
            "<sheetData>",
            '<row r="1">' + "".join(cell_xml(c, 1, i) for i, c in enumerate(cols)) + "</row>",
        ]
        for row_idx, (_, row) in enumerate(df.iterrows(), start=2):
            out.append(
                f'<row r="{row_idx}">'
                + "".join(cell_xml(row[c], row_idx, i) for i, c in enumerate(cols))
                + "</row>"
            )
        out.append("</sheetData></worksheet>")
        return "".join(out)

    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    for i, _ in enumerate(sheets, start=1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append("</Types>")

    workbook_sheets = []
    workbook_rels = []
    for i, (name, _) in enumerate(sheets, start=1):
        workbook_sheets.append(f'<sheet name="{escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>')
        workbook_rels.append(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        )
    workbook_rels.append(
        f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + "".join(workbook_sheets)
            + "</sheets></workbook>",
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(workbook_rels)
            + "</Relationships>",
        )
        zf.writestr(
            "xl/styles.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts><fills count="1"><fill><patternFill patternType="none"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs></styleSheet>',
        )
        for i, (_, df) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(df))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    paired = load_paired(Path(args.full_pool), Path(args.subpool))
    intensity, detection, ratio, subpool = summarize(paired)
    (
        focused_intensity,
        focused_intensity_matrix,
        focused_ratio,
        focused_ratio_absolute,
        focused_ratio_matrix,
    ) = focused_summaries(paired)

    paired.to_csv(out_dir / "paired_compound_matrix_effects.csv", index=False)
    intensity.to_csv(out_dir / "intensity_summary_by_adduct.csv", index=False)
    detection.to_csv(out_dir / "detection_status_by_adduct.csv", index=False)
    ratio.to_csv(out_dir / "adduct_ratio_shift_summary.csv", index=False)
    subpool.to_csv(out_dir / "subpool_matrix_effect_summary.csv", index=False)
    focused_intensity.to_csv(out_dir / "focused_intensity_correlation_summary.csv", index=False)
    focused_intensity_matrix.to_csv(out_dir / "focused_intensity_cross_correlation_matrix.csv", index=False)
    focused_ratio.to_csv(out_dir / "focused_ratio_correlation_summary.csv", index=False)
    focused_ratio_absolute.to_csv(out_dir / "focused_ratio_absolute_comparison_summary.csv", index=False)
    focused_ratio_matrix.to_csv(out_dir / "focused_ratio_cross_correlation_matrix.csv", index=False)
    write_minimal_xlsx(
        out_dir / "matrix_effects_summary.xlsx",
        [
            ("intensity_summary", intensity),
            ("detection_status", detection),
            ("ratio_shift", ratio),
            ("subpool_summary", subpool),
            ("paired_compounds", paired),
        ],
    )
    write_minimal_xlsx(
        out_dir / "focused_matrix_effects_summary.xlsx",
        [
            ("intensity_correlation", focused_intensity),
            ("intensity_cross_corr", focused_intensity_matrix),
            ("ratio_correlation", focused_ratio),
            ("ratio_absolute", focused_ratio_absolute),
            ("ratio_cross_corr", focused_ratio_matrix),
        ],
    )

    plot_scatter(paired, fig_dir)
    plot_log2fc(paired, fig_dir)
    plot_heatmap(paired, fig_dir)
    plot_ratio_delta(paired, fig_dir)
    plot_detection(detection, fig_dir)
    plot_focused_intensity_scatter(paired, fig_dir)
    plot_matrix_heatmap(
        focused_intensity_matrix,
        "full_pool_feature",
        "Intensity cross-correlation: full pool vs subpool",
        "Pearson r",
        fig_dir,
        "focused_intensity_correlation_heatmap",
    )
    plot_focused_ratio_scatter(paired, fig_dir)
    plot_matrix_heatmap(
        focused_ratio_matrix,
        "full_pool_ratio",
        "Ratio cross-correlation: full pool vs subpool",
        "Pearson r",
        fig_dir,
        "focused_ratio_correlation_heatmap",
    )
    plot_focused_ratio_absolute(paired, fig_dir)

    print(f"[Done] paired rows: {len(paired)}")
    print(f"[Done] results: {out_dir}")
    print(f"[Done] figures: {fig_dir}")


if __name__ == "__main__":
    main()
