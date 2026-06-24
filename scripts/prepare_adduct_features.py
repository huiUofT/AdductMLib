#!/usr/bin/env python
"""Prepare logNAH targets and auxiliary adduct features from intensity columns."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ADDUCT_COLUMNS = ["MH", "MNa", "MK", "MMeOH", "MNH4"]
COLUMN_ALIASES = {
    "MH": ["MH", "[M+H]+ intensity"],
    "MNa": ["MNa", "[M+Na]+ intensity"],
    "MK": ["MK", "[M+K]+ intensity"],
    "MMeOH": ["MMeOH", "[M+MeOH]+ intensity"],
    "MNH4": ["MNH4", "[M+NH4]+ intensity"],
    "rt": ["rt", "rt (min)"],
    "mz": ["mz", "mz(pos)"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw adduct intensities into a GNEprop regression table."
    )
    parser.add_argument("--input-csv", required=True, help="CSV with SMILES, MH, MNa, MK, MMeOH, MNH4.")
    parser.add_argument("--output-csv", required=True, help="Output CSV for logNAH training.")
    return parser.parse_args()


def log_ratio_or_zero(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(numerator.notna(), np.log10(numerator / denominator), 0.0),
        index=numerator.index,
    )


def first_existing_column(df: pd.DataFrame, canonical: str) -> str | None:
    for column in COLUMN_ALIASES.get(canonical, [canonical]):
        if column in df.columns:
            return column
    return None


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(input_csv)
    if "SMILES" not in raw.columns:
        raise ValueError("Missing columns: ['SMILES']")

    missing = [col for col in ADDUCT_COLUMNS if first_existing_column(raw, col) is None]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = pd.DataFrame()
    df["SMILES"] = raw["SMILES"]
    for col in ADDUCT_COLUMNS:
        source_col = first_existing_column(raw, col)
        assert source_col is not None
        df[col] = raw[source_col]
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(0, np.nan)

    rt_col = first_existing_column(raw, "rt")
    mz_col = first_existing_column(raw, "mz")
    if rt_col is not None:
        df["rt"] = pd.to_numeric(raw[rt_col], errors="coerce")
    if mz_col is not None:
        df["mz"] = pd.to_numeric(raw[mz_col], errors="coerce")

    valid = df["MH"].notna() & df["MNa"].notna()
    df = df.loc[valid].copy()

    df["Activity"] = np.log10(df["MNa"] / df["MH"])
    df["log_K_H_ratio"] = log_ratio_or_zero(df["MK"], df["MH"])
    df["has_K"] = df["MK"].notna().astype(float)
    df["log_NH4_H_ratio"] = log_ratio_or_zero(df["MNH4"], df["MH"])
    df["has_NH4"] = df["MNH4"].notna().astype(float)
    df["log_MeOH_H_ratio"] = log_ratio_or_zero(df["MMeOH"], df["MH"])
    df["has_MeOH"] = df["MMeOH"].notna().astype(float)

    out_cols = [
        "SMILES",
        "Activity",
        "log_K_H_ratio",
        "has_K",
        "log_NH4_H_ratio",
        "has_NH4",
        "log_MeOH_H_ratio",
        "has_MeOH",
    ]
    if "rt" in df.columns:
        out_cols.append("rt")
    if "mz" in df.columns:
        out_cols.append("mz")
    out = df[out_cols].copy()
    if not np.isfinite(out.select_dtypes(include=[np.number]).to_numpy()).all():
        raise RuntimeError("Prepared data contain non-finite numeric values.")

    out.to_csv(output_csv, index=False)
    print(f"[Done] Wrote {len(out)} rows to {output_csv}")
    print(out.describe().round(4).to_string())


if __name__ == "__main__":
    main()
