#!/usr/bin/env python
"""Prepare transfer-test raw adduct tables for logNAH and RT fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ADDUCT_COLUMNS = ["MH", "MNa", "MK", "MMeOH", "MNH4"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw transfer-test tables into GNEprop-ready logNAH/RT CSV files."
    )
    parser.add_argument("--input", nargs="+", required=True, help="Input raw CSV file(s).")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--lognah-only", action="store_true", help="Only write logNAH input tables.")
    parser.add_argument("--write-master", action="store_true", help="Also write a combined master table.")
    return parser.parse_args()


def safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce").fillna(0.0)
    denominator = pd.to_numeric(denominator, errors="coerce").fillna(0.0)
    out = np.zeros(len(numerator), dtype=float)
    mask = (numerator != 0) & (denominator != 0)
    out[mask.to_numpy()] = np.log10((numerator[mask] / denominator[mask]).to_numpy(dtype=float))
    return pd.Series(out, index=numerator.index)


def prepare_one(input_csv: Path, out_dir: Path, write_master: bool, lognah_only: bool) -> None:
    df = pd.read_csv(input_csv)
    required = ["SMILES", "rt", *ADDUCT_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{input_csv} is missing columns: {missing}")

    for col in ADDUCT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    valid_lognah = (df["MH"] != 0) & (df["MNa"] != 0)
    lognah_src = df.loc[valid_lognah].copy()

    lognah = pd.DataFrame(index=lognah_src.index)
    lognah["SMILES"] = lognah_src["SMILES"]
    lognah["Activity"] = safe_log_ratio(lognah_src["MNa"], lognah_src["MH"])
    lognah["log_K_H_ratio"] = safe_log_ratio(lognah_src["MK"], lognah_src["MH"])
    lognah["has_K"] = (lognah_src["MK"] != 0).astype(int)
    lognah["log_NH4_H_ratio"] = safe_log_ratio(lognah_src["MNH4"], lognah_src["MH"])
    lognah["has_NH4"] = (lognah_src["MNH4"] != 0).astype(int)
    lognah["log_MeOH_H_ratio"] = safe_log_ratio(lognah_src["MMeOH"], lognah_src["MH"])
    lognah["has_MeOH"] = (lognah_src["MMeOH"] != 0).astype(int)

    stem = input_csv.stem
    lognah_path = out_dir / f"{stem}_lognah.csv"
    lognah.to_csv(lognah_path, index=False)

    print(f"[Done] {input_csv.name}: logNAH {lognah.shape} -> {lognah_path}")

    if not lognah_only:
        rt = df.loc[df["rt"].notna(), ["SMILES", "rt"]].copy()
        rt_path = out_dir / f"{stem}_rt.csv"
        rt.to_csv(rt_path, index=False)
        print(f"[Done] {input_csv.name}: RT {rt.shape} -> {rt_path}")

    if write_master:
        master = lognah.copy()
        rt_map = df[["SMILES", "rt"]].dropna().drop_duplicates("SMILES")
        master = master.merge(rt_map, on="SMILES", how="left")
        if "mz" in df.columns:
            mz_map = df[["SMILES", "mz"]].drop_duplicates("SMILES")
            master = master.merge(mz_map, on="SMILES", how="left")
        master_path = out_dir / f"{stem}_master.csv"
        master.to_csv(master_path, index=False)
        print(f"[Done] {input_csv.name}: master {master.shape} -> {master_path}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in args.input:
        prepare_one(Path(item), out_dir, args.write_master, args.lognah_only)


if __name__ == "__main__":
    main()
