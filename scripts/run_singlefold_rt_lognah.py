#!/usr/bin/env python
"""Fine-tune GNEprop for logNAH and RT, then predict the full library."""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


REPO_ROOT = Path(__file__).resolve().parents[1]
GNEPROP_ROOT = REPO_ROOT / "external" / "gneprop"
sys.path.insert(0, str(GNEPROP_ROOT))

from gneprop_pyg import GNEprop, load_dataset_multi_format, read_csv  # noqa: E402


EXTRA_MOL_FEATURES = [
    "log_K_H_ratio",
    "has_K",
    "log_NH4_H_ratio",
    "has_NH4",
    "log_MeOH_H_ratio",
    "has_MeOH",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-fold GNEprop fine-tuning for logNAH and retention time."
    )
    parser.add_argument("--master-csv", required=True, help="Full-library CSV with SMILES, Activity, rt, and adduct features.")
    parser.add_argument("--pretrain-ckpt", required=True, help="GNEprop self-supervised checkpoint.")
    parser.add_argument("--out-dir", default="outputs/singlefold_pipeline", help="Directory for train CSVs and final predictions.")
    parser.add_argument("--log-root", default="outputs/training_logs", help="Root directory for GNEprop training logs.")
    parser.add_argument("--gneprop-script", default=str(GNEPROP_ROOT / "gneprop_pyg.py"), help="Path to gneprop_pyg.py.")
    parser.add_argument("--seed", type=int, default=20251211, help="Seed for the outer Murcko scaffold split.")
    parser.add_argument("--train-frac", type=float, default=0.90, help="Outer train fraction.")
    parser.add_argument("--val-frac", type=float, default=0.05, help="Outer validation fraction.")
    parser.add_argument("--lr", type=float, default=4.9379e-5)
    parser.add_argument("--hidden-size", type=int, default=500)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--num-readout-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.13)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--skip-training", action="store_true", help="Only run prediction using existing latest checkpoints in log-root.")
    parser.add_argument(
        "--freeze-pretrained-stem",
        action="store_true",
        help="Pass --freeze_ab_embeddings and --freeze_batchnorm to GNEprop.",
    )
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def compute_murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None:
        return ""
    return Chem.MolToSmiles(scaffold)


def murcko_scaffold_split(
    df: pd.DataFrame,
    smiles_col: str,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> pd.Series:
    rng = np.random.default_rng(seed)
    scaffold_to_indices: dict[str, list[int]] = {}
    for idx, smiles in enumerate(df[smiles_col].astype(str)):
        scaffold_to_indices.setdefault(compute_murcko_scaffold(smiles), []).append(idx)

    scaffolds = list(scaffold_to_indices.keys())
    rng.shuffle(scaffolds)

    n_total = len(df)
    n_train_target = int(round(train_frac * n_total))
    n_val_target = int(round(val_frac * n_total))

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for scaffold in scaffolds:
        idxs = scaffold_to_indices[scaffold]
        if len(train_idx) < n_train_target:
            train_idx.extend(idxs)
        elif len(val_idx) < n_val_target:
            val_idx.extend(idxs)
        else:
            test_idx.extend(idxs)

    split = np.empty(n_total, dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"
    split[test_idx] = "test"
    return pd.Series(split, index=df.index, name="split")


def run_subprocess(cmd: list[str], cwd: Path) -> None:
    print("\n[Run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def latest_checkpoint(log_dir: Path) -> Path:
    checkpoints = glob.glob(str(log_dir / "**" / "*.ckpt"), recursive=True)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {log_dir}")
    return Path(sorted(checkpoints, key=os.path.getmtime)[-1])


def build_dataset_for_prediction(
    csv_path: Path,
    target_name: str,
    extra_mol_features: list[str] | None,
):
    data = load_dataset_multi_format(
        str(csv_path),
        cluster_name=None,
        fixed_split=False,
        target_name=target_name,
        legacy=True,
    )

    if extra_mol_features:
        df = read_csv(str(csv_path))
        features = torch.tensor(df[extra_mol_features].to_numpy(dtype=np.float32), dtype=torch.float32)
        data.mol_features = features
    return data


def predict_full_library(
    checkpoint_path: Path,
    csv_path: Path,
    target_name: str,
    extra_mol_features: list[str] | None,
    gpus: int,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    data = build_dataset_for_prediction(csv_path, target_name, extra_mol_features)
    model = GNEprop.load_from_checkpoint(str(checkpoint_path))
    preds = model.predict_data(data, gpus=gpus, batch_size=batch_size, num_workers=num_workers)
    return preds.flatten()


def build_train_command(
    args: argparse.Namespace,
    dataset_path: Path,
    target_name: str,
    log_dir: Path,
    extra_features: list[str] | None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(resolve_path(args.gneprop_script)),
        "--dataset_path",
        str(dataset_path),
        "--target_name",
        target_name,
        "--task",
        "regression",
        "--metric",
        "val_mae",
        "--lr",
        str(args.lr),
        "--hidden_size",
        str(args.hidden_size),
        "--depth",
        str(args.depth),
        "--num_readout_layers",
        str(args.num_readout_layers),
        "--dropout",
        str(args.dropout),
        "--lr_strategy",
        "warmup_cosine_step",
        "--aggr",
        "mean",
        "--gpus",
        str(args.gpus),
        "--split_type",
        "scaffold",
        "--split_sizes",
        "0.9",
        "0.1",
        "0.0",
        "--max_epochs",
        str(args.max_epochs),
        "--num_workers",
        str(args.num_workers),
        "--train_batch_size",
        str(args.train_batch_size),
        "--log_directory",
        str(log_dir),
        "--parallel_folds",
        "1",
        "--num_folds",
        "1",
        "--pretrain_path",
        str(resolve_path(args.pretrain_ckpt)),
        "--mp_to_freeze",
        "0",
        "--output_preprocess",
        "standard",
        "--use_early_stopping",
    ]
    if extra_features:
        cmd.extend(["--extra_mol_features", *extra_features])
    if args.freeze_pretrained_stem:
        cmd.extend(["--freeze_ab_embeddings", "--freeze_batchnorm"])
    return cmd


def main() -> None:
    args = parse_args()

    master_csv = resolve_path(args.master_csv)
    pretrain_ckpt = resolve_path(args.pretrain_ckpt)
    out_dir = resolve_path(args.out_dir)
    log_root = resolve_path(args.log_root)
    lognah_log_dir = log_root / "singlefold_logNAH"
    rt_log_dir = log_root / "singlefold_rt"

    if not master_csv.is_file():
        raise FileNotFoundError(master_csv)
    if not pretrain_ckpt.is_file():
        raise FileNotFoundError(pretrain_ckpt)

    ensure_dir(out_dir)
    ensure_dir(lognah_log_dir)
    ensure_dir(rt_log_dir)

    df = pd.read_csv(master_csv)
    required_cols = ["SMILES", "Activity", "rt", *EXTRA_MOL_FEATURES]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in master CSV: {missing}")

    df["split"] = murcko_scaffold_split(df, "SMILES", args.train_frac, args.val_frac, args.seed)
    print("[Info] Outer split sizes:")
    print(df["split"].value_counts().to_string())

    master_with_split = out_dir / "Adduct460k_master_with_split.csv"
    df.to_csv(master_with_split, index=False)

    trainval = df[df["split"].isin(["train", "val"])].copy()
    lognah_trainval = out_dir / "Adduct460k_logNAH_trainval.csv"
    rt_trainval = out_dir / "Adduct460k_rt_trainval.csv"

    trainval[["SMILES", "Activity", *EXTRA_MOL_FEATURES]].to_csv(lognah_trainval, index=False)
    trainval[["SMILES", "rt"]].to_csv(rt_trainval, index=False)

    if not args.skip_training:
        run_subprocess(
            build_train_command(args, lognah_trainval, "Activity", lognah_log_dir, EXTRA_MOL_FEATURES),
            cwd=GNEPROP_ROOT,
        )
        run_subprocess(
            build_train_command(args, rt_trainval, "rt", rt_log_dir, None),
            cwd=GNEPROP_ROOT,
        )

    lognah_ckpt = latest_checkpoint(lognah_log_dir)
    rt_ckpt = latest_checkpoint(rt_log_dir)
    print(f"[Info] logNAH checkpoint: {lognah_ckpt}")
    print(f"[Info] RT checkpoint: {rt_ckpt}")

    lognah_preds = predict_full_library(
        lognah_ckpt,
        master_with_split,
        "Activity",
        EXTRA_MOL_FEATURES,
        args.gpus,
        args.train_batch_size,
        args.num_workers,
    )
    rt_preds = predict_full_library(
        rt_ckpt,
        master_with_split,
        "rt",
        None,
        args.gpus,
        args.train_batch_size,
        args.num_workers,
    )

    df_full = pd.read_csv(master_with_split)
    df_full["logNAH_true_gneprop"] = df_full["Activity"]
    df_full["logNAH_pred_gneprop"] = lognah_preds
    df_full["rt_true_gneprop"] = df_full["rt"]
    df_full["rt_pred_gneprop"] = rt_preds

    final_csv = out_dir / "Adduct460k_gneprop_rt_logNAH_with_split.csv"
    df_full.to_csv(final_csv, index=False)
    print(f"[Done] Final prediction CSV: {final_csv}")


if __name__ == "__main__":
    main()
