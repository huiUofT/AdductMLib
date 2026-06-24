#!/usr/bin/env python
"""Run low-data transfer learning experiments with GNEprop/AdductMLib checkpoints."""

from __future__ import annotations

import argparse
import csv
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:  # Allows --dry-run split planning outside the full conda env.
    Chem = None
    MurckoScaffold = None


REPO_ROOT = Path(__file__).resolve().parents[1]
GNEPROP_ROOT = REPO_ROOT / "external" / "gneprop"
GNEPROP_SCRIPT = GNEPROP_ROOT / "gneprop_pyg.py"

DEFAULT_LOGNAH_FEATURES = [
    "log_K_H_ratio",
    "has_K",
    "log_NH4_H_ratio",
    "has_NH4",
    "log_MeOH_H_ratio",
    "has_MeOH",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare scratch, GNEprop-pretrained, and AdductMLib-pretrained fine-tuning on a small dataset."
    )
    parser.add_argument("--dataset-csv", required=True, help="Small dataset CSV.")
    parser.add_argument("--task-kind", choices=["lognah", "rt"], required=True)
    parser.add_argument("--target-name", default=None, help="Override target column. Defaults: Activity for lognah, rt for rt.")
    parser.add_argument("--out-dir", default="outputs/transfer")
    parser.add_argument(
        "--init-modes",
        nargs="+",
        default=["scratch", "gneprop", "adductmlib", "adductmlib_frozen"],
        help=(
            "Conditions to compare: scratch, gneprop, gneprop_frozen, adductmlib, "
            "adductmlib_frozen, adductmlib_head_only."
        ),
    )
    parser.add_argument(
        "--train-sizes",
        nargs="+",
        default=["all"],
        help="Training subset sizes. Default uses the full small-set train split.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-sizes", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    parser.add_argument("--pretrain-ckpt", default="checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt")
    parser.add_argument("--adductmlib-lognah-ckpt", default="checkpoints/adductmlib_lognah/epoch=28-step=8584.ckpt")
    parser.add_argument("--adductmlib-rt-ckpt", default="checkpoints/adductmlib_rt/epoch=22-step=6808.ckpt")
    parser.add_argument("--extra-mol-features", nargs="*", default=None)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--hidden-size", type=int, default=500)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--num-readout-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.13)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--freeze-adductmlib-stem", action="store_true", help="Freeze embeddings and batchnorm for all AdductMLib-initialized runs.")
    parser.add_argument(
        "--adductmlib-mp-to-freeze",
        type=int,
        default=0,
        help="Number of message-passing layers to freeze for adductmlib_frozen runs.",
    )
    parser.add_argument(
        "--append-manifest",
        action="store_true",
        help="Append runs to an existing manifest instead of overwriting it.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write splits/manifest and print commands without launching training.")
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def scaffold_key(smiles: str) -> str:
    if Chem is None or MurckoScaffold is None:
        return str(smiles)
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return f"INVALID_{smiles}"
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold) if scaffold is not None else ""


def scaffold_split_indices(smiles: pd.Series, split_sizes: list[float], seed: int) -> tuple[list[int], list[int], list[int]]:
    if not np.isclose(sum(split_sizes), 1.0):
        raise ValueError("--split-sizes must sum to 1.")

    scaffold_to_indices: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles.astype(str)):
        scaffold_to_indices.setdefault(scaffold_key(smi), []).append(idx)

    rng = np.random.default_rng(seed)
    scaffolds = list(scaffold_to_indices)
    rng.shuffle(scaffolds)

    n_total = len(smiles)
    n_train_target = int(round(split_sizes[0] * n_total))
    n_val_target = int(round(split_sizes[1] * n_total))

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
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def sample_train_indices(train_idx: list[int], train_size: str, seed: int) -> list[int]:
    if train_size == "all":
        return sorted(train_idx)
    n = int(train_size)
    if n >= len(train_idx):
        return sorted(train_idx)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.array(train_idx), size=n, replace=False).tolist())


def write_split_pickle(path: Path, train_idx: list[int], val_idx: list[int], test_idx: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump([(train_idx, val_idx, test_idx)], fh)


def default_target_name(task_kind: str) -> str:
    return "Activity" if task_kind == "lognah" else "rt"


def default_extra_features(task_kind: str, user_features: list[str] | None) -> list[str]:
    if user_features is not None:
        return user_features
    return DEFAULT_LOGNAH_FEATURES if task_kind == "lognah" else []


def command_for_run(
    args: argparse.Namespace,
    dataset_csv: Path,
    target_name: str,
    split_file: Path,
    log_dir: Path,
    init_mode: str,
    extra_features: list[str],
) -> list[str]:
    mp_to_freeze = args.adductmlib_mp_to_freeze if init_mode == "adductmlib_frozen" else 0
    cmd = [
        sys.executable,
        str(GNEPROP_SCRIPT),
        "--dataset_path",
        str(dataset_csv),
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
        "index_predetermined",
        "--index_predetermined_file",
        str(split_file),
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
        "--all_seed",
        "0",
        "--mp_to_freeze",
        str(mp_to_freeze),
        "--output_preprocess",
        "standard",
        "--use_early_stopping",
    ]

    if extra_features:
        cmd.extend(["--extra_mol_features", *extra_features])

    if init_mode in {"gneprop", "gneprop_frozen"}:
        cmd.extend(["--pretrain_path", str(resolve_path(args.pretrain_ckpt))])
        if init_mode == "gneprop_frozen":
            cmd.extend(["--freeze_ab_embeddings", "--freeze_batchnorm"])
    elif init_mode in {"adductmlib", "adductmlib_frozen", "adductmlib_head_only"}:
        ckpt = args.adductmlib_lognah_ckpt if args.task_kind == "lognah" else args.adductmlib_rt_ckpt
        cmd.extend(["--supervised_pretrain_path", str(resolve_path(ckpt))])
        if args.freeze_adductmlib_stem or init_mode == "adductmlib_frozen":
            cmd.extend(["--freeze_ab_embeddings", "--freeze_batchnorm"])
        if init_mode == "adductmlib_head_only":
            cmd.extend(["--freeze_mpn_except_readout"])
    elif init_mode == "scratch":
        pass
    else:
        raise ValueError(f"Unknown init mode: {init_mode}")
    return cmd


def main() -> None:
    args = parse_args()
    dataset_csv = resolve_path(args.dataset_csv)
    out_dir = resolve_path(args.out_dir)
    splits_dir = out_dir / "splits"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_csv.is_file():
        raise FileNotFoundError(dataset_csv)
    if Chem is None or MurckoScaffold is None:
        print("[Warning] RDKit is not available; using exact SMILES strings instead of Murcko scaffolds for split planning.")

    df = pd.read_csv(dataset_csv)
    target_name = args.target_name or default_target_name(args.task_kind)
    extra_features = default_extra_features(args.task_kind, args.extra_mol_features)

    required = ["SMILES", target_name, *extra_features]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {dataset_csv}: {missing}")

    manifest_path = out_dir / "transfer_manifest.tsv"
    write_header = not args.append_manifest or not manifest_path.exists() or manifest_path.stat().st_size == 0
    with manifest_path.open("a" if args.append_manifest else "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "seed",
                "train_size",
                "init_mode",
                "n_train",
                "n_val",
                "n_test",
                "split_file",
                "log_dir",
                "command",
            ],
            delimiter="\t",
        )
        if write_header:
            writer.writeheader()

        for seed in args.seeds:
            base_train, val_idx, test_idx = scaffold_split_indices(df["SMILES"], args.split_sizes, seed)
            for train_size in args.train_sizes:
                train_idx = sample_train_indices(base_train, train_size, seed)
                split_file = splits_dir / f"seed{seed}_n{train_size}.pkl"
                write_split_pickle(split_file, train_idx, val_idx, test_idx)

                for init_mode in args.init_modes:
                    run_name = f"{args.task_kind}_seed{seed}_n{train_size}_{init_mode}"
                    log_dir = logs_dir / run_name
                    cmd = command_for_run(
                        args=args,
                        dataset_csv=dataset_csv,
                        target_name=target_name,
                        split_file=split_file,
                        log_dir=log_dir,
                        init_mode=init_mode,
                        extra_features=extra_features,
                    )
                    writer.writerow(
                        {
                            "seed": seed,
                            "train_size": train_size,
                            "init_mode": init_mode,
                            "n_train": len(train_idx),
                            "n_val": len(val_idx),
                            "n_test": len(test_idx),
                            "split_file": split_file,
                            "log_dir": log_dir,
                            "command": " ".join(cmd),
                        }
                    )
                    print("\n[Run]", run_name)
                    print(" ".join(cmd))
                    if not args.dry_run:
                        subprocess.run(cmd, cwd=str(GNEPROP_ROOT), check=True)

    print(f"\n[Done] Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
