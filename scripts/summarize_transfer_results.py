#!/usr/bin/env python
"""Summarize transfer-learning runs into an Excel workbook."""

from __future__ import annotations

import argparse
import pickle
import shlex
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize transfer-test final_metrics.pkl files.")
    parser.add_argument("--outputs-dir", default="outputs/transfer_test")
    parser.add_argument("--output-xlsx", default="outputs/transfer_test/transfer_test_results_summary.xlsx")
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def localize_path(path: str | Path) -> Path:
    return resolve_path(path).expanduser()


def command_value(command: str, option: str) -> str | None:
    parts = shlex.split(command)
    if option not in parts:
        return None
    idx = parts.index(option)
    if idx + 1 >= len(parts):
        return None
    return parts[idx + 1]


def command_values(command: str, option: str) -> str:
    parts = shlex.split(command)
    if option not in parts:
        return ""
    idx = parts.index(option) + 1
    values: list[str] = []
    while idx < len(parts) and not parts[idx].startswith("--"):
        values.append(parts[idx])
        idx += 1
    return " ".join(values)


def has_flag(command: str, flag: str) -> bool:
    return flag in shlex.split(command)


def metric_mean(metrics: dict, name: str) -> float | None:
    value = metrics.get(name)
    if isinstance(value, dict):
        return value.get("mean")
    return value


def latest_metrics(log_dir: str) -> tuple[Path | None, dict | None]:
    local_log_dir = localize_path(log_dir)
    metric_files = sorted(local_log_dir.glob("*/final_metrics.pkl"))
    if not metric_files:
        return None, None
    metrics_path = metric_files[-1]
    with metrics_path.open("rb") as fh:
        return metrics_path, pickle.load(fh)


def load_manifest_rows(outputs_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for manifest in sorted(outputs_dir.glob("*_lognah/transfer_manifest.tsv")):
        df = pd.read_csv(manifest, sep="\t")
        df.insert(0, "dataset", manifest.parent.name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No transfer_manifest.tsv files found under {outputs_dir}")
    return pd.concat(frames, ignore_index=True)


def build_all_runs(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for row in manifest.to_dict(orient="records"):
        command = row["command"]
        metrics_path, metrics = latest_metrics(row["log_dir"])
        out = {
            "dataset": row["dataset"],
            "seed": row["seed"],
            "train_size": row["train_size"],
            "init_mode": row["init_mode"],
            "n_train": row["n_train"],
            "n_val": row["n_val"],
            "n_test": row["n_test"],
            "split_file": row["split_file"],
            "log_dir": row["log_dir"],
            "run_dir_local": str(metrics_path.parent) if metrics_path is not None else "",
            "status": "ok" if metrics is not None else "missing_metrics",
            "dataset_path": command_value(command, "--dataset_path"),
            "pretrain_path": command_value(command, "--pretrain_path"),
            "supervised_pretrain_path": command_value(command, "--supervised_pretrain_path"),
            "freeze_ab_embeddings": has_flag(command, "--freeze_ab_embeddings"),
            "freeze_batchnorm": has_flag(command, "--freeze_batchnorm"),
            "freeze_mpn_except_readout": has_flag(command, "--freeze_mpn_except_readout"),
            "mp_to_freeze": command_value(command, "--mp_to_freeze"),
            "extra_mol_features": command_values(command, "--extra_mol_features"),
            "command": command,
        }
        if metrics is not None:
            out.update(
                {
                    "test_mae": metric_mean(metrics, "test_mae"),
                    "test_mse": metric_mean(metrics, "test_mse"),
                    "test_ev": metric_mean(metrics, "test_ev"),
                    "test_r2": metric_mean(metrics, "test_r2"),
                    "negative_pred_cnt": metric_mean(metrics, "negative pred cnt"),
                }
            )
        rows.append(out)
    return pd.DataFrame(rows).sort_values(["dataset", "init_mode", "seed"]).reset_index(drop=True)


def build_summary(all_runs: pd.DataFrame) -> pd.DataFrame:
    ok = all_runs[all_runs["status"].eq("ok")].copy()
    grouped = ok.groupby(["dataset", "init_mode"], as_index=False)
    summary = grouped.agg(
        n_runs=("test_mae", "count"),
        test_mae_mean=("test_mae", "mean"),
        test_mae_std=("test_mae", "std"),
        test_mse_mean=("test_mse", "mean"),
        test_mse_std=("test_mse", "std"),
        test_ev_mean=("test_ev", "mean"),
        test_ev_std=("test_ev", "std"),
        test_r2_mean=("test_r2", "mean"),
        test_r2_std=("test_r2", "std"),
    )
    return summary.sort_values(["dataset", "test_mae_mean", "init_mode"]).reset_index(drop=True)


def add_rankings(summary: pd.DataFrame) -> pd.DataFrame:
    ranked = summary.copy()
    ranked["rank_test_mae"] = ranked.groupby("dataset")["test_mae_mean"].rank(method="min", ascending=True)
    ranked["rank_test_mse"] = ranked.groupby("dataset")["test_mse_mean"].rank(method="min", ascending=True)
    ranked["rank_test_ev"] = ranked.groupby("dataset")["test_ev_mean"].rank(method="min", ascending=False)
    ranked["rank_test_r2"] = ranked.groupby("dataset")["test_r2_mean"].rank(method="min", ascending=False)
    return ranked.sort_values(["dataset", "rank_test_mae", "init_mode"]).reset_index(drop=True)


def build_best_board(summary: pd.DataFrame) -> pd.DataFrame:
    idx = summary.groupby("dataset")["test_mae_mean"].idxmin()
    board = summary.loc[idx, ["dataset", "init_mode", "test_mae_mean", "test_r2_mean", "n_runs"]].copy()
    board = board.rename(columns={"init_mode": "best_method_by_test_mae"})
    return board.sort_values("dataset").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    outputs_dir = resolve_path(args.outputs_dir)
    output_xlsx = resolve_path(args.output_xlsx)

    manifest = load_manifest_rows(outputs_dir)
    all_runs = build_all_runs(manifest)
    summary = build_summary(all_runs)
    ranking = add_rankings(summary)
    best_board = build_best_board(summary)

    conditions_cols = [
        "dataset",
        "seed",
        "train_size",
        "init_mode",
        "n_train",
        "n_val",
        "n_test",
        "dataset_path",
        "pretrain_path",
        "supervised_pretrain_path",
        "freeze_ab_embeddings",
        "freeze_batchnorm",
        "freeze_mpn_except_readout",
        "mp_to_freeze",
        "extra_mol_features",
        "split_file",
        "log_dir",
    ]
    method_conditions = all_runs[conditions_cols].copy()

    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx) as writer:
        all_runs.to_excel(writer, sheet_name="all_runs", index=False)
        summary.to_excel(writer, sheet_name="summary_by_method", index=False)
        method_conditions.to_excel(writer, sheet_name="method_conditions", index=False)
        ranking.to_excel(writer, sheet_name="method_ranking", index=False)
        best_board.to_excel(writer, sheet_name="best_method_board", index=False)

    print(f"Wrote {output_xlsx}")
    print(f"Runs summarized: {len(all_runs)}")
    print(all_runs["status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
