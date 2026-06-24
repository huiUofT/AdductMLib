#!/usr/bin/env python
"""Print key metadata from a GNEprop Lightning checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a GNEprop checkpoint.")
    parser.add_argument("checkpoint", help="Path to a .ckpt file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {})

    print(f"checkpoint: {checkpoint_path}")
    print(f"epoch: {ckpt.get('epoch')}")
    print(f"global_step: {ckpt.get('global_step')}")

    print("\n[hparams]")
    for key in [
        "dataset_path",
        "target_name",
        "task",
        "metric",
        "split_type",
        "split_sizes",
        "pretrain_path",
        "extra_mol_features",
        "mol_features_size",
        "max_epochs",
        "lr",
        "hidden_size",
        "depth",
        "dropout",
        "train_batch_size",
        "seed",
    ]:
        print(f"{key}: {hparams.get(key)}")

    print("\n[checkpoint selection]")
    callbacks = ckpt.get("callbacks", {})
    found = False
    for callback_name, state in callbacks.items():
        if "ModelCheckpoint" not in str(callback_name):
            continue
        found = True
        print(f"callback: {callback_name}")
        if isinstance(state, dict):
            for key in ["best_model_score", "best_model_path", "current_score", "best_k_models"]:
                print(f"{key}: {state.get(key)}")
    if not found:
        print("No ModelCheckpoint callback state found.")


if __name__ == "__main__":
    main()
