#!/usr/bin/env python
"""Replace machine-local paths stored in PyTorch Lightning checkpoint metadata."""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path
from typing import Any

import torch


PUBLIC_FILENAMES = {
    "Adduct460k_logNAH_trainval.csv": "outputs/singlefold_pipeline/Adduct460k_logNAH_trainval.csv",
    "Adduct460k_rt_trainval.csv": "outputs/singlefold_pipeline/Adduct460k_rt_trainval.csv",
    "epoch=26-step=2973239.ckpt": "checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt",
    "epoch=28-step=8584.ckpt": "checkpoints/adductmlib_lognah/epoch=28-step=8584.ckpt",
    "epoch=22-step=6808.ckpt": "checkpoints/adductmlib_rt/epoch=22-step=6808.ckpt",
}


class ModelCheckpoint:
    pass


ModelCheckpoint.__module__ = "pytorch_lightning.callbacks.model_checkpoint"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="+", help="Checkpoint file(s) to sanitize in place.")
    parser.add_argument("--dry-run", action="store_true", help="Print whether changes would be made.")
    return parser.parse_args()


def install_lightning_checkpoint_shim() -> None:
    if "pytorch_lightning.callbacks.model_checkpoint" in sys.modules:
        return

    pytorch_lightning = types.ModuleType("pytorch_lightning")
    callbacks = types.ModuleType("pytorch_lightning.callbacks")
    model_checkpoint = types.ModuleType("pytorch_lightning.callbacks.model_checkpoint")
    model_checkpoint.ModelCheckpoint = ModelCheckpoint
    callbacks.model_checkpoint = model_checkpoint
    pytorch_lightning.callbacks = callbacks

    sys.modules.setdefault("pytorch_lightning", pytorch_lightning)
    sys.modules.setdefault("pytorch_lightning.callbacks", callbacks)
    sys.modules.setdefault("pytorch_lightning.callbacks.model_checkpoint", model_checkpoint)


def sanitize_string(value: str) -> str:
    for filename, public_path in PUBLIC_FILENAMES.items():
        if filename in value:
            return public_path
    if "singlefold_logNAH" in value and "checkpoints" in value:
        return "checkpoints/adductmlib_lognah"
    if "singlefold_rt" in value and "checkpoints" in value:
        return "checkpoints/adductmlib_rt"
    if "20210827-082422" in value and "checkpoints" in value:
        return "checkpoints/gneprop_pretrained"
    return value


def sanitize(value: Any) -> tuple[Any, bool]:
    if isinstance(value, str):
        new_value = sanitize_string(value)
        return new_value, new_value != value
    if isinstance(value, dict):
        changed = False
        new_dict = {}
        for key, item in value.items():
            new_key, key_changed = sanitize(key)
            new_item, item_changed = sanitize(item)
            changed = changed or key_changed or item_changed
            new_dict[new_key] = new_item
        return new_dict, changed
    if isinstance(value, list):
        changed = False
        new_items = []
        for item in value:
            new_item, item_changed = sanitize(item)
            changed = changed or item_changed
            new_items.append(new_item)
        return new_items, changed
    if isinstance(value, tuple):
        changed = False
        new_items = []
        for item in value:
            new_item, item_changed = sanitize(item)
            changed = changed or item_changed
            new_items.append(new_item)
        return tuple(new_items), changed
    return value, False


def main() -> None:
    args = parse_args()
    for raw_path in args.checkpoint:
        checkpoint_path = Path(raw_path)
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except ModuleNotFoundError as exc:
            if exc.name != "pytorch_lightning":
                print(f"{checkpoint_path}: skipped, missing Python module while loading checkpoint: {exc.name}")
                continue
            install_lightning_checkpoint_shim()
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        sanitized, changed = sanitize(ckpt)
        print(f"{checkpoint_path}: {'changed' if changed else 'unchanged'}")
        if changed and not args.dry_run:
            tmp_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
            torch.save(sanitized, tmp_path)
            tmp_path.replace(checkpoint_path)


if __name__ == "__main__":
    main()
