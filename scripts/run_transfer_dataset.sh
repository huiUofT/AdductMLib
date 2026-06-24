#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:?Usage: bash scripts/run_transfer_dataset.sh <exploris_acn|exploris_meoh|qe_meoh> [--dry-run]}"
DRY_RUN=""
if [[ "${2:-}" == "--dry-run" ]]; then
  DRY_RUN="--dry-run"
fi

SEEDS="${SEEDS:-0 1 2}"
GPU="${GPU:-1}"
MP_FREEZE="${MP_FREEZE:-0}"

case "$DATASET" in
  exploris_acn)
    DATASET_CSV="data/transfer_test/prepared/460K_PL1A02-11_Exploris_ACN_rt_adduct_lognah.csv"
    OUT_DIR="outputs/transfer_test/exploris_acn_lognah"
    ;;
  exploris_meoh)
    DATASET_CSV="data/transfer_test/prepared/460K_PL1A02-11_Exploris_MeOH_rt_adduct_lognah.csv"
    OUT_DIR="outputs/transfer_test/exploris_meoh_lognah"
    ;;
  qe_meoh)
    DATASET_CSV="data/transfer_test/prepared/460K_PL1A02-11_QE_MeOH_rt_adduct_lognah.csv"
    OUT_DIR="outputs/transfer_test/qe_meoh_lognah"
    ;;
  *)
    echo "Unknown dataset: $DATASET" >&2
    exit 2
    ;;
esac

python scripts/transfer_smallset.py \
  --dataset-csv "$DATASET_CSV" \
  --task-kind lognah \
  --out-dir "$OUT_DIR" \
  --seeds $SEEDS \
  --gpus "$GPU" \
  --adductmlib-mp-to-freeze "$MP_FREEZE" \
  $DRY_RUN
