#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=""
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN="--dry-run"
fi

SEEDS="${SEEDS:-0 1 2}"
GPU="${GPU:-1}"
MP_FREEZE="${MP_FREEZE:-0}"
INIT_MODES="${INIT_MODES:-}"
TRANSFER_EXTRA_ARGS="${TRANSFER_EXTRA_ARGS:-}"

run_one() {
  local dataset_csv="$1"
  local task_kind="$2"
  local out_dir="$3"

  python scripts/transfer_smallset.py \
    --dataset-csv "$dataset_csv" \
    --task-kind "$task_kind" \
    --out-dir "$out_dir" \
    --seeds $SEEDS \
    --gpus "$GPU" \
    --adductmlib-mp-to-freeze "$MP_FREEZE" \
    ${INIT_MODES:+--init-modes $INIT_MODES} \
    $TRANSFER_EXTRA_ARGS \
    $DRY_RUN
}

run_one \
  data/transfer_test/prepared/460K_PL1A02-11_Exploris_ACN_rt_adduct_lognah.csv \
  lognah \
  outputs/transfer_test/exploris_acn_lognah

run_one \
  data/transfer_test/prepared/460K_PL1A02-11_Exploris_MeOH_rt_adduct_lognah.csv \
  lognah \
  outputs/transfer_test/exploris_meoh_lognah

run_one \
  data/transfer_test/prepared/460K_PL1A02-11_QE_MeOH_rt_adduct_lognah.csv \
  lognah \
  outputs/transfer_test/qe_meoh_lognah
