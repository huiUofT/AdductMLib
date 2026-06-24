#!/usr/bin/env bash
#SBATCH --job-name=adduct-transfer-lognah
#SBATCH --account=your_account
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/transfer_test/slurm/%x_%j.out
#SBATCH --error=outputs/transfer_test/slurm/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

mkdir -p outputs/transfer_test/slurm outputs/transfer_test/matplotlib

module load python/3.11.5 gcc/14.3 arrow/24.0.0 rdkit/2025.09.4 scipy-stack/2026a
source "$REPO_ROOT/.venv/bin/activate"

export DGLBACKEND=pytorch
export MPLCONFIGDIR="$REPO_ROOT/outputs/transfer_test/matplotlib"
export NUMBA_CACHE_DIR="$REPO_ROOT/outputs/transfer_test/numba_cache"
export SEEDS="${SEEDS:-0 1 2}"
export GPU="${GPU:-1}"
export MP_FREEZE="${MP_FREEZE:-0}"

mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"

echo "[Info] Host: $(hostname)"
echo "[Info] Date: $(date)"
echo "[Info] Python: $(which python)"
python - <<'PY'
import rdkit
import torch
import torch_geometric
import pytorch_lightning
import dgllife
import pyarrow

print("[Info] rdkit", rdkit.__version__)
print("[Info] torch", torch.__version__)
print("[Info] torch_geometric", torch_geometric.__version__)
print("[Info] pytorch_lightning", pytorch_lightning.__version__)
print("[Info] dgllife", dgllife.__version__)
print("[Info] pyarrow", pyarrow.__version__)
print("[Info] cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[Info] cuda_device", torch.cuda.get_device_name(0))
PY

bash scripts/run_transfer_tests.sh
