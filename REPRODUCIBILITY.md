# Reproducibility

This file lists the public-release commands for regenerating the main processed tables,
transfer-learning summaries, matrix-effect analysis, and single-fold predictions.

Run commands from the repository root after creating the conda environment described in
`README.md`.

## 1. Prepare logNAH Features

```bash
python scripts/prepare_adduct_features.py \
  --input-csv data/raw/Adduct_library_177984.csv \
  --output-csv outputs/Adduct_library_177984_prepared.csv
```

The prepared output contains the logNAH target, auxiliary adduct features, RT, and m/z columns
used by the single-fold workflow.

## 2. Reproduce Single-Fold RT And logNAH Models

```bash
python scripts/run_singlefold_rt_lognah.py \
  --master-csv outputs/Adduct_library_177984_prepared.csv \
  --pretrain-ckpt checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt \
  --out-dir outputs/singlefold_pipeline \
  --log-root outputs/training_logs
```

Expected key output:

```text
outputs/singlefold_pipeline/Adduct460k_gneprop_rt_logNAH_with_split.csv
```

To regenerate predictions from existing training logs without retraining, add `--skip-training`.

## 3. Regenerate Transfer-Test Prepared Tables

```bash
python scripts/prepare_transfer_tables.py \
  --input data/transfer_test/raw/*.csv \
  --out-dir data/transfer_test/prepared \
  --write-master
```

## 4. Run Transfer-Learning Evaluation

Dry-run first to write splits and inspect commands:

```bash
bash scripts/run_transfer_tests.sh --dry-run
```

Run all three transfer-test datasets:

```bash
bash scripts/run_transfer_tests.sh
```

Summarize completed transfer runs:

```bash
python scripts/summarize_transfer_results.py \
  --outputs-dir outputs/transfer_test \
  --output-xlsx outputs/transfer_test/transfer_test_results_summary.xlsx
```

Slurm helper scripts are available in `scripts/submit_transfer_lognah*.sbatch`. Edit the
`#SBATCH --account` and GPU resource lines for your cluster before submitting.

## 5. Regenerate Matrix-Effect Analysis

```bash
python scripts/analyze_matrix_effects.py \
  --full-pool data/matrics_effects/raw/EASMSV1_P01_rt_adduct.csv \
  --subpool data/matrics_effects/raw/EASMSV1_P01_rt_sub_adduct.csv \
  --out-dir data/matrics_effects/results \
  --fig-dir data/matrics_effects/results/figures
```

## Artifacts

Large CSV, XLSX, PNG, and checkpoint files are tracked with Git LFS through `.gitattributes`.
Run `git lfs install` before cloning or adding release artifacts.

The released checkpoints have machine-local PyTorch Lightning metadata rewritten to repository
relative paths. To repeat that cleanup after retraining or copying checkpoints from another
machine, run:

```bash
python scripts/sanitize_checkpoint_metadata.py checkpoints/*/*.ckpt
```

If a third-party checkpoint requires unavailable legacy Python modules during metadata cleanup,
the script reports the skipped file and leaves it unchanged.
