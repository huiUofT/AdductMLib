# AdductMLib

AdductMLib provides reproducibility code for fine-tuning GNEprop on LC-MS adduct and retention-time prediction tasks.

This repository is not a new molecular GNN framework. It packages the data,
checkpoints, and scripts needed to reproduce the AdductMLib experiments.

## Repository Layout

```text
external/gneprop/          Adapted third-party GNEprop core code.
scripts/                   Adduct-specific reproducibility scripts.
configs/                   Example command/configuration files.
data/                      Input datasets; large CSV files are tracked with Git LFS.
checkpoints/               Pretrained and fine-tuned checkpoints tracked with Git LFS.
outputs/                   Generated outputs; not tracked except README.
figures/                   Generated figures; not tracked except README.
THIRD_PARTY_LICENSES/      Licenses for external code.
REPRODUCIBILITY.md         End-to-end commands for regenerating release artifacts.
```

## License

AdductMLib code and documentation are released under the Apache License 2.0; see `LICENSE`.
The adapted GNEprop code under `external/gneprop/` remains covered by the original GNEprop
Apache License notice in `THIRD_PARTY_LICENSES/GNEprop_LICENSE`. See `NOTICE.md` for the
short attribution and citation notice.

## Setup

Create the environment:

```bash
conda env create -f environment.yml
conda activate gneprop
```

Install `learn2learn` if it is not available in the environment:

```bash
python -m pip install git+https://github.com/learnables/learn2learn
```

## Data And Checkpoints

Data and checkpoints are tracked with Git LFS. Before cloning or adding release artifacts, run:

```bash
git lfs install
```

Released paths:

```text
data/raw/Adduct_library_177984.csv
checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt
checkpoints/adductmlib_lognah/epoch=28-step=8584.ckpt
checkpoints/adductmlib_rt/epoch=22-step=6808.ckpt
```

The released full-library raw table contains:

```text
SMILES, mz(pos), rt (min),
[M+H]+ intensity, [M+Na]+ intensity, [M+K]+ intensity,
[M+NH4]+ intensity, [M+MeOH]+ intensity
```

`scripts/prepare_adduct_features.py` converts this raw table into the GNEprop-ready master
table with `Activity` as the logNAH target and the auxiliary adduct-ratio features.

Detailed column definitions, data types, and model input requirements are in `DATA_SCHEMA.md`.

## Using Our Fine-Tuned Checkpoints

Readers can use our fine-tuned checkpoints in two ways:

- Direct prediction on new molecules with the same target definition.
- Further fine-tuning on their own adduct/RT data.

For further fine-tuning from an AdductMLib checkpoint, use GNEprop's supervised-pretraining option:

```bash
python external/gneprop/gneprop_pyg.py \
  --dataset_path data/my_lognah_data.csv \
  --target_name Activity \
  --task regression \
  --metric val_mae \
  --split_type scaffold \
  --split_sizes 0.9 0.05 0.05 \
  --supervised_pretrain_path checkpoints/adductmlib_lognah/epoch=28-step=8584.ckpt \
  --output_preprocess standard \
  --gpus 1
```

Use a logNAH checkpoint for logNAH-like regression and an RT checkpoint for retention-time-like regression. If readers change the output task substantially, the GNEprop pretrained checkpoint may be a better starting point than the task-specific fine-tuned checkpoint.

Compatibility note: `--supervised_pretrain_path` loads the full model state. The input feature size and output size should therefore match the checkpoint. The released logNAH checkpoint expects the six auxiliary adduct features listed above; the released RT checkpoint uses molecular graphs only.

## Checkpoint Selection

The released checkpoints in this repository are single-fold fine-tuned models:

```text
checkpoints/adductmlib_lognah/epoch=28-step=8584.ckpt
checkpoints/adductmlib_rt/epoch=22-step=6808.ckpt
```

They come from the single-fold RT/logNAH reproduction workflow, where GNEprop's
`ModelCheckpoint` callback monitors `val_mae` and saves the best validation checkpoint for
that run.

To inspect the metadata and best-validation score stored in a checkpoint:

```bash
python scripts/inspect_checkpoint.py checkpoints/adductmlib_lognah/epoch=28-step=8584.ckpt
python scripts/inspect_checkpoint.py checkpoints/adductmlib_rt/epoch=22-step=6808.ckpt
```

## Minimal Reproduction: RT And logNAH Fine-Tuning

If starting from raw adduct intensity columns, first prepare the logNAH target and auxiliary features:

```bash
python scripts/prepare_adduct_features.py \
  --input-csv data/raw/Adduct_library_177984.csv \
  --output-csv outputs/Adduct_library_177984_prepared.csv
```

Run single-fold GNEprop fine-tuning for logNAH and RT, then predict the full library:

```bash
python scripts/run_singlefold_rt_lognah.py \
  --master-csv outputs/Adduct_library_177984_prepared.csv \
  --pretrain-ckpt checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt \
  --out-dir outputs/singlefold_pipeline \
  --log-root outputs/training_logs
```

Expected key outputs:

```text
outputs/singlefold_pipeline/Adduct460k_gneprop_rt_logNAH_with_split.csv
```

## Transfer Learning On A New Small Dataset

To test whether AdductMLib checkpoints transfer to a smaller dataset, use `scripts/transfer_smallset.py`. It fixes a scaffold train/validation/test split and compares multiple fine-tuning conditions on the same split:

```text
scratch             Randomly initialized GNEprop.
gneprop             Original self-supervised GNEprop checkpoint.
adductmlib          Our fine-tuned AdductMLib checkpoint; all layers trainable.
adductmlib_frozen   Our fine-tuned AdductMLib checkpoint with atom/bond embeddings and batchnorm frozen.
```

For a small logNAH dataset with the six auxiliary adduct features:

```bash
python scripts/transfer_smallset.py \
  --dataset-csv data/my_small_lognah_dataset.csv \
  --task-kind lognah \
  --out-dir outputs/transfer_lognah \
  --seeds 0 1 2
```

The script writes:

```text
outputs/transfer_*/transfer_manifest.tsv
outputs/transfer_*/splits/*.pkl
outputs/transfer_*/logs/
```

Use `--dry-run` to generate the split files and command manifest without launching training. For very small datasets, reduce `--train-batch-size`.

By default, `adductmlib_frozen` freezes atom/bond embeddings and batchnorm but does not freeze message-passing layers (`--adductmlib-mp-to-freeze 0`). To make the adaptation more conservative for very small datasets, use for example:

```bash
python scripts/transfer_smallset.py \
  --dataset-csv data/my_small_lognah_dataset.csv \
  --task-kind lognah \
  --out-dir outputs/transfer_lognah \
  --seeds 0 1 2 \
  --adductmlib-mp-to-freeze 2
```

For the prepared transfer-test datasets in `data/transfer_test/prepared/`, run all three logNAH transfer tests with:

```bash
bash scripts/run_transfer_tests.sh --dry-run
bash scripts/run_transfer_tests.sh
```

## Fine-Tuning Parameters

The released checkpoints were generated with the following GNEprop settings.

Shared settings for logNAH and RT:

```text
task: regression
metric: val_mae
lr: 4.9379e-05
hidden_size: 500
depth: 5
num_readout_layers: 1
dropout: 0.13
lr_strategy: warmup_cosine_step
aggr: mean
split_type: scaffold
split_sizes: 0.9 0.1 0.0
max_epochs: 30
train_batch_size: 512
num_workers: 16
parallel_folds: 1
num_folds: 1
mp_to_freeze: 0
output_preprocess: standard
use_early_stopping: true
pretrain_path: checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt
```

logNAH-specific settings:

```text
dataset_path: outputs/singlefold_pipeline/Adduct460k_logNAH_trainval.csv
target_name: Activity
extra_mol_features:
  log_K_H_ratio
  has_K
  log_NH4_H_ratio
  has_NH4
  log_MeOH_H_ratio
  has_MeOH
```

RT-specific settings:

```text
dataset_path: outputs/singlefold_pipeline/Adduct460k_rt_trainval.csv
target_name: rt
extra_mol_features: none
```

The wrapper script `scripts/run_singlefold_rt_lognah.py` uses these values as defaults. To reproduce the released single-fold checkpoints, run:

```bash
python scripts/run_singlefold_rt_lognah.py \
  --master-csv outputs/Adduct_library_177984_prepared.csv \
  --pretrain-ckpt checkpoints/gneprop_pretrained/epoch=26-step=2973239.ckpt \
  --out-dir outputs/singlefold_pipeline \
  --log-root outputs/training_logs
```

Cluster helper scripts are provided under `scripts/submit_transfer_lognah*.sbatch`.
Before using them, change `#SBATCH --account=your_account` and GPU resource settings to match
your Slurm cluster. Submit from the repository root after creating the Slurm output directory:

```bash
mkdir -p outputs/transfer_test/slurm
sbatch scripts/submit_transfer_lognah_array.sbatch
```

## Notes

- Full training requires a CUDA GPU.
- The scripts use Murcko scaffold splitting to avoid close analog leakage between train/validation/test.
- Targets are standardized during GNEprop training via `--output_preprocess standard`; predictions are exported on the original scale.
- `external/gneprop/` is kept close to the original implementation for transparency.
- See `REPRODUCIBILITY.md` for the recommended order of commands to regenerate processed tables, transfer-test outputs, matrix-effect summaries, and single-fold predictions.

## Citation

Please cite the original GNEprop work for the model and our paper for the adduct and
retention-time fine-tuning workflow:

https://doi.org/10.26434/chemrxiv.10001689/v1
