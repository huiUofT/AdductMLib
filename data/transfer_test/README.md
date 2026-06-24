# Transfer-Test Data

This folder contains three small datasets for transfer-learning evaluation:

```text
460K_PL1A02-11_Exploris_ACN_rt_adduct.csv
460K_PL1A02-11_Exploris_MeOH_rt_adduct.csv
460K_PL1A02-11_QE_MeOH_rt_adduct.csv
```

Prepared transfer-ready files are under `prepared/`. The transfer-learning evaluation in this repository uses the logNAH tables.

Use `scripts/prepare_transfer_tables.py` to regenerate them:

```bash
python scripts/prepare_transfer_tables.py \
  --input data/transfer_test/raw/*.csv \
  --out-dir data/transfer_test/prepared
```

By default the script writes logNAH and RT prepared tables. Add `--write-master` if you also
want combined `*_master.csv` files, or add `--lognah-only` if you only want the logNAH tables.
The public release includes the logNAH prepared tables used by `scripts/run_transfer_tests.sh`;
RT and master prepared tables can be regenerated from the raw files with the command above.

## Prepared Tables

| Dataset | Raw rows | logNAH rows | RT rows | Notes |
| --- | ---: | ---: | ---: | --- |
| Exploris_ACN | 4869 | 2681 | 4869 | All raw rows have RT. |
| Exploris_MeOH | 4921 | 3835 | 4921 | All raw rows have RT. |
| QE_MeOH | 4975 | 2919 | 4975 | All raw rows have RT. |

The logNAH tables keep rows with both nonzero `MH` and nonzero `MNa`, then compute:

```text
Activity = log10(MNa / MH)
```

The RT tables keep rows with non-missing `rt`, but they are not used in the current transfer-learning evaluation.

## Which Table Should Be Used?

For logNAH transfer learning, use the `*_lognah.csv` files. They contain exactly the columns expected by the released logNAH checkpoint:

```text
SMILES
Activity
log_K_H_ratio
has_K
log_NH4_H_ratio
has_NH4
log_MeOH_H_ratio
has_MeOH
```

The `*_rt.csv` files are kept only as prepared metadata:

```text
SMILES
rt
```

The `*_master.csv` files follow the same combined format produced by `scripts/prepare_adduct_features.py`:

```text
SMILES
Activity
log_K_H_ratio
has_K
log_NH4_H_ratio
has_NH4
log_MeOH_H_ratio
has_MeOH
rt
mz
```

These master files are useful for bookkeeping or combined downstream analysis. The transfer-learning script should receive the task-specific `*_lognah.csv` file for the current evaluation.

## Example Commands

Exploris ACN, logNAH:

```bash
python scripts/transfer_smallset.py \
  --dataset-csv data/transfer_test/prepared/460K_PL1A02-11_Exploris_ACN_rt_adduct_lognah.csv \
  --task-kind lognah \
  --out-dir outputs/transfer_test/exploris_acn_lognah \
  --seeds 0 1 2
```

Repeat the same pattern for `Exploris_MeOH` and `QE_MeOH`.

Use `--dry-run` first to write split files and inspect the command manifest without launching training.

To run all three logNAH transfer tests, use:

```bash
bash scripts/run_transfer_tests.sh --dry-run
bash scripts/run_transfer_tests.sh
```

Optional environment variables:

```bash
SEEDS="0 1 2" GPU=1 MP_FREEZE=0 bash scripts/run_transfer_tests.sh
```
