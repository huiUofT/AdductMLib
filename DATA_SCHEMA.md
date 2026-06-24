# Data Schema

This repository uses one raw full-library CSV for the main reproduction workflow. The
GNEprop-ready master table is generated from it with `scripts/prepare_adduct_features.py`.

## `data/raw/Adduct_library_177984.csv`

De-duplicated raw adduct intensity table used by `scripts/prepare_adduct_features.py`.

Shape in the released dataset: `177984` rows x `11` columns.

| Column | Type | Description |
| --- | --- | --- |
| `Chemical ID` | string | Compound identifier retained as metadata. |
| `mz(pos)` | float | Positive-mode m/z retained as metadata. |
| `rt (min)` | float | Retention time target in minutes. |
| `Pooled well` | string | Library pooled-well metadata. |
| `SMILES` | string | Molecular structure as a SMILES string. |
| `formula` | string | Molecular formula retained as metadata. |
| `[M+H]+ intensity` | float | Observed `[M+H]+` intensity. Zero means the adduct was not observed. |
| `[M+Na]+ intensity` | float | Observed `[M+Na]+` intensity. Zero means the adduct was not observed. |
| `[M+K]+ intensity` | float | Observed `[M+K]+` intensity. Zero means the adduct was not observed. |
| `[M+NH4]+ intensity` | float | Observed `[M+NH4]+` intensity. Zero means the adduct was not observed. |
| `[M+MeOH]+ intensity` | float | Observed `[M+MeOH]+` intensity. Zero means the adduct was not observed. |

`scripts/prepare_adduct_features.py` treats zero intensity values as missing values. It keeps rows with both `MH` and `MNa`, then computes:

```text
Activity = log10(MNa / MH)
```

In this repository, `Activity` is the logNAH target.

## Generated Master Table

`scripts/prepare_adduct_features.py` writes the GNEprop-ready master table used by
`scripts/run_singlefold_rt_lognah.py`.

Expected generated shape from the released raw table: `177984` rows x `10` columns.

| Column | Type | Description |
| --- | --- | --- |
| `SMILES` | string | Molecular structure as a SMILES string. |
| `Activity` | float | logNAH target, defined as `log10(MNa / MH)`. |
| `log_K_H_ratio` | float | `log10(MK / MH)` when `[M+K]+` is observed; otherwise `0`. |
| `has_K` | integer or float, binary | Indicator for observed `[M+K]+`; `1` if observed, otherwise `0`. |
| `log_NH4_H_ratio` | float | `log10(MNH4 / MH)` when `[M+NH4]+` is observed; otherwise `0`. |
| `has_NH4` | integer or float, binary | Indicator for observed `[M+NH4]+`; `1` if observed, otherwise `0`. |
| `log_MeOH_H_ratio` | float | `log10(MMeOH / MH)` when `[M+MeOH]+` is observed; otherwise `0`. |
| `has_MeOH` | integer or float, binary | Indicator for observed `[M+MeOH]+`; `1` if observed, otherwise `0`. |
| `rt` | float | Retention time target in minutes, copied from `rt (min)`. |
| `mz` | float, optional | Observed m/z retained as metadata, copied from `mz(pos)`. It is not used by the fine-tuning scripts. |

The released raw table contains `177984` unique SMILES and no duplicate SMILES rows.

## Model Inputs

The released logNAH checkpoint expects:

```text
SMILES
log_K_H_ratio
has_K
log_NH4_H_ratio
has_NH4
log_MeOH_H_ratio
has_MeOH
```

with `Activity` as the training target.

The released RT checkpoint expects:

```text
SMILES
```

with `rt` as the training target.

## Transfer-Learning SmallSet Format

For logNAH transfer learning, the small dataset should contain:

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

For RT transfer learning, the small dataset should contain:

```text
SMILES
rt
```

If a logNAH small dataset does not have the six auxiliary adduct features, compare only `scratch` and `gneprop` initializations or train a graph-only AdductMLib checkpoint first. The released logNAH checkpoint requires those six features.

## Data Quality Expectations

- `SMILES` must be parseable by RDKit.
- Numeric columns should contain finite values after preprocessing.
- Binary indicator columns should be `0` or `1`.
- For the raw intensity table, zero adduct intensities are interpreted as not observed.
