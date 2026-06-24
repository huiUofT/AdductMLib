# Data

Large datasets are tracked with Git LFS when included in a release.

Recommended layout:

```text
data/
  raw/
    Adduct_library_177984.csv
  transfer_test/
  matrics_effects/
  example/
```

`raw/Adduct_library_177984.csv` is the de-duplicated full-library raw table with adduct
intensity columns, RT, and m/z. It can be converted into a GNEprop-ready master table with
`scripts/prepare_adduct_features.py`.

See `../DATA_SCHEMA.md` for column types, target definitions, and feature requirements.

Transfer-learning evaluation tables are provided under:

```text
data/transfer_test/raw/
data/transfer_test/prepared/
```

Required columns for `scripts/run_singlefold_rt_lognah.py`:

```text
SMILES
Activity
rt
log_K_H_ratio
has_K
log_NH4_H_ratio
has_NH4
log_MeOH_H_ratio
has_MeOH
```

`Activity` is used as the logNAH regression target.
