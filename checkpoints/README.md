# Checkpoints

Large model checkpoints are tracked with Git LFS when included in a release.

Recommended layout:

```text
checkpoints/
  gneprop_pretrained/
    epoch=26-step=2973239.ckpt
  adductmlib_lognah/
    epoch=28-step=8584.ckpt
  adductmlib_rt/
    epoch=22-step=6808.ckpt
```

`gneprop_pretrained/` contains the original GNEprop self-supervised checkpoint used for our fine-tuning.

`adductmlib_lognah/` and `adductmlib_rt/` contain our task-specific fine-tuned checkpoints. They can be used for direct prediction or as supervised initialization for further fine-tuning through `--supervised_pretrain_path`.

The logNAH checkpoint expects six auxiliary adduct features:

```text
log_K_H_ratio
has_K
log_NH4_H_ratio
has_NH4
log_MeOH_H_ratio
has_MeOH
```

The RT checkpoint uses molecular graphs only.

See `../DATA_SCHEMA.md` for the corresponding data columns and feature types.
