# U-Net Training — Furqan

`train_unet.py` trains and selects checkpoints using only the persisted train
and validation splits. It hashes all three split files for provenance, without
parsing or loading the test examples. Each invocation creates a unique
directory under `checkpoints/unet_furqan/runs/`; existing directories and
checkpoint files are never overwritten.

The defaults reproduce the original configuration: base width 16, batch size
16, Adam at 0.001, L1 loss, up to 20 epochs, patience 5, seed 42, and no
augmentation. Example from the repository root (choose a new run name each
time):

```powershell
python -m src.training.unet_furqan.train_unet --run-name unet-baseline-20261204
```

An optional experimental objective is available as
`--loss chroma_weighted_l1`. For normalized targets, it converts a/b back to
physical Lab units with `a_phys = 110 * a_target` and
`b_phys = 110 * b_target`, then computes:

```text
C_gt = sqrt(a_phys^2 + b_phys^2)
w = 1 + 0.5 * min(C_gt / 40, 1)
w_normalized = w / mean(w over batch and spatial dimensions)
loss = mean(w_normalized * abs(prediction - target))
```

The same target-derived spatial weight is broadcast to a and b. Its maximum
raw weight is 1.5, and mean normalization keeps the overall loss scale
comparable. Plain `l1` remains the default and reproduces the baseline
objective. The chroma-weighted loss is experimental, has not yet been used for
training, and does not guarantee that ambiguous colors will be predicted
correctly. To select it in a future, separately approved run:

```powershell
python -m src.training.unet_furqan.train_unet --run-name unet-chroma-weighted-l1 --loss chroma_weighted_l1
```

The run directory contains metadata, per-epoch JSON history, unique
best-validation checkpoint files, and a summary verifying the restored best
checkpoint. For example, evaluate a selected checkpoint on validation with:

```powershell
python -m src.training.unet_furqan.evaluate_unet `
  --checkpoint checkpoints\unet_furqan\runs\unet-baseline-20261204\best_epoch_0001.pt `
  --run-name validation-baseline-20261204
```

Replace the example epoch with the `best_epoch_XXXX.pt` created by training.
The evaluator uses the same validation examples for RF, CNN, and U-Net; it
requires the corrected local baseline checkpoints and writes to a unique
validation result directory. It does not read the test split.

For a small integration smoke test, use the archived epoch-9 checkpoint only
to verify loading, prediction, metrics, and panel generation. Its training
provenance is unverified, so this is not a model-quality comparison:

```powershell
python -m src.training.unet_furqan.evaluate_unet `
  --checkpoint checkpoints\unet_furqan\unet_colorizer_5000_lab_l_epoch9_unverified_20261204.archive.pt `
  --run-name validation-integration-20261204 `
  --max-images 8
```

`--max-images` selects a deterministic subset using seed 42. Omit it for a
full validation-split evaluation.

Optional paired horizontal flips are enabled only with `--horizontal-flip`;
the flag is off by default. See `PROJECT_CONTEXT_REPORT.md` for the audit and
the approval-gated experiment roadmap.
