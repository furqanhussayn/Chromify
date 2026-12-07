# CHROMIFY Project Context Report

Last verified: 2026-12-04. This is a working-tree handoff: the U-Net implementation
exists locally but is not yet committed.

This document summarizes the CHROMIFY repository, completed experiments,
diagnostics, GitHub preparation, and the next recommended work. It is intended
to provide context to another engineering or research assistant.

Current status: the verified U-Net baseline is complete. Phase 4's validation-only
chroma investigation found a contracted output distribution, especially for
high-chroma and several cool/green Lab hue directions. No implementation defect
or test-set access was found. The optional target-chroma-weighted L1 objective
was implemented and tested, then one authorized run was attempted. It stopped
after 15 completed epochs before normal finalization; its saved best checkpoint
was evaluated on validation only. No additional training run was launched.

## 1. Project objective

CHROMIFY is a Python/PyTorch project for colorizing grayscale face portraits.
The pipeline uses:

- CelebA face images
- 128 x 160 pixel portrait outputs
- OpenCV CIELAB color space
- Grayscale/L input to predict LAB a/b chroma channels
- PyTorch for neural models
- Scikit-learn for the Random Forest baseline

Model families include Random Forest, Kazi's lightweight CNN, U-Net, an
autoencoder, and MobileNetV2-based experiments. ResNet is not being pursued in
the current project schedule.

## 2. Dataset and split status

The local dataset is intentionally excluded from GitHub.

- Original CelebA source:
  `C:\Users\icon\Downloads\img_align_celeba\img_align_celeba`
- Local selected dataset:
  `data/raw/`
- Identity annotation:
  `data/annotations/identity_CelebA.txt`
- Selected images: **5,000**
- Existing preserved images: **500**
- Newly selected images: **4,500**
- Selection seed: **20261114**
- Duplicate image hashes in selected set: **0**

Approved identity-disjoint split:

| Split | Images | Identities |
|---|---:|---:|
| Train | 4,000 | 2,799 |
| Validation | 500 | 500 |
| Test | 500 | 500 |

No identity appears in more than one split. The split files remain local and
must not be committed.

## 3. Preprocessing pipeline

The pipeline:

1. Reads raw JPG/JPEG/PNG files recursively.
2. Crops to a 4:5 portrait aspect ratio.
3. Resizes to exactly 128 x 160 using Pillow LANCZOS.
4. Saves lossless PNG-encoded color outputs.
5. Converts the resized RGB image to OpenCV LAB.
6. Saves lossless LAB outputs.
7. Saves the LAB L channel as the grayscale model input.

### LAB convention

OpenCV 8-bit LAB is used:

- L: `0..255`, normalized as `L / 255`
- a: centered with `a - 128`, normalized as `(a - 128) / 110`
- b: centered with `b - 128`, normalized as `(b - 128) / 110`

The helper functions are in:

- `src/preprocessing/image_utils.py`
- `src/preprocess.py`

## 4. Important preprocessing bug and fix

The original pipeline generated grayscale inputs with `RGB2GRAY`, but inference
treated those values as LAB L. This caused a mean grayscale/L difference of
approximately 5.7 intensity levels and approximately 6.67 MAE when reconstructing
RGB with grayscale incorrectly used as LAB L.

The fix:

- Added `lab_l_channel()` in `src/preprocessing/image_utils.py`.
- Changed preprocessing to derive grayscale from the same LAB conversion used
  for targets.
- Regenerated only `data/processed/grayscale/`.
- Preserved all raw, color, and LAB files.

Verification after the fix:

- 5,000 grayscale files checked.
- Exact grayscale/L matches: **5,000/5,000**
- Mismatches: **0**
- Maximum absolute difference: **0**
- Five-image direct-LAB vs extracted-L reconstruction MAE: **0.0**
- Normal 8-bit LAB round-trip MAE: approximately **0.39–0.52**

Existing model checkpoints were not silently treated as corrected-input models;
they were trained before this correction.

## 5. Dataset validation completed

The expanded dataset passed:

- 5,000 raw images
- 5,000 processed color images
- 5,000 processed grayscale images
- 5,000 processed LAB images
- Exact 128 x 160 dimensions
- No missing processed files
- No unreadable processed files
- No duplicate selected hashes
- Identity-disjoint splits
- DataLoader input shape: `[16, 1, 160, 128]`
- DataLoader target shape: `[16, 2, 160, 128]`

Validation utility:

```powershell
python src/utils/validate_expanded_dataset.py
```

## 6. Completed model experiments

### Original 500-image baselines

Random Forest test metrics:

- MAE: **0.05040**
- MSE: **0.006610**
- PSNR: **24.087 dB**
- SSIM: **0.89006**

CNN test metrics:

- MAE: **0.05246**
- MSE: **0.006571**
- PSNR: **23.497 dB**
- SSIM: **0.92160**

### 5,000-image baselines before LAB-L correction

Random Forest:

- Training samples: **600,000**
- Training duration: **562.78 seconds**
- Test MAE: **0.04711**
- Test MSE: **0.005290**
- Test PSNR: **24.403 dB**
- Test SSIM: **0.91926**

CNN:

- Architecture parameters: **38,114**
- Best epoch: **18**
- Best validation loss: **0.067465**
- Test MAE: **0.04582**
- Test MSE: **0.005162**
- Test PSNR: **24.625 dB**
- Test SSIM: **0.93134**

These checkpoints used the old RGB2GRAY-derived input and should not be used
as final corrected-input comparisons.

### Corrected LAB-L Random Forest

The corrected-input Random Forest completed successfully:

- Training samples: **600,000**
- Training duration: **403.62 seconds**
- Validation MAE: **0.04294**
- Validation MSE: **0.004927**
- Validation PSNR: **24.935 dB**
- Validation SSIM: **0.91981**
- Test MAE: **0.04289**
- Test MSE: **0.004981**
- Test PSNR: **24.946 dB**
- Test SSIM: **0.92237**

Checkpoint:

```text
checkpoints/random_forest_colorizer_5000_lab_l.pkl
```

Results:

```text
results/plots/5000_lab_l/random_forest_metrics.json
results/plots/5000_lab_l/random_forest_metrics.png
results/predictions/5000_lab_l/random_forest_test_comparisons.png
```

### Corrected LAB-L CNN

The corrected-input CNN resumed from epoch 3 with the original architecture,
Adam optimizer, L1 loss, batch size, CPU execution, and early stopping settings.
It completed resumed epochs 4–9 and stopped after three non-improving validation
epochs.

- Best epoch: **6**
- Best validation loss: **0.069960**
- Test MAE: **0.04281**
- Test MSE: **0.005006**
- Test PSNR: **24.962 dB**
- Test SSIM: **0.93518**

Checkpoint:

```text
checkpoints/cnn_colorizer_5000_lab_l.pt
```

The corrected CNN experiment is complete. Final evaluation, comparison images,
and chroma diagnostics are stored under the local `results/` directory.

### U-Net baseline and Phase 1 infrastructure

Furqan's model remains a three-stage U-Net in
`src/models/unet_furqan/unet.py`. The existing local checkpoint
`checkpoints/unet_furqan/unet_colorizer_5000_lab_l.pt` records epoch **9** and
validation loss **0.0619766**; its original training configuration and source
revision are unknown. No training or validation experiment was run during the
infrastructure work.

The original checkpoint was archived at
`checkpoints/unet_furqan/unet_colorizer_5000_lab_l_epoch9_unverified_20261204.archive.pt`.
Original and archive are **5,872,971 bytes**, SHA256
`537E42BF4A13C6943D78674FD20AD861F2043A7D7F1C71F8D4487CF77305D329`.
The archive loads with `weights_only=True`; strict state-dict loading succeeds,
and a CPU forward pass produces finite `[2, 2, 160, 128]` output. This verifies
structural loadability, not provenance or colorization quality. Both files must
remain untouched.

Phase 1 infrastructure is now implemented:

- `src/training/unet_furqan/train_unet.py` trains and validates only. It parses
  train/validation names; the test split is read only as bytes to hash it for
  metadata, never parsed into a dataset or evaluated.
- Each run creates a unique directory under
  `checkpoints/unet_furqan/runs/`. Existing run names fail; each improved epoch
  receives a new checkpoint file, published atomically and without overwrite.
  The original fixed-path checkpoint is not used as a training destination.
- Run metadata records Git revision/status, SHA256 for all split files and key
  sources, seed, device/thread count, model parameter count, data normalization,
  optimizer/loss settings, augmentation, and all baseline hyperparameters.
  `training_history.json` is atomically updated after each epoch. A summary
  records the best epoch/loss, restored validation loss, RGB validation metrics,
  and duration.
- After training, the best checkpoint is loaded with `weights_only=True` and
  strict state-dict matching. Its validation loss is recomputed and must match
  the saved best loss; non-finite data, predictions, or losses abort explicitly.
- Baseline defaults are unchanged: base width 16, batch 16, Adam at 0.001,
  L1, 20 epochs maximum, patience 5, seed 42, CPU, and no augmentation.
  Optional CLI settings allow controlled optimizer/loss/width/flip runs.
- Paired horizontal flip is optional and disabled by default. Only a training
  loader can enable it; the same sampled flip is applied to L and both LAB
  chroma targets. Validation/evaluation loaders always disable augmentation.
- `src/training/unet_furqan/evaluate_unet.py` evaluates the selected checkpoint
  on validation only. It compares all 500 identical validation examples with
  RF, CNN, and U-Net, writes shared RGB metrics and chroma diagnostics, and
  creates a deterministic 12-image five-column comparison panel in a unique
  output directory. It does not read the test split.
- `src/models/unet_furqan/shape_sanity.py` checks batch sizes 1 and 16, output
  shape, finiteness, device preservation, and a clear failure for unsupported
  dimensions. CPU thread count is capped at four; data loaders use zero worker
  processes and no pinned memory to fit the stated 8 GB / 4-logical-core host.

Audit conclusions remain: preprocessing derives grayscale from OpenCV LAB L;
the shared dataset uses `L / 255` and `(a,b - 128) / 110`, matching RF/CNN.
Validation grayscale/L equality was exact (max difference 0); one validation
RGB↔LAB round trip had MAE **0.3562/255**. The project size `(H,W)=(160,128)`
aligns with all three factor-2 pools; arbitrary dimensions not divisible by 8
can fail at a skip connection. The base-16 model has **482,466** parameters,
with a `20 x 16 x 128` bottleneck; base 32 has **1,926,466** parameters and
much higher CPU convolution cost. No architecture change is justified before
validation visuals show a problem.

The persisted split files remain unchanged: 4,000/500/500 unique names,
complete identity labels, zero image and identity overlap. SHA256: train
`12BBA6A808536BE1CAB90CB4D4C7CDE6A5A8CB7502DD6CD1348E9EC754CF12B4`, val
`C8C65BA1A72CB583936997AF0758B4537D9E6125E9CEA710F5398355A8718D0A`, test
`734945BD31BE6018E1130781FAE18FE093C71881529B487A7F25AA5ADCBCF780`.

Runtime is PyTorch `2.15.0+cpu`, **4 logical CPU cores**, no CUDA. One training
epoch contains 250 train and 32 validation batches at the baseline batch size;
no full-epoch timing or model training has been performed. The corrected RF
checkpoint is about **326 MB**, so validation comparison loads a significant
baseline artifact; evaluation uses batch size 8 and retains only the selected
visual panel to limit memory.

## 7. Color-collapse diagnosis

Using the pre-correction 5,000-image test split:

| Statistic | Ground truth | Random Forest | CNN |
|---|---:|---:|---:|
| a standard deviation | 10.81 | 4.78 | 5.06 |
| b standard deviation | 14.61 | 6.90 | 7.10 |
| Mean chroma | 16.57 | 12.80 | 12.08 |
| Near-neutral pixels | 25.50% | 23.50% | 29.00% |

Both models collapsed toward conservative average chroma values. Ground-truth
test pixels with chroma above 40 were approximately 5.9%, while both models
produced effectively zero pixels in that range.

Likely causes:

1. The original L-channel mismatch.
2. L1 regression averaging when multiple colors are plausible for the same
   luminance.
3. Limited local/contextual information in the shallow CNN and 5 x 5
   Random Forest features.
4. A warm dataset average, approximately positive a and b, producing a
   brown/sepia bias.

The LAB normalization and reconstruction code itself passed round-trip tests;
the main confirmed pipeline issue was the grayscale/L mismatch.

## 8. Repository and GitHub status

The GitHub repository is:

```text
https://github.com/furqanhussayn/Chromify
```

Current branch:

```text
main
```

Latest commit on `main` and `origin/main`:

```text
2e73e56 Document corrected baseline close-out
```

Local `main` points to the same commit as `origin/main`. The worktree has local
documentation edits and untracked Furqan U-Net implementation files
(`__init__.py`, `unet.py`, `shape_sanity.py`, `train_unet.py`,
`evaluate_unet.py`, and `test_infrastructure.py`); do not assume these changes
are committed or pushed.

GitHub excludes:

- `data/raw/`
- `data/processed/`
- `data/annotations/`
- `data/splits/`
- `data/expansion_preview/`
- `checkpoints/`
- `results/`
- Model files such as `.pt`, `.pkl`, `.onnx`, `.h5`, and `.weights`
- Images, logs, caches, virtual environments, and environment files

Tracked repository content includes source code, documentation, configuration,
and requirements. No dataset, checkpoint, generated result, or secret-like
path is tracked.

## 9. Architecture-first collaboration structure

Visible source directories now include:

```text
src/
├── models/
│   ├── baselines/
│   ├── cnn_kazi/
│   ├── unet_furqan/
│   ├── autoencoder_yasir/
│   └── mobilenetv2_huzaifa/
└── training/
    ├── cnn_kazi/
    ├── unet_furqan/
    ├── autoencoder_yasir/
    └── mobilenetv2_huzaifa/
```

CNN model and training code are grouped under Kazi's folders. ResNet placeholder
folders were removed. Shared Random Forest workflows remain directly under
`src/training/`.

Checkpoint and result architecture directories should remain local-only unless
the team later chooses to publish metadata-only documentation files.

## 10. Important source files

- `config.py`: centralized paths and hyperparameters
- `src/preprocess.py`: raw-image preprocessing
- `src/preprocessing/image_utils.py`: RGB, LAB, normalization, and reconstruction
- `src/dataset.py`: identity splitting and PyTorch Dataset
- `src/models/random_forest.py`: Random Forest baseline
- `src/models/cnn_kazi/cnn.py`: lightweight CNN
- `src/training/train_random_forest.py`: RF training/evaluation workflow
- `src/training/cnn_kazi/train_cnn.py`: CNN training/evaluation workflow
- `src/utils/evaluation.py`: shared RGB metrics
- `src/utils/plan_dataset_expansion.py`: preview-only 5,000-image planner
- `src/utils/execute_dataset_expansion.py`: approved expansion executor
- `src/utils/validate_expanded_dataset.py`: expanded dataset validator
- `data/README.md`: local dataset setup and Git exclusion policy
- `src/models/unet_furqan/unet.py`: current Furqan U-Net model (untracked)
- `src/models/unet_furqan/shape_sanity.py`: model output shape check (untracked)
- `src/training/unet_furqan/train_unet.py`: safe train/validation workflow (untracked)
- `src/training/unet_furqan/evaluate_unet.py`: validation-only comparison (untracked)
- `src/training/unet_furqan/test_infrastructure.py`: synthetic safety tests (untracked)

## 11. Furqan's U-Net success plan

Goal: establish a reproducible U-Net result on the corrected LAB-L input and
the existing identity-disjoint split, then improve visual colorization without
test-set leakage. Do not promise vivid or semantically exact colors: grayscale
does not uniquely determine color, and pixelwise regression tends to average
ambiguous color choices.

### Phase 0 — Protect the baseline and verify the data

1. Keep the corrected RF/CNN checkpoints, their metrics, and the identity split
   files unchanged. Never regenerate `data/splits/` for this comparison.
2. The epoch-9 checkpoint is already archived and SHA256-verified above. Keep
   both files. Training now writes only to a newly created run-specific path.
3. The 5,000-image split counts and identity separation were verified above.
   Never rewrite the split files.
4. Shape checks pass for `[N, 1, 160, 128]` to `[N, 2, 160, 128]`.

### Phase 1 — Completed safety infrastructure

Completed in `train_unet.py`, `evaluate_unet.py`, `dataset.py`, and
`shape_sanity.py`: isolated runs/checkpoints, atomic saves, provenance hashes,
finite-loss checks, restricted Torch loading, validation-only evaluation,
off-by-default paired flips, and shape/device checks. Nine focused
`unittest` cases pass, along with CLI/import checks and a synthetic
forward/backward test. The RF/CNN implementation files were not changed.

No changes are indicated for `config.py`, shared LAB normalization/reconstruction,
shared RGB metrics, or RF/CNN implementations. No model or dataset dependency
needs to be added.

### Phase 2 — Real-data validation integration (completed)

The evaluator was inspected and extended with `--max-images` so integration
checks can use a deterministic subset without running all 500 validation
examples. It still reads `read_split("val")` only; no test image or test metric
was accessed. The selected eight examples were the same for RF, CNN, and U-Net:

```text
002566.jpg, 019282.jpg, 025990.jpg, 045334.jpg,
052127.jpg, 057115.jpg, 132954.jpg, 151180.jpg
```

The corrected grayscale input was compared with the L channel stored in the
LAB image for all eight examples; all matched exactly. The evaluator loaded the
existing RF and CNN checkpoints and the archived epoch-9 U-Net checkpoint. The
U-Net and CNN Torch checkpoints use `weights_only=True`; RF uses the existing
pickle-based loader and therefore must remain a trusted local artifact. The
archived U-Net has unverified training provenance and was used only to exercise
integration.
All model outputs had the expected 160 x 128 x 2 LAB a/b shape, were finite,
and reconstructed to valid 160 x 128 RGB predictions. The shared RGB metric
outputs and chroma diagnostics were all finite.

Artifacts are local and ignored by Git:

```text
results/predictions/5000_lab_l/unet_furqan/validation/
  phase2-integration-20261204-0340/
    validation_comparisons.png
    validation_metrics.json
    run_metadata.json
```

The comparison image is an RGB PNG, 800 x 1792 pixels, with eight rows and
columns for original, grayscale, RF, CNN, and U-Net. The selected names and
subset seed are recorded in the JSON artifacts. The panel was visually
reviewed; this small convenience sample does not support generalization or
final model-quality claims.

| Model | RGB MAE | RGB MSE | PSNR | SSIM |
|---|---:|---:|---:|---:|
| Random Forest | 0.05844 | 0.009223 | 23.376 | 0.91533 |
| CNN | 0.05706 | 0.008999 | 23.542 | 0.92977 |
| Archived U-Net | 0.04790 | 0.006789 | 24.742 | 0.94691 |

These are only eight validation images and the U-Net checkpoint is
provenance-unverified; do not treat the table as a fair or final comparison.
Ground-truth mean chroma on this subset was 18.95, with 17.15% near-neutral
pixels and 2.28% above chroma 40. U-Net output mean chroma was 12.31 and its
near-neutral fraction was 36.13%; all three predictions had 0% of pixels above
chroma 40. These diagnostics indicate conservative color predictions, not a
reason to increase saturation blindly.

Visual observations from this panel:

- RF and CNN often appear warm/sepia and similar to each other. U-Net is
  generally less strongly colored, but still warm on several portraits.
- The predicted skin is often pale/beige and does not consistently match the
  reference hue. The U-Net is especially neutral on one cool-toned portrait.
- Fine hair color is plausible in some rows but tends toward simplified brown
  or blonde estimates; ambiguous clothing/background hues are not reliably
  recovered.
- Red and cyan/blue background colors are muted or lost across the models.
  Dark clothing and broad facial structure are preserved better than exact
  color boundaries.
- Edges look soft at this panel size. No clear checkerboard pattern was
  observed in these eight outputs.

Evaluator issues fixed during this phase: the original CLI could only run the
full validation split, so it lacked a bounded integration mode; and it did not
explicitly reject non-finite or incorrectly shaped RF predictions/reconstructions
or non-finite per-image metrics. The new deterministic `--max-images` mode and
runtime guards address those gaps. RF behavior and the RF/CNN model files were
not changed.

An isolated RF timing pilot predicted the same eight validation images in
1.90 seconds total (about 0.24 seconds/image); loading the 326 MB RF checkpoint
took 0.72 seconds. Its process working set peaked at approximately 913 MB
(about 601 MB after RF load, including the Python/PyTorch runtime). Linear
extrapolation gives roughly 2 minutes for RF inference on 500 images. The
combined 8-image evaluation took 18.2 seconds including process startup and
checkpoint loading; budget approximately 3–5 minutes for a full 500-image
validation evaluation. Memory use should remain near 1 GB because batches are
bounded and only panel predictions are retained. The full evaluation had not
run at Phase 2 closeout; the complete 500-image baseline validation evaluation
is recorded in Phase 3 below.

### Phase 3 — Verified U-Net baseline (completed 2026-12-04)

The approved baseline was trained once with the following unchanged settings:

| Setting | Value |
|---|---|
| Architecture | `ColorizationUNet`, base channels 16 |
| Trainable parameters | 482,466 |
| Training examples | Existing train split, 4,000 |
| Validation examples | Existing validation split, 500 |
| Batch size | 16 |
| Optimizer | Adam, learning rate 0.001, weight decay 0 |
| Loss | L1 |
| Epoch limit / patience | 20 / 5 |
| Seed | 42 |
| Horizontal flip | Disabled |
| Device | CPU, PyTorch 2.15.0+cpu, 4 Torch threads |

Exact command used:

```powershell
python -m src.training.unet_furqan.train_unet --run-name unet-baseline-20261204 --base-channels 16 --batch-size 16 --optimizer adam --learning-rate 0.001 --loss l1 --epochs 20 --patience 5 --seed 42
```

The run started at **2026-12-04 11:55:28 +05:00** with 2,359 MB available RAM
and 43.59 GB free disk. The initial preflight was paused when available memory
was under 1 GB; it resumed only after memory recovered to about 2.49 GB. No
other Python training process was present at launch. CPU-only PyTorch and the
requested configuration were reverified at launch.

The run completed normally after **15 of 20 epochs**. Early stopping triggered
after five consecutive epochs without beating epoch 10's best validation loss.
The trainer recorded **9,464.01 seconds (2 h 37 min 44 s)** for training and
best-checkpoint verification:

- Best epoch: **10**
- Best / restored validation L1: **0.06180858397483826**
- Checkpoint: `checkpoints/unet_furqan/runs/unet-baseline-20261204/best_epoch_0010.pt`
- Size: **5,874,419 bytes**
- SHA256: `DF68F2AD03EAF7725ED20C529A31C874C4672952AB6558910939BC7C700E40CC`

The restricted `weights_only=True` loader reconstructed the recorded base-16
architecture. Inference checks passed for batches 1 and 16 with finite outputs
of shape `[B, 2, 160, 128]`. Run metadata records the Git revision, source and
split hashes, hyperparameters, device, model shape, and train/validation
counts. The training utility hashes the test split file for provenance but
does not parse or load test examples; no test metrics were evaluated or
reported.

#### Per-epoch training history

| Epoch | Train L1 | Validation L1 |
|---:|---:|---:|
| 1 | 0.075751 | 0.068138 |
| 2 | 0.065493 | 0.066563 |
| 3 | 0.064454 | 0.064895 |
| 4 | 0.063416 | 0.063584 |
| 5 | 0.062947 | 0.065092 |
| 6 | 0.063008 | 0.062815 |
| 7 | 0.062339 | 0.063233 |
| 8 | 0.062190 | 0.062021 |
| 9 | 0.061919 | 0.062267 |
| 10 | 0.061477 | **0.061809** |
| 11 | 0.061207 | 0.062692 |
| 12 | 0.061038 | 0.062135 |
| 13 | 0.060841 | 0.063250 |
| 14 | 0.060698 | 0.062248 |
| 15 | 0.060485 | 0.061950 |

All epochs produced finite losses. Best checkpoints were retained at each
improving epoch; the complete history and summary remain in the run directory.
`resource_monitor.csv` contains 5-minute process-memory samples: sampled peak
working set was **790.5 MB**, and sampled available system memory stayed at or
above **1,234 MB**. No monotonic memory growth or training error was observed.

#### Full validation comparison

The full evaluator used all **500 persisted validation images**, with the same
image names for RF, CNN, and U-Net. It completed successfully in **176 seconds**
and wrote a 12-example comparison panel (panel seed 42), a metrics JSON, and
run metadata under:

```text
results/predictions/5000_lab_l/unet_furqan/validation/
  unet-baseline-full-validation-20261204/
    validation_comparisons.png
    validation_metrics.json
    run_metadata.json
```

All predictions, reconstructed RGB images, and reported metrics were finite.
U-Net metrics in the standalone evaluation exactly match the trainer's
restored-checkpoint validation metrics.

| Model | RGB MAE | RGB MSE | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| Random Forest | 0.042945 | 0.004927 | 24.935 | 0.91981 |
| CNN | 0.043058 | 0.004953 | 24.910 | 0.93298 |
| U-Net baseline | **0.037863** | **0.004292** | **26.039** | **0.94342** |

These are validation metrics, not test results. U-Net has lower RGB MAE/MSE
and higher PSNR/SSIM than RF/CNN in this shared validation run, but this alone
does not establish the visually best model.

| Chroma diagnostic | Ground truth | Random Forest | CNN | U-Net |
|---|---:|---:|---:|---:|
| a-channel standard deviation | 10.759 | 5.085 | 4.468 | 6.546 |
| b-channel standard deviation | 14.589 | 6.997 | 6.450 | 8.985 |
| Mean chroma | 16.884 | 12.672 | 11.528 | 12.042 |
| Near-neutral pixels (< 5) | 25.479% | 25.150% | 28.837% | 38.832% |
| Pixels with chroma > 40 | 5.874% | 0.0001% | 0.000% | 0.000% |

#### Visual review and interpretation

The full panel is at the path above. U-Net predictions preserve broad facial
structure and often appear less strongly sepia than RF/CNN, but they remain
conservative and too neutral overall. U-Net a/b variability exceeds RF/CNN,
yet both channel standard deviations and mean chroma remain below ground
truth; 38.83% of U-Net pixels are near-neutral versus 25.48% in ground truth,
and no U-Net pixels exceed chroma 40.

- Skin tones are often plausible but tend toward pale beige or muted warm
  hues; some portraits lose the reference's stronger red/brown skin tones.
- Hair color is generally plausible at a broad level, but texture and fine
  color variation are soft. Blonde and brown estimates are simplified.
- Dark clothing is retained, but garment and accessory colors are often
  neutralized rather than diversified.
- Saturated red, blue, and cyan backgrounds are frequently lost or shifted
  toward gray, beige, or brown. This remains a clear semantic color-collapse
  weakness.
- Facial edges and details are somewhat softened. No obvious checkerboard
  artifacts were visible in the 12-image panel.

Pixel metrics favor U-Net in this validation comparison, but chroma
diagnostics and visual inspection show that realistic color diversity has not
been solved. Do not tune on test data or treat lower MAE/PSNR as sufficient
visual success. No architecture, loss, hyperparameter changes, or further
experiments were started after this baseline.

The archived epoch-9 checkpoint and RF/CNN checkpoints remain unchanged; train
and validation split hashes still match their pre-run values. No deviations
from the requested baseline configuration occurred. The final test comparison
remains a separate, approval-gated step.

### Phase 4 — Chroma collapse investigation (completed 2026-12-04)

This was an investigation only. No training was started, no checkpoint or split
was modified, and no test images or metrics were accessed. The analysis used
the 500 persisted validation names and the verified epoch-10 baseline
checkpoint. Each reference/prediction statistic uses the same 10,240,000
validation pixel locations.

#### Implementation audit

| Area | Confirmed behavior | Finding |
|---|---|---|
| U-Net output | Final layer is a linear `Conv2d(..., 2, kernel_size=1)` with no sigmoid/tanh or output clamp. | The architecture does not impose a low-chroma output ceiling. |
| Target normalization | LAB a/b bytes are centered by 128 and divided by 110; model outputs use that same normalized scale. | Ground truth and predictions convert back to physical a/b units by multiplying by 110. |
| LAB storage | Preprocessing encodes the OpenCV RGB-to-Lab array as PNG; the dataset reads it with OpenCV and applies the shared normalization. | A validation sample round-trip (`000111.jpg`) matched recomputed RGB-to-Lab exactly, with max channel difference 0. |
| Loss | Baseline uses mean `nn.L1Loss` on normalized a/b, with equal weighting for both channels and every pixel. | No explicit chroma penalty or magnitude-dependent weight exists. |
| RGB reconstruction | `lab_to_rgb` clips L/a/b to representable 8-bit ranges at conversion time. | No baseline validation prediction exceeded physical a/b bounds [-128, 127], so this clipping did not suppress this run's chroma. |
| Chroma evaluation | Both reference targets and raw U-Net predictions are converted to physical a/b units and use `sqrt(a²+b²)`, population standard deviations, `<5` neutral and `>40` high-chroma thresholds. | The calculation is consistent and uses the same images and pixel locations. |

No implementation bug was found in the baseline output range, LAB scaling,
reconstruction, or evaluator chroma calculations. The validation distribution
below was measured before RGB reconstruction; because no output channel crossed
the representable LAB limits, reconstruction clipping cannot explain the
observed collapse.

#### Validation chroma distributions

Chroma is `sqrt(a²+b²)` in physical OpenCV Lab units. Percentages use strict
`>` thresholds; standard deviations use population (`ddof=0`) statistics.

| Statistic | Ground truth | U-Net |
|---|---:|---:|
| Mean a | 7.270 | 6.825 |
| a standard deviation | 10.759 | 6.546 |
| Mean b | 9.860 | 9.265 |
| b standard deviation | 14.589 | 8.985 |
| Mean chroma | 16.884 | 12.042 |
| Median chroma | 14.213 | 8.595 |
| 90th percentile chroma | 35.511 | 28.113 |
| 95th percentile chroma | 41.400 | 30.081 |
| 99th percentile chroma | 57.489 | 32.358 |
| Pixels with chroma > 5 | 74.111% | 61.168% |
| Pixels with chroma > 10 | 59.707% | 46.536% |
| Pixels with chroma > 20 | 37.742% | 29.192% |
| Pixels with chroma > 30 | 17.945% | 5.195% |
| Pixels with chroma > 40 | 5.874% | 0.000% |
| Pixels with chroma > 60 | 0.810% | 0.000% |

The a/b histograms (`ab_histograms.png` and `ab_histograms.csv` in the
diagnostic directory) show narrower predicted distributions, particularly in
the tails. This is not a uniform scale-down: reference pixels with chroma below
5 average 2.01, while their predictions average 3.19, indicating some color
leakage into near-neutral pixels. Conversely, all reference pixels with chroma
at least 40 are underpredicted in magnitude; that group averages 49.64 versus
16.95 predicted, and none of its predictions exceed chroma 40.

#### Brightness- and reference-color-conditioned results

Brightness uses descriptive input LAB-L byte ranges, not semantic classes.
The ratio column is the ratio of group means, not an average of pixelwise
ratios.

| Input L group | Pixel count | GT mean chroma | U-Net mean chroma | Ratio of means | GT pixels >40 | U-Net pixels >40 | Predicted chroma below GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dark [0, 85) | 3,788,652 | 11.30 | 7.68 | 0.679 | 2.92% | 0.00% | 62.59% |
| Mid [85, 170) | 3,441,252 | 24.34 | 19.18 | 0.788 | 10.62% | 0.00% | 60.07% |
| Bright [170, 256) | 3,010,096 | 15.38 | 9.38 | 0.610 | 4.17% | 0.00% | 72.54% |

Chroma is suppressed in every brightness group. The largest absolute a/b and
chroma errors occur in mid-brightness pixels, where reference chroma is highest.
Bright pixels have the largest relative reduction and the weakest mean
reference/prediction direction cosine (0.521 for reference chroma >=5).

| Ground-truth chroma bin | Pixels | GT mean chroma | U-Net mean chroma | Ratio of means | Pixels predicted below GT | Share of validation L1 |
|---|---:|---:|---:|---:|---:|---:|
| [0, 5) | 2,518,456 | 2.01 | 3.19 | 1.590 | 44.21% | 8.67% |
| [5, 10) | 1,558,716 | 7.18 | 6.79 | 0.945 | 63.86% | 11.56% |
| [10, 20) | 2,274,565 | 14.74 | 12.91 | 0.876 | 59.43% | 21.96% |
| [20, 40) | 3,282,403 | 28.35 | 19.82 | 0.699 | 77.85% | 38.38% |
| [40, infinity) | 605,860 | 49.64 | 16.95 | 0.341 | 100.00% | 19.42% |

The upper tail is the clearest measured failure: the 5.91% of pixels with
reference chroma >=40 have their mean magnitude reduced to about 34% of
reference, and the 99th percentile prediction (32.36) is below the reference
95th percentile (41.40).

Hue-sector summaries use `atan2(b,a)` in 45-degree Lab-coordinate sectors and
only reference pixels with chroma >=5. They are color-coordinate diagnostics,
not skin/background/clothing labels.

| Reference Lab hue angle | Pixels | GT mean chroma | U-Net mean chroma | Mean direction cosine |
|---|---:|---:|---:|---:|
| [-180, -135) | 141,089 | 12.38 | 4.93 | -0.185 |
| [-135, -90) | 339,282 | 14.83 | 4.94 | -0.352 |
| [-90, -45) | 536,466 | 18.26 | 6.22 | -0.205 |
| [-45, 0) | 200,493 | 14.16 | 7.81 | 0.257 |
| [0, 45) | 1,521,184 | 22.48 | 15.93 | 0.883 |
| [45, 90) | 4,165,153 | 23.88 | 18.73 | 0.892 |
| [90, 135) | 653,305 | 19.08 | 7.11 | 0.321 |
| [135, 180] | 164,572 | 13.89 | 6.78 | -0.141 |

The two positive-a/positive-b sectors dominate the validation pixels and have
the strongest directional agreement. Several negative-b and negative-a
sectors are shrunk and sometimes point in the wrong direction, often toward
positive a/b. This supports a warm-color prior and loss of some cool/green
directions, but does not establish which semantic objects contain those
colors.

No reliable face-parsing or semantic segmentation masks were found in the
project code, so skin, hair, background, and clothing were not assigned masks.
The existing fixed 12-image panel visually shows saturated blue/cyan/red
backgrounds becoming muted or nearly neutral in several examples; this is
illustrative only and is not a semantic or generalization estimate.

#### Comparison with existing validation baselines

| Model | RGB MAE | RGB MSE | PSNR | SSIM | a std | b std | Mean chroma | Near-neutral <5 | Chroma >40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth | — | — | — | — | 10.759 | 14.589 | 16.884 | 25.479% | 5.874% |
| Random Forest | 0.042945 | 0.004927 | 24.935 | 0.91981 | 5.085 | 6.997 | 12.672 | 25.150% | 0.0001% |
| CNN | 0.043058 | 0.004953 | 24.910 | 0.93298 | 4.468 | 6.450 | 11.528 | 28.837% | 0.000% |
| U-Net | **0.037863** | **0.004292** | **26.039** | **0.94342** | 6.546 | 8.985 | 12.042 | 38.832% | 0.000% |

U-Net has higher a/b variability than RF/CNN and mean chroma between theirs,
but its mean chroma is below RF's, its near-neutral fraction is worse than
both, and it has no >40 chroma pixels. It is therefore not a general chroma
distribution win. Its RGB metrics can still improve because those image-level
metrics aggregate errors over all RGB pixels, while high-chroma pixels are a
small fraction of the split; spatially better estimates on common colors can
lower RGB errors without reproducing the rare-color tail. This is a plausible
interpretation, not an isolated causal result.

#### Cause assessment and loss candidates

**Confirmed evidence:** the output range is unbounded, normalization matches,
and no prediction was clipped by the LAB conversion. The output distribution
is narrower than the target, neutral-ish pixels receive some extra chroma,
high-chroma targets are strongly suppressed, and several cool/green Lab
directions are less accurately recovered.

**Likely but unproven explanation:** grayscale L does not uniquely determine
color; under ambiguous targets, pointwise L1 favors conditional channel
medians, which can lie closer to neutral or a frequent warm color than another
plausible color. Dataset priors and model capacity may also contribute. The
high-chroma tail is not negligible in the observed validation loss: pixels
with reference chroma >=40 are 5.92% of pixels but account for 19.42% of
validation L1, with mean normalized L1 per pixel about 0.203. Thus the collapse
persists despite large errors and loss contribution in that tail; chroma
weighting is an ablation to test, not a proven correction for simple pixel
imbalance. This analysis cannot isolate loss, architecture, and training
distribution effects.

| Rank | Candidate | Target problem / possible gain | Main risks and fair validation |
|---:|---|---|---|
| 1 | Bounded target-chroma-weighted L1 | Directly increases the contribution of the measured high-chroma tail while retaining pixelwise color direction. | Can overemphasize noisy/saturated labels and reduce common-color or RGB quality. Cap weights and normalize their mean; evaluate the same full validation split, RGB metrics, target-chroma bins, and fixed panel. |
| 2 | Hue-frequency-aware weighting | Could address underrepresented Lab directions and reduce the measured warm-direction bias. | Depends on stable hue-frequency estimates; can amplify rare label noise and invent colors. More complex than needed for the first ablation. |
| 3 | L1 plus a chroma-distribution penalty | Could widen the predicted marginal chroma distribution and recover a tail. | Global distribution matching can place colors on the wrong objects or increase chroma without improving reference agreement; risk of oversaturation. |
| 4 | Separate a/b channel weights | Could address unequal a/b errors in specific groups. | Changes hue balance globally and does not directly target rare high-chroma pixels; not justified as the first change. |

**Recommended next controlled experiment:** use the opt-in loss variant
implemented in Phase 5, leaving architecture, optimizer, seed, batch size,
epoch limit, and splits unchanged. Use
`w = 1 + 0.5 * min(C_gt / 40, 1)`, where `C_gt = sqrt(a_gt²+b_gt²)` in physical
Lab units; compute `mean(w * abs(pred-target)) / mean(w)` with the same weight
applied to both normalized channels. This caps per-pixel emphasis at 1.5 and
keeps overall loss scale comparable. Compare against the frozen baseline on
the same 500 validation images. Require no material RGB regression, reduced
error in the >=20 and >=40 target-chroma bins, and a visually improved fixed
panel without excessive chroma or color-direction errors. This tests whether
the long-tail weighting hypothesis helps; it will not by itself resolve
intrinsic color ambiguity.

Diagnostic artifacts are in
`results/diagnostics/chroma-collapse-20261204/`. Use
`distribution_summary.json`, `ab_histograms.png`, `brightness_groups.csv`,
`ground_truth_chroma_strata.csv`, `ground_truth_hue_sectors.csv`,
`group_chroma_response.csv`, `validation_l1_by_gt_chroma.csv`,
`diagnostic_manifest.json`, and `diagnostic_addendum.json`. Group ratios in
`group_chroma_response.csv` are explicitly ratios of group means; do not
interpret them as mean pixelwise ratios. The initial summary's optional
pixelwise-ratio field was not populated by the accumulator and is not used in
the conclusions.

### Phase 5 — Chroma-weighted L1 implementation (prepared; training not started)

Added `ChromaWeightedL1Loss` and `make_criterion()` in
`src/training/unet_furqan/train_unet.py`. The loss is available only through
the explicit `--loss chroma_weighted_l1` option. Existing `--loss l1` remains
the default and still constructs PyTorch's unchanged `nn.L1Loss`; the existing
`smooth_l1` option is also preserved.

For target tensor `[B, 2, H, W]`, normalized Lab channels are converted to
physical units and weights are computed exclusively from the target:

```text
C_gt = norm(110 * target_ab, dim=channel)
w = 1 + 0.5 * clamp(C_gt / 40, max=1)
w_normalized = w / mean(w over B, H, W)
loss = mean(w_normalized * abs(prediction - target))
```

The weight tensor has shape `[B, 1, H, W]`, so the identical spatial weight
broadcasts to both a and b. Its raw range is [1, 1.5], making the denominator
strictly positive. Weight computation stays on the tensors' device and does
not detach or otherwise block gradients through predictions. Shape, device,
and floating-point checks fail clearly. This loss remains experimental; the
one authorized run and its validation results are documented in Phase 6 below.

Focused coverage is in
`src/training/unet_furqan/test_chroma_weighted_loss.py`. It checks the raw
formula at target chroma 0, 20, 40, and above 40, normalized mean weights,
shared a/b pixel weights, finite loss and gradients, gradient flow, shape and
dtype errors, determinism, explicit CLI selection, and unchanged default L1.
The training run command for a future approved experiment is documented in
`src/training/unet_furqan/README.md`; no run directory or checkpoint was
created for this change.

Verification completed without training or dataset access:

- `python -m unittest src.training.unet_furqan.test_chroma_weighted_loss src.training.unet_furqan.test_infrastructure` — 16 tests passed.
- `python -m src.models.unet_furqan.shape_sanity` — batch sizes 1 and 16 passed on CPU.
- `python -m src.training.unet_furqan.train_unet --help` — lists `chroma_weighted_l1` and retains `l1` as the default.
- `python -m py_compile` on the trainer and both U-Net test modules — passed.
- `git diff --check` — passed.

The protected baseline checkpoint SHA256 remains
`DF68F2AD03EAF7725ED20C529A31C874C4672952AB6558910939BC7C700E40CC`.
At the end of Phase 5, no training process had been started; Phase 6 records
the subsequent authorized run. RF/CNN, preprocessing, and split files were
not changed, and no test data was accessed.

### Phase 6 — Authorized weighted-L1 experiment (incomplete; validation evaluated)

The explicitly authorized single run used:

```text
run name: unet-chroma-weighted-20261204
base channels: 16
batch size: 16
optimizer: Adam, learning rate 0.001
loss: chroma_weighted_l1
maximum epochs / patience: 20 / 5
seed: 42
horizontal flip: disabled
device: CPU
```

The first preflight stopped at 1,713 MB available RAM. A subsequent preflight
passed with 2,932 MB RAM, 43.77 GB free disk, no other training process, a
nonexistent run directory, and the expected baseline and split hashes. CLI
configuration accepted the experimental loss with flips disabled.

The trainer persisted **15 epochs**, then its tool execution was interrupted
before normal run finalization. Inspection found no active training process,
no `summary.json`, and no trainer-reported duration. Do not treat this as a
normally completed 20-epoch/early-stopped run, and do not silently restart it.
The best checkpoint saved by validation selection is epoch 14:

- Best epoch: **14**
- Best validation loss under the weighted objective: **0.0664827573**
- Checkpoint: `checkpoints/unet_furqan/runs/unet-chroma-weighted-20261204/best_epoch_0014.pt`
- Size: **5,874,419 bytes**
- SHA256: `76B677C8817C8699696333AA544B876B8E08E71EE1F59BC2EF5553503591A91D`
- Elapsed from run metadata creation to the final training-process resource
  sample: **2 h 48 min 10 s**. Exact trainer runtime is unavailable because
  finalization did not complete.
- Sampled training-process peak working set: **795.4 MB**; peak private
  memory: **1,080.9 MB**; minimum sampled available system RAM: **1,513.9 MB**.
  No non-finite loss is present in the persisted 15-epoch history. The sampled
  memory figure does not prove memory availability between samples.

| Epoch | Train weighted L1 | Validation weighted L1 |
|---:|---:|---:|
| 1 | 0.080572 | 0.072311 |
| 2 | 0.070678 | 0.069051 |
| 3 | 0.069777 | 0.069188 |
| 4 | 0.068699 | 0.068698 |
| 5 | 0.068262 | 0.067673 |
| 6 | 0.067910 | 0.067658 |
| 7 | 0.067490 | 0.067991 |
| 8 | 0.067468 | 0.067370 |
| 9 | 0.067139 | 0.066829 |
| 10 | 0.066602 | 0.066674 |
| 11 | 0.066457 | 0.067635 |
| 12 | 0.066239 | 0.066777 |
| 13 | 0.066086 | 0.067410 |
| 14 | 0.065882 | **0.066483** |
| 15 | 0.065663 | 0.066901 |

#### Full validation comparison

The saved epoch-14 checkpoint loaded through the restricted `weights_only=True`
path and produced finite `[1, 2, 160, 128]` output. The evaluator completed on
all 500 persisted validation images, using the same examples for RF, CNN, and
the weighted U-Net. The separate paired-chroma analysis also compared the
frozen baseline epoch 10 and weighted epoch 14 at the same 10,240,000 pixel
locations. No test split or test image was accessed.

| Model | RGB MAE | RGB MSE | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| Random Forest | 0.042945 | 0.004927 | 24.93495 | 0.919813 |
| CNN | 0.043058 | 0.004953 | 24.91036 | 0.932981 |
| Baseline U-Net, epoch 10 | **0.037863** | 0.004292 | **26.03850** | **0.943420** |
| Weighted U-Net, epoch 14 | 0.038133 | **0.004292** | 26.02025 | 0.938460 |

Compared with baseline U-Net, the weighted checkpoint has slightly worse RGB
MAE, PSNR, and SSIM; MSE is effectively unchanged (about 1.7e-7 lower). The
best weighted validation loss is for a different objective and must not be
compared numerically with the baseline's ordinary L1 validation loss.

| Chroma diagnostic | Ground truth | Baseline U-Net | Weighted U-Net |
|---|---:|---:|---:|
| a standard deviation | 10.759 | 6.546 | 6.094 |
| b standard deviation | 14.589 | 8.985 | 8.599 |
| Mean chroma | 16.884 | 12.042 | 12.155 |
| Median chroma | 14.213 | 8.595 | 9.380 |
| 90th percentile chroma | 35.511 | 28.113 | 26.938 |
| 95th percentile chroma | 41.400 | 30.081 | 28.696 |
| 99th percentile chroma | 57.489 | 32.358 | 30.821 |
| Near-neutral pixels (<5) | 25.479% | 38.832% | 36.199% |
| Pixels with chroma >30 | 17.945% | 5.195% | 2.110% |
| Pixels with chroma >40 | 5.874% | 0.000% | 0.000928% |
| Pixels with chroma >60 | 0.810% | 0.000% | 0.000% |

The slight rise in mean/median chroma and lower near-neutral percentage do not
translate to tail recovery: weighted 90th–99th percentile chroma is lower than
baseline, and >30 coverage is reduced. The weighted model produced about 95
pixels above chroma 40 out of 10.24 million, versus none for baseline, but
most are not sufficient evidence of correct recovery of reference colors.

| Ground-truth chroma bin | Baseline mean predicted chroma | Weighted mean predicted chroma | Baseline normalized L1 | Weighted normalized L1 |
|---|---:|---:|---:|---:|
| [0, 5) | 3.294 | 3.388 | 0.022332 | 0.023773 |
| [5, 10) | 6.900 | 7.171 | 0.047626 | 0.048996 |
| [10, 20) | 13.018 | 13.110 | 0.061206 | 0.060589 |
| [20, 40) | 19.830 | 19.819 | 0.074178 | 0.073753 |
| [40, infinity) | 16.904 | 17.454 | 0.203552 | 0.204149 |

For reference chroma >=40, both models underpredict every pixel relative to
its reference magnitude. The weighted model slightly raises mean predicted
chroma in that group but has slightly higher normalized a/b L1 there. It
slightly improves normalized L1 in the 10–20 and 20–40 bins, while worsening
the 0–10 bins. This is a mixed trade-off, not a successful high-chroma recovery.

Visual review of the fixed 12-image panels shows no clear, material color
diversity improvement over baseline. The weighted outputs remain conservative;
saturated backgrounds are still muted, and the overall appearance is very
similar. The full panel is a small illustrative sample, not a separate
generalization claim.

#### Outcome, interruptions, and integrity

The experiment does **not** establish that the proposed weighting solves
chroma collapse. It marginally raises mean chroma and lowers the near-neutral
fraction, but worsens some RGB metrics and the highest predicted chroma
percentiles, and does not reduce error in the >=40 target-chroma bin. Because
the run ended after 15 epochs without trainer finalization, it is also
incomplete relative to its 20-epoch/patience configuration. No additional run
was started.

The execution tool reported an interruption; after that, the process was no
longer present, the history ended at epoch 15, and no completion summary was
written. The exact operating-system/process exit cause is unavailable. The
saved best checkpoint was nevertheless loadable and was used for the requested
full validation comparison. No non-finite losses were observed in saved
history; no other training warnings were recorded.

Afterward, hashes remained unchanged:

- Baseline checkpoint:
  `DF68F2AD03EAF7725ED20C529A31C874C4672952AB6558910939BC7C700E40CC`
- Train split:
  `12BBA6A808536BE1CAB90CB4D4C7CDE6A5A8CB7502DD6CD1348E9EC754CF12B4`
- Validation split:
  `C8C65BA1A72CB583936997AF0758B4537D9E6125E9CEA710F5398355A8718D0A`

Validation artifacts are under
`results/predictions/5000_lab_l/unet_furqan/validation/unet-chroma-weighted-full-validation-20261204/`:

- `validation_metrics.json`
- `validation_comparisons.png`
- `run_metadata.json`
- `paired_chroma_analysis.json`
- `paired_chroma_bins.csv`

The incomplete training run's `run_metadata.json`, `training_history.json`,
epoch checkpoints, and `resource_monitor.csv` are preserved under
`checkpoints/unet_furqan/runs/unet-chroma-weighted-20261204/`.

### Phase 7 — Define success criteria

For the eventual final comparison, evaluate the frozen U-Net, corrected RF,
and CNN on the same test images using the existing shared RGB metric
implementation:

- RGB MAE, MSE, PSNR, and SSIM.
- a/b standard deviations, mean chroma, near-neutral fraction, and fraction
  with chroma above 40, compared with ground truth.
- A fixed, representative visual panel of original, grayscale, RF, CNN, and
  U-Net outputs; inspect skin, hair, background, edges, and color artifacts.

Use validation for all iterative selection and visual checks; reserve the test
split for the final comparison. Do not call a lower pixelwise loss a success if
color diversity or visual quality collapses. Conversely, do not optimize chroma
magnitude alone and introduce oversaturated colors.

### Phase 8 — Controlled improvements

Change one factor at a time and retain the same split and evaluation pipeline.
Run short validation-led experiments, then repeat promising finalists with
multiple seeds before spending time on full comparisons:

| Candidate | Why it may help | Trade-off and cost | Validation success measure |
|---|---|---|---|
| Adam LR `1e-3` baseline vs `3e-4` | Lower LR may stabilize a deeper encoder-decoder. | Same compute per epoch; lower LR may need more epochs. | Best val L1 and shared RGB metrics; train/val gap. |
| Adam vs AdamW, then small weight decay (`1e-5` / `1e-4`) | Decoupled regularization may improve generalization. | Negligible compute; too much decay can underfit. Compare one variable at a time. | Val RGB metrics and repeatability across seeds. |
| ReduceLROnPlateau | Reduce LR when validation stops improving. | Negligible overhead; scheduler and patience need coordinated settings. | Better best-val result or convergence in fewer epochs. |
| Base width 16 vs 32 | More channels may represent richer color/context cues. | Parameters rise from 0.48M to 1.93M; convolution cost roughly scales with width squared, costly on this CPU. | Only test 32 after a baseline and pilot show feasible runtime; visual and metric gains must justify cost. |
| BatchNorm vs GroupNorm | GroupNorm is less dependent on batch statistics. | BatchNorm is reasonable with batch 16; GroupNorm can change convergence and adds a controlled comparison. | Validation stability/quality, especially repeated seeds. |
| Transpose-conv vs bilinear upsample + conv | Alternative may reduce checkerboard artifacts if observed. | Additional implementation/validation; no reason to switch absent visible artifacts. | Same fixed validation panel and RGB metrics. |
| Paired horizontal flip | Adds left/right variation while preserving color labels. | Very low cost; keep train-only and apply same flip to input/target. | Improved validation generalization without artifact increase. |
| Smooth L1 | Less sensitive to outlier pixels than L1. | May smooth details; little added compute. | Val RGB metrics and visual edges/chroma. |
| L1 plus modest chroma/edge term | May retain chroma structure or boundaries better than pixelwise L1 alone. | Can oversaturate or create noisy/halo edges; requires a small weight sweep. | Val chroma distribution against GT plus visual review; reject oversaturation. |

L1 remains the reference because chroma is ambiguous given luminance; changing
loss cannot recover uniquely determined ground-truth colors. Do not optimize
chroma magnitude alone. Defer adversarial/perceptual or distributional losses
until simpler experiments are stable. Keep the search small and maintain a run
table with setting, seed, best validation loss, RGB metrics, chroma diagnostics,
runtime, and artifact paths. Promote only changes with repeatable visual/metric
benefit and no material regression.

### Phase 9 — Freeze, test once, and hand off

1. Select the final configuration using validation results and visual review.
2. Train the selected configuration reproducibly; save best checkpoint,
   training history, configuration, and code revision to architecture-specific
   local artifact paths.
3. Evaluate the frozen model once on the existing test split and generate
   shared-metric JSON, chroma diagnostics, and side-by-side comparisons.
4. Update this report and the README with actual measured results, limitations,
   and exact reproduction commands. Mark the experiment complete only after
   checkpoint loading and every expected artifact have been verified.

Keep Furqan's implementation in:

```text
src/models/unet_furqan/
src/training/unet_furqan/
```

Keep checkpoints and generated result images local-only, under matching
architecture/run-specific directories. Never overwrite RF/CNN checkpoints.

### Longer-term options

- Use larger spatial context and skip connections.
- Consider color-aware or distribution-aware losses after establishing a
  corrected-input baseline.
- Increase dataset diversity if available.
- Keep all model comparisons on the same identity-disjoint test set.
- Never tune architecture or loss using the test split.

## 12. CHROMIFY Playground backend

The local API backend is implemented under `backend/app/`. It is FastAPI-based
and deliberately loads model checkpoints only after a model is selected.

- `GET /api/health` reports backend and CPU status.
- `GET /api/models` reports public model metadata and availability.
- `POST /api/colorize` accepts a JPG, JPEG, PNG, or WebP multipart upload and
  a model identifier, then returns base64-encoded PNG outputs and metadata.
- Model loading is serialized and only one predictor is retained at a time.
  Switching models releases the active predictor before loading the next one.
- The corrected RF, CNN, baseline U-Net, and weighted U-Net checkpoints are
  discovered by the existing repository paths; paths are not exposed publicly.
- Inference uses the shared RGB-to-LAB, LAB-L, LAB normalization, and
  LAB-to-RGB helpers. Uploaded images are resized to 128 x 160.
- The baseline U-Net is the default. The weighted U-Net is marked
  `EXPERIMENTAL` and is not represented as a baseline or best model.
- Uploads are limited to 10 MB and 20 megapixels. One inference request is
  allowed at a time to protect the 8 GB CPU-only host.

Backend compatibility verification used Python 3.15.2 with the existing
PyTorch 2.15.0+cpu installation. FastAPI was pinned to 0.128.1 after the newer
0.165.1 telemetry implementation was found incompatible with the installed
OpenTelemetry API; no ML package was upgraded or replaced.

Commands:

```powershell
python -m pip install fastapi==0.128.1 uvicorn==0.55.0 python-multipart==0.0.34
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
python -m pytest backend/tests -v
```

Backend tests used synthetic images and mocked predictors. Live smoke testing
confirmed `/api/health`, `/api/models`, and real baseline U-Net inference.
No test dataset, split file, checkpoint, or training workflow was modified.

## 12A. CHROMIFY Playground frontend

The React, TypeScript, and Vite frontend is under `frontend/`. It consumes the
FastAPI model and colorization APIs directly:

- `GET /api/models` populates model metadata and the default selection.
- Uploaded files are validated and cropped to an exact 128 x 160 PNG in a fixed
  4:5 crop workspace.
- `POST /api/colorize` receives the cropped PNG and selected model identifier.
- The response supplies grayscale and colorized base64 PNG images, model metadata,
  processing duration, and output dimensions.
- The results workspace includes original/cropped/grayscale views, a before-and-
  after slider, and a PNG download action.

Environment configuration uses `VITE_API_BASE_URL`, defaulting to
`http://127.0.0.1:8000`.

Frontend commands:

```powershell
cd frontend
npm install
npm run dev
npm run build
npm run lint
```

## 13. Safety rules for future agents

- Do not commit or push CelebA images, annotations, split files, manifests,
  checkpoints, prediction images, or generated datasets.
- Do not use `git add .`; stage explicitly reviewed files.
- Run `git status --short`, `git ls-files`, `git diff --cached --name-only`,
  and forbidden-path checks before committing.
- Do not force-push or rewrite remote history.
- Do not regenerate identity splits without explicit approval.
- Do not claim a model experiment is complete without a saved checkpoint,
  validation metrics, test metrics, and artifact verification.
