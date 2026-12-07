# MobileNetV2 Training — Huzaifa

Run these commands from the repository root. Use the existing project
dependencies in `requirements.txt`; training needs torch, torchvision, numpy,
OpenCV and Pillow. Evaluation additionally requires scikit-image so reported
SSIM uses the same implementation as the shared evaluator.

## Required local team data

Obtain the approved files from the team; the Kaggle CelebA archive alone does
not contain this experiment's selection and split assignments. Follow
`data/README.md`: `data/splits/{train,val,test}.txt`,
`data/annotations/identity_CelebA.txt` and lossless processed
`data/processed/{color,grayscale,lab}/` files. Expected current counts are
4,000 / 500 / 500. `--data-dir PATH` can point to another local copy with the
same structure. No command here generates or modifies splits.

The original approved records were also found in upstream Git history at
`63abf778e6ff401194daa7a6e236953812cccedf`, before their removal from tracking.
Archived split membership matches the 5,000-row selection manifest and the
documented 4,000/500/500 identity-disjoint experiment. They may be recovered
locally as exact bytes, but must not be added back to Git. Match downloaded
raw image SHA256 values to that manifest before preprocessing.

Preflight rejects duplicates, filename overlap, identity overlap and missing
annotations. Before using pixels, it checks 160 x 128 dimensions, exact
grayscale = Lab L and Lab consistency with the processed color image. This
catches the obsolete conventional-luminance preprocessing. Training checks
train/validation pixels only; test pixels are not opened. Counts are recorded
rather than hardcoded, allowing isolated synthetic correctness tests.

## Train and select on validation

```powershell
python -m src.training.mobilenetv2_huzaifa.train --run-name mobilenet-baseline-01 --device cpu
```

Defaults: random initialization, L1, Adam, LR 0.001, batch 16, up to 20 epochs,
patience 5, seed 42, no augmentation. Change `--device cuda` only on a CUDA
machine. `--pretrained` opts into ImageNet transfer and a possible download;
use a separate run name for that experiment. `--horizontal-flip` enables
paired train-only flips. Tune using validation only; test is held out.

Each unique run writes `checkpoints/mobilenetv2_huzaifa/RUN/` containing
`best.pt`, `metadata.json`, `history.json`, and `summary.json`. Existing runs
are rejected. The checkpoint contains model/optimizer state, selected epoch,
validation L1, architecture version, arguments, split/annotation/source hashes,
Git revision and library versions. The best checkpoint is restored and its
validation loss checked after training. This workflow starts new experiments;
it does not implement resume. Keep new experiment outputs local; only the
verified final checkpoint described in the model README is submitted.

`--output-root PATH` can place checkpoints on a drive with adequate space;
the evaluator accepts the same flag for its result root. For example, use
`--data-dir D:/Chromify-Huzaifa/data` and
`--output-root D:/Chromify-Huzaifa/checkpoints` when C: is full. Set
`TORCH_HOME` to a local cache on that drive before using `--pretrained`.

## Evaluate the frozen checkpoint

```powershell
python -m src.training.mobilenetv2_huzaifa.evaluate --checkpoint checkpoints/mobilenetv2_huzaifa/mobilenet-baseline-01/best.pt --run-name mobilenet-val-01
python -m src.training.mobilenetv2_huzaifa.evaluate --checkpoint checkpoints/mobilenetv2_huzaifa/mobilenet-baseline-01/best.pt --split test --run-name mobilenet-test-final-01
```

Run final test evaluation after validation decisions are frozen. Both commands
use `weights_only=True`, strict state loading, and verify that split and
identity annotation hashes match training. They evaluate every image in the
chosen split with shared `reconstruct_rgb_from_prediction`,
`calculate_rgb_metrics`, and `average_metrics`, including per-image RGB MAE,
MSE, PSNR and SSIM. No test-driven training or checkpoint selection occurs.

Local outputs: `results/mobilenetv2_huzaifa/{val,test}/RUN/metrics.json`,
`per_image_metrics.json`, and `comparison.png`. Each comparison has original,
Lab L input and MobileNetV2 columns for the first eight persisted split names.
RGB metrics are means of per-image scores. Chroma statistics pool all pixels:
a/b means and population standard deviations, mean sqrt(a^2+b^2), near-neutral
percentage (<5) and high-chroma percentage (>40). Both targets and raw
predictions use physical Lab units (normalized a/b times 110), before RGB
conversion clips out-of-gamut predictions. RF weights are not required; the
supplied RF numbers are labeled as an unverified reference, not a local rerun.

The actual 2026-12-06 run completed six epochs, selected epoch three and was
evaluated on the full validation and test splits. Measured scores, chroma
limitations and local artifact paths are in the model README. Its exact training
invocation was:

```powershell
$env:TORCH_HOME = 'D:/Chromify-Huzaifa/torch-cache'
python -m src.training.mobilenetv2_huzaifa.train --data-dir D:/Chromify-Huzaifa/data --output-root D:/Chromify-Huzaifa/checkpoints --run-name mobilenet-imagenet-20261206 --pretrained --epochs 10 --patience 3 --batch-size 16 --lr 0.0003 --device cpu
```

That run name already exists; use a new name to reproduce. The frozen checkpoint
was evaluated once on each full split with the evaluator above, adding
`--data-dir D:/Chromify-Huzaifa/data --output-root D:/Chromify-Huzaifa/results`
and using `--run-name mobilenet-final-20261206`. Original result files remain
local; their exact aggregate metrics and provenance are preserved in
`src/models/mobilenetv2_huzaifa/submission.json`.

## Verify offline

```powershell
python -m unittest src.training.mobilenetv2_huzaifa.test_workflow -v
```

Eight tests cover full-size gradients and odd sizes, missing/duplicate/overlap
splits, identity separation, preprocessing integrity, physical chroma units,
output-directory protection, synthetic training/checkpoint restoration and
shared metric/panel integration. Fixtures use temporary directories. Where
the host restricts its system temporary folder, point TEMP and TMP to a
writable local scratch directory before running tests.

For this submission, stage only the required MobileNetV2 files, the narrow
checkpoint exception in `.gitignore`, and its backend registry entry. The
submitted checkpoint is
`checkpoints/mobilenetv2_huzaifa/mobilenet-imagenet-20261206/best.pt`.
Never use `git add .` or force-add checkpoint directories; data, manifests,
unrelated checkpoints and generated images remain excluded. See the
[model README](../../models/mobilenetv2_huzaifa/README.md) for portable inference
and the exact original training configuration.
