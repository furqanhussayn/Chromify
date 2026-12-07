# MobileNetV2 — Huzaifa

Implemented in `mobilenetv2.py`: Torchvision MobileNetV2 encoder with skip
features at strides 2/4/8/16, a stride-32 bottleneck, and bilinear decoder.
The decoder uses GroupNorm and a linear two-channel head, without tanh or
sigmoid restricting chroma. Total trainable parameters: **4,142,610**.

Input is `[B,1,160,128]` Lab L / 255. L is replicated to three channels and
ImageNet-normalized internally. Output is `[B,2,160,128]`, following the shared
OpenCV convention `(a,b - 128) / 110`. This adapts an RGB encoder to lightness;
ImageNet transfer quality on L-only faces remains an empirical question.

```python
from src.models.mobilenetv2_huzaifa import MobileNetV2Colorizer
model = MobileNetV2Colorizer()  # offline, random initialization
```

`pretrained=True` opts into Torchvision's default ImageNet weights; it may
download weights. No classification resize or crop is applied, preserving
the team's aligned 128 x 160 portraits. Checkpoint restoration always builds
with `pretrained=False`, then loads the saved state. See the
[official encoder documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html).

## Actual results — 2026-12-06

Trained on the exact archived 4,000/500/500 identity-disjoint CelebA splits.
Records were recovered byte-for-byte from upstream commit
`63abf778e6ff401194daa7a6e236953812cccedf`; all 5,000 downloaded raw-image
SHA256 values matched its selection manifest before shared Lab-L preprocessing.
No split assignments were regenerated. Validation target a/b standard deviations
and mean chroma agree with the existing project report to its published precision.

Run `mobilenet-imagenet-20261206`: ImageNet-pretrained encoder, all layers
trainable, Adam LR 0.0003, batch 16, L1, seed 42, no augmentation, CPU.
Six epochs completed out of a limit of ten; patience-three early stopping
selected **epoch 3**, validation L1 **0.061422**. Training took **6,626.89 s**
(110.45 min), excluding data preparation and final evaluation.
Environment: PyTorch 2.7.1+cpu / Torchvision 0.22.1+cpu.

The selected checkpoint was frozen before one full final test evaluation.
All scores use the shared RGB reconstruction, per-image metrics and averaging,
with scikit-image SSIM. MAE/MSE use RGB normalized to [0,1].

| Split / model | Images | RGB MAE | RGB MSE | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|---:|
| Validation / MobileNetV2 | 500 | 0.037299 | 0.00422549 | 26.1692 | 0.943615 |
| Test / MobileNetV2 | 500 | **0.036553** | 0.00417097 | **26.3044** | **0.946053** |
| Test / reported RF reference | 500 | 0.042890 | 0.004981 | 24.9460 | 0.922370 |

MobileNetV2 has **14.8% lower test MAE**, +1.3584 dB PSNR and +0.02368 SSIM
against the assignment/project-report RF numbers. RF was not retrained or
reevaluated locally; these are reference scores from the corrected Lab-L
experiment. The MobileNetV2 run uses additional ImageNet pretraining.

Chroma statistics pool pixels in physical Lab units, before RGB gamut clipping:

| Split / source | a std | b std | Mean chroma | C < 5 (%) | C > 40 (%) |
|---|---:|---:|---:|---:|---:|
| Validation / target | 10.759 | 14.589 | 16.884 | 25.479 | 5.877 |
| Validation / prediction | 6.035 | 8.257 | 11.792 | 39.112 | 0.000 |
| Test / target | 10.807 | 14.608 | 16.568 | 26.399 | 5.870 |
| Test / prediction | 5.956 | 8.147 | 12.151 | 36.163 | 0.000 |

**Limitation:** output colors remain too conservative. The fixed panels show
plausible skin/hair colors but muted red/green backgrounds, clothing and other
saturated colors. Predicted chroma variability is below the targets, and no
predicted pixels exceed chroma 40. Better RGB metrics do not establish accurate
recovery of ambiguous colors or solve the project's chroma-collapse issue.

Full training checkpoint (bundled in Git, relative to the repository root):
`checkpoints/mobilenetv2_huzaifa/mobilenet-imagenet-20261206/best.pt`.
SHA256: `6209a9ba24f79d6a56697c3afcf955f07d82b04a97f4476252a4509e03e91fbf`.
Size: **50,072,359 bytes** (47.75 MiB). This is the original complete checkpoint,
including optimizer state, not a retrained or reduced replacement. Its embedded
epoch, architecture, configuration and provenance match the recorded run.
Source content was checked against the training revision; Git checkout line
endings differ for some files, with no source-content difference.

[`submission.json`](submission.json) preserves the original configuration,
six-epoch history, best-checkpoint details, split/source fingerprints and exact
validation/test metrics. Metric sources are the original
`results/{val,test}/mobilenet-final-20261206/metrics.json` files, identified by
SHA256. Metrics were not recomputed or changed for this submission. Per-image
scores and comparison PNGs remain local. No datasets, manifests, split records,
other checkpoints or caches are bundled. The original checkpoint metadata
retains historical Windows storage paths; inference never uses those paths.

## Run the submitted model

From the repository root, install the shared `requirements.txt` in an isolated
Python environment. The checkpoint records PyTorch 2.7.1+cpu and
Torchvision 0.22.1+cpu; submission verification used Python 3.11. Use those PyTorch/Torchvision
versions for the closest reproduction; hardware/library changes can affect
numerical reproducibility. `scikit-image` is required for the reported SSIM
implementation. API tests additionally need `httpx` and `pytest`.

Inference runs on CPU, uses `pretrained=False` before strict checkpoint loading,
and needs no training data, split files, network download or machine-specific
paths. The model receives `[B,1,160,128]` and emits `[B,2,160,128]`; the app adapter
returns normalized chroma as `[160,128,2]`.

### Single image

```powershell
python -m src.models.mobilenetv2_huzaifa.inference --input portrait.jpg --output results/mobilenetv2_huzaifa/portrait.png
```

This uses shared center cropping, 128 x 160 LANCZOS resizing, LAB L extraction
and RGB reconstruction. For a truly grayscale source, original color recovery
is ambiguous; its gray pixel values are interpreted through the same LAB
conversion as app uploads. An optional `--checkpoint PATH` overrides the bundled
repository-relative default.

### Playground and API

Start the existing backend and frontend as described in the root README, then
select **Huzaifa's MobileNetV2**. The model ID is `mobilenetv2-huzaifa`.

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In another terminal (use `curl.exe` on Windows):

```powershell
curl.exe http://127.0.0.1:8000/api/models
curl.exe -X POST http://127.0.0.1:8000/api/colorize -F "model_id=mobilenetv2-huzaifa" -F "file=@portrait.jpg"
```

The registry reports `available` when the checkpoint exists and has no cached
load error; `/api/colorize` actually loads it and returns base64 PNGs. Crop to
4:5 before direct API upload. Restart the backend after pulling this submission.

### Reproduce training and verify

Use the team-approved fixed manifests and lossless processed data from
`data/README.md`; never regenerate splits or train/select on test images.
With that data installed under the repository's `data/` directory:

```powershell
python -m src.training.mobilenetv2_huzaifa.train --run-name mobilenet-imagenet-reproduction --pretrained --epochs 10 --patience 3 --batch-size 16 --lr 0.0003 --seed 42 --device cpu
python -m unittest src.training.mobilenetv2_huzaifa.test_workflow src.models.mobilenetv2_huzaifa.test_submission -v
```

All encoder/decoder parameters are trained, with no augmentation. A new run
name avoids overwriting the submitted epoch-3 checkpoint. The original run
completed six epochs with a best validation L1 of **0.06142201209068298**.
Training was not repeated during submission. The existing evaluator verifies
split/annotation fingerprints and supports `--data-dir PATH` for external data:

```powershell
python -m src.training.mobilenetv2_huzaifa.evaluate --checkpoint checkpoints/mobilenetv2_huzaifa/mobilenet-imagenet-20261206/best.pt --split val --run-name submitted-val-check
```

Submission verification passed all eight original workflow tests, four
bundled-checkpoint tests and nine backend regression tests. Three fixed
validation portraits (`000111.jpg`, `000682.jpg`, `000916.jpg`) also passed the
actual evaluator and API inference paths: finite `[160,128,2]` chroma and
`[160,128,3]` RGB, with MAE matching the original per-image records within 1e-6.
The registry reported `available` after successful loading. No new test-set
evaluation or training was performed. See the
[training instructions](../../training/mobilenetv2_huzaifa/README.md) for usage.
