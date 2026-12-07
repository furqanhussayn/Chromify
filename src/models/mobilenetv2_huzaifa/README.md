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

Full training checkpoint (local only):
`D:/Chromify-Huzaifa/checkpoints/mobilenet-imagenet-20261206/best.pt`.
SHA256: `6209a9ba24f79d6a56697c3afcf955f07d82b04a97f4476252a4509e03e91fbf`.
Metrics, per-image scores and eight-row comparison PNGs are local under
`D:/Chromify-Huzaifa/results/{val,test}/mobilenet-final-20261206/`.
No datasets, manifests, split records, weights or generated results are committed.

Eight workflow tests passed after training, including temporary synthetic
train/checkpoint/evaluation integration. See the
[training instructions](../../training/mobilenetv2_huzaifa/README.md) for usage.
