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

## Actual findings — 2026-12-05

The contribution was implemented and tested on PyTorch 2.7.1+cpu and
Torchvision 0.22.1+cpu. No CUDA device is available here. Eight offline tests
passed, including full-size forward/backward, odd-size inference, one
synthetic training epoch, checkpoint roundtrip, shared RGB evaluation and
comparison-panel generation. Synthetic artifacts are temporary test fixtures,
deleted after testing; their metrics are not CelebA results.

| Split | RGB MAE | PSNR (dB) | SSIM | Chroma statistics |
|---|---|---|---|---|
| Validation | Not measured | Not measured | Not measured | Not measured |
| Test | Not measured | Not measured | Not measured | Not measured |

Real training was attempted but stopped at preflight: the team-approved
`data/splits/train.txt` is absent. The shared split files, identity annotations
and processed CelebA data were not found in the checked local project/download
folders and are deliberately excluded from upstream Git. No splits were
created or regenerated. No trained CelebA checkpoint or real comparison image
exists from this work. Beating RF is **not demonstrated**.

The assignment's RF test reference is MAE 0.04289, PSNR 24.946, SSIM 0.92237.
These are supplied reference numbers, not measurements from this machine;
their exact split/preprocessing provenance has not been verified here.
Report a comparison only after evaluating the frozen MobileNetV2 checkpoint
on the approved shared split with matching preprocessing.

See [training instructions](../../training/mobilenetv2_huzaifa/README.md) for
the commands to finish the experiment once the team data is installed.
