# U-Net — Furqan

`unet.py` defines `ColorizationUNet`, a compact encoder-decoder with three
downsampling stages, a bottleneck, and skip-connected upsampling stages. It
takes normalized LAB L as a single-channel tensor and predicts normalized LAB
a/b chroma as a two-channel tensor.

The default base width is 16. The expected project input/output shapes are
`[N, 1, 160, 128]` and `[N, 2, 160, 128]`. Run the lightweight shape check with:

```powershell
python -m src.models.unet_furqan.shape_sanity
```

The model is experimental; see the root project context report for its
reproducibility and evaluation status.
