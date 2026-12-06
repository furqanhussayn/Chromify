# Colorization autoencoder

This PyTorch model predicts the two missing CIELAB chroma channels from a grayscale portrait's Lightness channel. It uses Chromify's center crop to 4:5, Lanczos resize to 128 × 160, and OpenCV LAB normalization. The encoder compresses the input to a 48 × 20 × 16 tensor by default. The decoder upsamples with transposed convolutions and predicts chroma with a linear output. Evaluation combines predicted chroma with source Lightness to reconstruct RGB.

## Try the trained model

Start the original playground and choose **Yasir's Autoencoder**. The app loads the bundled epoch 11 checkpoint from `weights/celeba-5000.pt` on CPU. A checkout includes everything specific to this model that the playground needs for inference. [Playground setup](../../../README.md#run-the-playground-locally)

The bundled file is the best validation checkpoint from the documented run. Its SHA-256 is `a34742cdb6330c110d73866d08bc2ead6060b8d21a47a7ad7991c828eb277858`.

## Data

Download the original aligned images from [Kaggle CelebA](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset). The loader accepts the ZIP directly or a directory with one copy of each image. Place `identity_CelebA.txt` from the [CelebA dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) in `data/annotations/`.

The experiment used the [mirrored identity file](https://huggingface.co/datasets/Yuehao/celeba/blob/main/identity_CelebA.txt) with MD5 `32bd1bd63d3c78cd57e08160ec5ed1e2`.

From the repository root, install `requirements.txt` with a compatible Python/PyTorch environment. To reproduce the autoencoder experiment, create its local split once:

```powershell
python -m src.models.autoencoder_yasir.prepare --images data/raw/celeba-dataset.zip
```

Preparation sorts and shuffles identity groups with seed 42, partitions identities 80/10/10, then samples 4,000/500/500 images from the respective partitions. The manifests live in this model's ignored `splits/` folder. The experiment uses an independent selection because this checkout lacked the earlier team manifests. Its metrics apply to this selection. If you have the original team manifests, omit preparation and use `--splits data/splits`.

## Train and evaluate

```powershell
python -m src.models.autoencoder_yasir.train --images data/raw/celeba-dataset.zip --splits src/models/autoencoder_yasir/splits --run celeba-5000 --evaluate
```

Defaults are 12 epochs, batch size 16, Adam at 0.001, normalized chroma L1 loss, and a 0.5 learning-rate reduction after a validation plateau. Early stopping uses five epochs without validation improvement. CUDA is selected when available. Run `--help` for configurable widths, epochs, batch size, learning rate, patience, seed and CPU threads. Choose a unique run name for each training attempt.

Evaluation can also run independently by replacing `.train` with `.evaluate` and removing `--evaluate`. It verifies the split fingerprints against the checkpoint and scores the best validation epoch. RGB MSE, MAE, PSNR and SSIM use normalized RGB and are averaged across portraits. Chroma MAE measures normalized LAB a/b directly. Since source Lightness is preserved, SSIM can be high even when the colors differ visibly.

## Review artifacts

Under this model folder, find checkpoints from your own runs in `checkpoints/<run>/best.pt` and training JSON, logs, metrics, loss curves, side-by-side portraits, and the HTML report in `results/<run>/`. Keep those training outputs and sampled manifests local.

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory src/models/autoencoder_yasir/results
```

Open [the experiment report](http://127.0.0.1:8765/celeba-5000/) after generating the artifacts.
