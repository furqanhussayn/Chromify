# CHROMIFY

CHROMIFY is an academic, experimental machine-learning project exploring
automatic colorization of grayscale portrait photographs. It compares
classical and neural approaches and includes a local web playground for
trying available models.

> **Colorization is an interpretation, not historical recovery.** The model
> estimates plausible colors; a grayscale image does not contain enough
> information to establish its original colors with certainty.

## How it works

1. Select a portrait and crop it to a consistent 4:5 frame in the browser.
2. The backend resizes the crop to 128 × 160 and converts it to CIELAB using
   the repository's shared preprocessing utilities.
3. The selected model receives the Lightness (L) channel and predicts the
   missing chroma (a and b) channels.
4. The predicted chroma is combined with the original Lightness to reconstruct
   the color image.

The playground displays the original, grayscale input, and colorized result,
with a comparison slider and PNG download. Choose one model or compare all
available models on the same crop; multi-model runs execute sequentially to
limit CPU memory use.

## Models

| Model | Description | Playground role |
|---|---|---|
| Random Forest | Traditional model using local grayscale neighborhoods. | Available when its local checkpoint is present. |
| CNN | Lightweight convolutional network for chroma prediction. | Available when its local checkpoint is present. |
| U-Net | Skip-connected neural network. | Baseline and default model. |
| Weighted U-Net | Experimental U-Net variation with a chroma-weighted objective. | Clearly marked experimental. |
| MobileNetV2 (Huzaifa) | MobileNetV2 encoder with a full-resolution chroma decoder. | Available when its local checkpoint is present. |
| Yasir's Autoencoder | Convolutional portrait colorization trained on CelebA. | Ready to try using the bundled checkpoint. |

Model availability is determined at runtime from checkpoints. Git includes the
trained autoencoder checkpoint. The other models use local checkpoints. The
backend loads a model on its first request, reuses it for subsequent requests,
and unloads it when a different model is selected to limit CPU memory use.
Huzaifa's MobileNetV2 checkpoint is not included in this checkout; to enable it,
place `best.pt` at
`checkpoints/mobilenetv2_huzaifa/mobilenet-imagenet-20261206/best.pt`.

## Run the playground locally

The backend uses the project's existing Python ML packages and runs inference
on CPU. Start it and the frontend in separate terminals.

### 1. Install backend dependencies

For an existing environment that already has the project ML dependencies,
install only the backend packages:

```powershell
python -m pip install fastapi==0.128.1 uvicorn==0.55.0 python-multipart==0.0.34
```

This avoids replacing existing PyTorch packages. `requirements.txt` lists the
broader ML and backend dependencies for a fresh environment. In a new,
isolated environment, first select a Python/PyTorch combination compatible
with your system, then install the requirements:

```powershell
python -m pip install -r requirements.txt
```

### 2. Start the backend

From the repository root:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

The API listens locally at `http://127.0.0.1:8000`.

### 3. Start the frontend

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. The frontend defaults to the backend URL above.
To change it, copy `frontend/.env.example` to `frontend/.env` and set
`VITE_API_BASE_URL` to the backend's base URL.

Choose **Yasir's Autoencoder**, confirm a crop, and click **Chromify this image**.
The playground selects an available model if its usual default checkpoint is
missing. A fresh checkout can run the autoencoder with the bundled weights and
the standard application dependencies.

## API

- `GET /api/health` — backend status, CPU device, and active/default model.
- `GET /api/models` — model metadata, runtime availability, and default model.
- `POST /api/colorize` — multipart form with `file` and optional `model_id`
  (defaults to `unet`).

Colorization accepts JPG, JPEG, PNG, and WebP uploads up to 10 MB. The success
response includes base64 PNGs for the grayscale and colorized images, selected
model metadata, processing duration, output dimensions, and input dimensions.
For direct API calls, crop the image to 4:5 first; the Playground does this
before submitting the image.

## Dataset and model development

Datasets, split files, training checkpoints, and generated results are local-only
and excluded from Git. Follow [`data/README.md`](data/README.md) for approved
dataset placement and split requirements; do not regenerate or commit the
shared split files.

With the required local data installed, preprocess images from the repository
root:

```powershell
python src/preprocess.py
```

This creates 4:5 portrait images at 128 × 160 and derives their grayscale
Lightness and LAB representations. Training and evaluation workflows are
grouped by model and contributor under `src/training/`; see the
[Kazi CNN instructions](src/training/cnn_kazi/README.md) and
[U-Net-specific instructions](src/training/unet_furqan/README.md), as well as
[Huzaifa's MobileNetV2 instructions](src/training/mobilenetv2_huzaifa/README.md).
Detailed project context and experiment notes are in
[`PROJECT_CONTEXT_REPORT.md`](PROJECT_CONTEXT_REPORT.md).

## Checks

Backend API tests use synthetic images and mocked or lightweight predictors:

```powershell
python -m pip install pytest httpx
python -m pytest backend/tests -v
```

Frontend checks:

```powershell
cd frontend
npm run lint
npm run build
```

## Project layout

```text
backend/                 FastAPI endpoints, preprocessing adapters, model registry, tests
frontend/                React + TypeScript + Vite playground
src/preprocessing/       Shared image and CIELAB utilities
src/models/              Model definitions, grouped into contributor/architecture folders
src/training/            Training/evaluation workflows, grouped by model and contributor
src/models/cnn_kazi/     Kazi's CNN architecture
src/training/cnn_kazi/   Kazi's CNN training, resume, and experiment entry points
data/                    Local dataset instructions; image data is not committed
checkpoints/             Local model weights; excluded from Git
results/                 Local plots, predictions, and experiment outputs; excluded from Git
notebooks/               Exploratory notebooks
app/                     Application notes
```
