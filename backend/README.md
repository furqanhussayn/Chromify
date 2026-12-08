# CHROMIFY Backend

The backend is a FastAPI application that runs the existing CHROMIFY predictors
locally on CPU. Models are not loaded during application startup. The selected
checkpoint is loaded lazily on the first request, reused while active, and
replaced when a different model is selected so duplicate model copies are avoided.

## Install

The existing Python environment already has NumPy, OpenCV, Pillow, scikit-learn,
and PyTorch. Install only the backend packages:

```powershell
python -m pip install fastapi==0.128.1 uvicorn==0.55.0 python-multipart==0.0.34
```

Huzaifa's MobileNetV2 model also requires `torchvision`, which is listed in the
root `requirements.txt`. If the model appears unavailable, install a
`torchvision` release compatible with the active PyTorch installation:

```powershell
python -m pip install torchvision
```

For tests:

```powershell
python -m pip install pytest httpx
```

Do not upgrade or replace PyTorch or the existing ML dependencies.

## Run

From the repository root:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

API endpoints:

- `GET /api/health`
- `GET /api/models`
- `POST /api/colorize`

The `/api/colorize` request uses multipart form fields:

- `file`: a JPG, JPEG, PNG, or WebP image that is already cropped to 4:5
- `model_id`: `random-forest`, `cnn`, `unet`, `weighted-unet`, `autoencoder-yasir`,
  or `mobilenetv2-huzaifa`

The default model is `unet`. `weighted-unet` is returned with
`experimental: true`.

## Tests

```powershell
python -m pytest backend/tests -v
```
