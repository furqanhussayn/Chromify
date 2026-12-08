# CHROMIFY Backend

The backend is a FastAPI application that runs the existing CHROMIFY predictors
locally on CPU. Models are not loaded during application startup. The selected
checkpoint is loaded lazily on the first request, reused while active, and
replaced when a different model is selected so duplicate model copies are avoided.

## Install

The backend launcher creates an isolated Python 3.11 environment and installs
the root `requirements.txt` on first run. Python 3.11 must be available through
the Windows Python Launcher (`py`).

## Run

From the `frontend` directory, run this single command:

```powershell
npm.cmd run backend
```

The launcher reuses its environment on later runs and starts Uvicorn at
`http://127.0.0.1:8000`.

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
