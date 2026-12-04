"""FastAPI entry point for CHROMIFY Playground."""

from __future__ import annotations

import base64
import time
import threading

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.app.preprocessing import (
    decode_uploaded_image,
    prepare_cropped_image,
    reconstruct_rgb,
)
from backend.app.registry import ModelRegistry


app = FastAPI(title="CHROMIFY Playground API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

registry = ModelRegistry()
inference_lock = threading.Lock()


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": "cpu",
        "active_model": registry.active_model_id,
        "default_model": "unet",
    }


@app.get("/api/models")
def models() -> dict:
    return {"models": registry.list_models(), "default_model": "unet"}


@app.post("/api/colorize")
async def colorize(
    file: UploadFile = File(...),
    model_id: str = Form("unet"),
) -> dict:
    if not inference_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="An inference request is already running.")

    started = time.perf_counter()
    try:
        content = await file.read()
        try:
            rgb, dimensions = decode_uploaded_image(file.filename or "", content)
            _, luminance, original_lab = prepare_cropped_image(rgb)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            predictor = registry.get(model_id)
            predicted_ab = predictor.predict_ab(luminance)
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=f"Model could not be loaded: {exc}") from exc

        if not np.isfinite(predicted_ab).all():
            raise HTTPException(status_code=500, detail="The model produced non-finite output.")

        predicted_rgb = reconstruct_rgb(original_lab, predicted_ab)
        grayscale_rgb = cv2.cvtColor(luminance, cv2.COLOR_GRAY2RGB)

        ok, png = cv2.imencode(".png", cv2.cvtColor(predicted_rgb, cv2.COLOR_RGB2BGR))
        grayscale_ok, grayscale_png = cv2.imencode(
            ".png", cv2.cvtColor(grayscale_rgb, cv2.COLOR_RGB2BGR)
        )
        if not ok or not grayscale_ok:
            raise HTTPException(status_code=500, detail="Could not encode the output image.")

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        model_name = next(
            (item["name"] for item in registry.list_models() if item["id"] == model_id),
            model_id,
        )
        return {
            "output_png_base64": base64.b64encode(png.tobytes()).decode("ascii"),
            "grayscale_png_base64": base64.b64encode(grayscale_png.tobytes()).decode("ascii"),
            "model": {
                "id": model_id,
                "name": model_name,
            },
            "processing_duration_ms": elapsed_ms,
            "output": {
                "width": 128,
                "height": 160,
                "mime_type": "image/png",
            },
            "input_dimensions": dimensions,
        }
    finally:
        inference_lock.release()
