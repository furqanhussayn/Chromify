from __future__ import annotations

import base64
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app, registry
import backend.app.predictors as predictors
import backend.app.registry as registry_module
from backend.app.registry import MODEL_SPECS


client = TestClient(app)


def synthetic_png(width: int = 128, height: int = 160) -> bytes:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = np.linspace(20, 220, width, dtype=np.uint8)
    rgb[..., 1] = np.linspace(40, 180, height, dtype=np.uint8)[:, None]
    rgb[..., 2] = 120
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return encoded.tobytes()


class DummyPredictor:
    def __init__(self) -> None:
        self.calls = 0

    def predict_ab(self, luminance: np.ndarray) -> np.ndarray:
        self.calls += 1
        assert luminance.shape == (160, 128)
        return np.zeros((160, 128, 2), dtype=np.float32)


def test_health_endpoint() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["default_model"] == "unet"


def test_models_endpoint_exposes_weighted_experimental() -> None:
    response = client.get("/api/models")
    assert response.status_code == 200
    payload = response.json()
    assert payload["default_model"] == "unet"
    weighted = next(model for model in payload["models"] if model["id"] == "weighted-unet")
    assert weighted["experimental"] is True
    assert weighted["status"] in {"available", "experimental", "unavailable"}
    assert next(model for model in payload["models"] if model["default"])["id"] == "unet"


def test_models_endpoint_includes_huzaifa_mobilenetv2() -> None:
    response = client.get("/api/models")
    assert response.status_code == 200
    model = next(
        model for model in response.json()["models"] if model["id"] == "mobilenetv2-huzaifa"
    )
    assert model["family"] == "MobileNetV2"
    assert model["name"] == "MobileNetV2"
    assert model["experimental"] is False
    autoencoder = next(
        model for model in response.json()["models"] if model["id"] == "autoencoder-yasir"
    )
    assert autoencoder["name"] == "Autoencoder"
    if not MODEL_SPECS["mobilenetv2-huzaifa"]["checkpoint"].is_file():
        assert model["status"] == "unavailable"
        assert model["unavailable_reason"] == "Checkpoint not found."


def test_huzaifa_model_is_unavailable_without_torchvision(monkeypatch, tmp_path) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    monkeypatch.setitem(
        MODEL_SPECS["mobilenetv2-huzaifa"], "checkpoint", checkpoint
    )
    monkeypatch.setattr(registry_module, "find_spec", lambda name: None)

    model = next(
        model for model in registry.list_models() if model["id"] == "mobilenetv2-huzaifa"
    )
    assert model["status"] == "unavailable"
    assert model["unavailable_reason"] == "Required dependency 'torchvision' is not installed."


def test_mobilenetv2_loader_rejects_wrong_architecture(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        predictors.torch,
        "load",
        lambda *args, **kwargs: {"model_config": {"architecture": "wrong"}},
    )
    with pytest.raises(ValueError, match="Invalid MobileNetV2 checkpoint architecture"):
        predictors.load_mobilenetv2(tmp_path / "best.pt")


def test_colorize_returns_png_and_metadata(monkeypatch) -> None:
    predictor = DummyPredictor()
    monkeypatch.setattr(registry, "get", lambda model_id: predictor)

    response = client.post(
        "/api/colorize",
        data={"model_id": "unet"},
        files={"file": ("portrait.png", synthetic_png(), "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"]["id"] == "unet"
    assert payload["output"]["width"] == 128
    assert payload["output"]["height"] == 160
    assert payload["output"]["mime_type"] == "image/png"
    assert payload["processing_duration_ms"] >= 0

    for key in ("output_png_base64", "grayscale_png_base64"):
        decoded = cv2.imdecode(
            np.frombuffer(base64.b64decode(payload[key]), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        assert decoded is not None
        assert decoded.shape[:2] == (160, 128)
    assert predictor.calls == 1


def test_bundled_autoencoder_colorizes_without_local_training_artifacts() -> None:
    model_id = "autoencoder-yasir"
    models = client.get("/api/models").json()["models"]
    assert next(model for model in models if model["id"] == model_id)["status"] == "available"

    try:
        response = client.post(
            "/api/colorize",
            data={"model_id": model_id},
            files={"file": ("portrait.png", synthetic_png(), "image/png")},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["model"]["id"] == model_id
        output = cv2.imdecode(
            np.frombuffer(base64.b64decode(payload["output_png_base64"]), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        assert output is not None and output.shape == (160, 128, 3)
        assert (np.ptp(output, axis=2) > 5).any()
    finally:
        registry.unload()


def test_invalid_extension_is_rejected(monkeypatch) -> None:
    predictor = DummyPredictor()
    monkeypatch.setattr(registry, "get", lambda model_id: predictor)
    response = client.post(
        "/api/colorize",
        data={"model_id": "unet"},
        files={"file": ("portrait.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_fake_image_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(registry, "get", lambda model_id: DummyPredictor())
    response = client.post(
        "/api/colorize",
        data={"model_id": "unet"},
        files={"file": ("portrait.png", b"not a png", "image/png")},
    )
    assert response.status_code == 400
    assert "valid image" in response.json()["detail"]


def test_unknown_model_is_rejected(monkeypatch) -> None:
    def unknown(model_id: str):
        raise KeyError("Unknown model identifier.")

    monkeypatch.setattr(registry, "get", unknown)
    response = client.post(
        "/api/colorize",
        data={"model_id": "unknown"},
        files={"file": ("portrait.png", synthetic_png(), "image/png")},
    )
    assert response.status_code == 422


def test_missing_model_checkpoint_is_reported(monkeypatch) -> None:
    def unavailable(model_id: str):
        raise FileNotFoundError("The selected model checkpoint is unavailable.")

    monkeypatch.setattr(registry, "get", unavailable)
    response = client.post(
        "/api/colorize",
        data={"model_id": "random-forest"},
        files={"file": ("portrait.png", synthetic_png(), "image/png")},
    )
    assert response.status_code == 503


def test_lazy_registry_reuses_one_predictor_and_unloads_when_switching(monkeypatch, tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic")
    first = DummyPredictor()
    second = DummyPredictor()
    load_count = {"first": 0, "second": 0}

    monkeypatch.setitem(
        MODEL_SPECS,
        "first-test",
        {**MODEL_SPECS["unet"], "checkpoint": checkpoint, "loader": lambda path: (
            load_count.update(first=load_count["first"] + 1) or first
        )},
    )
    monkeypatch.setitem(
        MODEL_SPECS,
        "second-test",
        {**MODEL_SPECS["cnn"], "checkpoint": checkpoint, "loader": lambda path: (
            load_count.update(second=load_count["second"] + 1) or second
        )},
    )

    registry.unload()
    assert registry.get("first-test") is first
    assert registry.get("first-test") is first
    assert load_count["first"] == 1
    assert registry.get("second-test") is second
    assert load_count["second"] == 1
