"""Submission checks using the bundled checkpoint, without local training data."""

import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.app.main import app, registry
from backend.app.registry import MODEL_SPECS, ModelRegistry
from .inference import CHECKPOINT_PATH, load_predictor, main


class SubmissionTests(unittest.TestCase):
    def test_checkpoint_integrity_and_offline_restore(self):
        record = json.loads(Path(__file__).with_name("submission.json").read_text())
        self.assertEqual(CHECKPOINT_PATH.stat().st_size, record["checkpoint"]["bytes"])
        self.assertEqual(hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest(),
                         record["checkpoint"]["sha256"])
        payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        self.assertEqual(payload["epoch"], record["summary"]["best_epoch"])
        self.assertEqual(payload["validation_loss"], record["summary"]["validation_l1"])
        for setting, value in record["training"].items():
            self.assertEqual(payload["metadata"]["args"][setting], value)
        self.assertEqual(payload["metadata"]["split_sha256"], record["split_sha256"])
        with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Offline inference required")):
            predictor = load_predictor()
        with torch.inference_mode():
            output = predictor.model(torch.zeros(1, 1, 160, 128))
        self.assertEqual(tuple(output.shape), (1, 2, 160, 128))
        self.assertTrue(torch.isfinite(output).all())

    def test_registry_detects_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(MODEL_SPECS["mobilenetv2-huzaifa"], {"checkpoint": Path(tmp) / "missing.pt"}):
                item = next(x for x in ModelRegistry().list_models() if x["id"] == "mobilenetv2-huzaifa")
                self.assertEqual(item["status"], "unavailable")

    def test_actual_api_colorizes_with_bundled_checkpoint(self):
        registry.unload()
        try:
            client = TestClient(app)
            item = next(x for x in client.get("/api/models").json()["models"]
                        if x["id"] == "mobilenetv2-huzaifa")
            self.assertEqual(item["status"], "available")
            image = np.tile(np.arange(128, dtype=np.uint8), (160, 1))
            ok, png = cv2.imencode(".png", image)
            self.assertTrue(ok)
            response = client.post("/api/colorize", data={"model_id": item["id"]},
                                   files={"file": ("portrait.png", png.tobytes(), "image/png")})
            self.assertEqual(response.status_code, 200, response.text)
            rgb = cv2.imdecode(np.frombuffer(base64.b64decode(response.json()["output_png_base64"]),
                                            dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(rgb.shape, (160, 128, 3))
            self.assertTrue(np.isfinite(rgb).all())
            self.assertEqual(registry.active_model_id, item["id"])
        finally:
            registry.unload()

    def test_standalone_inference_needs_no_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "portrait.png", Path(tmp) / "colorized.png"
            self.assertTrue(cv2.imwrite(str(source), np.full((240, 200, 3), 128, np.uint8)))
            main(["--input", str(source), "--output", str(output)])
            self.assertEqual(cv2.imread(str(output)).shape, (160, 128, 3))


if __name__ == "__main__":
    unittest.main()
