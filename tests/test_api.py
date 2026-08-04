import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from visionops.api import create_app
from visionops.detector import DetectorOutput
from visionops.schemas import Detection


class TestDetector:
    name = "test-detector-not-for-benchmarking"

    def predict(self, image: np.ndarray, confidence: float) -> DetectorOutput:
        assert image.shape == (8, 8, 3)
        return DetectorOutput(
            detections=[
                Detection(
                    class_id=0,
                    label="object",
                    confidence=max(confidence, 0.8),
                    xyxy=(1, 1, 7, 7),
                )
            ],
            model_name=self.name,
        )


def encoded_image() -> str:
    image = Image.new("RGB", (8, 8), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_health_without_model_requires_configuration() -> None:
    response = TestClient(create_app()).get("/health")
    assert response.json()["detector_ready"] is False


def test_detection_contract_and_metrics() -> None:
    client = TestClient(create_app(TestDetector()))
    response = client.post("/v1/detect", json={"image_base64": encoded_image()})
    assert response.status_code == 200
    assert response.json()["detections"][0]["label"] == "object"
    assert client.get("/v1/metrics").json()["requests"] == 1


def test_rejects_invalid_image() -> None:
    client = TestClient(create_app(TestDetector()))
    response = client.post("/v1/detect", json={"image_base64": "not-base64"})
    assert response.status_code == 422

