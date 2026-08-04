"""Inference orchestration with explicit input and privacy limits."""

from __future__ import annotations

import base64
import binascii
import io
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

from .detector import Detector
from .monitoring import MetricsStore
from .schemas import DetectionResponse


class InvalidImageError(ValueError):
    pass


class InferenceService:
    def __init__(
        self,
        detector: Detector,
        metrics: MetricsStore | None = None,
        *,
        max_pixels: int = 12_000_000,
    ) -> None:
        self.detector = detector
        self.metrics = metrics or MetricsStore()
        self.max_pixels = max_pixels

    def infer_base64(self, payload: str, confidence: float) -> DetectionResponse:
        try:
            raw = base64.b64decode(payload, validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                rgb = image.convert("RGB")
        except (binascii.Error, UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("Input must be a valid base64 JPEG or PNG") from exc

        width, height = rgb.size
        if width * height > self.max_pixels:
            raise InvalidImageError("Image exceeds the 12-megapixel safety limit")

        array = np.asarray(rgb)
        started = time.perf_counter()
        try:
            output = self.detector.predict(array, confidence)
        except Exception:
            self.metrics.record_failure()
            raise
        latency_ms = (time.perf_counter() - started) * 1_000
        self.metrics.record(latency_ms, output.detections)
        return DetectionResponse(
            detections=output.detections,
            latency_ms=latency_ms,
            image_width=width,
            image_height=height,
            model=output.model_name,
        )

