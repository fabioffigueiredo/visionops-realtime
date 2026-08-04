"""Detector adapters.

The production adapter is loaded only when Ultralytics is installed and a model is
explicitly configured. Tests inject a deterministic detector and never fabricate a
public performance result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .schemas import Detection


@dataclass(frozen=True)
class DetectorOutput:
    detections: list[Detection]
    model_name: str


class Detector(Protocol):
    name: str

    def predict(self, image: np.ndarray, confidence: float) -> DetectorOutput: ...


class UltralyticsDetector:
    """YOLO inference with an optional ByteTrack path for video workloads."""

    def __init__(
        self, model_path: str, *, enable_tracking: bool = False, device: str | None = None
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install the 'vision' extra to use a YOLO model") from exc
        self._model = YOLO(model_path)
        self.name = model_path
        self.enable_tracking = enable_tracking
        self.device = device

    def predict(self, image: np.ndarray, confidence: float) -> DetectorOutput:
        if self.enable_tracking:
            results = self._model.track(
                image,
                conf=confidence,
                persist=True,
                tracker="bytetrack.yaml",
                device=self.device,
                verbose=False,
            )
        else:
            results = self._model.predict(
                image, conf=confidence, device=self.device, verbose=False
            )

        detections: list[Detection] = []
        result = results[0]
        names = result.names
        boxes = result.boxes
        if boxes is None:
            return DetectorOutput(detections=detections, model_name=self.name)

        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        for coordinates, score, class_id, track_id in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.cls.int().cpu().tolist(),
            track_ids,
            strict=True,
        ):
            detections.append(
                Detection(
                    class_id=class_id,
                    label=str(names[class_id]),
                    confidence=float(score),
                    xyxy=tuple(float(value) for value in coordinates),
                    track_id=track_id,
                )
            )
        return DetectorOutput(detections=detections, model_name=self.name)
