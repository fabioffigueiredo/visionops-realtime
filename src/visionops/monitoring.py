"""In-memory operational metrics and drift indicators."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .schemas import Detection


def population_stability_index(
    reference: list[float], current: list[float], *, bins: int = 10
) -> float | None:
    """Return PSI using reference quantile bins, or None for insufficient data."""
    if len(reference) < bins * 2 or len(current) < bins * 2:
        return None
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_hist = np.histogram(current, bins=edges)[0] / len(current)
    ref_hist = np.clip(ref_hist, 1e-6, None)
    cur_hist = np.clip(cur_hist, 1e-6, None)
    return float(np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist)))


@dataclass
class MetricsStore:
    max_samples: int = 1_000
    latencies: deque[float] = field(default_factory=lambda: deque(maxlen=1_000))
    confidences: deque[float] = field(default_factory=lambda: deque(maxlen=1_000))
    reference_confidences: list[float] = field(default_factory=list)
    classes: Counter[str] = field(default_factory=Counter)
    requests: int = 0
    failures: int = 0

    def record(self, latency_ms: float, detections: list[Detection]) -> None:
        self.requests += 1
        self.latencies.append(latency_ms)
        self.confidences.extend(item.confidence for item in detections)
        self.classes.update(item.label for item in detections)

    def record_failure(self) -> None:
        self.failures += 1

    def set_reference(self, confidences: list[float]) -> None:
        self.reference_confidences = confidences[-self.max_samples :]

    def snapshot(self) -> dict[str, object]:
        latency = list(self.latencies)
        confidence = list(self.confidences)
        return {
            "requests": self.requests,
            "failures": self.failures,
            "latency_ms": {
                "p50": float(np.percentile(latency, 50)) if latency else None,
                "p95": float(np.percentile(latency, 95)) if latency else None,
            },
            "confidence": {
                "mean": float(np.mean(confidence)) if confidence else None,
                "psi": population_stability_index(self.reference_confidences, confidence),
            },
            "class_distribution": dict(self.classes),
        }

