"""FastAPI application factory."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException

from .detector import Detector, UltralyticsDetector
from .monitoring import MetricsStore
from .schemas import DetectionResponse, HealthResponse, ImageRequest
from .service import InferenceService, InvalidImageError


def create_app(detector: Detector | None = None) -> FastAPI:
    metrics = MetricsStore()
    configured_model = os.getenv("VISIONOPS_MODEL")
    tracking = os.getenv("VISIONOPS_TRACKING", "false").lower() == "true"
    device = os.getenv("VISIONOPS_DEVICE") or None
    if detector is None and configured_model:
        detector = UltralyticsDetector(
            configured_model, enable_tracking=tracking, device=device
        )
    service = InferenceService(detector, metrics) if detector else None

    app = FastAPI(
        title="VisionOps Realtime",
        version="0.1.0",
        description=(
            "Detecção de objetos observável, sem retenção de imagens ou reconhecimento "
            "de identidade."
        ),
    )

    @app.get("/health", response_model=HealthResponse, summary="Saúde do serviço")
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if service else "configuration-required",
            detector_ready=service is not None,
            model=service.detector.name if service else configured_model,
        )

    @app.post("/v1/detect", response_model=DetectionResponse, summary="Executar detecção")
    def detect(request: ImageRequest) -> DetectionResponse:
        if service is None:
            raise HTTPException(status_code=503, detail="Set VISIONOPS_MODEL to enable inference")
        try:
            return service.infer_base64(request.image_base64, request.confidence)
        except InvalidImageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/metrics", summary="Métricas operacionais")
    def operational_metrics() -> dict[str, object]:
        return metrics.snapshot()

    return app


app = create_app()
