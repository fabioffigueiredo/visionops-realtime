"""Public API contracts. No biometric or identity fields are supported."""

from pydantic import BaseModel, Field


class ImageRequest(BaseModel):
    image_base64: str = Field(description="Base64-encoded JPEG or PNG, without a data URL prefix")
    confidence: float = Field(default=0.35, ge=0.05, le=0.95)


class Detection(BaseModel):
    class_id: int
    label: str
    confidence: float = Field(ge=0, le=1)
    xyxy: tuple[float, float, float, float]
    track_id: int | None = None


class DetectionResponse(BaseModel):
    detections: list[Detection]
    latency_ms: float
    image_width: int
    image_height: int
    model: str


class HealthResponse(BaseModel):
    status: str
    detector_ready: bool
    model: str | None
    privacy_mode: str = "no-storage"

