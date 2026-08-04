# VisionOps Realtime

An open, reproducible computer-vision engineering project focused on the work around a model:
serving, tracking, latency, monitoring, drift and privacy.

The repository starts with a tested FastAPI inference contract, an optional Ultralytics adapter,
ByteTrack support for video sessions, operational metrics and a benchmark harness for Apple Silicon.
It does **not** ship weights, private data or fabricated model results.

## Why this project

Moving computer vision from a notebook to a service changes the questions: Which checkpoint and
threshold are appropriate? What is the p95 latency? Has confidence distribution shifted? Can the
result be reproduced? Which privacy constraints apply? VisionOps makes those questions visible.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install ".[dev,vision]"
export VISIONOPS_MODEL=yolo11n.pt
export VISIONOPS_DEVICE=mps
visionops serve
```

The API exposes `GET /health`, `POST /v1/detect` and `GET /v1/metrics`. Images are base64-encoded in
the request and processed in memory. OpenAPI documentation is available at `/docs`.

Run tests without downloading a model:

```bash
pip install ".[dev]"
ruff check .
pytest -q
```

Run a local benchmark only with a licensed test image:

```bash
visionops benchmark --model yolo11n.pt --image path/to/open-image.jpg --runs 30 --device mps \
  --output artifacts/m5-pro-yolo11n.json
```

The generated JSON labels its scope as a local benchmark. Add the image source and license to the
experiment notes before publishing a result.

## First Apple Silicon benchmark

The first checked-in benchmark uses a locally generated 640×640 synthetic frame, so it measures
runtime latency without introducing personal data or claiming detection accuracy. On a MacBook Pro
with M5 Pro and 24 GB RAM, YOLO11n ran 30 post-warm-up iterations:

| Device | Mean | p50 | p95 |
|---|---:|---:|---:|
| Apple MPS | 5.48 ms | 5.06 ms | 7.69 ms |
| CPU | 24.73 ms | 24.72 ms | 25.50 ms |

For this narrow local test, MPS was about 4.9× faster at p50. These numbers are not accuracy results,
video-throughput results or a general hardware claim. Raw results are in [`benchmarks/`](benchmarks/).

## Current scope

- YOLO inference through an optional adapter.
- ByteTrack through the Ultralytics tracking path.
- FastAPI serving with explicit image-size limits.
- Latency percentiles, confidence distribution, class counts and PSI drift indicator.
- Model card, data card, privacy analysis, Docker and CI.
- Export to ONNX/Core ML and MLflow tracking are the next measured experiments, not completed claims.

See [architecture](docs/ARCHITECTURE.md), [model card](docs/MODEL_CARD.md),
[data card](docs/DATA_CARD.md) and [privacy](docs/PRIVACY.md).

## Responsible use

This project is not designed for face recognition, biometric inference, individual surveillance or
automated high-impact decisions. Do not send employer, client or otherwise confidential material.

## License

MIT. Model weights and datasets retain their own licenses.
