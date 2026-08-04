# Benchmark protocol

- Date: 2026-08-04.
- Hardware: MacBook Pro, Apple M5 Pro, 24 GB unified memory.
- Runtime: Python 3.12, Ultralytics 8.4.115, PyTorch 2.13.0.
- Model: YOLO11n checkpoint downloaded by Ultralytics.
- Input: synthetic 640×640 PNG generated locally with geometric shapes; no personal data.
- Runs: one warm-up excluded, followed by 30 measured calls.
- Devices: Apple MPS and CPU.
- Scope: end-to-end `UltralyticsDetector.predict` call in one process.

The input was intentionally synthetic. The results support only a local latency comparison and say
nothing about mAP, recall, tracking quality, real-video throughput or production capacity.

