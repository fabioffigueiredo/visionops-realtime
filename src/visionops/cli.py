"""Command-line entry points for the API and local benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .detector import UltralyticsDetector
from .schemas import Detection
from .tracking import GateCounter


def benchmark(model: str, image: Path, runs: int, device: str | None) -> dict[str, object]:
    from PIL import Image

    frame = np.asarray(Image.open(image).convert("RGB"))
    detector = UltralyticsDetector(model, device=device)
    detector.predict(frame, 0.35)  # warm-up is intentionally excluded
    samples: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        detector.predict(frame, 0.35)
        samples.append((time.perf_counter() - started) * 1_000)
    return {
        "model": model,
        "image": str(image),
        "runs": runs,
        "device": platform.platform(),
        "inference_device": device or "runtime-default",
        "latency_ms": {
            "mean": float(np.mean(samples)),
            "p50": float(np.percentile(samples, 50)),
            "p95": float(np.percentile(samples, 95)),
        },
        "claim_scope": "local benchmark; not a general performance claim",
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="visionops")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    bench = subparsers.add_parser("benchmark")
    bench.add_argument("--model", required=True)
    bench.add_argument("--image", type=Path, required=True)
    bench.add_argument("--runs", type=int, default=30)
    bench.add_argument("--device", help="Ultralytics device, e.g. mps or cpu")
    bench.add_argument("--output", type=Path)
    track = subparsers.add_parser("track", help="Count gate/dock events from video or detections")
    track.add_argument("--video", type=Path)
    track.add_argument("--model", default="yolo11n.pt")
    track.add_argument("--detections-jsonl", type=Path,
                       help="Offline mode: {frame, detections[]} per line, no model needed")
    track.add_argument("--zone", required=True, help="x1,y1,x2,y2")
    track.add_argument("--line", required=True, help="ax,ay,bx,by")
    track.add_argument("--labels", help="Comma separated labels, e.g. truck,car")
    track.add_argument("--hysteresis", type=float, default=2.0)
    track.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("visionops.api:app", host=args.host, port=args.port)
        return

    if args.command == "track":
        run_track(args)
        return
    result = benchmark(args.model, args.image, args.runs, args.device)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()


def _parse_numbers(value: str, count: int) -> tuple[float, ...]:
    parts = tuple(float(part) for part in value.split(","))
    if len(parts) != count:
        raise ValueError(f"expected {count} comma separated numbers, got {value!r}")
    return parts


def run_track(args: argparse.Namespace) -> None:
    zone = _parse_numbers(args.zone, 4)
    ax, ay, bx, by = _parse_numbers(args.line, 4)
    labels = set(args.labels.split(",")) if args.labels else None
    gate = GateCounter(zone, (ax, ay), (bx, by), labels=labels, hysteresis=args.hysteresis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        if args.detections_jsonl:
            for line in args.detections_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                detections = [Detection(**item) for item in row["detections"]]
                for event in gate.update(int(row["frame"]), detections):
                    out.write(json.dumps(event, ensure_ascii=False) + "\n")
            return
        if not args.video:
            raise SystemExit("track needs --video or --detections-jsonl")
        import cv2  # optional vision extra

        detector = UltralyticsDetector(args.model, enable_tracking=True)
        capture = cv2.VideoCapture(str(args.video))
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                output = detector.predict(frame, 0.35)
                for event in gate.update(frame_index, output.detections):
                    out.write(json.dumps(event, ensure_ascii=False) + "\n")
                frame_index += 1
        finally:
            capture.release()
