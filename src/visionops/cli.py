"""Command-line entry points for the API and local benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from .detector import UltralyticsDetector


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
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("visionops.api:app", host=args.host, port=args.port)
        return

    result = benchmark(args.model, args.image, args.runs, args.device)
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
