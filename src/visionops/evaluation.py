"""Counting error against a manually counted golden set.

This is the sales proof for gate/dock pilots: predicted crossings are
compared with a human count on the same video, never with the model itself.
"""
from __future__ import annotations


def count_error_report(
    predicted: list[dict[str, int]], expected: list[dict[str, int]]
) -> dict[str, float | int | None]:
    if len(predicted) != len(expected) or not predicted:
        raise ValueError("predicted and expected must be non-empty and aligned")
    errors: list[float] = []
    percent_errors: list[float] = []
    for pred, exp in zip(predicted, expected, strict=True):
        for key in set(pred) | set(exp):
            diff = pred.get(key, 0) - exp.get(key, 0)
            errors.append(float(diff))
            if exp.get(key, 0):
                percent_errors.append(abs(diff) / exp[key] * 100.0)
    return {
        "samples": len(predicted),
        "mae": sum(abs(error) for error in errors) / len(errors),
        "bias": sum(errors) / len(errors),
        "mape_percent": (
            sum(percent_errors) / len(percent_errors) if percent_errors else None
        ),
    }
