from visionops.monitoring import MetricsStore, population_stability_index
from visionops.schemas import Detection


def test_psi_requires_enough_samples() -> None:
    assert population_stability_index([0.5], [0.6]) is None


def test_metrics_snapshot_is_reproducible() -> None:
    store = MetricsStore()
    store.record(
        10.0,
        [Detection(class_id=0, label="person", confidence=0.8, xyxy=(1, 2, 3, 4))],
    )
    snapshot = store.snapshot()
    assert snapshot["requests"] == 1
    assert snapshot["class_distribution"] == {"person": 1}
    assert snapshot["latency_ms"]["p50"] == 10.0

