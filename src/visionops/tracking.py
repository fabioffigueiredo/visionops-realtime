"""Gate/dock counting over tracked detections, emitting JSON-ready events."""

from __future__ import annotations

from .schemas import Detection
from .zones import LineCrossingCounter, ZoneCounter


class GateCounter:
    def __init__(self, zone_xyxy, line_a, line_b, labels=None, hysteresis=0.0, track_ttl_frames=90):
        self.zone = ZoneCounter(zone_xyxy=zone_xyxy, labels=labels)
        self.line = LineCrossingCounter(
            line_a=line_a,
            line_b=line_b,
            labels=labels,
            hysteresis=hysteresis,
            track_ttl_frames=track_ttl_frames,
        )

    def update(self, frame: int, detections: list[Detection]) -> list[dict]:
        before = len(self.line.crossings)
        counts = self.line.update(detections)
        zone_counts = self.zone.count(detections)
        return [
            {
                "frame": frame,
                "zone_counts": zone_counts,
                "zone_total": sum(zone_counts.values()),
                "crossings": counts,
                "new_crossings": [
                    {"track_id": t, "label": label, "direction": d}
                    for t, label, d in self.line.crossings[before:]
                ],
            }
        ]
