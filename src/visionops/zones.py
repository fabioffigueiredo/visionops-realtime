"""Zone counting and line crossing over tracked detections.

Pure geometry, no model dependency: feed it the Detection objects the
service already returns (with track_id from ByteTrack) frame by frame and
it reports how many objects are inside a zone right now and how many
crossed a counting line in each direction. Counting by track_id means the
same vehicle is never counted twice for one crossing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import Detection

Point = tuple[float, float]


def _center(det: Detection) -> Point:
    x1, y1, x2, y2 = det.xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _side(point: Point, a: Point, b: Point) -> float:
    """Signed cross product: >0 one side of line a->b, <0 the other."""
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


@dataclass
class ZoneCounter:
    """Counts tracked objects inside an axis-aligned zone, per frame."""

    zone_xyxy: tuple[float, float, float, float]
    labels: set[str] | None = None  # None counts every label

    def count(self, detections: list[Detection]) -> dict[str, int]:
        x1, y1, x2, y2 = self.zone_xyxy
        counts: dict[str, int] = {}
        for det in detections:
            if self.labels is not None and det.label not in self.labels:
                continue
            cx, cy = _center(det)
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                counts[det.label] = counts.get(det.label, 0) + 1
        return counts

    def total(self, detections: list[Detection]) -> int:
        return sum(self.count(detections).values())


@dataclass
class LineCrossingCounter:
    """Counts unique tracks crossing a line, split by direction.

    Direction "in" is crossing from the negative side to the positive side
    of the directed line a->b; "out" is the reverse. A track must be seen
    on both sides to count, and jitter on the line does not double count
    because the last confirmed side is kept until it flips.
    """

    line_a: Point
    line_b: Point
    labels: set[str] | None = None
    _last_side: dict[int, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    crossings: list[tuple[int, str, str]] = field(default_factory=list)

    def update(self, detections: list[Detection]) -> dict[str, int]:
        for det in detections:
            if det.track_id is None:
                continue
            if self.labels is not None and det.label not in self.labels:
                continue
            side_value = _side(_center(det), self.line_a, self.line_b)
            if side_value == 0:
                continue
            side = 1 if side_value > 0 else -1
            previous = self._last_side.get(det.track_id)
            if previous is not None and previous != side:
                direction = "in" if side > 0 else "out"
                self.counts[direction] += 1
                self.crossings.append((det.track_id, det.label, direction))
            self._last_side[det.track_id] = side
        return dict(self.counts)
