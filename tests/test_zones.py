from visionops.schemas import Detection
from visionops.zones import LineCrossingCounter, ZoneCounter


def det(track_id, cx, cy, label="car"):
    return Detection(
        class_id=2, label=label, confidence=0.9,
        xyxy=(cx - 10, cy - 10, cx + 10, cy + 10), track_id=track_id,
    )


def test_zone_counter_counts_by_label():
    zone = ZoneCounter(zone_xyxy=(0, 0, 100, 100))
    frame = [det(1, 50, 50), det(2, 20, 20, "truck"), det(3, 500, 500)]
    assert zone.count(frame) == {"car": 1, "truck": 1}
    assert zone.total(frame) == 2


def test_zone_counter_label_filter():
    zone = ZoneCounter(zone_xyxy=(0, 0, 100, 100), labels={"car"})
    assert zone.total([det(1, 50, 50), det(2, 50, 50, "truck")]) == 1


def test_line_crossing_counts_once_per_track_and_direction():
    counter = LineCrossingCounter(line_a=(0, 100), line_b=(200, 100))
    counter.update([det(1, 50, 50), det(2, 60, 150)])   # track1 above, track2 below
    counter.update([det(1, 50, 80), det(2, 60, 120)])   # moving, no crossing yet
    result = counter.update([det(1, 50, 130), det(2, 60, 70)])  # both cross
    assert result == {"in": 1, "out": 1}
    # staying on the new side must not recount
    assert counter.update([det(1, 50, 140), det(2, 60, 60)]) == {"in": 1, "out": 1}
    assert counter.crossings == [(1, "car", "in"), (2, "car", "out")]


def test_line_crossing_ignores_untracked_and_filtered():
    counter = LineCrossingCounter(line_a=(0, 100), line_b=(200, 100), labels={"car"})
    counter.update([det(None, 50, 50), det(9, 50, 50, "person")])
    assert counter.update([det(None, 50, 150), det(9, 50, 150, "person")]) == {
        "in": 0, "out": 0,
    }


def test_line_crossing_only_within_finite_segment():
    counter = LineCrossingCounter(line_a=(0, 100), line_b=(200, 100))
    counter.update([det(1, 500, 50)])  # beyond segment end
    assert counter.update([det(1, 500, 150)]) == {"in": 0, "out": 0}


def test_line_crossing_hysteresis_ignores_jitter_near_line():
    counter = LineCrossingCounter(line_a=(0, 100), line_b=(200, 100), hysteresis=5)
    counter.update([det(1, 50, 80)])
    counter.update([det(1, 50, 103)])  # inside hysteresis band
    counter.update([det(1, 50, 97)])
    assert counter.counts == {"in": 0, "out": 0}
    assert counter.update([det(1, 50, 120)]) == {"in": 1, "out": 0}


def test_line_crossing_prunes_stale_tracks():
    counter = LineCrossingCounter(line_a=(0, 100), line_b=(200, 100), track_ttl_frames=2)
    counter.update([det(1, 50, 50)])
    counter.update([])
    counter.update([])
    counter.update([])  # stale, forgotten
    assert counter.update([det(1, 50, 150)]) == {"in": 0, "out": 0}
