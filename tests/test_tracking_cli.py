import json

from visionops.cli import main
from visionops.schemas import Detection
from visionops.tracking import GateCounter


def det(tid, cx, cy):
    return Detection(
        class_id=7,
        label="truck",
        confidence=0.9,
        xyxy=(cx - 10, cy - 10, cx + 10, cy + 10),
        track_id=tid,
    )


def test_gate_counter_emits_crossing_and_zone_events():
    gate = GateCounter(zone_xyxy=(0, 0, 200, 200), line_a=(0, 100), line_b=(200, 100), hysteresis=2)
    assert gate.update(0, [det(1, 50, 50)])[0]["zone_total"] == 1
    events = gate.update(1, [det(1, 50, 150)])
    assert events[0]["crossings"] == {"in": 1, "out": 0}
    assert events[0]["new_crossings"][0]["direction"] == "in"


def test_cli_track_from_detections_jsonl(tmp_path, monkeypatch):
    src = tmp_path / "dets.jsonl"
    out = tmp_path / "events.jsonl"
    rows = [
        {"frame": 0, "detections": [det(1, 50, 50).model_dump()]},
        {"frame": 1, "detections": [det(1, 50, 150).model_dump()]},
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(
        "sys.argv",
        [
            "visionops",
            "track",
            "--detections-jsonl",
            str(src),
            "--zone",
            "0,0,200,200",
            "--line",
            "0,100,200,100",
            "--output",
            str(out),
        ],
    )
    main()
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines[-1]["crossings"] == {"in": 1, "out": 0}
