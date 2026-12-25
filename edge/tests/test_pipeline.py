"""End to end: a short generated video through the real model, then every output is checked.

Needs the exported model (default: the Android app's assets). Set ROADAI_TEST_SET to a test_set
folder (images/, labels/, classes.txt) to use real road images, which gives the model something to find.
"""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roadai_edge.cli import main  # noqa: E402
from roadai_edge.detector import sha256_file  # noqa: E402
from roadai_edge.pipeline import DEFAULT_MODEL, RunConfig, run  # noqa: E402
from roadai_edge.records import check_detection, stable_id  # noqa: E402

FPS, HOLD = 10, 4  # each picture stays on screen for 4 frames


def make_video(path: Path, n_images: int = 6) -> int:
    test_set = os.environ.get("ROADAI_TEST_SET")
    images = sorted((Path(test_set) / "images").glob("*.jpg"))[:n_images] if test_set else []
    if not images:
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(n_images)]
    else:
        frames = [cv2.resize(cv2.imread(str(p)), (640, 640)) for p in images]
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for f in frames:
        for _ in range(HOLD):
            writer.write(f)
    writer.release()
    return len(frames) * HOLD


@unittest.skipUnless(DEFAULT_MODEL.exists(), f"model not exported: {DEFAULT_MODEL}")
class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.video = cls.dir / "road.mp4"
        cls.total = make_video(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, name, **kw):
        return RunConfig(source=str(self.video), out_root=self.dir / "runs", run_name=name, progress=False, **kw)

    @staticmethod
    def events(result):
        return [json.loads(line) for line in (result.out_dir / "events.jsonl").read_text().splitlines()]

    def test_full_run_records(self):
        start = datetime(2026, 12, 25, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        result = run(self.config("full", target_fps=5, start_time=start, annotated_video=True, save_frames=True))
        s, events = result.summary, self.events(result)
        processed = self.total // 2

        self.assertEqual(result.final_state, "COMPLETED")
        self.assertEqual(s["counts"]["frames_read"], self.total)
        self.assertEqual(s["counts"]["frames_processed"], processed)
        self.assertEqual(s["counts"]["frames_skipped"]["FRAME_SAMPLING"], self.total - processed)

        for e in events:
            self.assertEqual(set(e), {"schema", "event_type", "event_id", "session_id", "recorded_at", "data"})
            self.assertEqual(e["session_id"], s["inspection_session"]["inspection_session_id"])
        self.assertEqual(len({e["event_id"] for e in events}), len(events))
        by_type = {}
        for e in events:
            by_type.setdefault(e["event_type"], []).append(e["data"])

        states = [c["new_state"] for c in by_type["session_state_change"]]
        self.assertEqual(states, ["CREATED", "READY", "ACTIVE", "COMPLETED"])

        model = by_type["model_version"][0]
        self.assertEqual(model["model_version_id"], stable_id("model_version", sha256_file(DEFAULT_MODEL)))
        self.assertEqual(model["classes"], ["D00", "D10", "D20", "D40"])

        frames = {f["frame_id"]: f for f in by_type["video_frame"]}
        runs = {r["inference_run_id"]: r for r in by_type["model_inference_run"]}
        self.assertEqual(len(frames), processed)
        self.assertEqual(len(runs), processed)
        for f in frames.values():  # capture time = start time + offset in the video
            expected = start + timedelta(milliseconds=f["media_offset_ms"])
            self.assertEqual(datetime.fromisoformat(f["capture_timestamp"].replace("Z", "+00:00")), expected)
        for r in runs.values():
            self.assertIn(r["frame_id"], frames)
            self.assertEqual(r["inference_status"], "SUCCEEDED")
            self.assertEqual(r["model_version_id"], model["model_version_id"])
        dets = by_type.get("detection_observation", [])
        for d in dets:  # BR-02: every detection belongs to a run and a frame of this session
            check_detection(d)
            self.assertIn(d["inference_run_id"], runs)
            self.assertEqual(runs[d["inference_run_id"]]["frame_id"], d["frame_id"])
        self.assertEqual(sum(r["detection_count"] for r in runs.values()), len(dets))
        self.assertEqual(s["counts"]["detections"], len(dets))

        cap = cv2.VideoCapture(str(result.out_dir / "annotated.mp4"))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), processed)
        cap.release()
        evidence = by_type["evidence_asset"]
        self.assertEqual(len(evidence), s["counts"]["frames_with_detections"] + 1)
        for ev in evidence:
            self.assertFalse(ev["is_original"])
            self.assertEqual(ev["checksum_sha256"], sha256_file(result.out_dir / ev["file"]))
        if os.environ.get("ROADAI_TEST_SET"):
            self.assertGreater(len(dets), 0, "real road images should give some detections")

    def test_clean_frames_with_pre_labels(self):
        result = run(self.config("clean", clean_frames_s=1.0))
        s, events = result.summary, self.events(result)
        clean = result.out_dir / "clean"
        self.assertEqual((clean / "classes.txt").read_text(), "D00\nD10\nD20\nD40\n")
        frames = {e["data"]["frame_id"]: e["data"] for e in events if e["event_type"] == "video_frame"}
        runs = {e["data"]["frame_id"]: e["data"] for e in events if e["event_type"] == "model_inference_run"}
        evidence = [e["data"] for e in events if e["event_type"] == "evidence_asset"]
        offsets = sorted(frames[ev["frame_id"]]["media_offset_ms"] for ev in evidence)
        expected = [i * 1000.0 for i in range(int(self.total / FPS) + 1) if i * 1000 < self.total * 1000 / FPS]
        self.assertEqual([round(o) for o in offsets], expected)  # one per second of video, on a fixed grid
        self.assertEqual(s["counts"]["clean_frames_saved"], len(evidence))
        self.assertEqual(s["outputs"]["clean_frames_dir"], "clean")
        policy = s["inspection_session"]["evidence_policy"]
        self.assertEqual((policy["raw_frames"], policy["raw_frame_interval_ms"], policy["source_video"]), (True, 1000, False))
        for ev in evidence:
            self.assertEqual((ev["evidence_type"], ev["is_original"]), ("FRAME", True))
            image = result.out_dir / ev["file"]
            self.assertEqual(ev["checksum_sha256"], sha256_file(image))
            self.assertEqual(cv2.imread(str(image)).shape[:2], (ev["height_px"], ev["width_px"]))
            label = (result.out_dir / ev["pre_label"]["file"]).read_text()
            n = runs[ev["frame_id"]]["detection_count"]
            self.assertEqual((len(label.splitlines()), ev["pre_label"]["box_count"]), (n, n))
            self.assertFalse(ev["pre_label"]["reviewed"])
            for line in label.splitlines():
                cls, *xywh = line.split()
                self.assertIn(int(cls), range(4))
                self.assertTrue(all(0.0 <= float(v) <= 1.0 for v in xywh))

    def test_max_frames_stops_early(self):
        result = run(self.config("short", max_frames=3))
        self.assertEqual(result.summary["counts"]["frames_processed"], 3)
        self.assertIn("--max-frames", result.summary["inspection_session"]["reason"])
        first_frame = next(e["data"] for e in self.events(result) if e["event_type"] == "video_frame")
        self.assertIsNone(first_frame["capture_timestamp"])  # no --start-time: offset only
        self.assertEqual(first_frame["capture_timestamp_source"], "UNAVAILABLE")

    def test_live_replay_accounts_for_every_frame(self):
        result = run(self.config("live", live=True))
        c = result.summary["counts"]
        self.assertEqual(c["frames_read"] + c["frames_skipped"]["OVERLOAD"], self.total)
        self.assertEqual(c["frames_processed"], c["frames_read"])

    def test_cli_errors(self):
        out = str(self.dir / "runs")
        self.assertEqual(main(["--source", str(self.dir / "missing.mp4"), "--out", out, "--quiet"]), 2)
        self.assertEqual(main(["--source", str(self.video), "--model", str(self.dir / "none.onnx"), "--out", out]), 2)
        with self.assertRaises(SystemExit):
            main(["--source", str(self.video), "--clean-frames", "0"])  # must be greater than 0
        with self.assertRaises(SystemExit):
            main(["--source", str(self.video), "--start-time", "2026-12-25T10:00:00"])  # no UTC offset


if __name__ == "__main__":
    unittest.main()
