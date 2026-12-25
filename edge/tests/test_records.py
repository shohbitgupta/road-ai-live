"""Ontology records, their checks, the session lifecycle and frame sampling."""

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roadai_edge.records import (  # noqa: E402
    Labeler,
    RecordError,
    check_detection,
    check_taxonomy,
    check_transition,
    configuration_record,
    detection_record,
    iso_utc,
    stable_id,
    yolo_label,
)
from roadai_edge.sources import FrameSampler, redact_uri  # noqa: E402

CLASSES = ["D00", "D10", "D20", "D40"]


def detection(**changes):
    args = dict(
        label="DET-000001", run_id="run", frame_id="frame", model_version_id="mv", configuration_id="cfg",
        class_names=CLASSES, box_px=(72, 0, 720, 360), score=0.5, cls=3, frame_w=720, frame_h=720,
        frame_sequence=12, media_offset_ms=400.0, capture_ts=None, detected_at=datetime.now(timezone.utc),
    )
    args.update(changes)
    return detection_record(**args)


class RecordTest(unittest.TestCase):
    def test_box_is_normalised_to_the_original_frame(self):
        box = detection()["bounding_box"]
        self.assertEqual((box["x_min"], box["y_min"], box["x_max"], box["y_max"]), (0.1, 0.0, 1.0, 0.5))
        self.assertEqual((box["frame_width_px"], box["frame_height_px"]), (720, 720))

    def test_detection_keeps_type_model_frame_and_missing_location(self):
        det = detection()
        self.assertEqual(det["predicted_damage_type"], "D40")
        self.assertEqual(det["damage_type_name"], "Pothole")
        self.assertEqual(det["model_version_id"], "mv")
        self.assertEqual(det["source_frame"]["media_offset_ms"], 400.0)
        self.assertEqual(det["location_status"], "UNAVAILABLE")

    def test_invalid_detections_are_rejected(self):
        good = detection()
        for change in (
            {"confidence_score": 1.2},
            {"predicted_damage_type": "D99"},
            {"bounding_box": {**good["bounding_box"], "x_min": 0.6, "x_max": 0.6}},
            {"bounding_box": {**good["bounding_box"], "y_max": 1.2}},
            {"frame_id": None},
        ):
            with self.subTest(change=change), self.assertRaises(RecordError):
                check_detection({**good, **change})

    def test_taxonomy(self):
        check_taxonomy(CLASSES)
        for bad in ([], ["D00", "D99"], ["car"]):
            with self.subTest(classes=bad), self.assertRaises(RecordError):
                check_taxonomy(bad)

    def test_session_lifecycle(self):
        state = None
        for new in ("CREATED", "READY", "ACTIVE", "PAUSED", "ACTIVE", "COMPLETED"):
            check_transition(state, new)
            state = new
        for old, new in (("CREATED", "ACTIVE"), ("COMPLETED", "ACTIVE"), ("ACTIVE", "SOMETHING")):
            with self.subTest(old=old, new=new), self.assertRaises(RecordError):
                check_transition(old, new)

    def test_ids_and_labels(self):
        self.assertEqual(stable_id("model_version", "abc"), stable_id("model_version", "abc"))
        self.assertNotEqual(stable_id("model_version", "abc"), stable_id("model_version", "abd"))
        a = configuration_record({"postprocessing": {"confidence_threshold": 0.25}})
        b = configuration_record({"postprocessing": {"confidence_threshold": 0.25}})
        c = configuration_record({"postprocessing": {"confidence_threshold": 0.30}})
        self.assertEqual(a["inference_configuration_id"], b["inference_configuration_id"])
        self.assertNotEqual(a["inference_configuration_id"], c["inference_configuration_id"])
        labels = Labeler()
        self.assertEqual([labels.next("DET"), labels.next("DET"), labels.next("FRM")], ["DET-000001", "DET-000002", "FRM-000001"])

    def test_timestamps_are_utc_with_milliseconds(self):
        ist = timezone(timedelta(hours=5, minutes=30))
        self.assertEqual(iso_utc(datetime(2026, 12, 25, 10, 0, 0, 125000, tzinfo=ist)), "2026-12-25T04:30:00.125Z")
        self.assertIsNone(iso_utc(None))

    def test_stream_credentials_are_removed(self):
        self.assertEqual(redact_uri("rtsp://admin:secret@10.0.0.5:554/live"), "rtsp://10.0.0.5:554/live")
        self.assertEqual(redact_uri("rtsp://10.0.0.5/live"), "rtsp://10.0.0.5/live")


class YoloLabelTest(unittest.TestCase):
    """Same cases and expected text as the Android app's YoloLabelsTest.kt."""

    def test_boxes_become_centre_and_size_fractions(self):
        boxes = [(320, 180, 960, 540), (0, 360, 128, 720)]
        self.assertEqual(yolo_label(boxes, [3, 0], 1280, 720),
                         "3 0.500000 0.500000 0.500000 0.500000\n0 0.050000 0.750000 0.100000 0.500000\n")

    def test_no_boxes_give_an_empty_file(self):
        self.assertEqual(yolo_label([], [], 1280, 720), "")

    def test_values_stay_inside_the_frame(self):
        self.assertEqual(yolo_label([(-10, -10, 1300, 740)], [2], 1280, 720), "2 0.500000 0.500000 1.000000 1.000000\n")


class SamplerTest(unittest.TestCase):
    @staticmethod
    def kept(source_fps, target_fps, n=30):
        sampler = FrameSampler(target_fps)
        return [i for i in range(n) if sampler.keep(i * 1000.0 / source_fps)]

    def test_every_frame_without_target(self):
        self.assertEqual(self.kept(30, None, 5), [0, 1, 2, 3, 4])

    def test_30_to_10_keeps_every_third_frame(self):
        self.assertEqual(self.kept(30, 10, 10), [0, 3, 6, 9])

    def test_30_to_15_keeps_every_second_frame(self):
        self.assertEqual(self.kept(30, 15, 8), [0, 2, 4, 6])

    def test_30_to_20_keeps_two_of_three(self):
        self.assertEqual(len(self.kept(30, 20, 30)), 20)

    def test_rounded_container_timestamps(self):
        sampler = FrameSampler(15)
        times = [0, 33, 67, 100, 133, 167, 200]  # 30 FPS rounded to whole milliseconds
        self.assertEqual([t for t in times if sampler.keep(t)], [0, 67, 133, 200])

    def test_schedule_restarts_after_a_gap(self):
        sampler = FrameSampler(10)
        self.assertEqual([t for t in (0, 100, 5000, 5100, 5200) if sampler.keep(t)], [0, 100, 5000, 5100, 5200])


if __name__ == "__main__":
    unittest.main()
