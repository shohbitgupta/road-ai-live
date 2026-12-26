"""Tests for the labelling tools.

    ml/.venv/bin/python -m unittest discover -s ml/labelling/tests
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_labels  # noqa: E402
from roadai_labels import (BACKGROUND_FOR_4CLS, CODES, CONDITIONS, GREY_FOR_4CLS, SKIP, TRAINED,  # noqa: E402
                           label_config_xml, ls_to_yolo, yolo_line, yolo_to_ls)


class LabelSetTest(unittest.TestCase):
    def test_ids_are_fixed(self):
        # Ids are stored in label files: changing an existing position would silently relabel old data.
        self.assertEqual(CODES[:4], TRAINED)
        self.assertEqual(CODES, ["D00", "D10", "D20", "D40", "speed_breaker", "open_gap", "ignore", "broken_area", "human",
                                 "uneven_patch"])

    def test_every_label_has_a_4_class_rule(self):
        groups = [TRAINED, BACKGROUND_FOR_4CLS, GREY_FOR_4CLS]
        self.assertEqual(sorted(c for g in groups for c in g), sorted(CODES))

    def test_config_lists_every_label_and_condition(self):
        root = ET.fromstring(label_config_xml())
        self.assertEqual([e.get("value") for e in root.iter("Label")], CODES)
        choices = {c.get("name"): [e.get("value") for e in c.iter("Choice")] for c in root.iter("Choices")}
        self.assertEqual(choices["conditions"], CONDITIONS)
        self.assertEqual(choices["frame"], [SKIP])
        self.assertEqual(root.find("RectangleLabels").get("canRotate"), "false")


class ConversionTest(unittest.TestCase):
    def test_round_trip(self):
        cx, cy, w, h = ls_to_yolo(yolo_to_ls(0.4, 0.6, 0.2, 0.1))
        for got, want in zip((cx, cy, w, h), (0.4, 0.6, 0.2, 0.1)):
            self.assertAlmostEqual(got, want, places=9)

    def test_clipped_to_image(self):
        cx, cy, w, h = ls_to_yolo({"x": -10, "y": 90, "width": 30, "height": 20})
        self.assertAlmostEqual(cx, 0.1)
        self.assertAlmostEqual(w, 0.2)
        self.assertAlmostEqual(cy, 0.95)
        self.assertAlmostEqual(h, 0.1)

    def test_line_format_matches_app_and_edge(self):
        # Same cases as YoloLabelsTest.kt and test_records.py.
        self.assertEqual(yolo_line(3, 0.5, 0.25, 0.1, 0.05), "3 0.500000 0.250000 0.100000 0.050000\n")


def rect(code, x, y, w, h, rid="r"):
    return {"id": rid, "type": "rectanglelabels", "from_name": "label", "to_name": "image",
            "value": {"x": x, "y": y, "width": w, "height": h, "rotation": 0, "rectanglelabels": [code]}}


def choices(name, values):
    return {"id": name, "type": "choices", "from_name": name, "to_name": "image", "value": {"choices": values}}


def task(iid, *annotations, outing="outing"):
    return {"id": hash(iid) % 1000,
            "data": {"item_id": iid, "outing": outing, "image": f"/data/local-files/?d={outing}/images/{iid}.jpg"},
            "annotations": list(annotations), "predictions": []}


def ann(result, updated="2026-12-26T10:00:00Z", cancelled=False, aid=1):
    return {"id": aid, "result": result, "was_cancelled": cancelled, "updated_at": updated}


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ds = self.root / "outing"
        (self.ds / "images").mkdir(parents=True)
        items = []
        for iid in ["a", "b", "c", "d", "e"]:
            Image.new("RGB", (200, 100), (200, 30, 30)).save(self.ds / "images" / f"{iid}.jpg", quality=95)
            items.append(dict(id=iid, status="to_label", width=200, height=100))
        items.append(dict(id="r", status="rejected", width=200, height=100))
        (self.ds / "manifest.json").write_text(json.dumps(dict(name="outing", items=items)))

    def tearDown(self):
        self.tmp.cleanup()

    def run_export(self, tasks):
        f = self.root / "export.json"
        f.write_text(json.dumps(tasks))
        return export_labels.export(f, self.ds)

    def test_full_export(self):
        s = self.run_export([
            # a: pothole, breaker and an ignore area; an older annotation and a cancelled one are not used
            task("a",
                 ann([rect("D10", 0, 0, 10, 10)], updated="2026-12-26T09:00:00Z", aid=1),
                 ann([rect("D40", 10, 10, 20, 20, "p"), rect("speed_breaker", 50, 50, 40, 10, "s"),
                      rect("ignore", 60, 0, 40, 40, "g"), choices("conditions", ["night", "mud"])], aid=2),
                 ann([], updated="2026-12-27T09:00:00Z", cancelled=True, aid=3)),
            task("b", ann([rect("speed_breaker", 0, 50, 100, 20)])),      # breaker only: background for 4 classes
            task("c", ann([rect("D40", 0, 0, 50, 50), choices("frame", [SKIP])])),  # skipped
            task("d"),                                                    # not labelled yet
            # e is not in the export at all
        ])
        out = self.ds / "labelled"
        self.assertEqual((out / "labels" / "a.txt").read_text().splitlines(), [
            "3 0.200000 0.200000 0.200000 0.200000",
            "4 0.700000 0.550000 0.400000 0.100000",
            "6 0.800000 0.200000 0.400000 0.400000",
        ])
        self.assertEqual((out / "train_4cls" / "labels" / "a.txt").read_text(),
                         "3 0.200000 0.200000 0.200000 0.200000\n")
        self.assertEqual((out / "train_4cls" / "labels" / "b.txt").read_text(), "")
        self.assertFalse((out / "train_4cls" / "images" / "c.jpg").exists())
        self.assertFalse((out / "train_4cls" / "images" / "d.jpg").exists())
        self.assertEqual((out / "classes.txt").read_text().split(), CODES)

        with Image.open(out / "train_4cls" / "images" / "a.jpg") as im:
            grey = im.getpixel((160, 20))     # inside the ignore area (x 120-200, y 0-40)
            kept = im.getpixel((40, 20))      # inside the pothole box (x 20-60, y 10-30)
        self.assertTrue(all(abs(v - 114) <= 3 for v in grey), grey)
        self.assertGreater(kept[0], 150)
        self.assertEqual((out / "train_4cls" / "images" / "b.jpg").read_bytes(),
                         (self.ds / "images" / "b.jpg").read_bytes())

        self.assertEqual(s["counts"], {"box:D40": 1, "box:ignore": 1, "box:speed_breaker": 2,
                                       "condition:mud": 1, "condition:night": 1, "labelled": 2,
                                       "not labelled": 2, "skipped": 1})
        self.assertEqual(s["frames"]["a"]["conditions"], ["mud", "night"])
        self.assertTrue(s["frames"]["b"]["background_for_4cls"])
        self.assertEqual(json.loads((out / "labels.json").read_text())["frames"]["c"]["status"], "skipped")
        self.assertIn("val: images", (out / "train_4cls" / "dataset.yaml").read_text())

    def test_other_outings_passed_over(self):
        s = self.run_export([task("a", ann([rect("D40", 10, 10, 20, 20)])),
                             task("zz", ann([rect("D40", 0, 0, 5, 5)]), outing="other_outing"),
                             task("a", ann([]), outing="other_outing")])  # same id in another outing: no clash
        self.assertEqual(s["tasks_from_other_outings"], {"other_outing": 2})
        self.assertEqual(s["frames"]["a"]["status"], "labelled")
        self.assertFalse((self.ds / "labelled" / "labels" / "zz.txt").exists())

    def test_broken_area_and_open_gap_greyed_but_pothole_inside_kept(self):
        self.run_export([task("a", ann([rect("broken_area", 0, 0, 80, 100, "b"), rect("D40", 10, 20, 20, 30, "p"),
                                        rect("open_gap", 85, 0, 15, 50, "o")]))])
        out = self.ds / "labelled"
        self.assertEqual((out / "labels" / "a.txt").read_text().splitlines(), [
            "7 0.400000 0.500000 0.800000 1.000000",
            "3 0.200000 0.350000 0.200000 0.300000",
            "5 0.925000 0.250000 0.150000 0.500000",
        ])
        self.assertEqual((out / "train_4cls" / "labels" / "a.txt").read_text(),
                         "3 0.200000 0.350000 0.200000 0.300000\n")
        with Image.open(out / "train_4cls" / "images" / "a.jpg") as im:
            broken = im.getpixel((120, 80))    # broken area outside the pothole (x 0-160)
            gap = im.getpixel((190, 20))       # open gap (x 170-200, y 0-50)
            pothole = im.getpixel((40, 35))    # pothole (x 20-60, y 20-50) inside the broken area
            right = im.getpixel((190, 90))     # nothing there
        for px in (broken, gap):
            self.assertTrue(all(abs(v - 114) <= 3 for v in px), px)
        self.assertGreater(pothole[0], 150)
        self.assertGreater(right[0], 150)

    def test_label_studio_skip_button_counts_as_skipped(self):
        s = self.run_export([task("a", ann([], cancelled=True)), task("b")])
        self.assertEqual(s["frames"]["a"], {"status": "skipped", "how": "Label Studio Skip button"})
        self.assertEqual(s["frames"]["b"]["status"], "not labelled")
        self.assertFalse((self.ds / "labelled" / "train_4cls" / "images" / "a.jpg").exists())

    def test_repeated_box_dropped_but_other_label_kept(self):
        s = self.run_export([task("a", ann([rect("D40", 10, 10, 20, 20, "p"), rect("D40", 10, 10, 20, 20.5, "q"),
                                            rect("broken_area", 10, 10, 20, 20, "b")]))])
        self.assertEqual(len((self.ds / "labelled" / "labels" / "a.txt").read_text().splitlines()), 2)
        self.assertTrue(any("repeated" in w for w in s["warnings"]))

    def test_tiny_box_dropped_with_warning(self):
        s = self.run_export([task("a", ann([rect("D40", 10, 10, 0.4, 20)]))])
        self.assertEqual((self.ds / "labelled" / "labels" / "a.txt").read_text(), "")
        self.assertTrue(any("dropped" in w for w in s["warnings"]))

    def test_box_under_ignore_warns(self):
        s = self.run_export([task("a", ann([rect("D40", 10, 10, 10, 10, "p"), rect("ignore", 0, 0, 50, 50, "g")]))])
        self.assertTrue(any("ignore area" in w for w in s["warnings"]))

    def test_rejects_unknown_item_and_rejected_frames(self):
        for iid in ["../../etc/passwd", "r"]:
            with self.assertRaises(export_labels.ExportError):
                self.run_export([task(iid, ann([]))])

    def test_rejects_unknown_label_and_duplicates(self):
        with self.assertRaises(export_labels.ExportError):
            self.run_export([task("a", ann([rect("crack", 0, 0, 10, 10)]))])
        with self.assertRaises(export_labels.ExportError):
            self.run_export([task("a", ann([])), task("a", ann([]))])

    def test_rejects_min_json_export(self):
        with self.assertRaises(export_labels.ExportError):
            self.run_export({"image": "x"})


if __name__ == "__main__":
    unittest.main()
