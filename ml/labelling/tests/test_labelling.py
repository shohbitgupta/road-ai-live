"""Tests for the labelling tools.

    ml/.venv/bin/python -m unittest discover -s ml/labelling/tests
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_labels  # noqa: E402
import pack_field_data  # noqa: E402
import prepare_field_data  # noqa: E402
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



class PackTest(unittest.TestCase):
    setUp = ExportTest.setUp
    tearDown = ExportTest.tearDown
    run_export = ExportTest.run_export

    def checkerboard_where_the_person_is(self):
        with Image.open(self.ds / "images" / "a.jpg") as im:
            im = im.convert("RGB")
        for x in range(90, 170):
            for y in range(10, 90):
                im.putpixel((x, y), (255, 255, 255) if (x // 4 + y // 4) % 2 else (0, 0, 0))
        im.save(self.ds / "images" / "a.jpg", quality=95)

    def test_people_blurred_labels_kept(self):
        self.checkerboard_where_the_person_is()
        self.run_export([task("a", ann([rect("D40", 5, 10, 20, 30, "p"), rect("human", 50, 20, 30, 60, "h"),
                                        choices("conditions", ["night"])])),
                         task("b", ann([rect("speed_breaker", 0, 50, 100, 20)])),
                         task("c", ann([], cancelled=True))])
        out = self.root / "pack.zip"
        m = pack_field_data.pack([self.ds], out)
        with zipfile.ZipFile(out) as z:
            self.assertEqual(sorted(z.namelist()), [
                "field/outing/images/a.jpg", "field/outing/images/b.jpg",
                "field/outing/labels/a.txt", "field/outing/labels/b.txt", "manifest.json"])
            self.assertEqual(z.read("field/outing/labels/a.txt").decode(), "3 0.150000 0.250000 0.200000 0.300000\n")
            self.assertEqual(z.read("field/outing/labels/b.txt").decode(), "")
            with Image.open(io.BytesIO(z.read("field/outing/images/a.jpg"))) as im:
                im = im.convert("L")
                person = list(im.crop((100, 20, 160, 80)).getdata())
                pothole = im.crop((12, 12, 48, 38))
                self.assertFalse(im.getexif())
            self.assertEqual(json.loads(z.read("manifest.json"))["schema"], "roadai.field_pack.v1")
        mean = sum(person) / len(person)
        spread = (sum((v - mean) ** 2 for v in person) / len(person)) ** 0.5
        self.assertLess(spread, 25)  # the checkerboard (spread about 127) is gone
        self.assertAlmostEqual(sum(pothole.getdata()) / (36 * 26), 81, delta=10)  # untouched red road
        s = m["outings"]["outing"]
        self.assertEqual((s["frames"], s["background_frames"], s["people_blurred"], s["boxes"]), (2, 1, 1, {"D40": 1}))
        self.assertEqual(m["frames"][0]["conditions"], ["night"])

    def test_excluded_frame_left_out(self):
        self.run_export([task("a", ann([rect("D40", 5, 10, 20, 30)])), task("b", ann([rect("D40", 5, 10, 20, 30)]))])
        m = pack_field_data.pack([self.ds], self.root / "pack.zip", {"b", "zz"})
        self.assertEqual([f["id"] for f in m["frames"]], ["a"])
        self.assertEqual(m["excluded_frames"], ["b"])
        self.assertTrue(any("zz" in w for w in m["warnings"]))

    def test_extra_area_blurred(self):
        self.checkerboard_where_the_person_is()
        self.run_export([task("a", ann([rect("D40", 5, 10, 20, 30)]))])
        out = self.root / "pack.zip"
        m = pack_field_data.pack([self.ds], out, extra_blur=pack_field_data.parse_blur(["a=45,10,85,90"]))
        with zipfile.ZipFile(out) as z, Image.open(io.BytesIO(z.read("field/outing/images/a.jpg"))) as im:
            area = list(im.convert("L").crop((100, 20, 160, 80)).getdata())
        mean = sum(area) / len(area)
        self.assertLess((sum((v - mean) ** 2 for v in area) / len(area)) ** 0.5, 25)
        self.assertEqual(m["frames"][0]["other_areas_blurred"], 1)
        with self.assertRaises(pack_field_data.PackError):
            pack_field_data.parse_blur(["a=50,10,40,20"])
        with self.assertRaises(pack_field_data.PackError):
            pack_field_data.pack([self.ds], out, extra_blur={"zz": [(0, 0, 10, 10)]})

    def test_needs_export_first(self):
        with self.assertRaises(pack_field_data.PackError):
            pack_field_data.pack([self.ds], self.root / "pack.zip")

    def test_repeated_blur_and_exclude_keep_every_value(self):
        args = pack_field_data.build_parser().parse_args(
            ["outing", "--blur", "a=1,2,3,4", "b=5,6,7,8", "--exclude", "x", "--blur", "c=0,0,9,9", "--exclude", "y"])
        self.assertEqual(args.blur, ["a=1,2,3,4", "b=5,6,7,8", "c=0,0,9,9"])
        self.assertEqual(args.exclude, ["x", "y"])
        self.assertEqual(sorted(pack_field_data.parse_blur(args.blur)), ["a", "b", "c"])


class RotateTest(unittest.TestCase):
    """--rotate: frames from a phone turned while recording are turned upright before the model sees them."""

    def test_rules(self):
        rules = prepare_field_data.parse_rotate(["vid_20261228_225214@14-42=cw", "vid_20261228_225157=ccw",
                                                 "img_20261225_202845_2=180"])
        self.assertEqual(rules[0], ("vid_20261228_225214", 14.0, 42.0, "cw"))
        self.assertEqual(rules[1], ("vid_20261228_225157", 0.0, float("inf"), "ccw"))
        rot = prepare_field_data.rotation_for
        self.assertEqual(rot(rules, "vid_20261228_225214", 14.0), "cw")
        self.assertEqual(rot(rules, "vid_20261228_225214", 42.0), "cw")
        self.assertIsNone(rot(rules, "vid_20261228_225214", 12.0))
        self.assertIsNone(rot(rules, "vid_20261228_225214_2", 20.0))  # another file's id
        self.assertEqual(rot(rules, "vid_20261228_225157", 999.0), "ccw")
        self.assertEqual(rot(rules, "img_20261225_202845_2", None), "180")

    def test_later_rule_wins(self):
        rules = prepare_field_data.parse_rotate(["vid_a@0-60=cw", "vid_a@30-40=180"])
        self.assertEqual(prepare_field_data.rotation_for(rules, "vid_a", 35), "180")
        self.assertEqual(prepare_field_data.rotation_for(rules, "vid_a", 50), "cw")

    def test_repeated_flag_keeps_every_rule(self):
        args = prepare_field_data.build_parser().parse_args(
            ["--source", "x", "--name", "y", "--rotate", "vid_a@1-2=cw", "--rotate", "vid_b=ccw", "vid_c=180"])
        self.assertEqual(args.rotate, ["vid_a@1-2=cw", "vid_b=ccw", "vid_c=180"])
        self.assertEqual(prepare_field_data.build_parser().parse_args(["--source", "x", "--name", "y"]).rotate, [])

    def test_bad_rules_rejected(self):
        for bad in ["vid_a@40-14=cw", "vid_a=left", "vid_a@14=cw", "../x=cw", "vid_a@1-2"]:
            with self.assertRaises(ValueError, msg=bad):
                prepare_field_data.parse_rotate([bad])


if __name__ == "__main__":
    unittest.main()
