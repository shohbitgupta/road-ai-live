"""The label set for RoadAI field data, shared by preparation, Label Studio and export.

Ids are positions in LABELS and never change: new labels are appended (ontology section 6: existing codes
keep their meaning). Ids 0-3 are the RDD2022 classes the current model is trained on; the others are
labelled now so the images need not be labelled again when the taxonomy grows.
"""

from __future__ import annotations

from xml.sax.saxutils import quoteattr

# (code, name, colour, hint). Colours match the Android app's boxes.
LABELS = [
    ("D00", "Longitudinal crack", "#00AAFF", "Crack along the road"),
    ("D10", "Transverse crack", "#FFC800", "Crack across the road"),
    ("D20", "Alligator crack", "#FF00C8", "Network of connected cracks"),
    ("D40", "Pothole", "#FF0000", "Hole with depth, also when filled with water or mud, and at the road edge"),
    ("speed_breaker", "Speed breaker", "#00C853", "Not damage: labelled so the model learns it is not a pothole"),
    ("open_gap", "Open gap / broken edge", "#AA00FF", "Broken or open gap at a road edge, a corner or a concrete-slab joint"),
    ("ignore", "Cannot judge", "#9E9E9E", "Area you cannot judge (covered by mud, too dark, blurred): left out of training"),
    ("broken_area", "Large broken area", "#FF6D00",
     "Surface broken or missing over a large area, about 1 m across or more (3-4 tiles): one box around all of it. "
     "A clearly deeper hole inside also gets its own D40 box"),
    ("human", "Person", "#3D5AFE", "Not damage: a person, so frames can be found and blurred before anyone else sees them"),
    ("uneven_patch", "Uneven surface / rough patch", "#00BFA5",
     "Surface that is rough, wavy, bumpy or sunken, or a patch repaired unevenly, without a clear hole: one box around it. "
     "A flat repair level with the road is not damage"),
]
CODES = [code for code, *_ in LABELS]
CLASS_ID = {code: i for i, code in enumerate(CODES)}
TRAINED = ["D00", "D10", "D20", "D40"]  # what the current model learns (taxonomy rdd2022-4cls-v1)
IGNORE = "ignore"
# How the 4-class training set treats every other label:
BACKGROUND_FOR_4CLS = ["speed_breaker", "human"]  # not damage: left unlabelled, so the model learns it is not damage
GREY_FOR_4CLS = ["open_gap", "ignore", "broken_area", "uneven_patch"]  # damage it has no class for, or unclear: painted grey
# Stored as text, so new conditions can be added anywhere; append them to keep the interface familiar.
CONDITIONS = ["night", "mud", "wet", "construction_zone", "unpaved", "blurry", "people_visible", "paver_tiles"]
SKIP = "skip: unusable"


def label_config_xml() -> str:
    """Label Studio labelling interface for this label set."""
    labels = "\n".join(
        f"    <Label value={quoteattr(code)} background={quoteattr(colour)} hint={quoteattr(f'{name}: {hint}')}/>"
        for code, name, colour, hint in LABELS
    )
    conditions = "\n".join(f"    <Choice value={quoteattr(c)}/>" for c in CONDITIONS)
    return f"""<View>
  <Header value="Box every defect you can clearly see in this frame. Rules: ml/labelling/README.md"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image" strokeWidth="2" canRotate="false">
{labels}
  </RectangleLabels>
  <Header value="Conditions" size="6"/>
  <Choices name="conditions" toName="image" choice="multiple" showInline="true">
{conditions}
  </Choices>
  <Choices name="frame" toName="image" choice="single" showInline="true">
    <Choice value={quoteattr(SKIP)}/>
  </Choices>
</View>
"""


def yolo_to_ls(cx: float, cy: float, w: float, h: float) -> dict:
    """YOLO centre/size fractions -> Label Studio rectangle (top-left corner and size, percent)."""
    return {"x": (cx - w / 2) * 100, "y": (cy - h / 2) * 100, "width": w * 100, "height": h * 100, "rotation": 0}


def ls_to_yolo(value: dict) -> tuple[float, float, float, float]:
    """Label Studio rectangle (percent) -> YOLO centre/size fractions, clipped to the image."""
    x1 = min(max(value["x"] / 100, 0.0), 1.0)
    y1 = min(max(value["y"] / 100, 0.0), 1.0)
    x2 = min(max((value["x"] + value["width"]) / 100, 0.0), 1.0)
    y2 = min(max((value["y"] + value["height"]) / 100, 0.0), 1.0)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def yolo_line(class_id: int, cx: float, cy: float, w: float, h: float) -> str:
    """One YOLO label line, the same text the app and the edge agent write."""
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
