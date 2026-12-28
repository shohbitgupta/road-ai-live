# Labelling field data

These tools turn photos and videos from the phone into labelled frames for training and testing. They cover
night drives, mud and construction roads, speed breakers and broken road edges: the conditions RDD2022 does
not cover well.

| File | What it does |
| --- | --- |
| [prepare_field_data.py](prepare_field_data.py) | Photos and videos in, frames to label out. It drops frames that are too dark, too blurred or repeats. It adds the model's boxes as starting labels and writes the Label Studio files and a preview page. |
| [start_label_studio.sh](start_label_studio.sh) | Starts Label Studio. Only this computer can reach it, and it sends nothing out. |
| [export_labels.py](export_labels.py) | Label Studio export in, YOLO labels out: all 10 labels, plus a 4-class set the current model can use. |
| [pack_field_data.py](pack_field_data.py) | Labelled outings in, one zip for training on Colab out, with people blurred. |
| [roadai_labels.py](roadai_labels.py) | The label set, shared by all of them. |

**Privacy:** frames can show people and number plates, so everything stays outside the repository, in
`~/Downloads/roadai_field/`. Each frame is re-encoded without its metadata, so no GPS and no camera details.
Do not upload these frames to any online service.

## Labels

Ids are fixed: new labels are only ever added at the end, so old label files keep their meaning.

| Id | Label | Box it when | Notes |
| --- | --- | --- | --- |
| 0 | `D00` longitudinal crack | a crack runs along the road | |
| 1 | `D10` transverse crack | a crack runs across the road | |
| 2 | `D20` alligator crack | connected cracks form a net | one box around the whole cracked area |
| 3 | `D40` pothole | a hole has depth, also when it is filled with water or mud, and also at the road edge or a corner | box the hole itself, not the wet area around it; one box per hole; if a few holes merge, one box. Larger than about 1 m across: `broken_area` |
| 4 | `speed_breaker` | a speed breaker (hump or strip) | **not damage.** It is labelled so the model learns it is not a pothole. A pothole on a breaker gets its own `D40` box as well |
| 5 | `open_gap` | an edge is broken, a corner has a gap, or a joint between concrete slabs has opened | a plain sealed joint is not a gap |
| 6 | `ignore` | you cannot tell what an area is: mud covers the surface, it is too dark, or motion blur hides it | use it sparingly, never for normal road |
| 7 | `broken_area` large broken area | the surface is broken or missing over a large area, about 1 m across or more (3–4 tiles), often ragged or running along the street | one box around all of it, including covers or rubble inside. A clearly deeper hole inside also gets its own `D40` box |
| 8 | `human` | a person anywhere in the frame | **not damage.** Box each person, so these frames can be found and blurred before they are shared. Also tick the `people_visible` condition |
| 9 | `uneven_patch` uneven surface | the surface is rough, wavy, bumpy or sunken, or a patch was repaired unevenly, but there is no clear hole | one box around the uneven part. A clear hole inside gets its own `D40` box. A flat repair, level with the road, is not damage |

Keys **8**, **9** and **0** pick `broken_area`, `human` and `uneven_patch`. The current model knows only `D00`–`D40`.
For its training set, `open_gap`, `ignore`, `broken_area` and `uneven_patch` areas are painted grey, and
`speed_breaker` and `human` stay in as examples of what is not damage. All labels are kept in full for a later model
that learns them.

On **paver tiles** (tiled streets and footpaths):

- Missing or broken-out tiles that leave a hole: `D40`, one box per hole.
- Tiles missing over a large area (more than 3–4 tiles across): one `broken_area` box around all of it.
- An open gap along drain slabs or a kerb: `open_gap`.
- Joints between tiles are **not** cracks. Do not box a single cracked tile that is still in place.
- Drain covers, manhole covers, open drains and loose rubble are not damage, so do not box them.

Box rules:

- Draw tight boxes around what you can see. If a defect runs off the edge of the frame, box the part in the frame.
- Repaired patches: a flat patch, level with the road and only a different colour, is not damage, so do not box it.
  A patch you can see is raised, sunken or rough is `uneven_patch`.
- Not damage, so do not box: road markings, shadows, headlight glare, puddles on intact road, tyre marks, vehicles, the car's own mirror.
- If you cannot tell what something is at full zoom, use `ignore` or leave it unboxed. Do not guess.
- Under **Conditions**, tick everything that applies: `night`, `mud`, `wet`, `construction_zone`, `unpaved`,
  `blurry`, `people_visible`, `paver_tiles`. Later these let you measure accuracy by condition, for example
  night vs day, or asphalt vs tiles.
- Choose **skip: unusable** when nothing useful shows: the dashboard, the sky, or a fully blurred frame.
  Label Studio's own **Skip** button means the same.
- Starting boxes come from the current model and are often wrong, especially at night. Delete the wrong
  ones, fix the rest, and add what it missed. Then **Submit**.

## Steps

**1. Get the files onto this computer.** Use the photos and videos as they are (WhatsApp, `adb pull`, or a
USB copy) and put them in one folder, for example `~/Downloads/data_set_whatsapp_roads/`. Prepare each
outing (one drive or walk) separately.

**2. Prepare the frames** (about 10 seconds for a few minutes of video):

```bash
ml/.venv/bin/python ml/labelling/prepare_field_data.py \
    --source ~/Downloads/data_set_whatsapp_roads --name whatsapp_2026-12-25 --tags night
```

Options:

- `--every 1.0`: seconds between video frames.
- `--tags`: conditions ticked in advance on every frame.
- `--conf 0.25`: confidence threshold for the starting boxes.
- `--rotate ID[@FROM-TO]=cw|ccw|180`: turns frames upright when the phone was turned while recording. `ID` is
  the video's or photo's id, as in the frame names (`vid_20261228_225157`). `FROM-TO` gives the seconds of that
  video to turn; leave it out to turn the whole file. `cw` turns a frame a quarter turn clockwise, which is
  right when the sky is on the left. Give one rule per sideways part, for example
  `--rotate 'vid_20261228_225157@6.5-113.5=cw' 'vid_20261228_225214@9.5-28.5=cw'`. Frames are turned before
  the model adds its starting boxes. To find the sideways parts, run once without `--rotate`, look through
  `preview.html`, then delete the folder and run again.

The output is `~/Downloads/roadai_field/<name>/`: `images/`, `prelabels/`, `rejected/`, `manifest.json`,
`label_studio/` and `preview.html`. Open `preview.html` in a browser to see every frame, with the model's
boxes and the frames that were left out.

**3. Start Label Studio:**

```bash
ml/labelling/start_label_studio.sh       # open http://127.0.0.1:8080
```

The first time, sign up with any email and password: the account lives only on this computer. Label Studio
is installed in its own environment, and the script tells you how to install it if it is missing.

**4. Set up a project** (steps for Label Studio 1.23). One project can hold all outings.

1. **Create Project** with any name, for example `road-pothole-ai`.
2. **Settings** → **Labeling Interface** → **Code**. Replace everything with the contents of
   `~/Downloads/roadai_field/<name>/label_studio/config.xml`, then **Save**. Every outing writes the same
   file. To copy it: `pbcopy < ~/Downloads/roadai_field/<name>/label_studio/config.xml`.
3. **Settings** → **Cloud Storage** → **Add Source Storage**. This only lets Label Studio show the frames:
   - Provider: **Local Files** → **Next**.
   - Storage Title: the outing name. Absolute local path: `/Users/<you>/Downloads/roadai_field/<name>/images`.
     **Test Connection** → **Next**.
   - Import method: **Files** → **Next**.
   - Press **Save**, not **Save & Sync**. Syncing would add every frame a second time, without the starting
     boxes.
4. Open the project → **Import** → upload `~/Downloads/roadai_field/<name>/label_studio/tasks.json` →
   **Import**. This adds every frame with its starting boxes and conditions.
5. **Settings** → **Annotation** → **Prelabeling**: turn on **Use predictions to prelabel tasks**, choose the
   model that step 2 printed (for example `rdd_yolo11n_416_fp32.onnx 13bb0be0`, the app's model since 27 Dec 2026),
   and **Save**. Without this, the starting boxes stay hidden.

For each later outing, repeat steps 3 and 4. When the app's model has changed since the last outing, step 2
prints a new name: choose it in step 5 too, or the new outing's starting boxes stay hidden.

**5. Label.** Open each frame, fix the boxes, tick the conditions, and **Submit**. Labels are saved in
`~/Downloads/roadai_field/label_studio_data/`, so you can stop and continue later.

**6. Export and convert.** In the project, **Export** → **JSON** → **Export**. Then:

```bash
ml/.venv/bin/python ml/labelling/export_labels.py \
    --export ~/Downloads/project-1-at-<date>.json \
    --dataset ~/Downloads/roadai_field/whatsapp_2026-12-25
```

This writes `<dataset>/labelled/`:

| Path | Contents |
| --- | --- |
| `labels/<id>.txt` | Every box, with the ids in `classes.txt` (0–9). This is the full record to keep. |
| `labels.json` | Each frame's status (labelled, skipped or not labelled), its conditions and box counts. |
| `train_4cls/` | What the current model can learn from: `D00`–`D40` only. Open gaps, large broken areas, uneven patches and `ignore` areas are painted grey, the same colour Ultralytics pads with, so the model is neither rewarded nor punished there; a `D40` box inside a broken area stays visible. Speed breakers and people stay in, unlabelled, so the model learns that they are not damage. Includes a `dataset.yaml`. |

You can run the export again at any time. It rebuilds `labelled/` from the latest export. If the project
holds several outings, use the same export file and run the command once per outing (`--dataset` each
time). Frames from the other outings are passed over.

**7. Test the model on your labels.** After exporting, score the app's model on one or more outings:

```bash
ml/.venv/bin/python -I ml/eval/evaluate_field.py \
    ~/Downloads/roadai_field/whatsapp_2026-12-25 ~/Downloads/roadai_field/whatsapp_tiles_2026-12-25
```

It runs the model on the original frames, as the phone camera saw them, and prints:

- AP, precision and recall for `D00`–`D40` at the app's settings;
- how many labelled damaged areas of every kind got a model box (centred on it);
- where the other boxes landed (a speed breaker, a person, plain road);
- a confidence sweep, and results per outing, photo or video, and condition.

A model box that lies mostly on damage the model has no class for (`broken_area`, `open_gap`, `uneven_patch`)
or on an `ignore` area counts as neither right nor wrong. Pass `--model` to score another ONNX model, for
example the one notebook 02 trains. The full report, which names every frame, is written to
`~/Downloads/roadai_field/eval/`, next to the frames.

**8. Pack for training.** To train on Colab ([notebook 03](../training/README.md#notebook-03-night-field-data)),
pack the outings into one zip:

```bash
ml/.venv/bin/python ml/labelling/pack_field_data.py \
    ~/Downloads/roadai_field/whatsapp_2026-12-25 ~/Downloads/roadai_field/whatsapp_tiles_2026-12-25
```

It takes each labelled frame's `train_4cls` copy and blurs every `human` box, so faces cannot be read. Number plates
are not labelled, so they are blurred only where you say: `--blur <frame id>=x1,y1,x2,y2` (percent of the image,
as Label Studio shows it), or leave a frame out with `--exclude <frame id>`. The zip goes to
`~/Downloads/roadai_field/upload/`. Nothing is sent anywhere: you upload it to your own Google Drive.

## Using a small dataset

A few hundred frames from one or two outings are too few to train on alone, but they still help:

1. **Test first.** Score the current model and each new model on the labelled frames. This shows how they do at
   night and in mud, which the RDD2022 test set cannot show. Use `ml/eval/evaluate_field.py` (step 7), or
   `yolo val` with `train_4cls/dataset.yaml`.
2. **Keep each outing on one side.** Frames from one video, or one evening's photos, look alike. If some
   go to training and others to testing, the test score is too high. `manifest.json` names each frame's
   outing: put a whole outing in training or a whole outing in testing.
3. **Train once there are three or more outings.** Train on all but one outing, test on the one held out,
   and add the training outings to RDD2022 with each frame listed 3–5 times. Ultralytics keeps repeated
   lines in a list file, so a small set is not drowned out by thousands of RDD2022 images. Notebook 03 does
   this for every outing in turn.
4. **Keep collecting.** The app's **Save clean frames** option saves one raw frame a second with starting
   boxes. It is the easiest way to get more frames from real drives.

**Augmentation** cannot replace this. Training already flips images and varies brightness, colour and
scale, and it builds mosaics. That helps the model cope with small changes. But it cannot create headlight
glare, a puddle hiding a pothole, or mud on a road; only real frames show those (decision D2 in
[docs/](../../docs/RoadAI_Live_Design_Decisions.md)).

## Notes

- **Video from WhatsApp** is cut down to about 480×850 px and heavily compressed. When you can, copy the
  original files with `adb pull` or USB: small cracks survive only in the originals.
- **Tiled surfaces** look nothing like the asphalt the model learnt from, and photos taken while standing look
  down at the surface from close by, unlike the view from a car. Tag them `paver_tiles` and test on them
  separately before deciding to train on them.
- Photos sent through WhatsApp lose the time and place they were taken, so each outing is one group (step 2
  in [Using a small dataset](#using-a-small-dataset)).
- **Thresholds** in `prepare_field_data.py` were set from the first night outing:
  - mean brightness under 25 means too dark;
  - Laplacian variance under 8 at 640 px means too blurred, and under 15 the frame is pre-ticked `blurry`.
  
  Frames left out are kept in `rejected/`, so you can check them.

## Tests

```bash
ml/.venv/bin/python -m unittest discover -s ml/labelling/tests
```

These cover:

- the fixed label ids and the Label Studio interface;
- box conversion, using the same YOLO line format as the app and the edge agent;
- `--rotate` rules for turning sideways video parts upright;
- the export: which annotation is used, skipped frames, grey areas (with a pothole inside kept visible), background frames, and rejection of unknown items and labels;
- packing for training: people and `--blur` areas blurred, labels kept, frames left out with `--exclude`.
