# Training (Colab)

| Notebook | Trains | Status |
|----------|--------|--------|
| [`01_rdd2022_india_baseline.ipynb`](01_rdd2022_india_baseline.ipynb) | v1: YOLO11n and YOLO26n on RDD2022 India (P0) | Done. YOLO11n is the app's model |
| [`02_rdd2022_all_countries.ipynb`](02_rdd2022_all_countries.ipynb) | YOLO11n on India plus five more RDD2022 countries, compared with v1 on the same India images | Ready to run ([below](#notebook-02-all-rdd2022-countries)) |
| [`03_night_field_finetune.ipynb`](03_night_field_finetune.ipynb) | v1 fine-tuned with our labelled field frames (night and day); scored on night frames it never saw | Ready to run ([below](#notebook-03-night-field-data)) |

## Notebook 01: India baseline (P0)

[`01_rdd2022_india_baseline.ipynb`](01_rdd2022_india_baseline.ipynb) trains the first RoadAI Live road-damage
detectors on **RDD2022 India** and packages them for the phone.

| Setting | Value | Why |
|---------|-------|-----|
| Data | RDD2022 India, 7,706 labelled images | India roads; official RDD2022 release |
| Classes | D00, D10, D20, D40 | Ontology §6 damage taxonomy |
| Split | 80 / 10 / 10 by blocks of 100 consecutive images, seed 42 | Neighbouring video frames must not leak between train and test |
| Models | YOLO11n and YOLO26n from COCO weights | Same speed on the M35; pick the more accurate one on validation, over the classes with 30+ boxes (D17) |
| Input size | 640 px for training; the phone runs the model at 416 px in FP32 | INT8 lost too much accuracy (D10); FP32 at 416 px is the most accurate option that runs at 8 FPS or more (D9) |
| Epochs | 100, early stop after 30 without improvement | Standard fine-tuning budget |

## How to run

1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → choose
   `ml/training/01_rdd2022_india_baseline.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. Allow Google Drive access when asked.

Expect about 2–3 hours per model (4–6 hours total). Everything that matters is saved to
`MyDrive/roadai-live/`:

```text
roadai-live/
├── raw/India.zip                         # cached download (527 MB, only India is fetched)
├── datasets/rdd2022-india-4cls-v1/       # split lists + manifest.json (DatasetVersion)
├── runs/                                 # checkpoints, training curves, evaluations.json
└── export/                               # what you download to the Mac
    ├── yolo11n_best.pt, yolo26n_best.pt
    ├── *_model_card.json                 # ModelVersion record with val + test metrics
    ├── dataset_manifest.json
    ├── calibration_images/               # 200 training images for INT8 calibration
    ├── verify_images/                    # 8 test images with damage, for the ONNX check and the phone
    └── test_set/                         # full test split (786 images + labels, ~55 MB) for the INT8 check
```

### If Colab disconnects

Reconnect, make sure the runtime is still **T4 GPU**, and **Run all** again. Data preparation is redone on
the local disk in a few minutes (the split lists on Drive keep it identical), finished models are skipped,
and an interrupted model **resumes from its last epoch**.

Free Colab sessions can end after a few hours. If the first model keeps being interrupted, that is
expected: each Run all continues where it stopped.

## After training: export to the phone (Mac)

1. Download `MyDrive/roadai-live/export` from Google Drive and unzip it to `~/Downloads/roadai/`, so that
   `~/Downloads/roadai/yolo11n_best.pt` exists.

   If you downloaded the whole `roadai-live` folder instead, the files are one level deeper, in
   `~/Downloads/roadai/export/`. Add `/export` to every path in the commands below, or the script stops with
   "Weights not found". Check with `ls ~/Downloads/roadai/yolo11n_best.pt ~/Downloads/roadai/export/yolo11n_best.pt`.
2. Export the chosen model for the phone, in FP32 at 416 px (decisions D9 and D10). From the repo root
   (replace `yolo11n` if the notebook chose the other model):

   ```bash
   ml/.venv/bin/python ml/speed_check/export_models.py --clean --sizes 416 --no-int8 \
       --models rdd_yolo11n=~/Downloads/roadai/yolo11n_best.pt \
       --verify-dir ~/Downloads/roadai/verify_images
   ```

3. Score it on the full test set, with the phone's own image preparation:

   ```bash
   ml/.venv/bin/python ml/eval/evaluate_onnx.py --test-dir ~/Downloads/roadai/test_set
   ```

   It takes 1–3 minutes per model and saves a JSON report to `ml/eval/results/`. Read the rows for D00, D20
   and D40: D10 has only 5 test boxes, so its score swings by 10+ points when one box is found or missed.

4. Rebuild the benchmark app in Android Studio (release variant) and run the 10-minute sustained test on the
   M35 as in [mobile/benchmark/README.md](../../mobile/benchmark/README.md). D9 stays provisional until this
   test holds 8 FPS or more.

### Re-testing INT8 (decision D10)

INT8 failed on the first models: it lost 4.0 AP50 points (YOLO11n) and 7.6 (YOLO26n) on D00, D20 and D40,
against a limit of 2. To test a new model or a better quantization, export FP32 and INT8 at 640 px into a
separate folder, so the app's models stay untouched, and score both:

```bash
ml/.venv/bin/python ml/speed_check/export_models.py --clean --sizes 640 \
    --models rdd_yolo11n=~/Downloads/roadai/yolo11n_best.pt \
    --calib-dir ~/Downloads/roadai/calibration_images --verify-dir ~/Downloads/roadai/verify_images \
    --assets /tmp/roadai_int8_test
ml/.venv/bin/python ml/eval/evaluate_onnx.py --test-dir ~/Downloads/roadai/test_set \
    --models-dir /tmp/roadai_int8_test/models
```

The last line of each model's report is the D10 verdict, computed on the classes with at least 30 test boxes.

### Notebook started before `test_set/` was added

Notebooks uploaded before 21 Dec 2026 do not export `test_set/`. After step 8 has finished, add a cell at
the end and run it in the same session (if the session has ended, first re-run steps 0–3, which take a few
minutes):

```python
for d in ("images", "labels"):
    shutil.rmtree(EXPORT_DIR / "test_set" / d, ignore_errors=True)
    shutil.copytree(DATA_DIR / d / "test", EXPORT_DIR / "test_set" / d)
(EXPORT_DIR / "test_set" / "classes.txt").write_text("\n".join(CLASSES) + "\n")
print(sum(1 for _ in (EXPORT_DIR / "test_set" / "images").iterdir()), "test images exported")
```

## What to bring back

- The **test** table from step 6 (per-class precision, recall, mAP), or `runs/evaluations.json`.
- The prediction grid from step 7: a quick look tells us more than the numbers about false alarms.

## Notebook 02: all RDD2022 countries

v1 saw only India: 6,140 training images, 68 boxes of transverse cracks (D10), all from a dashboard view. On the
first phone tests it boxed one clear pothole well but missed damage at steep angles and in dense, mixed scenes.
[`02_rdd2022_all_countries.ipynb`](02_rdd2022_all_countries.ipynb) adds the rest of RDD2022, which needs no
labelling:

| Country | Training images used | View |
|---------|---------------------:|------|
| India | 6,140 (v1's split, unchanged) | dashboard |
| China_MotorBike | about 1,780 | camera tilted down from a motorbike: close, steep views, mostly cracks (1,096 D10 boxes in all) |
| Czech, Japan, Norway, United States | about 23,700 | forward from a car |
| China_Drone | left out | straight down from a drone, a view the phone never has |

How it keeps the comparison with v1 fair:

- **India's split is v1's exactly**, checked against the sha256 of v1's lists. The India test set it exports is
  byte-identical to v1's `test_set/` (checked in the local test run).
- **Validation is India only**, so the best epoch is the best for Indian roads. The other countries are split
  90% train / 10% test by blocks of 100 images, and each test part is scored separately.
- **Same recipe** as v1: YOLO11n from COCO weights at 640 px. Set `START_FROM = "v1"` to fine-tune v1's weights
  instead (faster, but then two things change at once).
- The notebook scores **v1 and the new model on the same images**: India validation (decides, on D00, D20 and D40
  as in D17), India test at 640 and at 416 px (the phone's size), and each country's test part.

### How to run

Same as notebook 01: upload it to Colab, choose a **T4 GPU**, **Run all**. It shares `MyDrive/roadai-live/` with
notebook 01 and reuses `raw/India.zip`, v1's split lists and v1's weights from there.

- **First run:** about 30–60 minutes of data preparation. Each country's zip is copied out of the 13 GB release
  on its own (Norway alone is 10.6 GB), labels are converted with notebook 01's rules, and photos larger than
  1024 px are shrunk (Norway's are 3650 × 2044; training is at 640 anyway). The result is saved to
  `MyDrive/roadai-live/prepared/` (about 5 GB of Drive space); raw downloads are deleted from the Colab disk.
- **Training:** about 6 minutes per epoch on a T4, so roughly 4 hours for 40 epochs (v1 took 71 s per epoch on
  one fifth of the images). If Colab disconnects, **Run all** again: prepared data is reused and training resumes.

```text
roadai-live/
├── prepared/<country>_rdd2022-4cls-v1-max1024-q95.zip   # converted data per country (cached)
├── datasets/rdd2022-all-4cls-v1/      # split lists per country + manifest.json (DatasetVersion)
├── runs/yolo11n_rdd2022-all-4cls-v1_640/  # checkpoints and curves; evaluations_rdd2022-all-4cls-v1.json
└── export_all/                        # what you download to the Mac (v1's export/ is left untouched)
    ├── yolo11n_best.pt, yolo11n_model_card.json
    ├── dataset_manifest.json, evaluations.json
    ├── verify_images/                 # the same 8 India test images as v1's
    └── test_set/                      # India test split, identical to v1's (786 images)
```

### After training

Step 8 of the notebook lists the Mac commands: export the new model at 416 px into a separate folder, score it
and v1 on India's test set with `ml/eval/evaluate_onnx.py`, and only if it is better, export it under the app's
model name and rebuild the app. Bring back the comparison tables from step 5 and the prediction grids from step 6.

## Notebook 03: night field data

The night test (27 Dec 2026, [ml/eval/evaluate_field.py](../eval/evaluate_field.py)) scored v1 on 103 labelled
night frames from our own streets: it found **1 of 65 potholes**. v1 has seen only daytime photos.
[`03_night_field_finetune.ipynb`](03_night_field_finetune.ipynb) fine-tunes v1 with our labelled field frames (night
outings, and daytime outings from the same streets) mixed into RDD2022 India. The first run (27 Dec, three night
outings) found 7 of those 65 potholes on outings it had not seen, and its app model became the app's model.

| Setting | Value | Why |
|---------|-------|-----|
| Day data | RDD2022 India, v1's split exactly | Keeps daytime skill; validation stays India val, as in v1 |
| Field data | Every labelled field frame, night and day, each listed 5 times (`FIELD_REPEAT`) | A few hundred frames would vanish among 6,140 RDD images. An outing counts as night when most of its frames carry the `night` condition |
| Start | v1's weights, 25 epochs, SGD at learning rate 0.005 | Fine-tuning: faster, and keeps what v1 learned |
| Check models | One per night outing, with that outing held out; daytime outings always train (`HOLD_OUT`: `"night"`, `"all"` or a list of outings) | Frames from one outing look alike, so an outing is all in training or all in testing. The first three night outings hold the same 65 potholes, so their rows compare with the first run's 7 of 65 and v1's 1 of 65 |
| App model | Trained on every outing | The candidate for the phone; its night score is estimated by the check models |
| Simulated night (`NIGHT_SIM`) | 30% of the day training photos added again with a night look ([night_sim.py](night_sim.py)); 0 turns it off | Real night frames are few. Measured on our night frames, the phone records them about as bright as by day (auto exposure), with a dark sky, light pooled on the road, lamp colour, haze and soft detail, so the copies imitate that rather than just darkening. Nothing moves, so labels stay valid. It cannot make oncoming glare or wet reflections |

### How to run

1. On the Mac, export the labels (`ml/labelling/export_labels.py`), then pack them with people blurred:

   ```bash
   F=~/Downloads/roadai_field
   ml/.venv/bin/python ml/labelling/pack_field_data.py $F/whatsapp_2026-12-25 $F/whatsapp_tiles_2026-12-25 \
       $F/whatsapp_2026-12-27 $F/whatsapp_night_2026-12-28 $F/whatsapp_day_2026-12-27 --blur <areas>
   ```

   Number plates are not labelled, so they are blurred only where you say: `--blur <frame id>=x1,y1,x2,y2` (percent
   of the image), or leave a frame out with `--exclude <frame id>`. Several areas can follow one `--blur`, or repeat
   `--blur`.
2. Upload `~/Downloads/roadai_field/upload/roadai_field_<date>.zip` to `MyDrive/roadai-live/field/` (do not unzip).
3. Upload the notebook to Colab, choose a **T4 GPU**, **Run all**. It reuses `raw/India.zip`, v1's split lists and
   v1's weights from `MyDrive/roadai-live/`, like notebook 02.

Expect about 15 minutes of data preparation, then about 45 minutes per model (35 with `NIGHT_SIM = 0`): about
4 hours for four night check models and the app model. If Colab disconnects, **Run all** again: finished models are skipped and an interrupted
one resumes.

```text
roadai-live/
├── field/roadai_field_<date>.zip         # you upload this
├── datasets/rdd2022-india-field_<date>[-sim30]-4cls-v1/manifest.json   # DatasetVersion: day lists, field pack, runs
├── runs/yolo11n_…_holdout-<outing>/, …_all-outings/            # checkpoints and curves
└── export_night/ or export_night_sim30/  # what you download to the Mac; each NIGHT_SIM setting has its own
    ├── yolo11n_<model>_best.pt, yolo11n_<model>_model_card.json
    ├── runs.json                         # outings each model trained on and held out
    └── evaluations.json, dataset_manifest.json, field_manifest.json
```

### After training

Step 5 prints three tables: **potholes found** and **cracks along the road (D00) found** on the held-out outings
(check models vs v1, with the number of boxes drawn, to spot false alarms) and the **India test** score at 416 px
for every model. With simulated night on, the tables also show the same models trained without it (`no sim`), if that earlier run is on Drive. Step 7 prints the
Mac commands with this run's names: export each model to ONNX at 416 px into `onnx/` inside the downloaded export
folder (for example `~/Downloads/export_night_sim30/onnx/`), score each check
model with `ml/eval/evaluate_field.py` on the original frames of the outing it never saw, and score the app model
on the India test set. Export the app model under the app's name only if it finds clearly more potholes at night
and keeps its India test score.

## Testing a notebook without a GPU

The notebooks run on a laptop in a tiny test mode (3% of training images, 1 epoch, 320 px, CPU):

```bash
cd /tmp && ROADAI_LOCAL_TEST=1 ROADAI_PERSIST=/tmp/roadai_persist ROADAI_WORK=/tmp/roadai_work \
  path/to/road-ai-live/ml/.venv/bin/jupyter nbconvert --to notebook --execute \
  path/to/road-ai-live/ml/training/01_rdd2022_india_baseline.ipynb --output /tmp/executed.ipynb
```

For notebook 03, also put the field zip into `ROADAI_PERSIST/field/`; the test trains every model for 1 epoch on 3% of India.
`ROADAI_NIGHT_SIM` sets `NIGHT_SIM` for the test (for example `0` to test without simulated night).

The night simulation has its own tests (no GPU needed):

```bash
ml/.venv/bin/python -m unittest discover -s ml/training/tests
```

They check that a pothole stays visible in its box, that bright road is never burnt out to flat white, that the
brightness matches real night frames, and that the result repeats for the same seed.

For notebook 02, the test uses India and China_MotorBike (a 192 MB download; set `ROADAI_COUNTRIES` to change
it). Put a copy of `raw/India.zip`, and optionally v1's `datasets/` lists and `runs/…/weights/best.pt`, into
`ROADAI_PERSIST` first, in the same folders as on Drive, to test the reuse paths and the comparison with v1.

The metrics from a test run are meaningless; it only checks that every step works. If training stops with
`No module named '_lzma'`, the Mac's Python was built without xz support (torchvision imports `lzma`); Colab is
not affected. Reinstall Python after `brew install xz`, or for a test run only, put a stub `lzma.py` that defines
`open()` on `PYTHONPATH`.
