# P0: Baseline training (Colab)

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

## Testing the notebook without a GPU

The same notebook runs on a laptop in a tiny test mode (3% of images, 1 epoch, 320 px, CPU):

```bash
cd /tmp && ROADAI_LOCAL_TEST=1 ROADAI_PERSIST=/tmp/roadai_persist ROADAI_WORK=/tmp/roadai_work \
  path/to/road-ai-live/ml/.venv/bin/jupyter nbconvert --to notebook --execute \
  path/to/road-ai-live/ml/training/01_rdd2022_india_baseline.ipynb --output /tmp/executed.ipynb
```

The metrics from a test run are meaningless; it only checks that every step works.
