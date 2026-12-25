# RoadAI Live: Android camera app (P3)

The app shows the phone's camera with live road-damage boxes from the MVP model (YOLO11n, FP32, 416 px). Press **Start** to record an inspection session: every processed frame, inference run and detection is saved on the phone as ontology events, in the same format as the edge agent (P1).

It is the first version of the real app, for road testing. GPS (P4), offline sync (P5) and tracking (P2) come later.

## What you see

```text
┌──────────────────────────────────────────────────────────────┐
│ YOLO11n FP32 416 px · CPU 4 threads · camera 1280x720        │
│ 14.8 FPS · model 52 ms · thermal LIGHT · battery 29.1 °C     │
│ ● REC INS-2026-161500 · 03:21 · 12 detections                │
│                                                    ┌───────┐ │
│        [ D40 Pothole 0.62 ]                        │ Stop  │ │
│        └──────────────┘                            └───────┘ │
│                                                 ☑ Save       │
│                                                   snapshots  │
│                                                 ☐ Save clean │
│                                                   frames     │
│ Saved INS-2026-155900: 31 detections in 20261225_155900      │
└──────────────────────────────────────────────────────────────┘
```

- **Boxes** appear live before you press Start; nothing is saved until you do.
- **FPS** counts frames the model processed in the last 2 seconds, with the camera and preview running. **model** is the median time per frame over the last 30 frames. Decision D9 needs at least 8 FPS in the car.
- **thermal** is Android's thermal status (`NONE`, `LIGHT`, `MODERATE`, `SEVERE`...). The phone slows down from `MODERATE` on.
- **Save snapshots** (on by default) saves an annotated JPEG of a frame with detections, at most one every 2 seconds, for review afterwards.
- **Save clean frames** (off at every launch) saves training data: see [Collecting training frames](#collecting-training-frames).

The screen stays on, in landscape. Hold or mount the phone **landscape**, facing the road ahead.

## Build and install

From the repo root:

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
cd mobile/app && ./gradlew assembleRelease && cd ../..
adb install -r mobile/app/app/build/outputs/apk/release/app-release.apk
```

- Without Android Studio: `mobile/app/local.properties` needs `sdk.dir=/Users/<you>/Library/Android/sdk` (git-ignored), as for the benchmark app ([mobile/benchmark/README.md](../benchmark/README.md)).
- The build takes the model from the benchmark app's assets, where `ml/speed_check/export_models.py` puts it, and fails with the export command if it is missing. It also writes `models/model_info.json` (model checksum, source weights, training dataset version) from `manifest.json` and the trained-model card, without local file paths.
- Use the **release** build: debuggable builds run the Kotlin pre- and post-processing much slower. It is signed with the debug key, for local testing only.
- The app is `com.roadai.live` ("RoadAI Live"); the benchmark app (`com.roadai.live.benchmark`) stays installed next to it.

On first launch, allow camera access.

## Road test checklist

1. **Before driving:** charge the phone, close other apps, and let the phone cool to room temperature.
2. **Mount or hold:** landscape, facing forward, road in the lower two-thirds, horizon in the upper third. The driver never handles the phone: use a mount or a passenger.
3. **Conditions:** daylight on a dry road first. The training photos are all daytime and dry (overcast and hazy days included; no night, no rain found). Record night or rain only as a separate, labelled stress test.
4. **Record:** press Start, drive 10 minutes or more over roads with known potholes or cracks, press Stop.
5. **Watch:** FPS and thermal status. The open question from D9 is whether the full app holds 8 FPS in a hot car.
6. **Afterwards:** pull the session (below) and look at `run.json` and the snapshots.

## Getting sessions off the phone

Each session is a folder on the phone, named after its start time:

```bash
adb pull /sdcard/Android/data/com.roadai.live/files/sessions mobile/app/
```

This copies them to `mobile/app/sessions/` (git-ignored: snapshots and clean frames can show people and number plates).

```text
sessions/20261225_161500/
├── events.jsonl   # one event per line, written while recording
├── run.json       # summary, written at Stop
├── frames/        # snapshots: FRM-000123.jpg (with "Save snapshots")
└── clean/         # training frames (with "Save clean frames")
    ├── classes.txt          # D00, D10, D20, D40: line n is class id n
    ├── FRM-000123.jpg       # the camera frame, no boxes drawn
    └── FRM-000123.txt       # the model's boxes as a YOLO pre-label
```

Uninstalling the app deletes its sessions, so pull them first.

### Events

Same envelope and field names as the edge agent ([edge/README.md](../../edge/README.md#events)), so the same tools read both:

| `event_type` | When | Notes for the phone |
|--------------|------|---------------------|
| `inspection_session` | Start | `capture_source: PHONE_CAMERA`, phone model, app and ONNX Runtime versions, a per-install device id |
| `session_state_change` | every change | `CREATED → READY → ACTIVE`, `ACTIVE ⇄ PAUSED` when the app leaves or returns to the screen, then `COMPLETED` (or `INTERRUPTED`) |
| `model_version` | Start | Same `model_version_id` as P1 for the same model file (derived from its checksum) |
| `inference_configuration` | Start | Thresholds and pre-processing; the runtime is `onnxruntime-android` |
| `video_stream` | first frame | `source_kind: CAMERA`, frame size, `KEEP_ONLY_LATEST` frame delivery |
| `video_frame` | each processed frame | `capture_timestamp` from the camera sensor clock (`capture_timestamp_source: SENSOR_CLOCK`, or `RECEIVE_CLOCK` if the phone's sensor uses another clock) |
| `model_inference_run` | each processed frame | Adds `frame_conversion_latency_ms` (camera image to bitmap) to the P1 fields |
| `detection_observation` | each box | Normalized box, model version, source-frame time, `location_status: UNAVAILABLE` until P4 |
| `evidence_asset` | each snapshot | `ANNOTATED_IMAGE`, `is_original: false`, checksum |
| `evidence_asset` | each clean frame | `FRAME`, `is_original: true`, checksum, `frame_id`, and `pre_label` (file, model version, `reviewed: false`) |

The camera keeps only the newest frame, so when the model is busy, frames are dropped rather than queued. The live view never lags behind the road. Dropped camera frames are not counted. `frame_sequence` is the order in which frames reached the app.

### `run.json`

Counts (frames, detections per damage type, snapshots, clean frames), time per stage (camera conversion, preprocess, inference, postprocess) as mean, p50, p90, p99 and max, frames per second while recording, and battery and thermal status at start and end, with the worst thermal status seen.

The `inspection_session` record states what the session keeps besides events (`evidence_policy`: snapshots, raw frames and their interval; the app never keeps video), as BR-20 asks.

### When the app is closed mid-session

- **Home button or another app:** the session goes to `PAUSED`, and back to `ACTIVE` when you return.
- **Back button:** the app closes and the session ends as `COMPLETED`.
- **App swiped away from recent apps, Android killed it, or the phone switched off:** on the next launch, the app finds the session without a `run.json` and closes it as `INTERRUPTED`. If the phone died mid-write, it drops the cut-off last line. No session stays `ACTIVE` forever.

The ontology (7.3) lists only `ACTIVE → INTERRUPTED`; the app also allows `PAUSED → INTERRUPTED` for a session cut off while in the background.

## How it matches P1 and the benchmark

| Part | Source | Checked by |
|------|--------|------------|
| Model file | Same file as the benchmark app (copied at build time, checksum verified at launch) | `model_info.json` sha256 |
| Pre-processing | Benchmark `YoloRunner`: letterbox to 416, gray 114, bilinear, RGB, 0..1 | Same code as the speed test |
| Post-processing | Benchmark `Postprocess.kt` (copied), then mapping back to the frame | `ParityTest`: the same 37 boxes as P1 from the same raw model output, on 12 real test images |
| Records and ids | Same fields, envelope and id scheme as `edge/roadai_edge/records.py` | `RecordsTest`: `model_version_id` equals P1's |

First run on the Galaxy M35 (2026-12-25, indoors, two sessions of 18 s and 10 s, phone cool):

- **Speed:** 15.0 and 13.8 frames per second with camera and preview running. The model took 61–68 ms per frame (p50), about 10–15 ms more than in the model-only benchmark (52.6 ms), because the camera and preview share the CPU. The camera delivers 30 FPS; the app processes about every second frame.
- **Timestamps:** every frame was stamped by the sensor clock (`SENSOR_CLOCK`). A frame reaches the app about 115–125 ms after capture, and its boxes appear about 65 ms later. GPS matching (P4) must use the capture time, which the events record.
- **Still to check:** box alignment on screen (snapshots are drawn on the model's own frame, so they cannot show it), speed over a 10-minute drive in a warm car, and accuracy on real roads. Indoors, the model marks wall scratches and bedsheet patterns as cracks: it has only ever seen roads.

Android pre-processing (Canvas scaling) is not pixel-identical to OpenCV's, so phone confidence scores can differ slightly from P1's on the same frame.

## Collecting training frames

The model needs more examples of what it gets wrong: other camera angles, roads with cracks and potholes
together, long potholes, and things it mistakes for damage. Tick **Save clean frames** before Start, and the
session also saves:

- one camera frame per second (about 8 m apart at 30 km/h), **without boxes drawn**, as JPEG quality 95 at
  1280 × 720 (about 200–400 KB each, roughly 1 GB per hour);
- beside each frame, a `.txt` file with the model's boxes in YOLO format (`class cx cy w h`, fractions of the
  frame), the same format as the training notebooks. An empty file means the model saw nothing.

Frames are saved whether or not the model found damage: empty roads, shadows and patches teach it what is not
damage. If the phone's storage is too slow, a frame is skipped rather than held in memory
(`clean_frames_skipped_storage_busy` in `run.json`).

**The boxes are the model's guesses, not truth.** Load `clean/` into a labelling tool (CVAT or Label Studio both
import YOLO format with `classes.txt`), fix and add boxes, delete wrong ones, then add the reviewed frames to
training. Keep each drive's frames together (all in training, or all in testing), as the notebooks do with
blocks of consecutive images. Raw frames can show faces and number plates: keep them off the repo (the
`sessions/` folder is git-ignored) and blur or delete what is not needed.

Videos filmed with the phone's normal camera app give the same output through the edge agent:
`edge/detect_video.py --source drive.mp4 --clean-frames 1` ([edge/README.md](../../edge/README.md)).

## Tests

```bash
cd mobile/app && ./gradlew testReleaseUnitTest
```

18 JVM tests: post-processing rules, letterbox geometry, parity with P1, ids, timestamps, record checks, session lifecycle, JSON and statistics, and YOLO pre-label format (same cases as P1's). To refresh the parity fixture after a model change:

```bash
ml/.venv/bin/python mobile/app/tools/make_parity_fixture.py ~/Downloads/roadai/export/test_set
```

## Code layout

| File | Role |
|------|------|
| [MainActivity.kt](app/src/main/java/com/roadai/live/MainActivity.kt) | Screen, camera permission, CameraX setup (preview 1080p + analysis 720p, 16:9), status panel, Start/Stop |
| [FrameAnalyzer.kt](app/src/main/java/com/roadai/live/FrameAnalyzer.kt) | Camera frame to bitmap (buffers reused), capture time, runs the detector |
| [Detector.kt](app/src/main/java/com/roadai/live/Detector.kt) | ONNX Runtime session (CPU, 4 threads), pre- and post-processing |
| [Postprocess.kt](app/src/main/java/com/roadai/live/Postprocess.kt) | Threshold and class-aware NMS (copied from the benchmark app) |
| [Geometry.kt](app/src/main/java/com/roadai/live/Geometry.kt) | Letterbox and mapping boxes back to the frame |
| [SessionRecorder.kt](app/src/main/java/com/roadai/live/SessionRecorder.kt) | Session lifecycle, events, snapshots, clean frames, `run.json`, recovery of cut-off sessions |
| [YoloLabels.kt](app/src/main/java/com/roadai/live/YoloLabels.kt) | YOLO pre-labels and `classes.txt` for clean frames |
| [Records.kt](app/src/main/java/com/roadai/live/Records.kt) | Ontology records, ids, checks |
| [OverlayView.kt](app/src/main/java/com/roadai/live/OverlayView.kt) | Boxes on screen and on snapshots |
| [Json.kt](app/src/main/java/com/roadai/live/Json.kt), [Stats.kt](app/src/main/java/com/roadai/live/Stats.kt), [DeviceInfo.kt](app/src/main/java/com/roadai/live/DeviceInfo.kt) | JSON writer, timing statistics, battery and thermal status |
