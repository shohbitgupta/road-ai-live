# Edge agent: road-damage detection on recorded video (P1)

The agent runs the MVP model (YOLO11n, FP32, 416 px) on a recorded road video and writes what it finds as ontology records: frames, inference runs and detections. It gives the same boxes as the Android app and as the code that scored the model, so a video run here shows what the phone would detect.

Use it to:

- check the model on your own road footage before the camera app exists (P3);
- produce detection streams to build and test tracking (P2) and the backend (P6) against;
- review detections by eye with an annotated video.

It also reads webcams and RTSP streams, so the same code can later run on a laptop or next to a CCTV camera (see "Kept cheap for later" in the [design decisions](../docs/RoadAI_Live_Design_Decisions.md)).

## Quick start

1. Record a road video with the phone, held steady and facing the road ahead (for example on a dashboard mount).
2. Copy it to the Mac.
3. Run from the repo root:

```bash
ml/.venv/bin/python edge/detect_video.py \
    --source ~/Movies/20261225_103000.mp4 \
    --fps 15 \
    --start-time 2026-12-25T10:30:00+05:30 \
    --capture-source PHONE_CAMERA --capture-device SM-M356B \
    --annotated-video --save-frames
```

The run folder is printed at the end, by default `edge/runs/<date>_<time>_<video name>/`. Open `annotated.mp4` to see the boxes.

`ml/.venv` already has everything the agent needs. On another machine, `pip install -r edge/requirements.txt` is enough (numpy, OpenCV, ONNX Runtime; no PyTorch).

The model comes from the Android app's assets (`mobile/benchmark/app/src/main/assets/models/rdd_yolo11n_416_fp32.onnx`). If it is missing, export it as described in [ml/training/README.md](../ml/training/README.md) ("After training").

## Options

| Option | Default | What it does |
|--------|---------|--------------|
| `--source` | required | Video file, webcam index (`0`) or stream URL (`rtsp://...`) |
| `--fps` | every frame | Process about this many frames per second. `15` matches the phone's sustained speed (decision D9) |
| `--start-time` | none | Wall-clock time of the first frame, with UTC offset. Without it, frames of a recorded video keep their offset in the video but get no capture time |
| `--capture-source` | `IMPORTED_VIDEO` for files, `OTHER` for live | Where the footage came from: `PHONE_CAMERA`, `VEHICLE_CAMERA`, `IMPORTED_VIDEO`, `OTHER` |
| `--capture-device` | none | Phone or camera model that recorded it, e.g. `SM-M356B` |
| `--annotated-video` | off | Write `annotated.mp4`: the processed frames with boxes drawn |
| `--save-frames` | off | Save an annotated JPEG of every frame that has a detection |
| `--clean-frames SECONDS` | off | Every SECONDS of video, save the frame **without boxes** plus the model's boxes as a YOLO pre-label, in `clean/`, for building training data (see below) |
| `--conf`, `--iou`, `--max-det` | 0.25, 0.45, 300 | Thresholds. The defaults are the app's operating point; change them only to experiment |
| `--threads` | ONNX Runtime decides | CPU threads for the model |
| `--max-frames` | all | Stop after this many processed frames |
| `--live` / `--no-live` | live for webcams and streams | Live mode keeps only the newest frame, so a slow model skips frames instead of falling behind. On a file it replays the video in real time |
| `--model`, `--model-card` | app model; card found through `manifest.json` | Another ONNX model, and the trained-model card from the Colab notebook |
| `--out`, `--name` | `edge/runs`, date + video name | Where the run folder goes |

**Finding the start time of a phone video.** The Samsung camera names videos after the moment recording started, in local time: `20261225_103000.mp4` started at 10:30:00 on 25 Dec 2026. In India that is `--start-time 2026-12-25T10:30:00+05:30`. Capture times matter from P4 on, when detections are matched to GPS readings by timestamp.

## Output

```text
edge/runs/20261225_160000_road/
├── events.jsonl      # one event per line, in the order they happened
├── run.json          # summary: source, model, settings, counts, timing
├── annotated.mp4     # with --annotated-video
├── frames/           # with --save-frames: FRM-000123.jpg for each frame with a detection
└── clean/            # with --clean-frames: training frames
    ├── classes.txt   # D00, D10, D20, D40: line n is class id n
    ├── FRM-000001.jpg    # the frame as decoded from the video, no boxes drawn (JPEG quality 95)
    └── FRM-000001.txt    # the model's boxes in YOLO format: "class cx cy w h", fractions of the frame
```

The source video is never copied. Annotated video and frames are recorded as derived evidence (`is_original: false`), so they cannot be mistaken for original footage. Clean frames are recorded as `FRAME` evidence with `is_original: true` and their pre-label (`reviewed: false`). The `inspection_session` record lists what the run keeps (`evidence_policy`). Run folders are git-ignored because footage can show people and number plates.

**Training frames from a phone video.** Film a drive with the phone's normal camera app, then:

```bash
ml/.venv/bin/python edge/detect_video.py --source ~/Downloads/20261225_103000.mp4 --clean-frames 1 --quiet
```

This saves one frame per second of video, with or without detections, on a fixed grid of video time. The
pre-labels are the model's guesses: correct them in a labelling tool (CVAT or Label Studio import YOLO format with
`classes.txt`) before training on them. The Android app writes the same `clean/` folder with **Save clean frames**
([mobile/app/README.md](../mobile/app/README.md#collecting-training-frames)).

### Events

Every line of `events.jsonl` has the same envelope, so a later sync step (P5) can upload any event unchanged:

```json
{"schema": "roadai.edge.v1", "event_type": "detection_observation", "event_id": "<uuid>",
 "session_id": "<uuid>", "recorded_at": "2026-12-25T10:30:01.000Z", "data": {...}}
```

`event_id` is created once, when the event is written. The server will use it to ignore repeated uploads (BR-14).

| `event_type` | How many | Main fields in `data` |
|--------------|----------|-----------------------|
| `inspection_session` | 1 | label `INS-2026-153932`, capture source, capture device, processing device |
| `session_state_change` | 4 or more | previous and new state (`CREATED → READY → ACTIVE → COMPLETED`, or `INTERRUPTED`), actor, reason, time |
| `model_version` | 1 | model file checksum, precision, input size, classes, trained model it came from, training dataset version |
| `inference_configuration` | 1 | preprocessing (letterbox, 416 px, gray 114, RGB, 0..1) and post-processing (thresholds, NMS) |
| `video_stream` | 1 | file name and checksum, frame rate, frame count, size, duration |
| `video_frame` | 1 per processed frame | label `FRM-000001`, position in the video, `media_offset_ms`, `capture_timestamp`, size |
| `model_inference_run` | 1 per processed frame | label `INF-000001`, status, start and end time, latency of each stage, detection count |
| `detection_observation` | 1 per box | label `DET-000001`, damage type (`D40` Pothole), confidence, normalized box, source frame time, `location_status: UNAVAILABLE` |
| `evidence_asset` | with `--save-frames`, `--annotated-video` or `--clean-frames` | type, file, checksum, the frame or video it was made from; for clean frames, the pre-label file |

A detection's box uses the ontology convention: `x_min, y_min, x_max, y_max` from 0 to 1 relative to the original frame, with the frame's pixel size kept. Every detection carries its run, frame, model version and configuration ids, plus its source-frame time (acceptance criterion 4).

Ids: every record has a random UUID. The model version and configuration ids are derived from their content, so the same model file with the same settings always gets the same ids and runs can be compared. Labels such as `DET-000001` count up within a session; they are for people and are not unique across sessions.

### `run.json`

The run summary. It includes:

- the session, with its final state and full state history;
- the source, model version and configuration records;
- counts: frames read, processed and skipped (by reason: `FRAME_SAMPLING`, `OVERLOAD`, `INVALID_IMAGE`), failed runs, detections per damage type, and clean frames saved;
- time per stage (preprocess, inference, postprocess), as mean, p50, p90, p99 and max;
- throughput, and the code version that produced the run (git commit).

Skipped frames are counted here, by reason, rather than written as events one by one.

**The speed in `run.json` is this computer's, not the phone's.** Phone speed comes from the benchmark app ([mobile/benchmark](../mobile/benchmark/README.md)).

## What it does not do yet

These come in later phases; the records already leave room for them.

- **Tracking (P2).** Each detection stands alone. The same pothole seen in 10 frames gives 10 detections. Counting detections does not count potholes.
- **GPS (P4).** Every detection has `location_status: UNAVAILABLE`. `--start-time` gives frames the capture times that P4 will match to GPS readings.
- **Damage candidates (P7).** A detection is one model prediction in one frame, not a confirmed defect (design principle 1). Its confidence is how sure the model is, not how bad the damage is (BR-11).
- **Sync (P5).** Events stay in `events.jsonl`.

## How it matches the phone

| Step | Agent ([roadai_edge/detector.py](roadai_edge/detector.py)) | Android app |
|------|------|------|
| Fit the frame | Keep aspect ratio, bilinear resize, pad with gray 114 to 416×416 | `YoloRunner.preprocess` |
| Colour and scale | RGB, 0..1, NCHW float32 | same |
| Pick a class | Best class per box (one label per box) | `Postprocess.decodeRaw` |
| Filter | Keep score ≥ 0.25; drop a box whose IoU with a better box of the same class is > 0.45; at most 300 | same |
| Map back | Undo the letterbox, clip to the frame, normalize to 0..1; drop boxes under 1 px | — (the benchmark app only counts boxes) |

`tests/test_parity.py` checks the agent against the scoring code on every test image: same number of boxes, same classes and scores, coordinates within 0.001 px.

## Tests

```bash
# Unit tests and an end-to-end run on a generated video (about 10 s)
ml/.venv/bin/python -m unittest discover -s edge/tests -v

# With real road images, plus the parity check against ml/eval (about 30 s more)
ROADAI_TEST_SET=~/Downloads/roadai/export/test_set ml/.venv/bin/python -m unittest discover -s edge/tests -v
```

Without the exported model, the end-to-end tests are skipped. Without `ROADAI_TEST_SET`, so is the parity check.

## Code layout

| File | Role |
|------|------|
| [detect_video.py](detect_video.py) | Entry point (`python -m roadai_edge` also works with `edge/` on the path) |
| [roadai_edge/sources.py](roadai_edge/sources.py) | File, webcam and stream input, frame timestamps, frame sampling, live mode |
| [roadai_edge/detector.py](roadai_edge/detector.py) | ONNX model, pre- and post-processing, model metadata |
| [roadai_edge/records.py](roadai_edge/records.py) | Ontology records and their checks (taxonomy, confidence range, box order, state changes) |
| [roadai_edge/output.py](roadai_edge/output.py) | `events.jsonl`, `run.json`, annotated video and frames |
| [roadai_edge/pipeline.py](roadai_edge/pipeline.py) | The processing loop and timing |
| [roadai_edge/cli.py](roadai_edge/cli.py) | Command-line options and the printed summary |
