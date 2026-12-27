# RoadAI Live

**Real-time road damage detection and maintenance intelligence, running on a smartphone.**

RoadAI Live turns an Android phone mounted in a moving vehicle into a road inspection tool. The phone camera records the road, an on-device model detects damage, phone GPS supplies timestamped locations, and detection events are stored on the device and synced to a central backend when a network connection is available. Reviewers then confirm candidates and move them through a maintenance workflow.

> **Status:** P0 done (MVP model: YOLO11n, FP32, 416 px); P1 recorded-video detection built ([edge/](edge/)); P3 camera app built, awaiting its first road test ([mobile/app/](mobile/app/)); more training data under way (all of RDD2022, and frames collected on the road). The repository holds the domain ontology ([RoadAI_Live_Final_Ontology_v1.0.md](RoadAI_Live_Final_Ontology_v1.0.md)), which every implementation component must map to, the design decisions ([docs/](docs/)), the model speed check, training and evaluation code ([ml/](ml/)), the edge agent that runs the model on recorded video ([edge/](edge/)), the Android camera app ([mobile/app/](mobile/app/)) and an Android benchmark app ([mobile/benchmark/](mobile/benchmark/)). GPS, offline sync and the backend are not yet built.

---

## Contents

- [What it detects](#what-it-detects)
- [How it works](#how-it-works)
- [Design principles](#design-principles)
- [Core concepts](#core-concepts)
- [Lifecycles](#lifecycles)
- [Delivery phases](#delivery-phases)
- [Planned technology stack](#planned-technology-stack)
- [MVP scope](#mvp-scope)
- [Repository layout](#repository-layout)
- [Playbook: building an on-device vision model](#playbook-building-an-on-device-vision-model)
- [Contributing](#contributing)

---

## What it detects

The initial damage taxonomy follows the **RDD2022 (India)** dataset:

| Code | Class | Parent |
|------|-------|--------|
| `D00` | Longitudinal crack | Crack damage |
| `D10` | Transverse crack | Crack damage |
| `D20` | Alligator crack | Crack damage |
| `D40` | Pothole | — |

New classes can be added, but the meaning of an existing code never changes.

RoadAI Live does **not** claim to measure crack width, crack length, pothole depth or true area from a single uncalibrated RGB frame. Any physical measurement needs a validated method, with units and uncertainty recorded.

---

## How it works

```mermaid
flowchart LR
    A[Phone camera<br/>VideoFrame] --> B[On-device inference<br/>ModelInferenceRun]
    B --> C[DetectionObservation<br/>+ BoundingBox]
    G[Phone GPS<br/>GPSReading] --> H[LocationAssociation<br/>timestamp match / interpolation]
    A --> H
    C --> D[ObjectTrack<br/>frame-to-frame tracking]
    D --> E[ObservationCluster]
    E --> F[RoadDamageCandidate]
    H --> F
    C --> L[LocalEvent<br/>offline store]
    L --> S[SyncItem → SyncAttempt<br/>→ ServerReceipt]
    S --> K[Backend + live dashboard]
    F --> R[ReviewDecision]
    R --> M[MaintenanceRequest → Task<br/>→ RepairActivity → Verification]
```

1. **Capture.** The camera produces `VideoFrame`s within an `InspectionSession`. Each frame keeps its own capture timestamp.
2. **Infer.** A `ModelInferenceRun` runs one immutable `ModelVersion` on a frame and produces zero or more `DetectionObservation`s, each with a `BoundingBox` and confidence score.
3. **Locate.** Each frame is linked to a `GPSReading` / `LocationFix` by timestamp proximity or interpolation. The association method, time delta and horizontal accuracy are stored with it.
4. **Track.** An `ObjectTrack` links detections of the same visual object across consecutive frames.
5. **Group.** Tracks, possibly from different sessions and vehicles, are clustered into a `RoadDamageCandidate`: a hypothesis that a real defect exists at that spot.
6. **Persist and sync.** Events are written locally first, queued as `SyncItem`s, and uploaded idempotently when a connection is available.
7. **Review and maintain.** Authorized reviewers accept, reject, merge or split candidates. Confirmed candidates go through maintenance request, task, repair and verification.

---

## Design principles

These distinctions are central to the project. Code, schemas and APIs must keep them.

1. **A physical defect is not an AI prediction.** `RoadDamageCandidate` (possible real defect) ≠ `DetectionObservation` (one prediction in one frame).
2. **A track is not a permanent damage identity.** `ObjectTrack` links nearby frames; it does not prove two observations are the same pothole.
3. **A GPS reading is not the defect's coordinate.** It is where the phone was. The defect may be ahead of or beside the vehicle.
4. **Confidence is not severity or priority.** Model confidence measures how certain the model is, nothing more. Severity and priority are assessed separately.
5. **Every prediction has provenance:** model version, inference configuration, source frame, timestamps, runtime and pre/post-processing settings.
6. **Offline-first.** An inspection can create and keep events with no network.
7. **Idempotent sync.** Retried uploads never create duplicate server events.
8. **Humans gate operational decisions.** AI candidates stay unverified until an authorized reviewer, or a defined verification policy, accepts them.
9. **Time is first-class.** Capture, GPS, inference, upload, review and repair times are stored separately.
10. **Privacy and data minimization.** Store selected evidence; do not stream raw video by default. Apply access, retention and redaction policies.

---

## Core concepts

The ontology is organized into these modules (full definitions in the [ontology spec](RoadAI_Live_Final_Ontology_v1.0.md#4-top-level-ontology-modules)):

| Module | Core classes |
|--------|--------------|
| Road infrastructure | `Road`, `RoadSegment`, `Lane`, `RoadSurface` |
| Damage taxonomy | `DamageType`, `CrackDamage`, `Pothole` |
| Inspection & capture | `Vehicle`, `MobileDevice`, `Camera`, `InspectionSession`, `VideoStream`, `VideoFrame` |
| Location & geography | `GPSReading`, `LocationFix`, `LocationAssociation`, `GeographicArea`, `InspectionRoute` |
| AI & inference | `AIModel`, `ModelVersion`, `ModelInferenceRun`, `DetectionObservation`, `BoundingBox` |
| Tracking & association | `ObjectTrack`, `TrackObservation`, `ObservationCluster`, `RoadDamageCandidate` |
| Evidence & provenance | `EvidenceAsset`, `ImageEvidence`, `VideoEvidence`, `ProcessingProvenance` |
| Assessment & risk | `DamageAssessment`, `SeverityAssessment`, `RiskAssessment`, `PriorityAssessment` |
| Mobile operations | `LocalEvent`, `SyncItem`, `SyncAttempt`, `ServerReceipt`, `DeviceTelemetry` |
| Maintenance | `ReviewDecision`, `MaintenanceRequest`, `MaintenanceTask`, `RepairActivity`, `RepairVerification` |
| Identity & governance | `User`, `Role`, `AuthorizationRecord`, `ConsentRecord`, `AuditEvent` |
| Model operations | `Dataset`, `DatasetVersion`, `Annotation`, `ModelEvaluation`, `InferenceBenchmark`, `DriftSignal` |

### Identifiers

Technical primary keys are **UUIDs**. Human-readable labels use prefixes such as `VEH-0001`, `INS-2026-000001`, `DET-000001`, `DMG-000001` and `MREQ-000001`. These labels are for people and do not guarantee uniqueness.

### Key conventions

- **Coordinates:** WGS84 latitude/longitude, with the coordinate reference system stored explicitly.
- **Timestamps:** stored with a timezone or consistently in UTC.
- **Bounding boxes:** normalized `x_min, y_min, x_max, y_max` in `[0, 1]` relative to the original frame, with the original pixel dimensions kept.
- **Confidence:** within `[0, 1]`.
- **Missing GPS:** keep the detection with `location_status = UNAVAILABLE`. Never discard it.

---

## Lifecycles

Each lifecycle is a separate state machine. Every transition records actor, time, previous state, new state and reason. History is never overwritten.

| Entity | Main path | Alternatives |
|--------|-----------|--------------|
| Inspection session | `CREATED → READY → ACTIVE ⇄ PAUSED → COMPLETED` | `INTERRUPTED`, `CANCELLED` |
| Damage candidate | `OBSERVED → AI_CANDIDATE → UNDER_REVIEW → CONFIRMED → RESOLVED` | `REJECTED`, `DUPLICATE` |
| Maintenance request | `DRAFT → SUBMITTED → UNDER_REVIEW → APPROVED → ASSIGNED → IN_PROGRESS → COMPLETED → VERIFIED → CLOSED` | `REJECTED`, `CANCELLED`, `ON_HOLD`, `REOPENED` |
| Repair task | `CREATED → ASSIGNED → ACCEPTED → IN_PROGRESS → WORK_COMPLETED → AWAITING_VERIFICATION → VERIFIED` | — |
| Sync item | `PENDING → IN_PROGRESS → SYNCED` | `RETRYABLE_FAILURE`, `PERMANENT_FAILURE`, `CANCELLED` |
| Inference run | `QUEUED → RUNNING → SUCCEEDED` | `FAILED`, `CANCELLED`, `SKIPPED` (with reason) |

A repair is not closed just because the repair team reports it complete. Verification is a separate record, made by an authorized verifier.

The full controlled vocabularies are in [§17 of the ontology](RoadAI_Live_Final_Ontology_v1.0.md#17-controlled-vocabularies-and-data-constraints), and business rules BR-01 to BR-20 are in [§18](RoadAI_Live_Final_Ontology_v1.0.md#18-core-business-rules).

---

## Delivery phases

| Phase | Capability |
|-------|------------|
| **P0** | Dataset preparation and model training |
| **P1** | Inference on recorded video |
| **P2** | Frame-to-frame object tracking |
| **P3** | Android camera integration |
| **P4** | Phone GPS integration |
| **P5** | Local persistence and offline operation |
| **P6** | Backend and live dashboard |
| **P7** | Geospatial grouping and assessment |
| **P8** | Optimization and monitoring |
| **P9** | Maintenance workflow |
| Future | Multi-vehicle fleet, advanced localization, video evidence, municipal integration |

The ontology already defines future concepts so later phases can extend the same model. That does not mean they are part of the MVP.

---

## Planned technology stack

The ontology does not depend on any technology. This is the planned initial implementation:

| Area | Technology |
|------|------------|
| Mobile app | Android / Kotlin |
| Camera capture | CameraX |
| GPS | Fused Location Provider |
| On-device inference | ONNX Runtime Mobile (subject to operator compatibility) |
| Image processing | OpenCV and/or Android image APIs |
| Tracking | Lightweight IoU tracker; ByteTrack to be evaluated |
| Local persistence | Room / SQLite |
| Background sync | WorkManager |
| Backend API | FastAPI |
| Relational storage | PostgreSQL + PostGIS |
| Evidence storage | Object storage (MinIO or cloud equivalent) |
| Dashboard | Streamlit initially, with WebSocket live updates |
| Experiment tracking | MLflow |
| Containers | Docker (backend services) |
| Event streaming | Kafka, only if throughput or decoupling needs it |

If a different inference runtime turns out to be faster or more compatible, it can replace ONNX Runtime without changing the ontology, as long as provenance and execution details are still recorded.

---

## MVP scope

**In scope**

- Four-class RDD2022 road damage detection
- Recorded-video inference during development
- Android camera capture with on-device inference
- Phone GPS capture and timestamp association
- Basic frame-to-frame object tracking
- Local persistence and an offline event queue
- Backend ingestion with idempotent sync
- Live dashboard of vehicle location and damage events
- Human review status for damage candidates
- Inference and system performance measurement

**Out of scope for the MVP**

- Exact pothole depth or dimensions from a single RGB camera
- Survey-grade defect coordinates
- Continuous cloud video streaming
- Multi-vehicle fleet orchestration
- Fully automated municipal work orders
- Autonomous safety decisions or repair approvals
- An OWL knowledge graph in the runtime path

### Acceptance criteria

1. A phone can start and stop an inspection session.
2. The camera supplies frames to the on-device inference pipeline.
3. The app displays supported damage predictions.
4. Each detection records its model version and source-frame timestamp.
5. GPS readings are captured with accuracy and timestamp metadata.
6. Detection events can be stored while offline.
7. Pending events sync without duplicates when connectivity returns.
8. A dashboard shows the latest vehicle position and received damage events.
9. A reviewer can mark a candidate as accepted or rejected.
10. The system reports inference latency, frame throughput, GPS quality and sync failures.

Targets for accuracy, latency, battery use and location quality will come from device and field benchmarks. They will not be set in advance.

---

## Repository layout

```text
road-ai-live/
├── README.md                              # This file
├── RoadAI_Live_Final_Ontology_v1.0.md     # Domain ontology (architecture baseline)
├── docs/                                  # Design decisions and trade-offs (Markdown + PDF)
├── ml/
│   ├── speed_check/                       # Export YOLO models to ONNX (FP32 + INT8), verify, copy into the app
│   ├── training/                          # Colab notebooks: P0 on RDD2022 India, all RDD2022 countries, night field data
│   ├── labelling/                         # Phone photos and videos -> frames -> Label Studio -> YOLO labels
│   └── eval/                              # Score the ONNX models: RDD2022 test set (INT8 vs FP32) and our night field frames
├── edge/                                  # P1: run the model on recorded video (also webcam/RTSP), write ontology events
└── mobile/
    ├── app/                               # P3: Android camera app with live detection and session recording
    └── benchmark/                         # Android app: on-device speed check on the Galaxy M35
```

**Done:**

- On-device speed check on the Galaxy M35 ([mobile/benchmark/README.md](mobile/benchmark/README.md)).
- P0 baseline training on RDD2022 India ([ml/training/README.md](ml/training/README.md)).
- INT8 accuracy check ([ml/eval/](ml/eval/)): INT8 lost too much accuracy, so the MVP model is **YOLO11n in FP32 at 416 px**. It scores 43.4 AP50 on D00, D20 and D40 and held 15.8 FPS through a 10-minute sustained test on the M35 (19.0 FPS at the start). See decisions D9, D10 and D17 in [docs/](docs/RoadAI_Live_Design_Decisions.md).
- P1 recorded-video detection ([edge/README.md](edge/README.md)): runs the MVP model on a video file, webcam or RTSP stream and writes frames, inference runs and detections as ontology events (`events.jsonl`), with an optional annotated video. It gives exactly the same boxes as the scoring code on all 786 test images.
- P3 camera app ([mobile/app/README.md](mobile/app/README.md)): live camera view with damage boxes, FPS and thermal status; Start/Stop records an inspection session on the phone in the same event format as P1. Its post-processing gives the same boxes as P1 from the same model output. Not yet tested on the road.
- More training data, tooling ready: [notebook 02](ml/training/README.md#notebook-02-all-rdd2022-countries) trains YOLO11n on India plus five more RDD2022 countries (about 31,600 training images instead of 6,140) and compares it with v1 on the same India images. The app's **Save clean frames** option and P1's `--clean-frames` save raw frames with YOLO pre-labels from road drives, for labelling the cases the model gets wrong.
- Labelling tools ([ml/labelling/README.md](ml/labelling/README.md)): turn phone photos and videos into frames, label them in Label Studio on this computer (labels for potholes, cracks, speed breakers, open gaps and areas that cannot be judged, plus condition tags such as night and mud), and export YOLO labels. The first night outing (23 photos, 5 videos) gave 166 frames to label. The model found boxes in only 7 of them and missed most of the potholes.
- Night field test ([ml/eval/evaluate_field.py](ml/eval/evaluate_field.py)), 2026-12-27: three night outings, 103 labelled frames, 65 potholes. At the app's settings the MVP model found **1 of 65 potholes** (AP50 4.1, against 41.2 on the daytime India test) and put a box on 10 of 55 large broken areas. Lowering the confidence threshold does not rescue it (0.10 finds 3 potholes). The model needs night and field frames in training before it is useful at night.
- Night training ([notebook 03](ml/training/README.md#notebook-03-night-field-data)), 2026-12-27: v1 fine-tuned with the 103 labelled night frames (packed with people blurred by [ml/labelling/pack_field_data.py](ml/labelling/pack_field_data.py)). Each check model was scored on the original frames of the outing it never saw: together they found **7 of 65 potholes** against v1's 1 of 65, with about as many false alarms (8 against 7). The paver-tile outing stayed at 0 of 14, as neither of the other outings has tiles. The app model, trained on all three outings, keeps its daytime behaviour at the app's settings on the India test (recall 40.1% against 40.4%, precision 57.1% against 57.5%; pothole AP50 38.3 against 41.2), so it replaced v1 as the camera app's model (`CANDIDATE`; v1's file is kept outside the repo). Night detection is still weak: it needs many more night outings.
- Simulated night, ready to test: notebook 03's `NIGHT_SIM` adds night-looking copies of 30% of the day training photos ([ml/training/night_sim.py](ml/training/night_sim.py)). Measured on our night frames, the phone records night about as bright as day (auto exposure), with a dark sky, light pooled on the road, lamp colour and soft detail, so the copies imitate that instead of only darkening. Nothing moves, so labels stay valid; tests check that damage stays visible and is never burnt out. The run trains under its own name and compares with the models above.

**MVP model settled:** YOLO11n, FP32, 416 px (decisions D9, D10 and D17 are all decided). The app runs the night fine-tune of v1 (same architecture and size). Next: road-test the P3 app on the M35 (does the full app hold 8 FPS in a car, do boxes line up?) with **Save clean frames** on, run notebook 02 on Colab, then P2 (frame-to-frame tracking) and P4 (phone GPS).

Next engineering artifacts, as named in the ontology:

- Detailed mobile and backend component design
- API contracts
- Database ERD (see the logical table inventory in [§21](RoadAI_Live_Final_Ontology_v1.0.md#21-suggested-relational-data-model))
- Formal OWL 2 / SHACL files (see the validation strategy in [§23](RoadAI_Live_Final_Ontology_v1.0.md#23-validation-strategy))

---

## Playbook: building an on-device vision model

This is the order of work RoadAI Live followed, written so it can be reused for a similar problem: a CNN that must find or classify things in camera images on a phone or other edge device. Each step lists what to do, why it comes at that point, what this project did, and the result that lets you move on.

The main idea: **measure the hardware first, fix the evaluation rules before training, and treat every shortcut (smaller input, INT8, less data) as a decision that a test must confirm.**

### Step 1. Define the task, the device and "good enough"

- **Do:** write down what the model must output, where it runs, and the minimum acceptable speed and quality. Choose the task type from the output you need:
  - **Classifier** (for example ResNet or MobileNet): one label per image ("this image shows damage").
  - **Detector** (for example YOLO): boxes and labels for each object ("pothole here, crack there").
  - **Segmenter**: a label for every pixel.
- **Why:** the task type decides the model family, the kind of labels needed and how the model is scored. A speed target such as "at least 8 FPS" turns later debates into measurements.
- **Here:** a detector, because damage must be located in the frame. Four RDD2022 classes. The target was the Galaxy M35 at 8 FPS or more. See [docs/RoadAI_Live_Design_Decisions.md](docs/RoadAI_Live_Design_Decisions.md), decisions D1–D6.
- **Move on when:** the task, classes, target device and speed floor are written down.

### Step 2. Speed-check a pretrained model on the real device, before any training

- **Do:** take a small off-the-shelf model with generic COCO weights. Export it to the phone's runtime and time it on the actual device. Compare input sizes, FP32 vs INT8, thread counts and hardware backends. Then run a **10-minute sustained test**, because phones slow down as they heat up.
- **Why:** speed depends on the architecture and input size, not on what the weights learned. A one-day test tells you which input size and precision the phone can afford, so you don't spend GPU hours training a model the phone cannot run.
- **Here:** [ml/speed_check/](ml/speed_check/) exports the model and [mobile/benchmark/](mobile/benchmark/) times it on the phone. 84 configurations and a sustained run gave the answer: 640 px INT8 on the CPU with 4 threads, 11.2 FPS sustained.
  - Two "obvious" choices were wrong: 8 threads was 30–50% slower than 4, and the phone's AI chip (NNAPI) was 3–4× slower.
- **Move on when:** you know the input size, precision and runtime settings that meet the speed floor while the phone is warm.

### Step 3. Audit the data before training

- **Do:** count images and boxes per class, images with nothing to detect, box sizes, and any labels outside your classes. Check how the images were collected: video frames, cameras, countries.
- **Why:** problems found here are cheap to fix and very costly to discover after training. A class with very few examples will not be learned well, whatever the model.
- **Here:** RDD2022 India has only 68 transverse cracks (D10), 58% of images have no damage, and 31–38% of boxes are small. These findings became decisions D13 and D14 and the main risk in the decision doc.
- **Move on when:** every class has a known example count, and weak classes are flagged in advance.

### Step 4. Split the data so test scores are honest

- **Do:** split into train, validation and test sets once, with a fixed seed, and save the split lists. If images come from video, split by **blocks of consecutive frames** (or by route, drive or camera), never image by image.
- **Why:** neighbouring video frames are near-copies. A random split puts the same pothole in both training and test, and the test score looks better than the model really is. A saved split keeps every later model comparable.
- **Here:** blocks of 100 consecutive images, an 80/10/10 split, seed 42, with the lists saved on Drive (decision D15).
- **Move on when:** the split lists are saved and recorded in a dataset manifest.

### Step 5. Train a baseline with transfer learning

- **Do:** start from pretrained weights (COCO for detectors, ImageNet for classifiers), not from scratch. Train at the input size chosen in Step 2. Save checkpoints somewhere that outlives the session, and make reruns resume rather than restart. If two architectures are equally fast on the device, train both.
- **Why:** pretrained weights already recognise edges, textures and shapes, so far less data and time are needed. Free GPUs disconnect, so a resumable run is the difference between losing an epoch and losing a day.
- **Here:** [ml/training/](ml/training/) is a Colab notebook that trains YOLO11n and YOLO26n from COCO weights at 640 px and resumes after a disconnect. It writes a model card for each model (decisions D16 and D17).
- **Move on when:** both models are trained and their weights, metrics and model cards are saved.

### Step 6. Choose on validation, report on test, look at the pictures

- **Do:** pick the model on the **validation** set. Report the **test** set once, for the chosen model only. Report results **per class**, not just the average. Look at a grid of predictions on test images.
- **Why:** choosing on the test set slowly tunes the model to it, and the score stops meaning anything. An average hides a class that is almost never found. A prediction grid shows failure modes the numbers don't, such as shadows or lane markings detected as cracks.
- **Here:** the notebook picks the model on validation mAP50-95 over the classes with at least 30 validation boxes, prints per-class test tables and saves a prediction grid. Averaging over all four classes picked YOLO26n by luck: D10 has 6 validation boxes.
- **Watch for:** a class with very few test or validation boxes. One box found or missed moves its score by 10+ points and can flip a comparison. Show it, but choose and judge on the classes with enough boxes.
- **Move on when:** you have per-class test results and have looked at the false alarms and misses.

### Step 7. Export, quantize and verify against the real labels

- **Do:**
  - Export to the device format.
  - Calibrate INT8 with **real images from your own training set**, never test images.
  - Keep the output-decoding part of the model in FP32.
  - Then score FP32 and INT8 on the **full test set, against the labels**, using the same image preparation as the phone.
  - Set a limit for the accuracy loss in advance.
- **Why:** quantization can quietly damage a model. An INT8 model can agree with FP32 on a handful of images and still lose several points on the test set. The phone runs the exported file, so that file is what must be scored.
- **Here:** [ml/speed_check/export_models.py](ml/speed_check/export_models.py) exports, calibrates and does a quick 8-image check. [ml/eval/evaluate_onnx.py](ml/eval/evaluate_onnx.py) scores FP32 vs INT8 on all 786 test images and prints a PASS/FAIL line for decision D10 (at most 2 mAP points lost). Its scoring matches Ultralytics `val` to within 0.04 points for FP32.
- **Move on when:** the exported model passes the accuracy limit, or you fall back to the plan written in advance.
- **Result here:** INT8 failed (YOLO11n lost 4.0 AP50 points, YOLO26n 7.6). The fallback, FP32 at 416 px, was more accurate than INT8 at 640 px and faster, so it became the MVP model.

### Step 8. Re-test the trained model on the device, then in the field

- **Do:** run the sustained speed test again with the trained, exported model. Then test the full app (camera, preview, GPS, storage) in a vehicle, in the conditions where it will be used: heat, night, rain.
- **Why:** the speed check in Step 2 measured the model alone. The full app adds camera and storage work, and a car in summer is hotter than a desk.
- **Here:** the trained model (YOLO11n, FP32, 416 px) held 15.8 FPS over 10 minutes on the M35, 17% below its first minute. The full-app test in a car is planned for P3: "Does the full app hold 8 FPS in a hot car?"
- **Move on when:** the app meets the speed floor for a full drive, and precision and recall on your own footage are known.

### Step 9. Write down every decision with its trade-off and its "revisit if"

- **Do:** for each important choice, record what you picked, what you gave up, the evidence, and the signal that would change it. Mark choices still waiting for a test as **provisional**.
- **Why:** this makes the system realistic, not just buildable. When a test fails, you know which decision to revisit and what the fallback is, instead of reopening everything.
- **Here:** [docs/RoadAI_Live_Design_Decisions.md](docs/RoadAI_Live_Design_Decisions.md) (also as a PDF) records 21 decisions; D13, D14 and D21 are provisional.

### Step 10. Improve with data, one change at a time

- **Do:** when the model is weak, look at its mistakes first. Then add or fix **real labelled data** for the weak class or condition. Change one thing per run, and compare on the same unchanged test set.
- **Why:** with a reasonable architecture, data is usually the bottleneck. Augmentation makes existing examples more varied, but it cannot create a class that has no real examples. Changing several things at once makes it impossible to tell what helped.
- **Here:** the planned first step for a weak D10 is to add D10 examples from other RDD2022 countries, not to switch models (decision D2 and the augmentation table there).

### Traps this project ran into

| Trap | What happened | How to avoid it |
| --- | --- | --- |
| Measuring speed once, cold | The phone ran at 13.9 FPS at first, dropping to 11.2 FPS from minute 5 | Always run a sustained test of 10 minutes or more |
| More threads, or the AI chip | 8 threads and NNAPI were both slower than 4 CPU threads | Measure every option on the real device; never assume |
| Quantizing the output layer | Box coordinates (0–640) and scores (0–1) shared one INT8 scale, and all scores collapsed to zero | Keep the detection-head post-processing in FP32 |
| Checking INT8 on a few images | The 8-image check passed YOLO11n INT8; on all 786 test images it lost 4 AP50 points | Score the exported model on the full test set against the labels |
| Averaging over a class with very few boxes | D10 has 5 test and 6 validation boxes. Its swings made YOLO11n INT8 look like a pass and made the notebook pick YOLO26n | Judge and choose on classes with 30+ boxes; show rare classes separately |
| Random split of video frames | Near-copies of the same scene in train and test inflate scores | Split by blocks, routes or drives |
| Resuming a finished run | Ultralytics `resume=True` on a finished checkpoint silently started a new training on a sample dataset | Check the checkpoint can actually resume (`epoch >= 0` and optimizer saved) before resuming |
| Android asset folder named `images` | Android merged its own `images` assets into ours, so the app benchmarked 6 wrong images | Use a unique asset folder name (`bench_images`) |
| Python built without `_lzma` | torchvision, and Ultralytics code that imports it, failed on the Mac | Install `xz` before building Python, or keep evaluation code free of that dependency |
| Hoping augmentation creates new classes | Flips and brightness changes add no new defects | Collect and label real examples; keep validation and test sets 100% real |

---

## Contributing

- **Map to the ontology.** New tables, API fields and mobile models should match the ontology's terms. If a concept is missing, propose an ontology change first.
- **Keep the key distinctions.** Do not merge detections, tracks and damage candidates into one table or identity. Do not treat confidence as severity, or a GPS reading as the defect location.
- **Record provenance.** Every inference must be traceable to its model version, configuration, device and source frame.
- **Never overwrite history.** State changes are appended as auditable events.
- **Version independently.** The ontology, database schema, API contracts and model artifacts each have their own version.

The ontology namespace `https://schema.roadai.example/ontology#` is a placeholder and must be replaced before a formal ontology is published.
