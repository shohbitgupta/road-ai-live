# RoadAI Live

**Real-time road damage detection and maintenance intelligence, running on a smartphone.**

RoadAI Live turns an Android phone mounted in a moving vehicle into a road inspection tool. The phone camera records the road, an on-device model detects damage, phone GPS supplies timestamped locations, and detection events are stored on the device and synced to a central backend when a network connection is available. Reviewers then confirm candidates and move them through a maintenance workflow.

> **Status:** Architecture baseline. The repository currently holds the domain ontology ([RoadAI_Live_Final_Ontology_v1.0.md](RoadAI_Live_Final_Ontology_v1.0.md)), which every implementation component must map to. The mobile app, backend and model code are not yet in the repository.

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
└── RoadAI_Live_Final_Ontology_v1.0.md     # Domain ontology (architecture baseline)
```

Next engineering artifacts, as named in the ontology:

- Detailed mobile and backend component design
- API contracts
- Database ERD (see the logical table inventory in [§21](RoadAI_Live_Final_Ontology_v1.0.md#21-suggested-relational-data-model))
- Formal OWL 2 / SHACL files (see the validation strategy in [§23](RoadAI_Live_Final_Ontology_v1.0.md#23-validation-strategy))

---

## Contributing

- **Map to the ontology.** New tables, API fields and mobile models should match the ontology's terms. If a concept is missing, propose an ontology change first.
- **Keep the key distinctions.** Do not merge detections, tracks and damage candidates into one table or identity. Do not treat confidence as severity, or a GPS reading as the defect location.
- **Record provenance.** Every inference must be traceable to its model version, configuration, device and source frame.
- **Never overwrite history.** State changes are appended as auditable events.
- **Version independently.** The ontology, database schema, API contracts and model artifacts each have their own version.

The ontology namespace `https://schema.roadai.example/ontology#` is a placeholder and must be replaced before a formal ontology is published.
