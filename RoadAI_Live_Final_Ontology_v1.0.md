# RoadAI Live --- Final Ontology Specification

**Document version:** 1.0\
**Status:** Project architecture baseline\
**Project:** RoadAI Live --- Smartphone-Based Real-Time Road Damage
Detection and Maintenance Intelligence\
**Primary deployment model:** Android smartphone, on-device inference,
phone GPS, optional cloud synchronization\
**Initial damage taxonomy:** RDD2022 India --- longitudinal crack (D00),
transverse crack (D10), alligator crack (D20), pothole (D40)

------------------------------------------------------------------------

## 1. Purpose and scope

RoadAI Live is a mobile computer-vision system that inspects roads while
a vehicle is moving. A smartphone camera captures road video, an
on-device model detects road damage, the phone's location provider
supplies timestamped GPS readings, and the application associates
observations with approximate geographic locations. Detection events are
stored locally and synchronized with a central backend when connectivity
is available.

This ontology defines the domain concepts, relationships, controlled
vocabularies, lifecycle states, provenance requirements, constraints,
and competency questions needed to keep the application semantically
consistent as it grows.

The ontology is **not** a replacement for: - Relational database schemas
and migrations. - API request/response contracts. - Mobile application
architecture. - Model architecture, training code, or runtime
configuration. - Object-tracking algorithms or geospatial localization
algorithms. - Security implementation and operational runbooks.

Those implementation artifacts must map to this ontology and be
versioned independently.

### 1.1 Scope by delivery phase

  -----------------------------------------------------------------------
  Phase                   Capability              Ontology coverage
  ----------------------- ----------------------- -----------------------
  P0                      Dataset preparation and Dataset, annotation,
                          model training          damage taxonomy, AI
                                                  model, model version,
                                                  evaluation run

  P1                      Recorded-video          Video asset, video
                          inference               frame, inference run,
                                                  detection observation,
                                                  bounding box

  P2                      Frame-to-frame object   Object track, track
                          tracking                observation, track
                                                  lifecycle

  P3                      Android camera          Mobile device, camera,
                          integration             camera session,
                                                  inspection session,
                                                  frame metadata

  P4                      Phone GPS integration   GPS reading, location
                                                  fix, timestamp
                                                  association, location
                                                  quality

  P5                      Local persistence and   Local event, sync item,
                          offline operation       sync attempt, evidence
                                                  asset, retention
                                                  metadata

  P6                      Backend and live        Vehicle, user, API
                          dashboard               event, server receipt,
                                                  live position, map
                                                  layer

  P7                      Geospatial grouping and Damage candidate,
                          assessment              observation cluster,
                                                  road segment,
                                                  assessment, priority

  P8                      Optimization and        Runtime profile,
                          monitoring              inference benchmark,
                                                  device telemetry, model
                                                  health, drift signal

  P9                      Maintenance workflow    Review, maintenance
                                                  request, task, repair
                                                  activity, repair
                                                  verification

  Future                  Multi-vehicle fleet,    Fleet, route,
                          advanced localization,  calibration,
                          video evidence,         localization estimate,
                          municipal integration   integration endpoint,
                                                  audit and governance
  -----------------------------------------------------------------------

The ontology includes future concepts now so that later phases can
extend the same semantic model. Their inclusion does not mean they are
implemented in the MVP.

------------------------------------------------------------------------

## 2. Design principles and key distinctions

1.  **Physical defect is not the same as AI prediction.** A
    `RoadDamageCandidate` represents a potential physical defect; a
    `DetectionObservation` represents one model prediction in one frame.
2.  **A track is not a permanent damage identity.** An `ObjectTrack`
    links detections across nearby video frames. It does not by itself
    prove that observations are the same physical pothole.
3.  **A GPS reading is not the exact defect coordinate.** It records the
    phone/vehicle position at a time. The camera may see a defect ahead
    or to the side.
4.  **Model confidence is not damage severity or maintenance priority.**
    Confidence expresses model certainty about a prediction. Severity
    and priority require separate assessment logic and, where
    appropriate, human review.
5.  **Every prediction must have provenance.** Retain model version,
    inference configuration, source frame, timestamps, runtime, and
    preprocessing/postprocessing configuration.
6.  **Offline-first operation.** A mobile inspection must be able to
    create and retain events without network access.
7.  **Idempotent synchronization.** Repeated upload attempts must not
    create duplicate server-side events.
8.  **Human verification gates operational decisions.** AI-generated
    candidates remain unverified until accepted by an authorized
    reviewer or a defined verification policy.
9.  **Temporal data is first-class.** Capture time, GPS time, inference
    time, upload time, review time, and repair time are distinct.
10. **Privacy and data minimization.** Store selected evidence rather
    than continuously uploading raw video by default. Apply access,
    retention, and redaction policies.

------------------------------------------------------------------------

## 3. Namespace and identifier conventions

Suggested namespace for a future RDF/OWL representation:

``` text
https://schema.roadai.example/ontology#
```

The `.example` namespace is a placeholder and must be replaced before
publishing a formal ontology.

Suggested instance identifier prefixes:

  Entity                  Prefix   Example
  ----------------------- -------- -----------------
  Vehicle                 VEH      VEH-0001
  Mobile device           DEV      DEV-0001
  Inspection session      INS      INS-2026-000001
  Camera frame            FRM      FRM-000001
  GPS reading             GPS      GPS-000001
  Inference run           INF      INF-000001
  Detection observation   DET      DET-000001
  Object track            TRK      TRK-000001
  Damage candidate        DMG      DMG-000001
  Evidence asset          EVD      EVD-000001
  Assessment              ASM      ASM-000001
  Maintenance request     MREQ     MREQ-000001
  Maintenance task        MTASK    MTASK-000001

Use globally unique UUIDs as technical primary identifiers.
Human-readable prefixes are labels, not substitutes for uniqueness.

------------------------------------------------------------------------

## 4. Top-level ontology modules

  -----------------------------------------------------------------------
  Module                  Scope                   Core classes
  ----------------------- ----------------------- -----------------------
  Road infrastructure     Road network and        Road, RoadSegment,
                          physical road structure Lane, RoadSurface

  Damage taxonomy         Defect categories and   DamageType,
                          characteristics         CrackDamage, Pothole

  Inspection and capture  Vehicle, device, camera Vehicle, MobileDevice,
                          and inspection journey  Camera,
                                                  InspectionSession,
                                                  VideoStream, VideoFrame

  Location and geography  GPS, administrative     GPSReading,
                          areas and routes        LocationFix,
                                                  GeographicArea,
                                                  InspectionRoute

  AI and inference        Model versions,         AIModel, ModelVersion,
                          inference runs and      ModelInferenceRun,
                          predictions             DetectionObservation

  Tracking and            Temporal tracking and   ObjectTrack,
  association             candidate grouping      TrackObservation,
                                                  DamageCandidate,
                                                  ObservationCluster

  Evidence and provenance Original/derived media  EvidenceAsset,
                          and processing lineage  ImageEvidence,
                                                  VideoEvidence,
                                                  ProcessingProvenance

  Assessment and risk     Visual severity,        DamageAssessment,
                          exposure and            SeverityAssessment,
                          maintenance priority    RiskAssessment,
                                                  PriorityAssessment

  Mobile operations       Offline records, sync   LocalEvent, SyncItem,
                          and device health       SyncAttempt,
                                                  DeviceTelemetry

  Maintenance             Review, request, work   ReviewDecision,
                          and closure             MaintenanceRequest,
                                                  MaintenanceTask,
                                                  RepairActivity,
                                                  RepairVerification

  Identity and governance Actors, roles,          User, Role,
                          permissions, consent    AuthorizationRecord,
                          and audit               ConsentRecord,
                                                  AuditEvent

  Model operations        Evaluation, benchmark   Dataset,
                          and monitoring          DatasetVersion,
                                                  Annotation,
                                                  ModelEvaluation,
                                                  InferenceBenchmark,
                                                  DriftSignal
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 5. Road infrastructure ontology

### 5.1 Classes

  -----------------------------------------------------------------------
  Class                   Definition              Key attributes
  ----------------------- ----------------------- -----------------------
  `Road`                  A named or identified   road_id, name,
                          road                    road_type, authority

  `RoadSegment`           A manageable section of segment_id,
                          a road                  start_reference,
                                                  end_reference, length_m

  `Lane`                  A traffic lane within a lane_id, lane_number,
                          road segment            direction

  `RoadSurface`           The surface associated  surface_id, material,
                          with a lane or segment  observed_condition

  `GeographicArea`        Administrative or       area_id, area_name,
                          operational geography   area_type

  `InspectionRoute`       An intended or recorded route_id, route_name,
                          route through road      route_status
                          segments                
  -----------------------------------------------------------------------

### 5.2 Relationships

``` text
Road CONTAINS RoadSegment
RoadSegment CONTAINS Lane
Lane HAS_SURFACE RoadSurface
RoadSegment LOCATED_IN GeographicArea
InspectionRoute COVERS RoadSegment
InspectionSession FOLLOWS InspectionRoute (optional)
RoadDamageCandidate LOCATED_ON RoadSegment (when known)
```

Road-segment matching may be unavailable in the first MVP. A candidate
can retain coordinates without a confirmed road-segment association.

------------------------------------------------------------------------

## 6. Damage taxonomy ontology

### 6.1 Classes and hierarchy

``` text
RoadDamage
├── CrackDamage
│   ├── LongitudinalCrack       RDD2022 code D00
│   ├── TransverseCrack         RDD2022 code D10
│   └── AlligatorCrack          RDD2022 code D20
└── Pothole                     RDD2022 code D40
```

The taxonomy must support future classes without changing the meaning of
existing class codes.

### 6.2 `DamageType` attributes

-   `damage_type_id`
-   `code`
-   `canonical_name`
-   `description`
-   `parent_type_id` (optional)
-   `dataset_mapping`
-   `is_active`

### 6.3 `RoadDamageCandidate` attributes

-   `damage_candidate_id`
-   `candidate_status`
-   `first_observed_at`
-   `last_observed_at`
-   `approximate_location`
-   `visual_severity` (optional; separately assessed)
-   `verification_status`
-   `lifecycle_status`
-   `created_at`
-   `updated_at`

Do not store physical crack width, crack length, pothole depth, or true
area as if they were reliably measured from a single uncalibrated RGB
frame. Such properties require a validated measurement method and must
include units, method, and uncertainty.

------------------------------------------------------------------------

## 7. Inspection, vehicle, mobile device and camera ontology

### 7.1 Classes

  ------------------------------------------------------------------------
  Class                   Definition              Example attributes
  ----------------------- ----------------------- ------------------------
  `Vehicle`               Vehicle used during     vehicle_id,
                          road inspection         vehicle_type,
                                                  registration_reference
                                                  (restricted)

  `MobileDevice`          Smartphone running      device_id, platform,
                          RoadAI                  OS_version, device_model

  `Camera`                Physical camera used    camera_id, lens_type,
                          for capture             facing_direction

  `CameraSession`         Camera capture          camera_session_id,
                          lifecycle within an     started_at, ended_at,
                          inspection              capture_configuration

  `VideoStream`           Continuous or segmented stream_id, start_time,
                          camera capture          end_time, frame_rate

  `VideoFrame`            One captured frame      frame_id,
                                                  capture_timestamp,
                                                  width_px, height_px,
                                                  frame_sequence

  `InspectionSession`     One road inspection     inspection_id,
                          journey                 started_at, ended_at,
                                                  session_status,
                                                  operator_id

  `InspectionRoute`       Planned or actual route route_id, route_status,
                                                  route_geometry
                                                  (optional)
  ------------------------------------------------------------------------

### 7.2 Relationships

``` text
Vehicle USES MobileDevice
MobileDevice HAS_CAMERA Camera
Vehicle PARTICIPATES_IN InspectionSession
User OPERATES InspectionSession
InspectionSession USES CameraSession
CameraSession CAPTURES VideoStream
VideoStream CONTAINS VideoFrame
InspectionSession GENERATES GPSReading
InspectionSession GENERATES DetectionObservation
```

A device may be reused across multiple inspection sessions. A vehicle
may have multiple devices or cameras in future fleet configurations.

### 7.3 Inspection session states

``` text
CREATED
  → READY
  → ACTIVE
  → PAUSED
  → ACTIVE
  → COMPLETED

ACTIVE → INTERRUPTED
INTERRUPTED → ACTIVE (resume, if valid)
CREATED / READY / ACTIVE → CANCELLED (subject to policy)
```

Record state transitions as events with actor, timestamp, reason, and
device context. Do not overwrite history.

------------------------------------------------------------------------

## 8. GPS and geographic location ontology

### 8.1 Classes

  -----------------------------------------------------------------------------
  Class                   Definition              Key attributes
  ----------------------- ----------------------- -----------------------------
  `GPSReading`            Raw or                  latitude, longitude,
                          provider-supplied       recorded_at,
                          location reading        horizontal_accuracy_m

  `LocationFix`           A validated location    fix_timestamp, fix_method,
                          representation derived  quality_status
                          from one or more        
                          readings                

  `GeographicPosition`    Coordinate-based        latitude, longitude,
                          position                coordinate_reference_system

  `LocationAssociation`   Association between a   association_method,
                          frame/detection and a   time_delta_ms,
                          location fix            association_quality

  `GeographicArea`        Administrative or       area_id, area_name,
                          operational boundary    boundary_geometry

  `RoadSegment`           Road-network segment    segment_id, geometry
                          associated with an      
                          observation             
  -----------------------------------------------------------------------------

### 8.2 Relationships

``` text
InspectionSession GENERATES GPSReading
GPSReading SUPPORTS LocationFix
VideoFrame HAS_CAPTURE_LOCATION LocationAssociation
LocationAssociation USES LocationFix
DetectionObservation INHERITS_FRAME_LOCATION VideoFrame
RoadDamageCandidate HAS_APPROXIMATE_LOCATION GeographicPosition
RoadSegment LOCATED_IN GeographicArea
```

### 8.3 GPS and synchronization rules

-   Preserve the source timestamp of every GPS reading.
-   Preserve the frame capture timestamp independently from inference
    completion time.
-   Associate a frame with a suitable GPS reading using timestamp
    proximity or interpolation.
-   Store the association method and time delta.
-   Store horizontal accuracy and reject or flag poor-quality readings
    according to configurable policy.
-   Never silently treat the phone coordinate as the exact pothole
    coordinate.
-   Store coordinate reference system explicitly; WGS84
    latitude/longitude is the initial convention.
-   If GPS is unavailable, retain the detection with
    `location_status = UNAVAILABLE` rather than discarding the
    detection.
-   A stale location fix must be marked stale, not represented as
    current.

### 8.4 Future advanced localization

Future localization may use camera calibration, camera mounting
geometry, vehicle speed, heading, road-plane assumptions, stereo/depth
sensors, or visual localization. A derived defect coordinate must record
its method, uncertainty, calibration version, and source observations.

------------------------------------------------------------------------

## 9. AI model, inference and detection ontology

### 9.1 Classes

  -----------------------------------------------------------------------
  Class                               Definition
  ----------------------------------- -----------------------------------
  `AIModel`                           Logical model family or registered
                                      model

  `ModelVersion`                      Immutable trained/exported model
                                      artifact version

  `ModelArtifact`                     Checkpoint or deployment artifact
                                      with checksum and format

  `InferenceConfiguration`            Runtime and
                                      preprocessing/postprocessing
                                      settings

  `ModelInferenceRun`                 One model execution against a frame
                                      or batch

  `DetectionObservation`              One predicted object in one frame

  `BoundingBox`                       Image-space rectangle associated
                                      with a detection

  `ModelEvaluation`                   Evaluation result against a
                                      labelled dataset

  `InferenceBenchmark`                Runtime benchmark under a defined
                                      device/configuration
  -----------------------------------------------------------------------

### 9.2 Relationships

``` text
AIModel HAS_VERSION ModelVersion
ModelVersion HAS_ARTIFACT ModelArtifact
ModelInferenceRun USES_MODEL_VERSION ModelVersion
ModelInferenceRun USES_CONFIGURATION InferenceConfiguration
ModelInferenceRun PROCESSES VideoFrame
ModelInferenceRun GENERATES DetectionObservation
DetectionObservation PREDICTS DamageType
DetectionObservation HAS_BOUNDING_BOX BoundingBox
DetectionObservation HAS_PROVENANCE ProcessingProvenance
ModelVersion EVALUATED_BY ModelEvaluation
ModelVersion BENCHMARKED_BY InferenceBenchmark
```

### 9.3 Model version attributes

-   model_version_id
-   model_name
-   architecture
-   training_dataset_version
-   class_taxonomy_version
-   input_dimensions
-   artifact_format (PyTorch, ONNX, etc.)
-   artifact_checksum
-   export_tool_version
-   created_at
-   approval_status

### 9.4 Inference run attributes

-   inference_run_id
-   frame_id
-   model_version_id
-   inference_started_at
-   inference_completed_at
-   inference_latency_ms
-   preprocessing_latency_ms
-   postprocessing_latency_ms
-   device_id
-   execution_provider
-   precision_mode
-   input_resolution
-   inference_status
-   error_code (optional)

### 9.5 Detection observation attributes

-   detection_observation_id
-   predicted_damage_type
-   confidence_score (range 0 to 1)
-   bounding_box_coordinates
-   class_index
-   frame_id
-   inference_run_id
-   detection_timestamp
-   threshold_configuration_id

The bounding box must declare its coordinate convention. A recommended
persisted convention is normalized `x_min`, `y_min`, `x_max`, `y_max` in
the range 0--1 relative to the original frame, with original pixel
dimensions retained. If model-native coordinates are stored instead,
record that convention and the preprocessing transform.

### 9.6 Inference status vocabulary

`QUEUED`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELLED`, `SKIPPED`.

A skipped frame should have a reason, such as frame sampling, overload,
invalid image, or session pause.

------------------------------------------------------------------------

## 10. Object tracking and physical damage association ontology

### 10.1 Why three concepts are required

-   `DetectionObservation`: model prediction in one frame.
-   `ObjectTrack`: temporary association of observations across
    consecutive frames.
-   `RoadDamageCandidate`: hypothesized physical defect that may be
    supported by one or more tracks and inspection sessions.

These concepts must not be collapsed into one table or identity.

### 10.2 Classes

  -------------------------------------------------------------------------
  Class                     Definition              Key attributes
  ------------------------- ----------------------- -----------------------
  `ObjectTrack`             Temporal track of a     track_id, started_at,
                            visual object across    ended_at, track_status
                            frames                  

  `TrackObservation`        Link between a track    frame_order,
                            and a detection         association_score
                            observation             

  `DamageCandidate`         Potential real-world    candidate_id,
                            road defect             candidate_status

  `ObservationCluster`      Group of observations   cluster_id,
                            believed to relate to   grouping_method,
                            one physical defect     grouping_score

  `CandidateEvidenceLink`   Link between candidate  link_type,
                            and supporting          link_confidence
                            observation/evidence    
  -------------------------------------------------------------------------

### 10.3 Relationships

``` text
ObjectTrack LINKS DetectionObservation
ObjectTrack HAS TrackObservation
ObservationCluster GROUPS ObjectTrack
ObservationCluster SUPPORTS RoadDamageCandidate
RoadDamageCandidate HAS_EVIDENCE DetectionObservation
RoadDamageCandidate HAS_EVIDENCE EvidenceAsset
```

### 10.4 Tracking and grouping constraints

-   Track IDs are unique within a defined tracking/session scope; global
    uniqueness is optional.
-   A track can contain multiple detection observations.
-   A detection observation must not belong to unrelated simultaneous
    tracks unless the tracking design explicitly supports this.
-   Track termination does not mean the physical defect disappeared.
-   A candidate may be supported by multiple tracks from different
    sessions or vehicles.
-   Geospatial proximity alone is insufficient to merge candidates; use
    spatial, temporal, visual, and road-context evidence where
    available.
-   Preserve merge/split decisions and their provenance.
-   Human reviewers may confirm, reject, merge, or split candidates,
    with an audit record.

------------------------------------------------------------------------

## 11. Evidence and processing provenance ontology

### 11.1 Classes

`EvidenceAsset`, `ImageEvidence`, `VideoEvidence`, `AnnotatedImage`,
`FrameCrop`, `ProcessingProvenance`, `CaptureMetadata`,
`EvidenceRetentionPolicy`.

### 11.2 Relationships

``` text
VideoFrame DERIVED_FROM VideoEvidence (when source video is retained)
AnnotatedImage DERIVED_FROM ImageEvidence
FrameCrop DERIVED_FROM VideoFrame
DetectionObservation REFERENCES VideoFrame
DetectionObservation HAS_PROVENANCE ProcessingProvenance
RoadDamageCandidate SUPPORTED_BY EvidenceAsset
EvidenceAsset CAPTURED_DURING InspectionSession
EvidenceAsset CAPTURED_BY Camera
EvidenceAsset HAS_RETENTION_POLICY EvidenceRetentionPolicy
```

### 11.3 Provenance fields

-   source evidence ID
-   source frame ID
-   capture timestamp
-   model version
-   preprocessing configuration
-   inference configuration
-   postprocessing configuration
-   runtime/provider
-   application version
-   device model and OS version
-   derived artifact checksum
-   creation timestamp

Original evidence must remain distinguishable from annotated or
transformed evidence. Retention policy determines which original video,
frames, crops, and metadata are kept.

------------------------------------------------------------------------

## 12. Mobile offline operations and synchronization ontology

### 12.1 Classes

  -----------------------------------------------------------------------
  Class                               Definition
  ----------------------------------- -----------------------------------
  `LocalEvent`                        Event persisted on the phone before
                                      or during synchronization

  `SyncItem`                          Unit of data or evidence queued for
                                      upload

  `SyncAttempt`                       One attempt to synchronize an item

  `ServerReceipt`                     Backend acknowledgement of accepted
                                      data

  `DeviceTelemetry`                   Resource and health information
                                      from the phone

  `ApplicationRuntime`                Running mobile application
                                      instance/version
  -----------------------------------------------------------------------

### 12.2 Relationships

``` text
InspectionSession GENERATES LocalEvent
LocalEvent ENQUEUED_AS SyncItem
SyncItem HAS_ATTEMPT SyncAttempt
SyncAttempt MAY_PRODUCE ServerReceipt
MobileDevice RUNS ApplicationRuntime
ApplicationRuntime GENERATES DeviceTelemetry
```

### 12.3 Synchronization states

`PENDING`, `IN_PROGRESS`, `SYNCED`, `RETRYABLE_FAILURE`,
`PERMANENT_FAILURE`, `CANCELLED`.

### 12.4 Offline and sync invariants

-   Each event has a stable client-generated UUID.
-   Server ingestion is idempotent on the event identifier and
    tenant/user scope.
-   A client marks an event synchronized only after receiving a valid
    acknowledgement.
-   Retry policy uses bounded exponential backoff with jitter.
-   A partial upload must be resumable or safely retried.
-   Data ordering is based on event timestamps and sequence metadata,
    not assumed network arrival order.
-   Local storage quotas and retention policies must be explicit.
-   Authentication credentials are stored using platform-secure storage;
    secrets are never stored in plain text.
-   A sync failure must not erase locally persisted inspection evidence.

------------------------------------------------------------------------

## 13. Damage assessment, severity, risk and priority ontology

### 13.1 Classes

`DamageAssessment`, `SeverityAssessment`, `RiskAssessment`,
`PriorityAssessment`, `AssessmentFactor`, `AssessmentEvidence`,
`ReviewDecision`.

### 13.2 Separate assessment dimensions

  -----------------------------------------------------------------------
  Dimension               Meaning                 Example inputs
  ----------------------- ----------------------- -----------------------
  Detection confidence    Model certainty in      Model score,
                          class prediction        calibration

  Visual severity         Visible                 Visual grade, area
                          extent/appearance of    ratio, crack pattern
                          damage                  

  Exposure risk           Potential road-user     Traffic level, road
                          exposure                type, location context

  Safety/operational risk Potential consequence   Expert-defined criteria
                          if not repaired         

  Maintenance priority    Recommended order for   Severity, risk,
                          inspection/repair       recurrence, policy
  -----------------------------------------------------------------------

Do not use the detector confidence score as a proxy for severity or
priority.

### 13.3 Illustrative priority model

An initial candidate scoring model may be:

`PriorityScore = 0.40 × S + 0.25 × L + 0.20 × E + 0.15 × R`

Where: - `S`: visual severity score, normalized 0--100. - `L`:
location-related risk, normalized 0--100. - `E`: exposure/traffic risk,
normalized 0--100. - `R`: recurrence/repeated-report score, normalized
0--100.

This is an illustrative starting hypothesis only. Weights and thresholds
must be reviewed with road-maintenance or safety experts and validated
against real outcomes. Missing factors must not be silently treated as
zero; record missingness and the scoring policy version.

### 13.4 Assessment relationships

``` text
DamageAssessment ASSESSES RoadDamageCandidate
DamageAssessment USES DetectionObservation
DamageAssessment USES AssessmentFactor
DamageAssessment PRODUCES SeverityAssessment
RiskAssessment EVALUATES RoadDamageCandidate
PriorityAssessment RANKS RoadDamageCandidate
ReviewDecision REVIEWS DamageAssessment
```

------------------------------------------------------------------------

## 14. Review and maintenance management ontology

### 14.1 Classes

`ReviewDecision`, `MaintenanceRequest`, `MaintenanceTask`, `RepairTeam`,
`RepairActivity`, `RepairVerification`, `MaintenanceStatusEvent`.

### 14.2 Relationships

``` text
ReviewDecision REVIEWS RoadDamageCandidate
MaintenanceRequest CONCERNS RoadDamageCandidate
MaintenanceRequest MAY_CONTAIN RoadDamageCandidate
MaintenanceTask FULFILLS MaintenanceRequest
MaintenanceTask ASSIGNED_TO RepairTeam
RepairActivity PERFORMS MaintenanceTask
RepairVerification VERIFIES RepairActivity
MunicipalOfficer APPROVES MaintenanceRequest
RoadInspector REVIEWS RoadDamageCandidate
```

A many-to-many relationship between requests and candidates is supported
through a junction entity such as `MaintenanceRequestCandidateLink`,
with effective dates and link status. This permits one request to cover
multiple defects and a defect to be revisited by later requests.

### 14.3 Separate lifecycle state machines

**Damage candidate lifecycle**

`OBSERVED → AI_CANDIDATE → UNDER_REVIEW → CONFIRMED`

Alternative transitions: - `AI_CANDIDATE → REJECTED` -
`UNDER_REVIEW → REJECTED` - `CONFIRMED → RESOLVED` after verified
repair - `CONFIRMED → DUPLICATE` when merged into another candidate

**Maintenance request lifecycle**

`DRAFT → SUBMITTED → UNDER_REVIEW → APPROVED → ASSIGNED → IN_PROGRESS → COMPLETED → VERIFIED → CLOSED`

Possible alternatives include `REJECTED`, `CANCELLED`, `ON_HOLD`, or
`REOPENED`, subject to policy.

**Repair task lifecycle**

`CREATED → ASSIGNED → ACCEPTED → IN_PROGRESS → WORK_COMPLETED → AWAITING_VERIFICATION → VERIFIED`

A repair task must not be considered closed merely because a repair team
reports completion. Verification is a separate record and action.

### 14.4 Maintenance business rules

-   Only authorized roles can approve, assign, or verify work.
-   A rejected AI candidate cannot automatically create an approved
    maintenance task.
-   A task must reference an approved request.
-   Every state transition records actor, time, previous state, new
    state, and reason.
-   Repair completion requires evidence where policy specifies it.
-   Verification must be performed by an authorized verifier distinct
    from the repair submitter where separation of duties is required.
-   Reopening a defect or request creates an auditable transition;
    history is never overwritten.

------------------------------------------------------------------------

## 15. Identity, authorization, privacy and audit ontology

### 15.1 Classes

`User`, `Role`, `Permission`, `AuthorizationRecord`, `ConsentRecord`,
`PrivacyPolicy`, `DataRetentionPolicy`, `AuditEvent`, `AccessEvent`,
`RedactionEvent`.

### 15.2 Roles

-   `Citizen`
-   `RoadInspector`
-   `MunicipalOfficer`
-   `RepairTeamMember`
-   `SystemAdministrator`
-   `ModelOperator`

Roles are examples of application roles; actual permissions must be
defined in an authorization policy.

### 15.3 Governance requirements

-   Authenticate mobile and dashboard users.
-   Authorize access to inspection sessions, vehicles, evidence, and
    maintenance records.
-   Apply least-privilege access.
-   Protect evidence and location information in transit and at rest.
-   Avoid collecting unrelated personal data.
-   Apply retention and deletion rules to video and images.
-   Consider blurring faces and vehicle registration plates before broad
    evidence sharing.
-   Record privileged actions and changes to model versions or policies.
-   Do not expose precise live vehicle locations to unauthorized users.
-   Keep access to a citizen's own reports appropriately scoped.

------------------------------------------------------------------------

## 16. Model training, evaluation and model operations ontology

### 16.1 Classes

`Dataset`, `DatasetVersion`, `DatasetSplit`, `Annotation`,
`TrainingRun`, `ModelEvaluation`, `EvaluationMetric`, `ModelArtifact`,
`InferenceBenchmark`, `RuntimeProfile`, `DriftSignal`, `ModelRelease`.

### 16.2 Relationships

``` text
Dataset HAS_VERSION DatasetVersion
DatasetVersion CONTAINS Annotation
DatasetVersion HAS_SPLIT DatasetSplit
TrainingRun USES DatasetVersion
TrainingRun PRODUCES ModelVersion
ModelVersion EVALUATED_BY ModelEvaluation
ModelEvaluation REPORTS EvaluationMetric
ModelVersion HAS_ARTIFACT ModelArtifact
ModelVersion BENCHMARKED_BY InferenceBenchmark
ModelRelease PROMOTES ModelVersion
DriftSignal MONITORS ModelRelease
```

### 16.3 Evaluation and monitoring measures

**Detection quality** - Precision, recall and F1. - mAP@50 and
mAP@50--95. - Per-class false positives and false negatives. -
Performance by lighting, weather, road surface, and device where labels
support the analysis.

**Inference performance** - Mean, p50, p95 and p99 latency. - Throughput
in frames per second. - Preprocessing, model and postprocessing
latency. - CPU/GPU/NPU usage where observable. - Memory, battery drain
and thermal state.

**Tracking** - ID switches. - Track fragmentation. - Track continuity
and suitable tracking metrics.

**System reliability** - Dropped or skipped frames. - Crash rate. - Sync
success and retry rate. - GPS availability and accuracy distribution. -
Capture-to-display and capture-to-server latency.

**Drift** - Changes in input image characteristics. - Changes in
class/confidence distributions. - Changes in human-reviewed error
rates. - Performance changes on a labelled monitoring set.

A change in confidence distribution alone is a drift signal, not proof
that accuracy has degraded.

------------------------------------------------------------------------

## 17. Controlled vocabularies and data constraints

  -----------------------------------------------------------------------
  Property                            Controlled values / constraints
  ----------------------------------- -----------------------------------
  `damage_type_code`                  D00, D10, D20, D40 initially

  `inference_status`                  QUEUED, RUNNING, SUCCEEDED, FAILED,
                                      CANCELLED, SKIPPED

  `verification_status`               UNREVIEWED, PENDING, VERIFIED,
                                      REJECTED

  `candidate_status`                  AI_CANDIDATE, UNDER_REVIEW,
                                      CONFIRMED, REJECTED, DUPLICATE,
                                      RESOLVED

  `inspection_status`                 CREATED, READY, ACTIVE, PAUSED,
                                      INTERRUPTED, COMPLETED, CANCELLED

  `sync_status`                       PENDING, IN_PROGRESS, SYNCED,
                                      RETRYABLE_FAILURE,
                                      PERMANENT_FAILURE, CANCELLED

  `evidence_type`                     IMAGE, VIDEO, FRAME,
                                      ANNOTATED_IMAGE, FRAME_CROP

  `capture_source`                    PHONE_CAMERA, VEHICLE_CAMERA,
                                      IMPORTED_VIDEO, OTHER

  `execution_provider`                CPU, GPU, NPU, OTHER

  `precision_mode`                    FP32, FP16, INT8, OTHER

  `location_status`                   AVAILABLE, UNAVAILABLE, STALE,
                                      LOW_ACCURACY, INTERPOLATED

  `review_decision`                   ACCEPT, REJECT, MERGE, SPLIT,
                                      NEEDS_MORE_EVIDENCE

  `maintenance_status`                DRAFT, SUBMITTED, UNDER_REVIEW,
                                      APPROVED, ASSIGNED, IN_PROGRESS,
                                      COMPLETED, VERIFIED, CLOSED,
                                      REJECTED, CANCELLED, ON_HOLD,
                                      REOPENED
  -----------------------------------------------------------------------

General constraints: - Latitude must be within -90 to 90; longitude
within -180 to 180. - Confidence values must be between 0 and 1
inclusive. - Accuracy and latency values must be non-negative. - All
timestamps must include timezone or use a consistent UTC storage
convention. - Bounding-box coordinates must satisfy `x_min < x_max` and
`y_min < y_max`. - The coordinate reference system must be explicit. -
Every inference run references one immutable model version and one input
frame or a documented batch. - Every detection observation references
its inference run and source frame. - Every sync item references a
stable local event identifier. - State transitions must be validated
against the relevant lifecycle. - Every derived location must retain its
source and method.

------------------------------------------------------------------------

## 18. Core business rules

  -----------------------------------------------------------------------
  ID                                  Rule
  ----------------------------------- -----------------------------------
  BR-01                               Every physical damage candidate has
                                      a unique stable identifier.

  BR-02                               Every detection observation belongs
                                      to an inference run and source
                                      frame.

  BR-03                               Every inference run references an
                                      immutable model version.

  BR-04                               A predicted class must exist in the
                                      active damage taxonomy.

  BR-05                               Low-confidence detections are
                                      flagged or filtered according to a
                                      versioned threshold policy; they
                                      are not automatically confirmed
                                      defects.

  BR-06                               Multiple observations may belong to
                                      one object track.

  BR-07                               One physical damage candidate may
                                      have evidence from multiple frames,
                                      tracks, sessions, and vehicles.

  BR-08                               A track ID is not automatically a
                                      physical damage ID.

  BR-09                               A phone GPS coordinate is an
                                      observation location, not
                                      necessarily the exact defect
                                      location.

  BR-10                               GPS association preserves
                                      timestamps, accuracy, and
                                      association method.

  BR-11                               Detection confidence is not visual
                                      severity or maintenance priority.

  BR-12                               Damage candidates require an
                                      explicit review/verification policy
                                      before being treated as confirmed.

  BR-13                               Local events remain persisted until
                                      synchronization is acknowledged or
                                      a governed retention rule applies.

  BR-14                               Server ingestion is idempotent.

  BR-15                               Model, configuration, device and
                                      preprocessing provenance are
                                      retained for each inference.

  BR-16                               Maintenance tasks must reference
                                      valid approved requests and
                                      authorized teams.

  BR-17                               Repair completion and repair
                                      verification are distinct.

  BR-18                               All important lifecycle transitions
                                      are auditable.

  BR-19                               Duplicate candidate merge/split
                                      actions retain the original
                                      identities and decision provenance.

  BR-20                               Raw video and personal data are
                                      collected and retained only under
                                      explicit application policy.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 19. Competency questions

The ontology should support answering these questions.

### Road and damage

1.  Which damage types are detected most frequently?
2.  Which road segments have the highest number of confirmed potholes?
3.  Which candidates remain unverified?
4.  Which locations have repeated observations across different
    inspection sessions?
5.  Which candidates have no usable GPS location?
6.  Which candidates were merged as duplicates, and why?

### Inference and model quality

7.  Which model version produced a given detection?
8.  What preprocessing, threshold and runtime configuration were used?
9.  What is the per-class precision, recall and mAP for a model version?
10. What is the p95 inference latency on a given phone model?
11. How many frames were skipped due to overload?
12. Does a model version show performance differences across lighting or
    road conditions?

### Live inspection and GPS

13. Which vehicle is currently running an inspection session?
14. What is the latest known position and timestamp of a vehicle?
15. What GPS accuracy was associated with a detection?
16. Which detections were associated through interpolation rather than a
    direct location fix?
17. How many inspection events are waiting for synchronization?
18. Which synchronization attempts failed and what was the reason?

### Tracking and geospatial association

19. Which observations belong to a particular object track?
20. Which tracks support a particular damage candidate?
21. Which candidates have evidence from multiple vehicles or inspection
    sessions?
22. Which candidate merges need human review?

### Maintenance and governance

23. Which high-priority candidates have no maintenance request?
24. Which maintenance tasks are awaiting verification?
25. Which repairs were completed but later reopened?
26. Who approved, assigned, or verified a maintenance task?
27. Which users can access a particular evidence asset?
28. Which evidence assets are due for retention review or deletion?

------------------------------------------------------------------------

## 20. Ontology-to-implementation mapping

The ontology is technology-independent. The following is the proposed
implementation mapping for RoadAI Live.

  -----------------------------------------------------------------------
  Ontology area                       Initial implementation
  ----------------------------------- -----------------------------------
  Mobile application                  Android / Kotlin

  Camera capture                      CameraX

  GPS capture                         Fused Location Provider

  On-device inference                 ONNX Runtime Mobile, subject to
                                      model/operator compatibility

  Image processing                    OpenCV and/or Android image APIs

  Tracking                            Lightweight IoU tracker initially;
                                      evaluate ByteTrack integration

  Local persistence                   Room / SQLite

  Background sync                     WorkManager

  Backend API                         FastAPI

  Central relational storage          PostgreSQL

  Spatial storage and queries         PostGIS

  Evidence storage                    Object storage such as MinIO or a
                                      cloud equivalent

  Dashboard                           Streamlit initially; a richer web
                                      frontend can follow

  Live dashboard updates              WebSocket

  Model experiments                   MLflow

  Containerization                    Docker for backend services

  Future event processing             Kafka only when throughput,
                                      buffering, or service decoupling
                                      justifies it
  -----------------------------------------------------------------------

The mobile inference engine is an implementation choice, not an ontology
concept. If a different runtime is later faster or more compatible, the
ontology remains unchanged as long as provenance and execution details
are recorded.

------------------------------------------------------------------------

## 21. Suggested relational data model

The following is a logical table inventory. Exact normalization,
indexes, partitioning and migrations belong in the database design.

### Infrastructure and geography

-   `roads`
-   `road_segments`
-   `lanes`
-   `road_surfaces`
-   `geographic_areas`
-   `inspection_routes`

### Capture and inspection

-   `vehicles`
-   `mobile_devices`
-   `cameras`
-   `inspection_sessions`
-   `camera_sessions`
-   `video_streams`
-   `video_frames`
-   `gps_readings`
-   `location_associations`

### AI and tracking

-   `ai_models`
-   `model_versions`
-   `model_artifacts`
-   `inference_configurations`
-   `model_inference_runs`
-   `detection_observations`
-   `bounding_boxes`
-   `object_tracks`
-   `track_observations`
-   `observation_clusters`
-   `road_damage_candidates`
-   `candidate_evidence_links`

### Evidence and offline operations

-   `evidence_assets`
-   `processing_provenance`
-   `local_event_metadata` (mobile-side logical entity)
-   `sync_items`
-   `sync_attempts`
-   `server_receipts`
-   `device_telemetry`

### Assessment and maintenance

-   `damage_assessments`
-   `assessment_factors`
-   `review_decisions`
-   `maintenance_requests`
-   `maintenance_request_candidate_links`
-   `maintenance_tasks`
-   `repair_teams`
-   `repair_activities`
-   `repair_verifications`
-   `maintenance_status_events`

### Model operations and governance

-   `datasets`
-   `dataset_versions`
-   `annotations`
-   `training_runs`
-   `model_evaluations`
-   `evaluation_metrics`
-   `inference_benchmarks`
-   `model_releases`
-   `drift_signals`
-   `users`
-   `roles`
-   `permissions`
-   `authorization_records`
-   `consent_records`
-   `audit_events`
-   `retention_policies`

### Important cardinalities

-   One `InspectionSession` has many `GPSReading` records.
-   One `InspectionSession` has many `VideoFrame` records.
-   One `VideoFrame` can have zero or one primary inference run per
    model/configuration execution; repeated runs are permitted and
    separately identified.
-   One `ModelInferenceRun` can generate zero or many
    `DetectionObservation` records.
-   One `ObjectTrack` can link many detection observations.
-   One `RoadDamageCandidate` can have many evidence links.
-   One candidate can be associated with multiple tracks and sessions.
-   One maintenance request can cover many candidates, and a candidate
    can be associated with multiple requests over time through a
    junction entity.
-   One maintenance task can have many repair activity records and
    verification attempts.

------------------------------------------------------------------------

## 22. Future-phase ontology extensions

These capabilities are deliberately represented as future extensions.
They should be implemented only after the core live inspection loop is
stable.

### 22.1 Advanced defect localization

-   CameraCalibration
-   CameraMountConfiguration
-   VehiclePose
-   CameraPose
-   RoadPlaneEstimate
-   DepthEstimate
-   DefectLocalizationEstimate
-   LocalizationUncertainty

### 22.2 Multi-camera and multi-vehicle fleet

-   Fleet
-   FleetAssignment
-   VehicleDeviceBinding
-   MultiCameraSession
-   FleetInspectionPlan
-   CrossVehicleObservation
-   FleetCoverageMetric

### 22.3 Video and evidence intelligence

-   VideoSegment
-   EvidenceRedaction
-   PrivacyMask
-   EvidenceReview
-   EvidenceRetentionExecution

### 22.4 Advanced risk and maintenance planning

-   TrafficExposureEstimate
-   RoadCriticality
-   WeatherContext
-   RecurrencePattern
-   MaintenanceRecommendation
-   MaintenanceCostEstimate
-   RepairOutcome
-   PostRepairInspection

### 22.5 Model lifecycle and governance

-   ModelApproval
-   ModelRelease
-   ModelRollback
-   ModelDriftAlert
-   HumanFeedback
-   ActiveLearningCandidate
-   RetrainingDataset
-   ModelLineage

### 22.6 External authority integration

-   ExternalAuthority
-   IntegrationEndpoint
-   ExternalWorkOrder
-   IntegrationMessage
-   IntegrationAcknowledgement

External municipal integration is not assumed in the MVP. It requires an
actual partner API, authorization, data-sharing agreement and
integration validation.

------------------------------------------------------------------------

## 23. Validation strategy

The ontology should eventually be formalized and validated in
machine-readable form.

### Recommended formalization steps

1.  Define the canonical namespace and URI policy.
2.  Encode classes and object/data properties in OWL 2 using Turtle.
3.  Define domain, range, labels, definitions and suitable disjointness
    axioms.
4.  Create SHACL shapes for required properties, datatypes,
    cardinalities, ranges and controlled values.
5.  Create representative RDF instances for inspection sessions, GPS
    readings, frames, inference runs, detections, tracks, candidates and
    maintenance records.
6.  Run OWL consistency checks and SHACL validation in automated tests.
7.  Version the ontology and maintain migration notes.
8.  Maintain mappings between ontology terms, database columns and API
    fields.

### Example SHACL-style validation requirements

-   A `DetectionObservation` must reference exactly one
    `ModelInferenceRun`.
-   A `DetectionObservation` must have one predicted `DamageType`.
-   A `ModelInferenceRun` must reference one `ModelVersion`.
-   A `GPSReading` must have valid latitude, longitude and timestamp.
-   A `SyncItem` must have a stable event identifier and valid sync
    state.
-   A `RoadDamageCandidate` must have a valid candidate state.
-   A `RepairVerification` must reference a repair activity and
    verifier.
-   A `BoundingBox` must have valid coordinate bounds and a declared
    coordinate convention.

These are requirements to encode in SHACL; this Markdown document itself
is not a machine-validated OWL/SHACL package.

------------------------------------------------------------------------

## 24. MVP boundary and acceptance criteria

### MVP includes

-   RDD2022-based four-class road damage detection.
-   Recorded-video inference during development.
-   Android camera capture.
-   On-device model inference.
-   Phone GPS capture and timestamp association.
-   Basic frame-to-frame object tracking.
-   Local persistence and offline event queue.
-   Backend ingestion and idempotent synchronization.
-   Live vehicle location and damage-event dashboard.
-   Human review status for damage candidates.
-   Inference and system performance measurements.

### MVP does not require

-   Exact physical pothole depth or dimensions from a single RGB camera.
-   Survey-grade defect coordinates.
-   Continuous cloud video streaming.
-   Multi-vehicle fleet orchestration.
-   Fully automated municipal work-order creation.
-   Autonomous safety decisions or repair approvals.
-   A full OWL knowledge graph database in the runtime path.

### Initial acceptance criteria

1.  A phone can start and stop an inspection session.
2.  The camera supplies frames to the on-device inference pipeline.
3.  The application displays supported damage predictions.
4.  Each detection records model version and source-frame timestamp.
5.  GPS readings are captured with accuracy and timestamp metadata.
6.  Detection events can be stored while offline.
7.  Pending events synchronize without duplication when connectivity
    returns.
8.  A dashboard can show the latest vehicle position and received damage
    events.
9.  A reviewer can mark a candidate as accepted or rejected.
10. The system reports inference latency, frame throughput, GPS quality
    and sync failures.

Targets for accuracy, latency, battery use and location quality must be
established through device and field benchmarks rather than invented in
advance.

------------------------------------------------------------------------

## 25. Final architecture statement

RoadAI Live is an offline-capable, smartphone-based road inspection
platform. It combines live camera capture, on-device computer vision,
temporal object tracking, timestamp-aware phone GPS association,
geospatial damage candidate management, human verification, and optional
cloud synchronization.

Its semantic model deliberately distinguishes video frames, AI inference
runs, detection observations, object tracks, physical damage candidates,
geographic readings, evidence assets, assessments and maintenance
records. This separation preserves provenance, supports duplicate
handling, makes inference measurable, and allows the system to evolve
from a single-phone prototype into a multi-vehicle road inspection
platform without confusing model predictions with verified real-world
defects.

**Document status:** Architecture baseline for implementation.\
**Next engineering artifact:** Detailed mobile/backend component design,
API contracts, database ERD and formal OWL 2 / SHACL files.
