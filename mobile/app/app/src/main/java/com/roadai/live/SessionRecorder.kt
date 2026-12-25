package com.roadai.live

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.RectF
import android.os.Build
import android.os.SystemClock
import android.util.Log
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * One inspection session: lifecycle, ontology events (events.jsonl) and the summary (run.json).
 *
 * Every method is called on the camera analysis thread, so frames and Start/Stop never race.
 * File writes go to a separate thread so a slow flash write never delays the next frame.
 * Folder: <app external files>/sessions/<yyyyMMdd_HHmmss>/  (pull with adb, see mobile/app/README.md)
 */
class SessionRecorder(
    private val context: Context,
    private val rootDir: File,
    private val detector: Detector,
    private val modelInfo: Map<String, Any?>,
    private val deviceId: String,
) {
    private val io = Executors.newSingleThreadExecutor { Thread(it, "session-io") }

    val modelVersion: Map<String, Any?> = modelVersionRecord()
    val configuration: Map<String, Any?> = detector.configuration().let { config ->
        linkedMapOf<String, Any?>("inference_configuration_id" to Records.stableId("inference_configuration", Json.encode(config, sortKeys = true))) + config
    }
    private val modelVersionId = modelVersion["model_version_id"] as String
    private val configurationId = configuration["inference_configuration_id"] as String

    var state: SessionState? = null
        private set
    var label: String? = null
        private set
    var detections = 0
        private set
    var startedElapsedMs = 0L
        private set

    private var sessionId = ""
    private var dir: File? = null
    private var writer: BufferedWriter? = null
    private var labels = Labeler()
    private var snapshots = false
    private var lastSnapshotMs = 0L
    private var cleanFrames = false
    private var lastCleanMs = 0L
    private val pendingClean = AtomicInteger(0)
    var cleanFramesSaved = 0
        private set
    private var cleanFramesSkipped = 0
    val savingCleanFrames get() = cleanFrames && state != null
    private var streamId: String? = null
    private var stream: Map<String, Any?>? = null
    private var firstSensorNs = -1L
    private var activeSinceMs = 0L
    private var activeMs = 0L
    private var lastThermalCheckMs = 0L
    private var worstThermal = "NONE"
    private var framesProcessed = 0
    private var failedRuns = 0
    private var framesWithDetections = 0
    private var droppedBoxes = 0
    private var snapshotsSaved = 0
    private val byType = LinkedHashMap<String, Int>()
    private val eventCounts = LinkedHashMap<String, Int>()
    private val history = ArrayList<Map<String, Any?>>()
    private val timing = linkedMapOf(
        "frame_conversion_ms" to ArrayList<Double>(),
        "preprocess_ms" to ArrayList<Double>(),
        "inference_ms" to ArrayList<Double>(),
        "postprocess_ms" to ArrayList<Double>(),
        "model_total_ms" to ArrayList<Double>(),
    )
    private var inspection: Map<String, Any?> = emptyMap()
    private var startStatus: Map<String, Any?> = emptyMap()

    // ----------------------------------------------------------------------- lifecycle
    /**
     * saveSnapshots: annotated JPEGs of frames with detections (derived evidence).
     * saveCleanFrames: raw frames without boxes, one per second, with YOLO pre-labels, for building
     * training data. Off unless the user ticks it: raw frames can show faces and number plates (BR-20).
     */
    fun start(saveSnapshots: Boolean, saveCleanFrames: Boolean = false) {
        check(state == null) { "A session is already running" }
        val now = System.currentTimeMillis()
        sessionId = Records.newId()
        label = Records.sessionLabel(now)
        labels = Labeler()
        snapshots = saveSnapshots
        lastSnapshotMs = 0L
        cleanFrames = saveCleanFrames
        lastCleanMs = 0L
        cleanFramesSaved = 0
        cleanFramesSkipped = 0
        streamId = null
        stream = null
        firstSensorNs = -1L
        activeMs = 0L
        worstThermal = DeviceInfo.thermalStatus(context)
        framesProcessed = 0; failedRuns = 0; framesWithDetections = 0; droppedBoxes = 0; snapshotsSaved = 0; detections = 0
        byType.clear(); Records.DAMAGE_TYPES.keys.forEach { byType[it] = 0 }
        eventCounts.clear(); history.clear(); timing.values.forEach { it.clear() }

        val base = DIR_NAME.withZone(ZoneId.systemDefault()).format(Instant.ofEpochMilli(now))
        // Two sessions started in the same second must not share (and overwrite) one folder.
        val folder = generateSequence(1) { it + 1 }.map { File(rootDir, if (it == 1) base else "${base}_$it") }
            .first { !it.exists() }.apply { mkdirs() }
        if (snapshots) File(folder, "frames").mkdirs()
        if (cleanFrames) {
            val clean = File(folder, "clean").apply { mkdirs() }
            val classes = YoloLabels.classesFile(detector.classNames)
            ioRun { File(clean, "classes.txt").writeText(classes) }
        }
        dir = folder
        writer = File(folder, "events.jsonl").bufferedWriter()
        startStatus = deviceStatus()
        inspection = linkedMapOf(
            "inspection_session_id" to sessionId,
            "label" to label,
            "capture_source" to "PHONE_CAMERA",
            "capture_device_model" to Build.MODEL,
            "processing_device" to processingDevice(),
            "operator_id" to null,
            "vehicle_id" to null,
            "started_at" to Records.isoUtc(now),
            // What this session keeps besides events, as chosen in the app (BR-20)
            "evidence_policy" to linkedMapOf(
                "annotated_snapshots" to snapshots,
                "raw_frames" to cleanFrames,
                "raw_frame_interval_ms" to if (cleanFrames) CLEAN_FRAME_INTERVAL_MS else null,
                "source_video" to false,
            ),
        )
        emit("inspection_session", inspection)
        move(SessionState.CREATED, "inspection started in the app")
        emit("model_version", modelVersion)
        emit("inference_configuration", configuration)
        move(SessionState.READY, "model loaded and camera running")
        move(SessionState.ACTIVE, "recording")
        startedElapsedMs = SystemClock.elapsedRealtime()
        activeSinceMs = startedElapsedMs
        flush()
    }

    fun pause(reason: String) {
        if (state != SessionState.ACTIVE) return
        activeMs += SystemClock.elapsedRealtime() - activeSinceMs
        move(SessionState.PAUSED, reason)
        flush()
    }

    fun resume(reason: String) {
        if (state != SessionState.PAUSED) return
        move(SessionState.ACTIVE, reason)
        activeSinceMs = SystemClock.elapsedRealtime()
        flush()
    }

    /** End the session; returns its folder, or null if none was running. */
    fun stop(finalState: SessionState, reason: String): File? {
        val current = state ?: return null
        if (current == SessionState.ACTIVE) activeMs += SystemClock.elapsedRealtime() - activeSinceMs
        move(finalState, reason)
        val summary = summary(reason)
        val folder = dir
        val w = writer
        ioRun {
            w?.close()
            File(folder, "run.json").writeText(Json.encode(summary) + "\n")
        }
        state = null
        writer = null
        return folder
    }

    /** Finish pending writes; call once when the app closes. */
    fun shutdown() {
        io.shutdown()
        io.awaitTermination(5, TimeUnit.SECONDS)
    }

    // ----------------------------------------------------------------------- frames
    fun onFrame(r: FrameResult) {
        if (state != SessionState.ACTIVE) return
        val w = r.bitmap.width
        val h = r.bitmap.height
        if (streamId == null) {
            streamId = Records.newId()
            stream = linkedMapOf(
                "video_stream_id" to streamId,
                "source_kind" to "CAMERA",
                "source_name" to "back camera",
                "frame_rate" to null, // the camera delivers frames as fast as the model takes them
                "frame_count" to null,
                "width_px" to w,
                "height_px" to h,
                "duration_s" to null,
                "camera" to linkedMapOf(
                    "lens_facing" to "BACK",
                    "frame_delivery" to "KEEP_ONLY_LATEST",
                    "image_format" to "RGBA_8888",
                    "requested_resolution" to "${REQUESTED_WIDTH}x$REQUESTED_HEIGHT",
                ),
            )
            emit("video_stream", stream!!)
        }
        if (firstSensorNs < 0) firstSensorNs = r.sensorTimestampNs
        val mediaOffsetMs = (r.sensorTimestampNs - firstSensorNs) / 1e6

        val frameId = Records.newId()
        val frameLabel = labels.next("FRM")
        emit("video_frame", linkedMapOf(
            "frame_id" to frameId,
            "label" to frameLabel,
            "video_stream_id" to streamId,
            "frame_sequence" to r.sequence,
            "media_offset_ms" to Records.round(mediaOffsetMs, 3),
            "capture_timestamp" to Records.isoUtc(r.captureMillis),
            "capture_timestamp_source" to r.captureTimestampSource,
            "received_at" to Records.isoUtc(r.receivedMillis),
            "width_px" to w,
            "height_px" to h,
        ))

        val runId = Records.newId()
        val det = r.detection
        val run = linkedMapOf<String, Any?>(
            "inference_run_id" to runId,
            "label" to labels.next("INF"),
            "frame_id" to frameId,
            "model_version_id" to modelVersionId,
            "inference_configuration_id" to configurationId,
            "device_id" to deviceId,
            "execution_provider" to "CPU",
            "precision_mode" to precision(),
            "input_resolution" to listOf(detector.inputSize, detector.inputSize),
            "inference_started_at" to Records.isoUtc(r.inferenceStartedMillis),
            "inference_completed_at" to Records.isoUtc(r.inferenceCompletedMillis),
            "frame_conversion_latency_ms" to Records.round(r.convertMs, 3),
            "preprocessing_latency_ms" to det?.let { Records.round(it.preMs, 3) },
            "inference_latency_ms" to det?.let { Records.round(it.inferMs, 3) },
            "postprocessing_latency_ms" to det?.let { Records.round(it.postMs, 3) },
            "inference_status" to if (det != null) "SUCCEEDED" else "FAILED",
            "detection_count" to (det?.boxes?.size ?: 0),
            "error_code" to r.error?.javaClass?.simpleName,
            "skip_reason" to null,
        )
        emit("model_inference_run", run)
        if (det == null) {
            failedRuns++
            flush()
            return
        }
        timing.getValue("frame_conversion_ms").add(r.convertMs)
        timing.getValue("preprocess_ms").add(det.preMs)
        timing.getValue("inference_ms").add(det.inferMs)
        timing.getValue("postprocess_ms").add(det.postMs)
        timing.getValue("model_total_ms").add(det.modelMs)

        for (box in det.boxes) {
            val record = Records.detection(labels.next("DET"), runId, frameId, modelVersionId, configurationId,
                detector.classNames, box, r.sequence, mediaOffsetMs, r.captureMillis, r.inferenceCompletedMillis)
            emit("detection_observation", record)
            val code = record["predicted_damage_type"] as String
            byType[code] = (byType[code] ?: 0) + 1
            detections++
        }
        droppedBoxes += det.droppedUnder1px
        framesProcessed++
        if (det.boxes.isNotEmpty()) {
            framesWithDetections++
            maybeSnapshot(r, det.boxes, frameId, frameLabel)
        }
        maybeCleanFrame(r, det.boxes, frameId, frameLabel) // with or without detections: empty roads are training data too
        val nowElapsed = SystemClock.elapsedRealtime()
        if (nowElapsed - lastThermalCheckMs > 5000) {
            lastThermalCheckMs = nowElapsed
            val t = DeviceInfo.thermalStatus(context)
            if (THERMAL_ORDER.indexOf(t) > THERMAL_ORDER.indexOf(worstThermal)) worstThermal = t
        }
        flush()
    }

    /** Annotated JPEG of a frame with detections, at most one every SNAPSHOT_INTERVAL_MS (derived evidence). */
    private fun maybeSnapshot(r: FrameResult, boxes: List<FrameBox>, frameId: String, frameLabel: String) {
        if (!snapshots || r.receivedMillis - lastSnapshotMs < SNAPSHOT_INTERVAL_MS) return
        lastSnapshotMs = r.receivedMillis
        val copy = r.bitmap.copy(Bitmap.Config.ARGB_8888, true) // the analyzer reuses its bitmap
        val folder = File(dir, "frames")
        val evidenceLabel = labels.next("EVD")
        val names = detector.classNames
        val sid = sessionId
        val w = writer
        snapshotsSaved++
        eventCounts["evidence_asset"] = (eventCounts["evidence_asset"] ?: 0) + 1
        ioRun {
            val density = copy.width / 640f
            BoxPainter(textSizePx = 14 * density, strokePx = 3 * density)
                .draw(Canvas(copy), boxes, names, RectF(0f, 0f, copy.width.toFloat(), copy.height.toFloat()))
            val file = File(folder, "$frameLabel.jpg")
            FileOutputStream(file).use { copy.compress(Bitmap.CompressFormat.JPEG, 85, it) }
            copy.recycle()
            val bytes = file.readBytes()
            val evidence = linkedMapOf(
                "evidence_asset_id" to Records.newId(),
                "evidence_type" to "ANNOTATED_IMAGE",
                "file" to "frames/${file.name}",
                "checksum_sha256" to MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) },
                "size_bytes" to bytes.size,
                "is_original" to false,
                "transform" to "annotated with detection boxes",
                "created_at" to Records.isoUtc(System.currentTimeMillis()),
                "label" to evidenceLabel,
                "derived_from_frame_id" to frameId,
            )
            w?.write(Json.encode(Records.envelope("evidence_asset", sid, evidence)))
            w?.newLine()
            w?.flush()
        }
    }

    /**
     * Raw frame (no boxes drawn) plus the model's boxes as a YOLO pre-label, at most one every
     * CLEAN_FRAME_INTERVAL_MS, saved regardless of detections. Original evidence (ontology 11.3).
     */
    private fun maybeCleanFrame(r: FrameResult, boxes: List<FrameBox>, frameId: String, frameLabel: String) {
        if (!cleanFrames || r.receivedMillis - lastCleanMs < CLEAN_FRAME_INTERVAL_MS) return
        lastCleanMs = r.receivedMillis
        if (pendingClean.get() >= MAX_PENDING_CLEAN_FRAMES) { // storage too slow: skip rather than pile frames up in memory
            cleanFramesSkipped++
            return
        }
        val copy = r.bitmap.copy(Bitmap.Config.ARGB_8888, false) // the analyzer reuses its bitmap
        pendingClean.incrementAndGet() // after the copy: a failed copy must not leave the count raised
        val folder = File(dir, "clean")
        val evidenceLabel = labels.next("EVD")
        val preLabel = YoloLabels.format(boxes)
        val boxCount = boxes.size
        val sid = sessionId
        val w = writer
        val modelId = modelVersionId
        cleanFramesSaved++
        eventCounts["evidence_asset"] = (eventCounts["evidence_asset"] ?: 0) + 1
        ioRun {
            try {
                val file = File(folder, "$frameLabel.jpg")
                FileOutputStream(file).use { copy.compress(Bitmap.CompressFormat.JPEG, CLEAN_JPEG_QUALITY, it) }
                File(folder, "$frameLabel.txt").writeText(preLabel)
                val bytes = file.readBytes()
                val evidence = linkedMapOf(
                    "evidence_asset_id" to Records.newId(),
                    "evidence_type" to "FRAME",
                    "file" to "clean/${file.name}",
                    "checksum_sha256" to MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) },
                    "size_bytes" to bytes.size,
                    "width_px" to copy.width,
                    "height_px" to copy.height,
                    "is_original" to true,
                    "transform" to "JPEG quality $CLEAN_JPEG_QUALITY, no boxes drawn",
                    "created_at" to Records.isoUtc(System.currentTimeMillis()),
                    "label" to evidenceLabel,
                    "frame_id" to frameId,
                    "pre_label" to linkedMapOf(
                        "file" to "clean/$frameLabel.txt",
                        "format" to "YOLO txt",
                        "classes_file" to "clean/classes.txt",
                        "box_count" to boxCount,
                        "source_model_version_id" to modelId,
                        "min_confidence" to detector.confThreshold.toDouble(),
                        "reviewed" to false, // model output: a person must check it before training on it
                    ),
                )
                w?.write(Json.encode(Records.envelope("evidence_asset", sid, evidence)))
                w?.newLine()
                w?.flush()
            } finally {
                copy.recycle()
                pendingClean.decrementAndGet()
            }
        }
    }

    // ----------------------------------------------------------------------- helpers
    private fun move(next: SessionState, reason: String) {
        val current = state
        require((current == null && next == SessionState.CREATED) || (current != null && current.canMoveTo(next))) {
            "Session cannot go from $current to $next"
        }
        val change = linkedMapOf(
            "previous_state" to current?.name,
            "new_state" to next.name,
            "actor" to ACTOR,
            "reason" to reason,
            "changed_at" to Records.isoUtc(System.currentTimeMillis()),
        )
        emit("session_state_change", change)
        history.add(change)
        state = next
    }

    private fun emit(type: String, data: Map<String, Any?>) {
        val line = Json.encode(Records.envelope(type, sessionId, data))
        eventCounts[type] = (eventCounts[type] ?: 0) + 1
        val w = writer ?: return
        ioRun {
            w.write(line)
            w.newLine()
        }
    }

    /** File work on the io thread; a failed write (disk full) is logged, never fatal to the app. */
    private fun ioRun(block: () -> Unit) {
        io.execute {
            try {
                block()
            } catch (t: Throwable) {
                Log.e("RoadAILive", "Session file write failed", t)
            }
        }
    }

    private fun flush() {
        val w = writer ?: return
        ioRun { w.flush() }
    }

    private fun precision(): String = (modelInfo["precision"] as String?)?.uppercase()?.takeIf { it in setOf("FP32", "FP16", "INT8") } ?: "OTHER"

    private fun modelVersionRecord(): Map<String, Any?> {
        val expected = modelInfo["sha256"] as String?
        require(expected == null || expected == detector.modelSha256) {
            "The bundled model does not match the checksum in model_info.json: rebuild the app"
        }
        return linkedMapOf(
            "model_version_id" to Records.stableId("model_version", detector.modelSha256),
            "model_name" to (modelInfo["model"] ?: BuildConfig.MODEL_FILE.removeSuffix(".onnx")),
            "architecture" to modelInfo["architecture"],
            "derived_from_model_version" to modelInfo["derived_from_model_version"],
            "training_dataset_version" to modelInfo["training_dataset_version"],
            "class_taxonomy_version" to (modelInfo["class_taxonomy_version"] ?: Records.TAXONOMY_VERSION),
            "classes" to detector.classNames,
            "input_dimensions" to listOf(1, 3, detector.inputSize, detector.inputSize),
            "artifact_format" to "ONNX",
            "artifact_name" to BuildConfig.MODEL_FILE,
            "artifact_checksum" to detector.modelSha256,
            "artifact_size_bytes" to modelInfo["size_bytes"],
            "source_weights_checksum" to modelInfo["weights_sha256"],
            "precision_mode" to precision(),
            "nms_free" to detector.nmsFree,
            "export_tool_version" to detector.exportToolVersion,
            "opset" to modelInfo["opset"],
            "created_at" to modelInfo["created_utc"],
            "approval_status" to modelInfo["approval_status"],
        )
    }

    private fun processingDevice(): Map<String, Any?> = linkedMapOf(
        "device_id" to deviceId,
        "device_type" to "MOBILE_PHONE",
        "platform" to "Android",
        "os_version" to "${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})",
        "device_model" to DeviceInfo.device,
        "soc" to DeviceInfo.soc,
        "app_version" to BuildConfig.VERSION_NAME,
        "onnxruntime" to BuildConfig.ORT_VERSION,
        "intra_op_threads" to detector.threads,
    )

    private fun deviceStatus(): Map<String, Any?> = linkedMapOf(
        "at" to Records.isoUtc(System.currentTimeMillis()),
        "battery_percent" to DeviceInfo.batteryPercent(context),
        "battery_temp_c" to DeviceInfo.batteryTempC(context),
        "charging" to DeviceInfo.isCharging(context),
        "thermal_status" to DeviceInfo.thermalStatus(context),
    )

    private fun summary(reason: String): Map<String, Any?> {
        val activeSeconds = activeMs / 1000.0
        return linkedMapOf(
            "schema" to "roadai.edge.run.v1",
            "agent" to linkedMapOf("name" to "roadai-live-android", "version" to BuildConfig.VERSION_NAME),
            "inspection_session" to inspection + linkedMapOf(
                "ended_at" to Records.isoUtc(System.currentTimeMillis()),
                "final_state" to history.lastOrNull()?.get("new_state"),
                "reason" to reason,
                "state_history" to history.toList(),
            ),
            "video_stream" to stream,
            "model_version" to modelVersion,
            "inference_configuration" to configuration,
            "counts" to linkedMapOf(
                "frames_processed" to framesProcessed,
                "inference_runs_failed" to failedRuns,
                "frames_with_detections" to framesWithDetections,
                "detections" to detections,
                "detections_by_type" to LinkedHashMap(byType),
                "boxes_dropped_under_1px" to droppedBoxes,
                "snapshots_saved" to snapshotsSaved,
                "clean_frames_saved" to cleanFramesSaved,
                "clean_frames_skipped_storage_busy" to cleanFramesSkipped,
                "events_written" to LinkedHashMap(eventCounts),
            ),
            "timing_ms" to timing.mapValues { Stats.summary(it.value) },
            "throughput" to linkedMapOf(
                "active_seconds" to Records.round(activeSeconds, 1),
                "frames_per_second" to if (activeSeconds > 0) Records.round(framesProcessed / activeSeconds, 2) else null,
                "note" to "Frames the model processed per second while recording, on this phone, with camera and preview running.",
            ),
            "device_status" to linkedMapOf(
                "start" to startStatus,
                "end" to deviceStatus(),
                "worst_thermal_status" to worstThermal,
            ),
            "outputs" to linkedMapOf(
                "events" to "events.jsonl",
                "frames_dir" to if (snapshots) "frames" else null,
                "clean_frames_dir" to if (cleanFrames) "clean" else null,
            ),
        )
    }

    companion object {
        const val ACTOR = "roadai-live-android/0.1.0"
        const val REQUESTED_WIDTH = 1280
        const val REQUESTED_HEIGHT = 720
        const val SNAPSHOT_INTERVAL_MS = 2000L
        const val CLEAN_FRAME_INTERVAL_MS = 1000L // about 8 m apart at 30 km/h
        const val CLEAN_JPEG_QUALITY = 95
        private const val MAX_PENDING_CLEAN_FRAMES = 3
        private val DIR_NAME: DateTimeFormatter = DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss")
        private val THERMAL_ORDER = listOf("NONE", "LIGHT", "MODERATE", "SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN")

        /**
         * Sessions left without run.json were cut off (app closed by Android, phone off). Mark them
         * INTERRUPTED (or CANCELLED if recording never started) so no session stays ACTIVE forever.
         * Returns how many were closed.
         */
        fun recoverUnfinished(rootDir: File): Int {
            var closed = 0
            val folders = rootDir.listFiles { f -> f.isDirectory && !File(f, "run.json").exists() && File(f, "events.jsonl").exists() }
            for (folder in folders.orEmpty()) {
                val events = File(folder, "events.jsonl")
                var text = events.readText()
                val partial = text.isNotEmpty() && !text.endsWith("\n")
                if (partial) { // the last line was cut off mid-write: keep only complete events
                    text = text.substring(0, text.lastIndexOf('\n') + 1)
                    events.writeText(text)
                }
                val lines = text.lines().filter { it.isNotBlank() }
                val sessionId = lines.firstOrNull()?.let { Regex("\"session_id\":\"([^\"]+)\"").find(it)?.groupValues?.get(1) } ?: continue
                val lastState = lines.lastOrNull { it.contains("\"event_type\":\"session_state_change\"") }
                    ?.let { Regex("\"new_state\":\"([A-Z_]+)\"").find(it)?.groupValues?.get(1) }
                    ?.let { runCatching { SessionState.valueOf(it) }.getOrNull() }
                val final = when (lastState) {
                    SessionState.ACTIVE, SessionState.PAUSED -> SessionState.INTERRUPTED
                    SessionState.CREATED, SessionState.READY -> SessionState.CANCELLED
                    else -> null
                }
                val reason = "the app was closed before the session was stopped (found on the next launch)"
                if (final != null && lastState != null && lastState.canMoveTo(final)) {
                    val change = linkedMapOf(
                        "previous_state" to lastState.name, "new_state" to final.name, "actor" to ACTOR,
                        "reason" to reason, "changed_at" to Records.isoUtc(System.currentTimeMillis()),
                    )
                    events.appendText(Json.encode(Records.envelope("session_state_change", sessionId, change)) + "\n")
                }
                val counts = LinkedHashMap<String, Int>()
                for (line in events.readLines()) {
                    val type = Regex("\"event_type\":\"([a-z_]+)\"").find(line)?.groupValues?.get(1) ?: continue
                    counts[type] = (counts[type] ?: 0) + 1
                }
                val summary = linkedMapOf(
                    "schema" to "roadai.edge.run.v1",
                    "recovered" to true,
                    "inspection_session" to linkedMapOf(
                        "inspection_session_id" to sessionId,
                        "final_state" to (final ?: lastState)?.name,
                        "reason" to reason,
                        "partial_last_event_dropped" to partial,
                    ),
                    "counts" to linkedMapOf("events_written" to counts),
                )
                File(folder, "run.json").writeText(Json.encode(summary) + "\n")
                closed++
            }
            return closed
        }
    }
}
