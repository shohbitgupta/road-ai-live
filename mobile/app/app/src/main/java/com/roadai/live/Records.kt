package com.roadai.live

import java.nio.ByteBuffer
import java.security.MessageDigest
import java.time.Instant
import java.time.ZoneId
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.util.UUID
import kotlin.math.roundToLong

/**
 * Ontology records written by the app. Field names, ids and the event envelope are the same as the
 * edge agent's (edge/roadai_edge/records.py), so events from the phone and from P1 can be read by the
 * same tools: {"schema", "event_type", "event_id", "session_id", "recorded_at", "data"}.
 * Pure Kotlin (no Android classes), so it is unit-tested on the JVM.
 */
object Records {
    const val SCHEMA = "roadai.edge.v1"
    const val TAXONOMY_VERSION = "rdd2022-4cls-v1"

    /** Damage taxonomy (README "What it detects"). A code's meaning never changes. */
    val DAMAGE_TYPES = mapOf(
        "D00" to "Longitudinal crack",
        "D10" to "Transverse crack",
        "D20" to "Alligator crack",
        "D40" to "Pothole",
    )

    /** Same namespace as the edge agent, so the same model file gets the same model_version_id everywhere. */
    private val NAMESPACE: UUID = UUID.fromString("6f1c2d0e-5b7a-4e39-9d0f-2a7c4b1e8d53")

    private val ISO_MS: DateTimeFormatter = DateTimeFormatter.ofPattern("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'").withZone(ZoneOffset.UTC)

    fun newId(): String = UUID.randomUUID().toString()

    fun stableId(kind: String, key: String): String = uuid5(NAMESPACE, "$kind:$key").toString()

    /** RFC 4122 name-based UUID, version 5 (SHA-1), as Python's uuid.uuid5. */
    fun uuid5(namespace: UUID, name: String): UUID {
        val ns = ByteBuffer.allocate(16).putLong(namespace.mostSignificantBits).putLong(namespace.leastSignificantBits).array()
        val hash = MessageDigest.getInstance("SHA-1").run {
            update(ns)
            update(name.toByteArray(Charsets.UTF_8))
            digest()
        }
        hash[6] = ((hash[6].toInt() and 0x0f) or 0x50).toByte()
        hash[8] = ((hash[8].toInt() and 0x3f) or 0x80).toByte()
        val buf = ByteBuffer.wrap(hash, 0, 16)
        return UUID(buf.long, buf.long)
    }

    fun isoUtc(epochMillis: Long?): String? = epochMillis?.let { ISO_MS.format(Instant.ofEpochMilli(it)) }

    /** INS-<year>-<HHmmss> from the start time, in the phone's time zone. */
    fun sessionLabel(epochMillis: Long, zone: ZoneId = ZoneId.systemDefault()): String =
        DateTimeFormatter.ofPattern("'INS-'yyyy'-'HHmmss").withZone(zone).format(Instant.ofEpochMilli(epochMillis))

    fun round(value: Double, digits: Int): Double {
        val f = Math.pow(10.0, digits.toDouble())
        return (value * f).roundToLong() / f
    }

    /** Ultralytics stores class names in the ONNX metadata as "{0: 'D00', 1: 'D10', ...}". */
    fun parseClassNames(meta: String?): List<String> {
        if (meta == null) return emptyList()
        val pairs = Regex("""(\d+)\s*:\s*'([^']*)'""").findAll(meta).map { it.groupValues[1].toInt() to it.groupValues[2] }
        return pairs.sortedBy { it.first }.map { it.second }.toList()
    }

    fun envelope(eventType: String, sessionId: String, data: Map<String, Any?>, nowMillis: Long = System.currentTimeMillis()): Map<String, Any?> =
        linkedMapOf(
            "schema" to SCHEMA,
            "event_type" to eventType,
            "event_id" to newId(),
            "session_id" to sessionId,
            "recorded_at" to isoUtc(nowMillis),
            "data" to data,
        )

    // ----------------------------------------------------------------------- checks
    class RecordError(message: String) : IllegalArgumentException(message)

    /** BR-04: every class the model can predict must exist in the active damage taxonomy. */
    fun checkTaxonomy(classNames: List<String>) {
        val unknown = classNames.filter { it !in DAMAGE_TYPES }
        if (classNames.isEmpty() || unknown.isNotEmpty()) {
            throw RecordError("Model classes $classNames are not all in taxonomy $TAXONOMY_VERSION: unknown $unknown")
        }
    }

    /** Ontology section 17 constraints on one detection. */
    fun checkDetection(code: String, confidence: Double, xMin: Double, yMin: Double, xMax: Double, yMax: Double) {
        if (code !in DAMAGE_TYPES) throw RecordError("Unknown damage type $code")
        if (confidence !in 0.0..1.0) throw RecordError("Confidence $confidence is outside 0..1")
        if (!(0.0 <= xMin && xMin < xMax && xMax <= 1.0 && 0.0 <= yMin && yMin < yMax && yMax <= 1.0)) {
            throw RecordError("Bounding box ($xMin, $yMin, $xMax, $yMax) must satisfy 0 <= min < max <= 1")
        }
    }

    // ----------------------------------------------------------------------- builders
    fun detection(
        label: String,
        runId: String,
        frameId: String,
        modelVersionId: String,
        configurationId: String,
        classNames: List<String>,
        box: FrameBox,
        frameSequence: Long,
        mediaOffsetMs: Double,
        captureMillis: Long?,
        detectedMillis: Long,
    ): Map<String, Any?> {
        val code = classNames[box.cls]
        val conf = round(box.score.toDouble(), 4)
        val xMin = round(box.xMin.toDouble(), 6)
        val yMin = round(box.yMin.toDouble(), 6)
        val xMax = round(box.xMax.toDouble(), 6)
        val yMax = round(box.yMax.toDouble(), 6)
        checkDetection(code, conf, xMin, yMin, xMax, yMax)
        return linkedMapOf(
            "detection_observation_id" to newId(),
            "label" to label,
            "inference_run_id" to runId,
            "frame_id" to frameId,
            "model_version_id" to modelVersionId,
            "threshold_configuration_id" to configurationId,
            "predicted_damage_type" to code,
            "damage_type_name" to DAMAGE_TYPES[code],
            "class_index" to box.cls,
            "confidence_score" to conf,
            "bounding_box" to linkedMapOf(
                "convention" to "normalized_xyxy_original_frame",
                "x_min" to xMin,
                "y_min" to yMin,
                "x_max" to xMax,
                "y_max" to yMax,
                "frame_width_px" to box.frameWidth,
                "frame_height_px" to box.frameHeight,
            ),
            "source_frame" to linkedMapOf(
                "frame_sequence" to frameSequence,
                "media_offset_ms" to round(mediaOffsetMs, 3),
                "capture_timestamp" to isoUtc(captureMillis),
            ),
            "detection_timestamp" to isoUtc(detectedMillis),
            // No GPS before P4: keep the detection and say so, never drop it (README "Key conventions").
            "location_status" to "UNAVAILABLE",
        )
    }
}

/**
 * InspectionSession lifecycle (ontology 7.3). One addition: PAUSED -> INTERRUPTED, for an app that is
 * closed by Android while in the background; the ontology lists only ACTIVE -> INTERRUPTED.
 */
enum class SessionState {
    CREATED, READY, ACTIVE, PAUSED, INTERRUPTED, COMPLETED, CANCELLED;

    fun canMoveTo(next: SessionState): Boolean = next in (TRANSITIONS[this] ?: emptySet())

    companion object {
        private val TRANSITIONS = mapOf(
            CREATED to setOf(READY, CANCELLED),
            READY to setOf(ACTIVE, CANCELLED),
            ACTIVE to setOf(PAUSED, INTERRUPTED, COMPLETED, CANCELLED),
            PAUSED to setOf(ACTIVE, INTERRUPTED, CANCELLED),
            INTERRUPTED to setOf(ACTIVE),
        )
    }
}

/** Human-readable labels FRM-000001, INF-000001, DET-000001 ... counted within one session (ontology section 3). */
class Labeler {
    private val counts = HashMap<String, Int>()
    fun next(prefix: String): String {
        val n = (counts[prefix] ?: 0) + 1
        counts[prefix] = n
        return "%s-%06d".format(java.util.Locale.ROOT, prefix, n)
    }
}
