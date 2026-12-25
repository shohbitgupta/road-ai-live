package com.roadai.live

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy

/** One analysed camera frame. `bitmap` is reused for the next frame: copy it to keep it. */
class FrameResult(
    val sequence: Long, // order in which the camera delivered frames to the app (frames it dropped are not counted)
    val bitmap: Bitmap,
    val sensorTimestampNs: Long,
    val captureMillis: Long,
    val captureTimestampSource: String, // SENSOR_CLOCK or RECEIVE_CLOCK
    val receivedMillis: Long,
    val inferenceStartedMillis: Long,
    val inferenceCompletedMillis: Long,
    val convertMs: Double,
    val detection: DetectResult?, // null if the model failed on this frame
    val error: Throwable?,
)

/**
 * CameraX analyzer. The camera keeps only the newest frame (STRATEGY_KEEP_ONLY_LATEST), so a slow
 * model skips frames instead of falling behind, which is what a live inspection needs.
 */
class FrameAnalyzer(
    private val detector: Detector,
    private val onFrame: (FrameResult) -> Unit,
) : ImageAnalysis.Analyzer {

    private var sequence = 0L
    private var buffer: Bitmap? = null
    private var rotated: Bitmap? = null
    private val matrix = Matrix()

    override fun analyze(image: ImageProxy) {
        // An exception escaping a background thread would close the app mid-drive: log it and skip the frame.
        try {
            analyzeFrame(image)
        } catch (t: Throwable) {
            Log.e("RoadAILive", "Frame ${sequence - 1} could not be processed", t)
        }
    }

    private fun analyzeFrame(image: ImageProxy) {
        image.use { img ->
            val receivedMillis = System.currentTimeMillis()
            val ageNs = SystemClock.elapsedRealtimeNanos() - img.imageInfo.timestamp
            // Most phones stamp frames on the elapsedRealtime clock; if this one does not, fall back to arrival time.
            val (captureMillis, source) = if (ageNs in 0..MAX_SENSOR_AGE_NS) {
                (receivedMillis - ageNs / 1_000_000) to "SENSOR_CLOCK"
            } else {
                receivedMillis to "RECEIVE_CLOCK"
            }
            val t0 = System.nanoTime()
            val frame = toBitmap(img)
            val convertMs = (System.nanoTime() - t0) / 1e6
            val started = System.currentTimeMillis()
            var result: DetectResult? = null
            var error: Throwable? = null
            try {
                result = detector.detect(frame)
            } catch (t: Throwable) {
                error = t
            }
            onFrame(
                FrameResult(sequence++, frame, img.imageInfo.timestamp, captureMillis, source, receivedMillis,
                    started, System.currentTimeMillis(), convertMs, result, error),
            )
        }
    }

    /** RGBA camera image -> upright ARGB bitmap, reusing buffers between frames. */
    private fun toBitmap(img: ImageProxy): Bitmap {
        val w = img.width
        val h = img.height
        val buf = buffer?.takeIf { it.width == w && it.height == h }
            ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { buffer = it }
        val plane = img.planes[0]
        if (plane.pixelStride == 4 && plane.rowStride == w * 4) {
            plane.buffer.rewind()
            buf.copyPixelsFromBuffer(plane.buffer)
        } else { // padded rows: let CameraX convert, then copy into the reused buffer
            val converted = img.toBitmap()
            Canvas(buf).drawBitmap(converted, 0f, 0f, null)
            converted.recycle()
        }
        val rotation = img.imageInfo.rotationDegrees
        if (rotation == 0) return buf
        val (rw, rh) = if (rotation % 180 == 0) w to h else h to w
        val out = rotated?.takeIf { it.width == rw && it.height == rh }
            ?: Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888).also { rotated = it }
        matrix.setRotate(rotation.toFloat(), w / 2f, h / 2f)
        matrix.postTranslate((rw - w) / 2f, (rh - h) / 2f)
        Canvas(out).drawBitmap(buf, matrix, null)
        return out
    }

    private companion object {
        const val MAX_SENSOR_AGE_NS = 2_000_000_000L // a frame older than 2 s means the clocks differ
    }
}
