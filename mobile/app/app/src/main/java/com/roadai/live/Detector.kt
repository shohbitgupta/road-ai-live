package com.roadai.live

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest
import kotlin.math.roundToInt

/** Boxes of one frame in original-frame pixels, and the time spent in each stage. */
class DetectResult(
    val boxes: List<FrameBox>,
    val droppedUnder1px: Int,
    val preMs: Double,
    val inferMs: Double,
    val postMs: Double,
) {
    val modelMs get() = preMs + inferMs + postMs
}

/**
 * The MVP model on ONNX Runtime (CPU, 4 threads: fastest on the Galaxy M35, see the benchmark).
 *
 * Pre-processing is the benchmark app's YoloRunner: letterbox to S x S with gray 114 (bilinear Canvas
 * scaling), RGB, CHW, /255. Post-processing is Postprocess.decode (copied from the benchmark app), then
 * boxes are mapped back to the frame. Not thread-safe: call detect() from one thread (the camera analyzer).
 */
class Detector(
    private val env: OrtEnvironment,
    modelBytes: ByteArray,
    val threads: Int = 4,
    val confThreshold: Float = 0.25f,
    val iouThreshold: Float = 0.45f,
    val maxDetections: Int = 300,
) : AutoCloseable {

    val modelSha256: String = MessageDigest.getInstance("SHA-256").digest(modelBytes).joinToString("") { "%02x".format(it) }
    private val options = OrtSession.SessionOptions()
    private val session: OrtSession
    private val inputName: String
    val inputSize: Int
    val classNames: List<String>
    val exportToolVersion: String?
    val nmsFree: Boolean

    private val inputShape: LongArray
    private val pixels: IntArray
    private val input: FloatBuffer
    private val letterboxBitmap: Bitmap
    private val canvas: Canvas
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val dst = Rect()
    private var outputBuffer = FloatArray(0)

    init {
        try {
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            options.setIntraOpNumThreads(threads)
            session = env.createSession(modelBytes, options)
        } catch (t: Throwable) {
            options.close()
            throw t
        }
        inputName = session.inputNames.first()
        val info = session.inputInfo.getValue(inputName).info as TensorInfo
        inputSize = info.shape[2].toInt()
        val outShape = (session.outputInfo.values.first().info as TensorInfo).shape
        nmsFree = outShape.size == 3 && outShape[2] == 6L
        val meta = session.metadata.customMetadata
        classNames = Records.parseClassNames(meta["names"])
        exportToolVersion = meta["version"]?.let { "ultralytics $it" }

        inputShape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        pixels = IntArray(inputSize * inputSize)
        input = ByteBuffer.allocateDirect(4 * 3 * inputSize * inputSize).order(ByteOrder.nativeOrder()).asFloatBuffer()
        letterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        canvas = Canvas(letterboxBitmap)
    }

    fun detect(frame: Bitmap): DetectResult {
        val t0 = System.nanoTime()
        val lb = Letterbox.of(frame.width, frame.height, inputSize)
        preprocess(frame, lb)
        val tensor = OnnxTensor.createTensor(env, input, inputShape)
        val t1 = System.nanoTime()
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val t2 = System.nanoTime()
                val output = result.get(0) as OnnxTensor
                val floats = output.floatBuffer
                val n = floats.remaining()
                if (outputBuffer.size < n) outputBuffer = FloatArray(n)
                floats.get(outputBuffer, 0, n)
                val raw = Postprocess.decode(outputBuffer, output.info.shape, confThreshold, iouThreshold, maxDetections)
                val boxes = raw.mapNotNull { lb.toFrame(it) }
                val t3 = System.nanoTime()
                return DetectResult(boxes, raw.size - boxes.size, (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6)
            }
        } finally {
            tensor.close()
        }
    }

    private fun preprocess(source: Bitmap, lb: Letterbox) {
        val s = inputSize
        canvas.drawColor(PAD_COLOR)
        dst.set(lb.left, lb.top, lb.left + (source.width * lb.scale).roundToInt(), lb.top + (source.height * lb.scale).roundToInt())
        canvas.drawBitmap(source, null, dst, paint)
        letterboxBitmap.getPixels(pixels, 0, s, 0, 0, s, s)
        val area = s * s
        for (i in 0 until area) {
            val p = pixels[i]
            input.put(i, ((p shr 16) and 0xFF) * INV_255)
            input.put(area + i, ((p shr 8) and 0xFF) * INV_255)
            input.put(2 * area + i, (p and 0xFF) * INV_255)
        }
    }

    /** InferenceConfiguration (ontology 9.1): the settings that change what the model outputs. */
    fun configuration(): Map<String, Any?> = linkedMapOf(
        "preprocessing" to linkedMapOf(
            "method" to "letterbox",
            "input_size" to inputSize,
            "resize_interpolation" to "bilinear (Android Canvas)",
            "pad_value" to 114,
            "color_order" to "RGB",
            "scale" to "1/255",
            "layout" to "NCHW float32",
        ),
        "postprocessing" to linkedMapOf(
            "confidence_threshold" to confThreshold.toDouble(),
            "nms_iou_threshold" to iouThreshold.toDouble(),
            "nms" to if (nmsFree) "none (NMS-free head)" else "greedy, class-aware",
            "labels_per_box" to 1,
            "max_detections" to maxDetections,
            "box_output" to "normalized xyxy relative to the original frame",
        ),
        "runtime" to linkedMapOf(
            "engine" to "onnxruntime-android ${BuildConfig.ORT_VERSION}",
            "execution_provider" to "CPU",
        ),
    )

    override fun close() {
        session.close()
        options.close()
        letterboxBitmap.recycle()
    }

    private companion object {
        val PAD_COLOR = Color.rgb(114, 114, 114)
        const val INV_255 = 1f / 255f
    }
}
