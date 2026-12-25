package com.roadai.live.benchmark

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
import kotlin.math.min
import kotlin.math.roundToInt

enum class Backend { CPU, XNNPACK, NNAPI }

data class RunConfig(val modelFile: String, val backend: Backend, val threads: Int) {
    private val stem get() = modelFile.removeSuffix(".onnx")
    val precision get() = stem.substringAfterLast('_')
    val label get() = "$stem ${backend.name} t$threads"
}

/** Milliseconds spent in each stage of one frame. */
class FrameTimes(val preMs: Double, val inferMs: Double, val postMs: Double, val detections: Int) {
    val totalMs get() = preMs + inferMs + postMs
}

/**
 * One ONNX Runtime session plus reusable buffers.
 *
 * Stages timed per frame:
 *  - pre: letterbox the bitmap to S x S (gray 114 padding), RGB, CHW, /255, create the input tensor
 *  - infer: session.run
 *  - post: copy the output out of ORT, threshold, NMS (skipped for NMS-free models)
 */
class YoloRunner(
    private val env: OrtEnvironment,
    modelBytes: ByteArray,
    val config: RunConfig,
) : AutoCloseable {

    private val options = OrtSession.SessionOptions()
    private val session: OrtSession
    private val inputName: String
    val inputSize: Int
    val sessionLoadMs: Double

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
            when (config.backend) {
                Backend.CPU -> options.setIntraOpNumThreads(config.threads)
                Backend.XNNPACK -> {
                    // ONNX Runtime guidance: XNNPACK owns the thread pool; ORT's own pool stays at 1, not spinning.
                    options.addConfigEntry("session.intra_op.allow_spinning", "0")
                    options.addXnnpack(mapOf("intra_op_num_threads" to config.threads.toString()))
                    options.setIntraOpNumThreads(1)
                }
                Backend.NNAPI -> {
                    options.addNnapi()
                    options.setIntraOpNumThreads(config.threads) // CPU fallback for ops NNAPI can't take
                }
            }
            val start = System.nanoTime()
            session = env.createSession(modelBytes, options)
            sessionLoadMs = (System.nanoTime() - start) / 1e6
        } catch (t: Throwable) {
            options.close()
            throw t
        }

        inputName = session.inputNames.first()
        val info = session.inputInfo.getValue(inputName).info as TensorInfo
        inputSize = info.shape[2].toInt()
        inputShape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        pixels = IntArray(inputSize * inputSize)
        input = ByteBuffer.allocateDirect(4 * 3 * inputSize * inputSize)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        letterboxBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        canvas = Canvas(letterboxBitmap)
    }

    fun run(source: Bitmap, confThreshold: Float = 0.25f, iouThreshold: Float = 0.45f): FrameTimes {
        val t0 = System.nanoTime()
        preprocess(source)
        val tensor = OnnxTensor.createTensor(env, input, inputShape)
        val t1 = System.nanoTime()
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val t2 = System.nanoTime()
                val output = result.get(0) as OnnxTensor
                val shape = output.info.shape
                val floats = output.floatBuffer
                val n = floats.remaining()
                if (outputBuffer.size < n) outputBuffer = FloatArray(n)
                floats.get(outputBuffer, 0, n)
                val detections = Postprocess.decode(outputBuffer, shape, confThreshold, iouThreshold)
                val t3 = System.nanoTime()
                return FrameTimes((t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6, detections.size)
            }
        } finally {
            tensor.close()
        }
    }

    /** Same letterbox convention as `letterbox()` in ml/speed_check/export_models.py. */
    private fun preprocess(source: Bitmap) {
        val s = inputSize
        val scale = min(s.toFloat() / source.width, s.toFloat() / source.height)
        val nw = (source.width * scale).roundToInt()
        val nh = (source.height * scale).roundToInt()
        val left = (s - nw) / 2
        val top = (s - nh) / 2
        canvas.drawColor(PAD_COLOR)
        dst.set(left, top, left + nw, top + nh)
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
