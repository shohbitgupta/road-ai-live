package com.roadai.live.benchmark

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.io.File
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.ceil
import kotlin.math.floor

/** Collects per-frame times and reports percentiles. */
class Series {
    private val values = ArrayList<Double>()
    val size get() = values.size
    fun add(v: Double) = values.add(v)
    fun clear() = values.clear()
    fun mean(): Double = if (values.isEmpty()) Double.NaN else values.average()

    fun p(percentile: Double): Double {
        if (values.isEmpty()) return Double.NaN
        val sorted = values.sorted()
        val rank = percentile / 100.0 * (sorted.size - 1)
        val lo = floor(rank).toInt()
        val hi = ceil(rank).toInt()
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo)
    }
}

/**
 * Runs benchmark configurations and writes CSV files to
 * /sdcard/Android/data/com.roadai.live.benchmark/files/results/ (pull with adb, see README).
 */
class BenchmarkRunner(private val ctx: Context, private val log: (String) -> Unit) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val images: List<Bitmap> by lazy { loadImages() }
    private val shaCache = HashMap<String, String>()

    @Volatile
    var stopRequested = false

    val resultsDir: File = File(ctx.getExternalFilesDir(null), "results").apply { mkdirs() }

    fun modelFiles(): List<String> =
        ctx.assets.list(MODELS_DIR).orEmpty().filter { it.endsWith(".onnx") }.sorted()

    fun imageCount(): Int = images.size

    /** All models on CPU with 4 threads: the fastest useful overview (~5-10 min). */
    fun quickConfigs(models: List<String>): List<RunConfig> =
        models.map { RunConfig(it, Backend.CPU, 4) }

    /** CPU and XNNPACK at 2/4/8 threads, then NNAPI last (it is the most likely to crash natively). */
    fun matrixConfigs(models: List<String>, includeNnapi: Boolean): List<RunConfig> {
        val main = models.flatMap { m ->
            listOf(Backend.CPU, Backend.XNNPACK).flatMap { b -> THREADS.map { t -> RunConfig(m, b, t) } }
        }
        val nnapi = if (includeNnapi) models.map { RunConfig(it, Backend.NNAPI, 4) } else emptyList()
        return main + nnapi
    }

    // ------------------------------------------------------------------ batch (quick / matrix / single)

    fun runBatch(name: String, configs: List<RunConfig>, warmup: Int, runs: Int, cooldownSec: Int): File {
        val file = File(resultsDir, "${name}_${fileStamp()}.csv")
        file.writeText(BatchRow.HEADER + "\n")
        log("Writing ${file.name}  (${configs.size} configs, warm-up $warmup, runs $runs, cooldown ${cooldownSec}s)")
        for ((i, cfg) in configs.withIndex()) {
            if (stopRequested) {
                log("Stopped.")
                break
            }
            log("[${i + 1}/${configs.size}] ${cfg.label}")
            val row = try {
                measure(cfg, warmup, runs)
            } catch (t: Throwable) {
                Log.e(TAG, "Config failed: ${cfg.label}", t)
                BatchRow.failed(ctx, cfg, sha(cfg.modelFile), warmup, t)
            }
            file.appendText(row.csv() + "\n") // append per row so a native crash keeps earlier results
            log("    ${row.summary()}")
            if (cooldownSec > 0 && i < configs.lastIndex && !stopRequested) Thread.sleep(cooldownSec * 1000L)
        }
        log("Saved ${file.absolutePath}")
        return file
    }

    private fun measure(cfg: RunConfig, warmup: Int, runs: Int): BatchRow {
        val tempStart = DeviceInfo.batteryTempC(ctx)
        YoloRunner(env, readModel(cfg.modelFile), cfg).use { runner ->
            repeat(warmup) { runner.run(images[it % images.size]) }
            val pre = Series()
            val infer = Series()
            val post = Series()
            val total = Series()
            var detections = 0L
            for (i in 0 until runs) {
                if (stopRequested) break
                val t = runner.run(images[i % images.size])
                pre.add(t.preMs)
                infer.add(t.inferMs)
                post.add(t.postMs)
                total.add(t.totalMs)
                detections += t.detections
            }
            return BatchRow(
                timestamp = isoNow(), cfg = cfg, sha = sha(cfg.modelFile), inputSize = runner.inputSize,
                warmup = warmup, runs = total.size, sessionLoadMs = runner.sessionLoadMs,
                pre = pre, infer = infer, post = post, total = total,
                detsPerFrame = if (total.size > 0) detections.toDouble() / total.size else Double.NaN,
                tempStart = tempStart, tempEnd = DeviceInfo.batteryTempC(ctx),
                thermalEnd = DeviceInfo.thermalStatus(ctx), charging = DeviceInfo.isCharging(ctx),
                status = if (stopRequested) "STOPPED" else "OK", error = "",
            )
        }
    }

    // ------------------------------------------------------------------ sustained (heat / throttling)

    fun runSustained(cfg: RunConfig, minutes: Int): File {
        val file = File(resultsDir, "sustained_${cfg.modelFile.removeSuffix(".onnx")}_${cfg.backend}_t${cfg.threads}_${fileStamp()}.csv")
        file.writeText(
            "minute,elapsed_s,frames,fps,infer_p50_ms,infer_p95_ms,total_p50_ms,total_p95_ms," +
                "battery_temp_c,battery_pct,charging,thermal_status\n",
        )
        log("Sustained run: ${cfg.label} for $minutes min -> ${file.name}")
        log("Started at battery ${fmt(DeviceInfo.batteryTempC(ctx))} C, thermal ${DeviceInfo.thermalStatus(ctx)}")

        val fpsPerMinute = ArrayList<Double>()
        YoloRunner(env, readModel(cfg.modelFile), cfg).use { runner ->
            repeat(WARMUP) { runner.run(images[it % images.size]) }
            val start = System.nanoTime()
            val end = start + minutes * 60_000_000_000L
            var windowStart = start
            var minute = 1
            var frame = 0
            val infer = Series()
            val total = Series()

            fun flush(now: Long) {
                val seconds = (now - windowStart) / 1e9
                val fps = total.size / seconds
                fpsPerMinute.add(fps)
                file.appendText(
                    listOf(
                        minute, fmt((now - start) / 1e9), total.size, fmt(fps),
                        fmt(infer.p(50.0)), fmt(infer.p(95.0)), fmt(total.p(50.0)), fmt(total.p(95.0)),
                        fmt(DeviceInfo.batteryTempC(ctx)), DeviceInfo.batteryPercent(ctx),
                        DeviceInfo.isCharging(ctx), DeviceInfo.thermalStatus(ctx),
                    ).joinToString(",") + "\n",
                )
                log(
                    "  min $minute: ${fmt(fps)} FPS | infer p50 ${fmt(infer.p(50.0))} ms | " +
                        "battery ${fmt(DeviceInfo.batteryTempC(ctx))} C | thermal ${DeviceInfo.thermalStatus(ctx)}",
                )
                infer.clear()
                total.clear()
                windowStart = now
                minute++
            }

            while (!stopRequested) {
                val now = System.nanoTime()
                if (now >= end) break
                val t = runner.run(images[frame++ % images.size])
                infer.add(t.inferMs)
                total.add(t.totalMs)
                if (System.nanoTime() - windowStart >= 60_000_000_000L) flush(System.nanoTime())
            }
            if (total.size > 0) flush(System.nanoTime())
        }

        if (fpsPerMinute.size >= 2) {
            val first = fpsPerMinute.first()
            val last = fpsPerMinute.last()
            log("FPS minute 1: ${fmt(first)} -> last minute: ${fmt(last)} (${fmt((last - first) / first * 100)}% change)")
        }
        log("Saved ${file.absolutePath}")
        return file
    }

    // ------------------------------------------------------------------ helpers

    private fun readModel(name: String): ByteArray = ctx.assets.open("$MODELS_DIR/$name").use { it.readBytes() }

    private fun sha(name: String): String = shaCache.getOrPut(name) {
        MessageDigest.getInstance("SHA-256").digest(readModel(name))
            .joinToString("") { "%02x".format(it) }.take(12)
    }

    private fun loadImages(): List<Bitmap> {
        val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val list = ctx.assets.list(IMAGES_DIR).orEmpty().sorted()
            .filter { it.endsWith(".jpg", true) || it.endsWith(".jpeg", true) || it.endsWith(".png", true) }
            .mapNotNull { name -> ctx.assets.open("$IMAGES_DIR/$name").use { BitmapFactory.decodeStream(it, null, opts) } }
        check(list.isNotEmpty()) { "No test images in assets/$IMAGES_DIR. Run ml/speed_check/export_models.py first." }
        return list
    }

    companion object {
        const val TAG = "RoadAIBench"
        const val MODELS_DIR = "models"
        // Not "images": AssetManager.list() merges the app's assets with the system framework's,
        // and framework-res.apk ships its own assets/images/ (logo and font PNGs).
        const val IMAGES_DIR = "bench_images"
        const val WARMUP = 20
        const val RUNS = 100
        const val COOLDOWN_SEC = 10
        val THREADS = listOf(2, 4, 8)

        fun fmt(v: Double): String = if (v.isNaN()) "" else String.format(Locale.US, "%.2f", v)

        fun isoNow(): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date())

        fun fileStamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    }
}

/** One CSV row of a batch run. */
class BatchRow(
    private val timestamp: String,
    private val cfg: RunConfig,
    private val sha: String,
    private val inputSize: Int,
    private val warmup: Int,
    private val runs: Int,
    private val sessionLoadMs: Double,
    private val pre: Series,
    private val infer: Series,
    private val post: Series,
    private val total: Series,
    private val detsPerFrame: Double,
    private val tempStart: Double,
    private val tempEnd: Double,
    private val thermalEnd: String,
    private val charging: Boolean,
    private val status: String,
    private val error: String,
) {
    private fun fmt(v: Double) = BenchmarkRunner.fmt(v)

    fun csv(): String = listOf(
        timestamp, DeviceInfo.device, DeviceInfo.soc, DeviceInfo.android, BuildConfig.ORT_VERSION,
        cfg.modelFile, sha, if (inputSize > 0) inputSize else "", cfg.precision, cfg.backend, cfg.threads,
        warmup, runs, fmt(sessionLoadMs),
        fmt(pre.p(50.0)), fmt(pre.p(95.0)),
        fmt(infer.mean()), fmt(infer.p(50.0)), fmt(infer.p(95.0)), fmt(infer.p(99.0)),
        fmt(post.p(50.0)), fmt(post.p(95.0)),
        fmt(total.p(50.0)), fmt(total.p(95.0)),
        fmt(if (total.size > 0) 1000.0 / total.p(50.0) else Double.NaN),
        fmt(detsPerFrame), fmt(tempStart), fmt(tempEnd), thermalEnd, charging, status,
        error.replace(Regex("[,\\r\\n\"]+"), " ").take(200),
    ).joinToString(",") { it.toString().replace(",", " ") }

    fun summary(): String = if (status == "FAILED") {
        "FAILED: ${error.take(160)}"
    } else {
        "infer p50 ${fmt(infer.p(50.0))} ms (p95 ${fmt(infer.p(95.0))}) | pre ${fmt(pre.p(50.0))} | " +
            "post ${fmt(post.p(50.0))} | total p50 ${fmt(total.p(50.0))} ms = " +
            "${fmt(1000.0 / total.p(50.0))} FPS | dets/frame ${fmt(detsPerFrame)}"
    }

    companion object {
        const val HEADER =
            "timestamp_utc,device,soc,android,ort_version,model_file,model_sha256_12,input_size,precision," +
                "backend,threads,warmup,runs,session_load_ms,pre_p50_ms,pre_p95_ms,infer_mean_ms,infer_p50_ms," +
                "infer_p95_ms,infer_p99_ms,post_p50_ms,post_p95_ms,total_p50_ms,total_p95_ms,fps_p50," +
                "dets_per_frame,battery_temp_start_c,battery_temp_end_c,thermal_end,charging,status,error"

        fun failed(ctx: Context, cfg: RunConfig, sha: String, warmup: Int, t: Throwable) = BatchRow(
            timestamp = BenchmarkRunner.isoNow(), cfg = cfg, sha = sha, inputSize = 0, warmup = warmup, runs = 0,
            sessionLoadMs = Double.NaN, pre = Series(), infer = Series(), post = Series(), total = Series(),
            detsPerFrame = Double.NaN, tempStart = Double.NaN, tempEnd = DeviceInfo.batteryTempC(ctx),
            thermalEnd = DeviceInfo.thermalStatus(ctx), charging = DeviceInfo.isCharging(ctx),
            status = "FAILED", error = "${t.javaClass.simpleName}: ${t.message}",
        )
    }
}
