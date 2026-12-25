package com.roadai.live

import ai.onnxruntime.OrtEnvironment
import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors

/**
 * RoadAI Live (P3): camera preview with live road-damage boxes. Press Start to record an inspection
 * session: frames, inference runs and detections are written as ontology events on the phone.
 */
class MainActivity : ComponentActivity() {

    private val analysisExecutor = Executors.newSingleThreadExecutor { Thread(it, "camera-analysis") }
    private val loader = Executors.newSingleThreadExecutor { Thread(it, "model-loader") }

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var hud: TextView
    private lateinit var status: TextView
    private lateinit var startButton: Button
    private lateinit var snapshotBox: CheckBox
    private lateinit var cleanBox: CheckBox

    private var detector: Detector? = null
    private var recorder: SessionRecorder? = null
    private var cameraProvider: ProcessCameraProvider? = null

    // Used only on the analysis thread.
    private val rate = RollingRate()
    private var lastHudMs = 0L
    private var lastBatteryMs = 0L
    private var batteryTemp = Double.NaN

    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else status.text = "Camera permission is needed to detect road damage."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(buildUi())
        hideSystemBars()
        status.text = "Loading the model..."
        loader.execute {
            val error = runCatching { loadModel() }.exceptionOrNull()
            runOnUiThread {
                if (error != null) {
                    Log.e(TAG, "Model failed to load", error)
                    status.text = "Model failed to load: ${error.message}"
                } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    startCamera()
                } else {
                    requestCamera.launch(Manifest.permission.CAMERA)
                }
            }
        }
    }

    private fun loadModel() {
        val bytes = assets.open("models/${BuildConfig.MODEL_FILE}").use { it.readBytes() }
        val info = assets.open("models/model_info.json").use { JSONObject(it.reader().readText()) }
        val det = Detector(OrtEnvironment.getEnvironment(), bytes)
        Records.checkTaxonomy(det.classNames)
        val root = File(getExternalFilesDir(null), "sessions").apply { mkdirs() }
        val recovered = SessionRecorder.recoverUnfinished(root)
        if (recovered > 0) Log.i(TAG, "Closed $recovered unfinished session(s) as INTERRUPTED")
        recorder = SessionRecorder(applicationContext, root, det, info.toMap(), deviceId())
        detector = det
        Log.i(TAG, "Model ${BuildConfig.MODEL_FILE} sha256=${det.modelSha256} classes=${det.classNames}; sessions in $root")
    }

    /** A random id made once per install: identifies this phone in the records without any hardware id. */
    private fun deviceId(): String {
        val prefs = getSharedPreferences("device", MODE_PRIVATE)
        return prefs.getString("device_id", null) ?: UUID.randomUUID().toString().also {
            prefs.edit().putString("device_id", it).apply()
        }
    }

    // ----------------------------------------------------------------------- camera
    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            cameraProvider = future.get()
            bindCamera()
        }, mainExecutor)
    }

    private fun bindCamera() {
        val provider = cameraProvider ?: return
        val det = detector ?: return
        // Preview and analysis both use 16:9 frames from the full sensor width, so boxes line up with the preview.
        fun selector(w: Int, h: Int) = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(ResolutionStrategy(Size(w, h), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
            .build()
        val preview = Preview.Builder().setResolutionSelector(selector(1920, 1080)).build()
        preview.setSurfaceProvider(previewView.surfaceProvider)
        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(selector(SessionRecorder.REQUESTED_WIDTH, SessionRecorder.REQUESTED_HEIGHT))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()
        analysis.setAnalyzer(analysisExecutor, FrameAnalyzer(det) { onFrame(it) })
        try {
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            startButton.isEnabled = true
            status.text = "Aim at the road ahead, then press Start to record."
        } catch (e: Exception) {
            Log.e(TAG, "Camera failed to start", e)
            status.text = "Camera failed to start: ${e.message}"
        }
    }

    /** Runs on the analysis thread for every frame the model processed. */
    private fun onFrame(r: FrameResult) {
        val rec = recorder
        runCatching { rec?.onFrame(r) }.onFailure { Log.e(TAG, "Could not record frame ${r.sequence}", it) }
        val det = r.detection
        if (r.error != null) Log.w(TAG, "Inference failed on frame ${r.sequence}", r.error)
        val now = SystemClock.elapsedRealtime()
        rate.add(now, det?.modelMs ?: 0.0)
        var text: String? = null
        if (now - lastHudMs >= HUD_INTERVAL_MS) {
            lastHudMs = now
            if (now - lastBatteryMs >= 5000) {
                lastBatteryMs = now
                batteryTemp = DeviceInfo.batteryTempC(this)
            }
            text = hudText(rec, now, r.bitmap.width, r.bitmap.height)
        }
        val boxes = det?.boxes ?: emptyList()
        val names = detector?.classNames ?: emptyList()
        runOnUiThread {
            overlay.show(boxes, names)
            if (text != null) hud.text = text
        }
    }

    private fun hudText(rec: SessionRecorder?, now: Long, w: Int, h: Int): String {
        val det = detector
        val line1 = "YOLO11n FP32 ${det?.inputSize ?: "?"} px · CPU ${det?.threads ?: "?"} threads · camera ${w}x$h"
        val line2 = String.format(Locale.ROOT, "%.1f FPS · model %.0f ms · thermal %s · battery %.1f °C",
            rate.fps(), rate.medianModelMs(), DeviceInfo.thermalStatus(this), batteryTemp)
        val line3 = when (rec?.state) {
            SessionState.ACTIVE -> {
                val s = (now - rec.startedElapsedMs) / 1000
                String.format(Locale.ROOT, "● REC %s · %02d:%02d · %d detections", rec.label, s / 60, s % 60, rec.detections) +
                    if (rec.savingCleanFrames) " · ${rec.cleanFramesSaved} clean frames" else ""
            }
            SessionState.PAUSED -> "Paused"
            else -> "Not recording"
        }
        return "$line1\n$line2\n$line3"
    }

    // ----------------------------------------------------------------------- start / stop
    private fun toggleSession() {
        val rec = recorder ?: return
        val snapshots = snapshotBox.isChecked
        val cleanFrames = cleanBox.isChecked
        startButton.isEnabled = false
        analysisExecutor.execute {
            val outcome = runCatching {
                if (rec.state == null) {
                    rec.start(snapshots, cleanFrames)
                    "Recording ${rec.label}" + if (cleanFrames) " · saving clean frames" else ""
                } else {
                    val n = rec.detections
                    val label = rec.label
                    val clean = if (rec.savingCleanFrames) ", ${rec.cleanFramesSaved} clean frames" else ""
                    val folder = rec.stop(SessionState.COMPLETED, "stopped in the app")
                    "Saved $label: $n detections$clean in ${folder?.name}"
                }
            }
            val recording = rec.state == SessionState.ACTIVE
            runOnUiThread {
                startButton.isEnabled = true
                startButton.text = if (recording) "Stop" else "Start"
                startButton.setBackgroundColor(if (recording) Color.rgb(200, 30, 30) else Color.rgb(30, 130, 60))
                snapshotBox.isEnabled = !recording
                cleanBox.isEnabled = !recording
                status.text = outcome.getOrElse { e -> Log.e(TAG, "Session error", e); "Session error: ${e.message}" }
            }
        }
    }

    override fun onStart() {
        super.onStart()
        onAnalysisThread("resume") { recorder?.resume("app back in the foreground") }
    }

    override fun onStop() {
        onAnalysisThread("pause") { recorder?.pause("app moved to the background") }
        super.onStop()
    }

    /** Session work runs on the analysis thread (no races with frames); errors are logged, never fatal. */
    private fun onAnalysisThread(what: String, block: () -> Unit) {
        analysisExecutor.execute { runCatching(block).onFailure { Log.e(TAG, "Session $what failed", it) } }
    }

    override fun onDestroy() {
        cameraProvider?.unbindAll()
        val rec = recorder
        val det = detector
        onAnalysisThread("close") {
            try {
                when (rec?.state) {
                    SessionState.ACTIVE -> rec.stop(SessionState.COMPLETED, "app closed")
                    SessionState.PAUSED -> rec.stop(SessionState.INTERRUPTED, "app closed while in the background")
                    else -> Unit
                }
            } finally {
                rec?.shutdown()
                det?.close()
            }
        }
        analysisExecutor.shutdown()
        loader.shutdown()
        super.onDestroy()
    }

    // ----------------------------------------------------------------------- UI
    private fun buildUi(): View {
        val dp = resources.displayMetrics.density
        val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
        previewView = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FIT_CENTER }
        overlay = OverlayView(this)
        hud = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setBackgroundColor(Color.argb(150, 0, 0, 0))
            setPadding((8 * dp).toInt(), (6 * dp).toInt(), (8 * dp).toInt(), (6 * dp).toInt())
        }
        status = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 13f
            setBackgroundColor(Color.argb(150, 0, 0, 0))
            setPadding((8 * dp).toInt(), (4 * dp).toInt(), (8 * dp).toInt(), (4 * dp).toInt())
        }
        startButton = Button(this).apply {
            text = "Start"
            isEnabled = false
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.rgb(30, 130, 60))
            setOnClickListener { toggleSession() }
        }
        snapshotBox = CheckBox(this).apply {
            text = "Save snapshots"
            isChecked = true
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.argb(150, 0, 0, 0))
        }
        // Raw frames for training data. Off at every launch: they can show faces and number plates (BR-20).
        cleanBox = CheckBox(this).apply {
            text = "Save clean frames"
            isChecked = false
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.argb(150, 0, 0, 0))
        }
        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            addView(startButton, LinearLayout.LayoutParams((120 * dp).toInt(), (64 * dp).toInt()))
            for (box in listOf(snapshotBox, cleanBox)) {
                addView(box, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = (12 * dp).toInt()
                })
            }
        }
        val match = FrameLayout.LayoutParams.MATCH_PARENT
        val wrap = FrameLayout.LayoutParams.WRAP_CONTENT
        root.addView(previewView, FrameLayout.LayoutParams(match, match))
        root.addView(overlay, FrameLayout.LayoutParams(match, match))
        root.addView(hud, FrameLayout.LayoutParams(wrap, wrap, Gravity.TOP or Gravity.START).apply {
            setMargins((12 * dp).toInt(), (12 * dp).toInt(), 0, 0)
        })
        root.addView(status, FrameLayout.LayoutParams(wrap, wrap, Gravity.BOTTOM or Gravity.START).apply {
            setMargins((12 * dp).toInt(), 0, 0, (12 * dp).toInt())
        })
        root.addView(controls, FrameLayout.LayoutParams(wrap, wrap, Gravity.CENTER_VERTICAL or Gravity.END).apply {
            setMargins(0, 0, (16 * dp).toInt(), 0)
        })
        return root
    }

    @Suppress("DEPRECATION")
    private fun hideSystemBars() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.insetsController?.let {
                it.hide(WindowInsets.Type.systemBars())
                it.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } else {
            window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_FULLSCREEN or
                View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
        }
    }

    private fun JSONObject.toMap(): Map<String, Any?> =
        keys().asSequence().associateWith { key -> opt(key).takeUnless { it == JSONObject.NULL } }

    private companion object {
        const val TAG = "RoadAILive"
        const val HUD_INTERVAL_MS = 250L
    }
}
