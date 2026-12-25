package com.roadai.live.benchmark

import android.app.Activity
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView

/**
 * Minimal UI for the M35 speed check. No camera, GPS or storage permissions: it runs the bundled
 * ONNX models on bundled test images and writes CSV files (see README).
 */
class MainActivity : Activity() {

    private lateinit var runner: BenchmarkRunner
    private lateinit var scroll: ScrollView
    private lateinit var logView: TextView
    private lateinit var modelSpinner: Spinner
    private lateinit var backendSpinner: Spinner
    private lateinit var threadSpinner: Spinner
    private lateinit var minutesInput: EditText
    private lateinit var nnapiCheck: CheckBox
    private lateinit var stopButton: Button
    private val actionButtons = mutableListOf<Button>()

    @Volatile
    private var worker: Thread? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        runner = BenchmarkRunner(applicationContext, ::log)
        setContentView(buildUi())

        val models = runner.modelFiles()
        log("${DeviceInfo.device} | ${DeviceInfo.soc} | ${DeviceInfo.android}")
        log("ONNX Runtime ${BuildConfig.ORT_VERSION} | ${models.size} models in assets")
        log("Battery ${BenchmarkRunner.fmt(DeviceInfo.batteryTempC(this))} C, ${DeviceInfo.batteryPercent(this)}%, charging=${DeviceInfo.isCharging(this)}")
        log("Results folder: ${runner.resultsDir.absolutePath}")
        if (models.isEmpty()) {
            log("No models found. Run ml/speed_check/export_models.py on your Mac, then rebuild the app.")
            actionButtons.forEach { it.isEnabled = false }
        }
    }

    private fun buildUi(): View {
        val pad = dp(12)
        val column = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        column.addView(TextView(this).apply {
            text = "RoadAI Live: on-device speed check"
            textSize = 20f
            setTypeface(typeface, Typeface.BOLD)
        })

        modelSpinner = spinner(runner.modelFiles())
        backendSpinner = spinner(Backend.entries.map { it.name })
        threadSpinner = spinner(BenchmarkRunner.THREADS.map { it.toString() }).apply { setSelection(1) } // 4
        minutesInput = EditText(this).apply {
            setText("10")
            inputType = InputType.TYPE_CLASS_NUMBER
        }
        nnapiCheck = CheckBox(this).apply {
            text = "Include NNAPI in full matrix (runs last; may crash on some models)"
            isChecked = true
        }

        column.addView(label("Model"))
        column.addView(modelSpinner)
        column.addView(label("Backend"))
        column.addView(backendSpinner)
        column.addView(label("Threads"))
        column.addView(threadSpinner)
        column.addView(label("Sustained test length (minutes)"))
        column.addView(minutesInput)
        column.addView(nnapiCheck)

        column.addView(actionButton("Run selected config") { runSelected() })
        column.addView(actionButton("Quick: all models, CPU 4 threads (~5-10 min)") { runQuick() })
        column.addView(actionButton("Full matrix: CPU/XNNPACK x 2/4/8 threads (+NNAPI) (~45-60 min)") { runMatrix() })
        column.addView(actionButton("Sustained test (selected config)") { runSustained() })
        stopButton = Button(this).apply {
            text = "Stop"
            isEnabled = false
            setOnClickListener {
                runner.stopRequested = true
                log("Stop requested: finishing the current step...")
            }
        }
        column.addView(stopButton)

        logView = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextIsSelectable(true)
            setPadding(0, pad, 0, pad)
        }
        column.addView(logView)

        scroll = ScrollView(this).apply { addView(column) }
        scroll.setOnApplyWindowInsetsListener { v, insets ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val bars = insets.getInsets(WindowInsets.Type.systemBars())
                v.setPadding(bars.left + pad, bars.top + pad, bars.right + pad, bars.bottom + pad)
            } else {
                @Suppress("DEPRECATION")
                v.setPadding(
                    insets.systemWindowInsetLeft + pad, insets.systemWindowInsetTop + pad,
                    insets.systemWindowInsetRight + pad, insets.systemWindowInsetBottom + pad,
                )
            }
            insets
        }
        return scroll
    }

    // ------------------------------------------------------------------ actions

    private fun selectedConfig() = RunConfig(
        modelFile = modelSpinner.selectedItem as String,
        backend = Backend.valueOf(backendSpinner.selectedItem as String),
        threads = (threadSpinner.selectedItem as String).toInt(),
    )

    private fun runSelected() {
        val cfg = selectedConfig()
        startWork { runner.runBatch("single", listOf(cfg), BenchmarkRunner.WARMUP, BenchmarkRunner.RUNS, 0) }
    }

    private fun runQuick() {
        val configs = runner.quickConfigs(runner.modelFiles())
        startWork { runner.runBatch("quick", configs, BenchmarkRunner.WARMUP, BenchmarkRunner.RUNS, BenchmarkRunner.COOLDOWN_SEC) }
    }

    private fun runMatrix() {
        val configs = runner.matrixConfigs(runner.modelFiles(), nnapiCheck.isChecked)
        startWork { runner.runBatch("matrix", configs, BenchmarkRunner.WARMUP, BenchmarkRunner.RUNS, BenchmarkRunner.COOLDOWN_SEC) }
    }

    private fun runSustained() {
        val cfg = selectedConfig()
        val minutes = minutesInput.text.toString().toIntOrNull()?.coerceIn(1, 120) ?: 10
        startWork { runner.runSustained(cfg, minutes) }
    }

    private fun startWork(block: () -> Unit) {
        if (worker?.isAlive == true) return
        runner.stopRequested = false
        setRunning(true)
        worker = Thread({
            try {
                block()
            } catch (t: Throwable) {
                Log.e(BenchmarkRunner.TAG, "Benchmark failed", t)
                log("ERROR: ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                runOnUiThread { setRunning(false) }
            }
        }, "benchmark").apply { start() }
    }

    private fun setRunning(running: Boolean) {
        actionButtons.forEach { it.isEnabled = !running }
        stopButton.isEnabled = running
    }

    // ------------------------------------------------------------------ UI helpers

    private fun log(message: String) {
        Log.i(BenchmarkRunner.TAG, message)
        runOnUiThread {
            logView.append(message + "\n")
            scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        }
    }

    private fun spinner(items: List<String>) = Spinner(this).apply {
        adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, items)
    }

    private fun label(text: String) = TextView(this).apply {
        this.text = text
        setPadding(0, dp(8), 0, 0)
    }

    private fun actionButton(text: String, onClick: () -> Unit) = Button(this).apply {
        this.text = text
        isAllCaps = false
        setOnClickListener { onClick() }
        actionButtons.add(this)
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        runner.stopRequested = true
        super.onDestroy()
    }
}
