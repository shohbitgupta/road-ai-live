package com.roadai.live

import kotlin.math.ceil

/** Timing statistics. Pure Kotlin, unit-tested on the JVM. */
object Stats {
    /** Nearest-rank percentile, p in 0..100. */
    fun percentile(values: List<Double>, p: Double): Double {
        if (values.isEmpty()) return Double.NaN
        val sorted = values.sorted()
        val rank = ceil(p / 100.0 * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }

    fun summary(values: List<Double>): Map<String, Any?> {
        if (values.isEmpty()) return mapOf("count" to 0)
        return linkedMapOf(
            "count" to values.size,
            "mean" to Records.round(values.average(), 2),
            "p50" to Records.round(percentile(values, 50.0), 2),
            "p90" to Records.round(percentile(values, 90.0), 2),
            "p99" to Records.round(percentile(values, 99.0), 2),
            "max" to Records.round(values.max(), 2),
        )
    }
}

/** Frames per second and median model time over the last few seconds, for the on-screen display. */
class RollingRate(private val windowMs: Long = 2000, private val keep: Int = 30) {
    private val times = ArrayDeque<Long>()
    private val modelMs = ArrayDeque<Double>()

    fun add(nowMs: Long, ms: Double) {
        times.addLast(nowMs)
        while (times.isNotEmpty() && nowMs - times.first() > windowMs) times.removeFirst()
        modelMs.addLast(ms)
        while (modelMs.size > keep) modelMs.removeFirst()
    }

    fun fps(): Double {
        if (times.size < 2) return 0.0
        val span = times.last() - times.first()
        return if (span > 0) (times.size - 1) * 1000.0 / span else 0.0
    }

    fun medianModelMs(): Double = Stats.percentile(modelMs.toList(), 50.0)
}
