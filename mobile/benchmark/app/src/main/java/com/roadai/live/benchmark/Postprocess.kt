package com.roadai.live.benchmark

/** One detection in letterboxed-input pixel coordinates. */
data class Detection(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val cls: Int,
)

/**
 * Decodes YOLO ONNX outputs. Mirrors `decode()` in ml/speed_check/export_models.py.
 *
 *  - `[1, 4 + nc, A]`: raw head (YOLO11n). Threshold, then class-aware NMS.
 *  - `[1, K, 6]`: NMS-free head (YOLO26n, exported with nms=False). Threshold only.
 */
object Postprocess {

    fun decode(
        data: FloatArray,
        shape: LongArray,
        confThreshold: Float,
        iouThreshold: Float,
        maxDetections: Int = 300,
    ): List<Detection> {
        require(shape.size == 3) { "Unexpected output shape ${shape.contentToString()}" }
        return if (shape[2] == 6L) {
            decodeNmsFree(data, shape[1].toInt(), confThreshold, maxDetections)
        } else {
            decodeRaw(data, shape[1].toInt(), shape[2].toInt(), confThreshold, iouThreshold, maxDetections)
        }
    }

    private fun decodeNmsFree(d: FloatArray, rows: Int, conf: Float, maxDet: Int): List<Detection> {
        val out = ArrayList<Detection>()
        for (i in 0 until rows) {
            val o = i * 6
            val score = d[o + 4]
            if (score >= conf) {
                out.add(Detection(d[o], d[o + 1], d[o + 2], d[o + 3], score, d[o + 5].toInt()))
                if (out.size >= maxDet) break
            }
        }
        return out
    }

    private fun decodeRaw(
        d: FloatArray,
        channels: Int,
        anchors: Int,
        conf: Float,
        iouThreshold: Float,
        maxDet: Int,
    ): List<Detection> {
        val numClasses = channels - 4
        // Class-major loop: the tensor is laid out [channel][anchor], so this walks memory sequentially.
        val bestScore = FloatArray(anchors)
        val bestClass = IntArray(anchors)
        for (c in 0 until numClasses) {
            val base = (4 + c) * anchors
            for (a in 0 until anchors) {
                val s = d[base + a]
                if (s > bestScore[a]) {
                    bestScore[a] = s
                    bestClass[a] = c
                }
            }
        }

        val candidates = ArrayList<Detection>()
        for (a in 0 until anchors) {
            val score = bestScore[a]
            if (score < conf) continue
            val cx = d[a]
            val cy = d[anchors + a]
            val w = d[2 * anchors + a]
            val h = d[3 * anchors + a]
            candidates.add(Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, bestClass[a]))
        }
        candidates.sortByDescending { it.score }

        val kept = ArrayList<Detection>()
        val suppressed = BooleanArray(candidates.size)
        for (i in candidates.indices) {
            if (suppressed[i]) continue
            val a = candidates[i]
            kept.add(a)
            if (kept.size >= maxDet) break
            for (j in i + 1 until candidates.size) {
                if (!suppressed[j] && candidates[j].cls == a.cls && iou(a, candidates[j]) > iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }

    private fun iou(a: Detection, b: Detection): Float {
        val w = minOf(a.x2, b.x2) - maxOf(a.x1, b.x1)
        val h = minOf(a.y2, b.y2) - maxOf(a.y1, b.y1)
        if (w <= 0f || h <= 0f) return 0f
        val inter = w * h
        val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return if (union > 0f) inter / union else 0f
    }
}
