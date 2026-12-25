package com.roadai.live

import kotlin.math.min
import kotlin.math.roundToInt

/**
 * How a frame was fitted into the square model input (keep aspect ratio, centre, pad with gray 114).
 * Same convention as letterbox() in ml/speed_check/export_models.py and edge/roadai_edge/detector.py.
 */
data class Letterbox(val scale: Float, val left: Int, val top: Int, val width: Int, val height: Int) {

    /** Letterboxed-input box -> original-frame pixels, clipped to the frame; null if under 1 px wide or high. */
    fun toFrame(d: Detection): FrameBox? {
        val x1 = ((d.x1 - left) / scale).coerceIn(0f, width.toFloat())
        val y1 = ((d.y1 - top) / scale).coerceIn(0f, height.toFloat())
        val x2 = ((d.x2 - left) / scale).coerceIn(0f, width.toFloat())
        val y2 = ((d.y2 - top) / scale).coerceIn(0f, height.toFloat())
        if (x2 - x1 < MIN_BOX_PX || y2 - y1 < MIN_BOX_PX) return null
        return FrameBox(x1, y1, x2, y2, d.score, d.cls, width, height)
    }

    companion object {
        const val MIN_BOX_PX = 1f

        fun of(width: Int, height: Int, size: Int): Letterbox {
            val scale = min(size.toFloat() / width, size.toFloat() / height)
            val nw = (width * scale).roundToInt()
            val nh = (height * scale).roundToInt()
            return Letterbox(scale, (size - nw) / 2, (size - nh) / 2, width, height)
        }
    }
}

/** A detection in original-frame pixels, plus the frame size so it can be normalised (ontology 9.5). */
data class FrameBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val cls: Int,
    val frameWidth: Int,
    val frameHeight: Int,
) {
    val xMin get() = x1 / frameWidth
    val yMin get() = y1 / frameHeight
    val xMax get() = x2 / frameWidth
    val yMax get() = y2 / frameHeight
}
