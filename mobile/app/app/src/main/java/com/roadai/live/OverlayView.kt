package com.roadai.live

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import kotlin.math.max
import kotlin.math.min

/** Draws detection boxes; shared by the live overlay and the saved snapshots so both look the same. */
class BoxPainter(textSizePx: Float, strokePx: Float) {
    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = strokePx; isAntiAlias = true }
    private val fill = Paint().apply { style = Paint.Style.FILL }
    private val text = Paint().apply { color = Color.BLACK; textSize = textSizePx; isAntiAlias = true }

    /** Draw boxes (normalised to the frame) inside `area`, the part of the canvas that shows the frame. */
    fun draw(canvas: Canvas, boxes: List<FrameBox>, classNames: List<String>, area: RectF) {
        for (b in boxes) {
            val code = classNames.getOrElse(b.cls) { "?" }
            val color = COLORS[code] ?: Color.WHITE
            val r = RectF(
                area.left + b.xMin * area.width(), area.top + b.yMin * area.height(),
                area.left + b.xMax * area.width(), area.top + b.yMax * area.height(),
            )
            box.color = color
            canvas.drawRect(r, box)
            val label = "$code ${Records.DAMAGE_TYPES[code] ?: ""} ${"%.2f".format(java.util.Locale.ROOT, b.score)}"
            val tw = text.measureText(label)
            val th = text.textSize
            val tx = max(area.left, min(r.left, area.right - tw - 8))
            val ty = max(area.top + th + 6, r.top)
            fill.color = color
            canvas.drawRect(tx, ty - th - 6, tx + tw + 8, ty, fill)
            canvas.drawText(label, tx + 4, ty - 6, text)
        }
    }

    companion object {
        // Same colours as the edge agent's annotated video (edge/roadai_edge/output.py).
        val COLORS = mapOf(
            "D00" to Color.rgb(0, 170, 255),
            "D10" to Color.rgb(255, 200, 0),
            "D20" to Color.rgb(255, 0, 200),
            "D40" to Color.rgb(255, 0, 0),
        )

        /** Where a frame of the given size appears when fitted (FIT_CENTER) into a view of the given size. */
        fun fitCenter(viewW: Float, viewH: Float, frameW: Int, frameH: Int): RectF {
            val scale = min(viewW / frameW, viewH / frameH)
            val w = frameW * scale
            val h = frameH * scale
            return RectF((viewW - w) / 2, (viewH - h) / 2, (viewW + w) / 2, (viewH + h) / 2)
        }
    }
}

/** Transparent view over the camera preview that shows the latest boxes. */
class OverlayView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val painter = BoxPainter(textSizePx = 14 * density, strokePx = 3 * density)
    private var boxes: List<FrameBox> = emptyList()
    private var classNames: List<String> = emptyList()

    /** Call on the main thread. */
    fun show(newBoxes: List<FrameBox>, names: List<String>) {
        boxes = newBoxes
        classNames = names
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val first = boxes.firstOrNull() ?: return
        // The preview uses FIT_CENTER with the same 16:9 frames the model sees, so boxes line up.
        val area = BoxPainter.fitCenter(width.toFloat(), height.toFloat(), first.frameWidth, first.frameHeight)
        painter.draw(canvas, boxes, classNames, area)
    }
}
