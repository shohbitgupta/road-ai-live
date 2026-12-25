package com.roadai.live

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Same cases as edge/tests/test_detector.py, so the phone and P1 follow the same rules. */
class PostprocessTest {

    /** [1, 4 + nc, A] tensor from rows of (cx, cy, w, h, class, score). */
    private fun raw(rows: List<List<Float>>, nc: Int = 4): Pair<FloatArray, LongArray> {
        val a = rows.size
        val data = FloatArray((4 + nc) * a)
        rows.forEachIndexed { i, r ->
            for (k in 0 until 4) data[k * a + i] = r[k]
            data[(4 + r[4].toInt()) * a + i] = r[5]
        }
        return data to longArrayOf(1, (4 + nc).toLong(), a.toLong())
    }

    @Test
    fun thresholdAndClassAwareNms() {
        val (data, shape) = raw(listOf(
            listOf(100f, 100f, 50f, 50f, 0f, 0.90f), // kept
            listOf(102f, 101f, 50f, 50f, 0f, 0.80f), // same class, IoU ~0.9 -> suppressed
            listOf(100f, 100f, 50f, 50f, 1f, 0.70f), // other class, same place -> kept
            listOf(300f, 300f, 40f, 40f, 2f, 0.20f), // below 0.25 -> dropped
            listOf(200f, 200f, 40f, 40f, 3f, 0.25f), // exactly at the threshold -> kept
        ))
        val det = Postprocess.decode(data, shape, 0.25f, 0.45f)
        assertEquals(listOf(0, 1, 3), det.map { it.cls })
        assertEquals(listOf(0.90f, 0.70f, 0.25f), det.map { it.score })
        assertEquals(75f, det[0].x1, 1e-4f)
        assertEquals(125f, det[0].y2, 1e-4f)
    }

    @Test
    fun maxDetectionsKeepsHighestScores() {
        val (data, shape) = raw((0 until 5).map { i -> listOf(50f + 60 * i, 50f, 40f, 40f, 0f, 0.3f + 0.1f * i) })
        val det = Postprocess.decode(data, shape, 0.25f, 0.45f, maxDetections = 2)
        assertEquals(2, det.size)
        assertEquals(0.7f, det[0].score, 1e-6f)
        assertEquals(0.6f, det[1].score, 1e-6f)
    }

    @Test
    fun nmsFreeLayoutIsThresholdOnly() {
        val data = floatArrayOf(0f, 0f, 10f, 10f, 0.9f, 1f, 0f, 0f, 10f, 10f, 0.8f, 1f, 5f, 5f, 9f, 9f, 0.1f, 0f)
        val det = Postprocess.decode(data, longArrayOf(1, 3, 6), 0.25f, 0.45f)
        assertEquals(2, det.size)
    }

    @Test
    fun letterboxGeometryMatchesPython() {
        val lb = Letterbox.of(1920, 1080, 416)
        assertEquals(416f / 1920, lb.scale, 1e-7f)
        assertEquals(0, lb.left)
        assertEquals(91, lb.top)
        assertEquals(91, Letterbox.of(1080, 1920, 416).left)
        // input box 156..260 on both axes; x: 156 / scale = 720; y: (156 - 91) / scale = 300
        val box = lb.toFrame(Detection(156f, 156f, 260f, 260f, 0.8f, 3))!!
        assertEquals(720f, box.x1, 0.01f)
        assertEquals(300f, box.y1, 0.01f)
        assertEquals(1200f, box.x2, 0.01f)
        assertEquals(780f, box.y2, 0.01f)
        assertEquals(0.375f, box.xMin, 1e-6f)
    }

    @Test
    fun boxInsideThePaddingIsDropped() {
        val lb = Letterbox.of(1920, 1080, 416)
        assertNull(lb.toFrame(Detection(183f, 25f, 233f, 55f, 0.6f, 0))) // entirely in the top bar
    }
}
