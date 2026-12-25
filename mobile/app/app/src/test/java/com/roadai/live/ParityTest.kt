package com.roadai.live

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The app's post-processing must give the same boxes as the edge agent (P1) from the same model output.
 * Fixture: raw model output for 12 real test images and P1's boxes, written by
 * mobile/app/tools/make_parity_fixture.py.
 */
class ParityTest {

    private class Case(val name: String, val width: Int, val height: Int) {
        val anchors = ArrayList<FloatArray>()
        val expected = ArrayList<FloatArray>()
    }

    private fun load(): List<Case> {
        val text = javaClass.classLoader!!.getResource("postprocess_parity.txt")!!.readText()
        val cases = ArrayList<Case>()
        for (line in text.lines()) {
            val parts = line.trim().split(" ")
            when (parts[0]) {
                "image" -> cases.add(Case(parts[1], parts[2].toInt(), parts[3].toInt()))
                "A" -> cases.last().anchors.add(parts.drop(1).map { it.toFloat() }.toFloatArray())
                "E" -> cases.last().expected.add(parts.drop(1).map { it.toFloat() }.toFloatArray())
            }
        }
        return cases
    }

    @Test
    fun sameBoxesAsTheEdgeAgent() {
        val cases = load()
        assertEquals(12, cases.size)
        var boxes = 0
        for (c in cases) {
            val channels = c.anchors.first().size
            // Pad with empty anchors (score 0, never kept): with exactly 6 anchors the tensor would look like
            // the NMS-free [1, K, 6] layout. Real outputs always have thousands of anchors (3549 at 416 px).
            val a = c.anchors.size + PADDING
            val data = FloatArray(channels * a)
            c.anchors.forEachIndexed { i, row -> for (k in 0 until channels) data[k * a + i] = row[k] }
            val lb = Letterbox.of(c.width, c.height, 416)
            val got = Postprocess.decode(data, longArrayOf(1, channels.toLong(), a.toLong()), 0.25f, 0.45f, 300)
                .mapNotNull { lb.toFrame(it) }
            assertEquals("${c.name}: box count", c.expected.size, got.size)
            got.zip(c.expected).forEach { (g, e) -> // both lists are ordered by descending score
                assertEquals("${c.name}: class", e[5].toInt(), g.cls)
                assertEquals("${c.name}: score", e[4], g.score, 1e-6f)
                assertEquals("${c.name}: x1", e[0], g.x1, 1e-3f)
                assertEquals("${c.name}: y1", e[1], g.y1, 1e-3f)
                assertEquals("${c.name}: x2", e[2], g.x2, 1e-3f)
                assertEquals("${c.name}: y2", e[3], g.y2, 1e-3f)
            }
            boxes += got.size
        }
        assertTrue("fixture should exercise NMS", boxes >= 24)
    }

    private companion object {
        const val PADDING = 64
    }
}
