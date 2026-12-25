package com.roadai.live

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.ZoneId

class RecordsTest {

    @Test
    fun stableIdsMatchTheEdgeAgent() { // values from edge/roadai_edge/records.py stable_id()
        assertEquals("849629ed-f02e-5735-ad2c-2bae3b36a849",
            Records.stableId("model_version", "934bf61948adffc6dc32dfb9d0a8b8445f60aa89189fc476628ecc0ec7a53698"))
        assertEquals("17ba6664-2c8a-5a9f-960c-b865d9b0c6a4", Records.stableId("inference_configuration", "{\"a\":1}"))
        assertEquals("a7eb480a-601a-5348-a4b8-7cd9c60cedc9", Records.stableId("device", "é ünïcode"))
    }

    @Test
    fun timestampsAndLabels() {
        assertEquals("2026-12-25T04:30:00.125Z", Records.isoUtc(1798173000125L))
        assertNull(Records.isoUtc(null))
        assertEquals("INS-2026-100000", Records.sessionLabel(1798173000125L, ZoneId.of("Asia/Kolkata")))
        val labels = Labeler()
        assertEquals(listOf("DET-000001", "DET-000002", "FRM-000001"), listOf(labels.next("DET"), labels.next("DET"), labels.next("FRM")))
    }

    @Test
    fun classNamesFromOnnxMetadata() {
        assertEquals(listOf("D00", "D10", "D20", "D40"), Records.parseClassNames("{0: 'D00', 1: 'D10', 2: 'D20', 3: 'D40'}"))
        assertEquals(listOf("a", "b"), Records.parseClassNames("{1: 'b', 0: 'a'}"))
        assertEquals(emptyList<String>(), Records.parseClassNames(null))
    }

    @Test
    fun taxonomyCheck() {
        Records.checkTaxonomy(listOf("D00", "D10", "D20", "D40"))
        for (bad in listOf(emptyList(), listOf("D00", "D99"), listOf("car"))) {
            assertThrows { Records.checkTaxonomy(bad) }
        }
    }

    @Test
    fun detectionIsNormalisedAndChecked() {
        val box = FrameBox(128f, 0f, 1280f, 360f, 0.61234f, 3, 1280, 720)
        val det = Records.detection("DET-000001", "run", "frame", "mv", "cfg", listOf("D00", "D10", "D20", "D40"),
            box, 12, 400.0, 1798173000125L, 1798173000200L)
        assertEquals("D40", det["predicted_damage_type"])
        assertEquals("Pothole", det["damage_type_name"])
        assertEquals(0.6123, det["confidence_score"])
        @Suppress("UNCHECKED_CAST")
        val bb = det["bounding_box"] as Map<String, Any?>
        assertEquals(listOf(0.1, 0.0, 1.0, 0.5), listOf(bb["x_min"], bb["y_min"], bb["x_max"], bb["y_max"]))
        assertEquals("UNAVAILABLE", det["location_status"])
        assertThrows { Records.checkDetection("D40", 1.2, 0.1, 0.1, 0.2, 0.2) }
        assertThrows { Records.checkDetection("D99", 0.5, 0.1, 0.1, 0.2, 0.2) }
        assertThrows { Records.checkDetection("D40", 0.5, 0.3, 0.1, 0.3, 0.2) }
        assertThrows { Records.checkDetection("D40", 0.5, 0.1, 0.1, 0.2, 1.2) }
    }

    @Test
    fun sessionLifecycle() {
        val path = listOf(SessionState.CREATED, SessionState.READY, SessionState.ACTIVE, SessionState.PAUSED,
            SessionState.ACTIVE, SessionState.COMPLETED)
        path.zipWithNext().forEach { (a, b) -> assertTrue("$a -> $b", a.canMoveTo(b)) }
        assertTrue(SessionState.PAUSED.canMoveTo(SessionState.INTERRUPTED))
        assertFalse(SessionState.CREATED.canMoveTo(SessionState.ACTIVE))
        assertFalse(SessionState.COMPLETED.canMoveTo(SessionState.ACTIVE))
        assertFalse(SessionState.PAUSED.canMoveTo(SessionState.COMPLETED))
    }

    @Test
    fun jsonEncoding() {
        val obj = linkedMapOf("b" to 1, "a" to listOf(0.25, null, true), "s" to "q\"\\\n\u0001é", "n" to Double.NaN)
        assertEquals("""{"b":1,"a":[0.25,null,true],"s":"q\"\\\n\u0001é","n":null}""", Json.encode(obj))
        assertEquals("""{"a":[0.25,null,true],"b":1,"n":null,"s":"q\"\\\n\u0001é"}""", Json.encode(obj, sortKeys = true))
        assertEquals("""{"x":{"z":1,"y":2}}""", Json.encode(mapOf("x" to linkedMapOf("z" to 1, "y" to 2))))
    }

    @Test
    fun timingStatistics() {
        val v = (1..100).map { it.toDouble() }
        assertEquals(50.0, Stats.percentile(v, 50.0), 0.0)
        assertEquals(90.0, Stats.percentile(v, 90.0), 0.0)
        assertEquals(100.0, Stats.percentile(v, 100.0), 0.0)
        val rate = RollingRate(windowMs = 2000)
        for (i in 0..20) rate.add(i * 100L, 50.0) // 10 frames per second
        assertEquals(10.0, rate.fps(), 1e-9)
        assertEquals(50.0, rate.medianModelMs(), 0.0)
    }

    private fun assertThrows(block: () -> Unit) {
        try {
            block()
        } catch (e: Records.RecordError) {
            return
        }
        throw AssertionError("expected RecordError")
    }
}
