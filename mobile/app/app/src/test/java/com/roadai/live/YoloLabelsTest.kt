package com.roadai.live

import org.junit.Assert.assertEquals
import org.junit.Test

class YoloLabelsTest {

    @Test
    fun boxesBecomeCentreAndSizeFractions() {
        val boxes = listOf(
            FrameBox(320f, 180f, 960f, 540f, 0.9f, 3, 1280, 720), // middle of a 1280x720 frame
            FrameBox(0f, 360f, 128f, 720f, 0.4f, 0, 1280, 720),   // touching the left and bottom edges
        )
        assertEquals(
            "3 0.500000 0.500000 0.500000 0.500000\n" +
                "0 0.050000 0.750000 0.100000 0.500000\n",
            YoloLabels.format(boxes),
        )
    }

    @Test
    fun noBoxesGiveAnEmptyFile() { // a frame without damage is a background example, not a missing label
        assertEquals("", YoloLabels.format(emptyList()))
    }

    @Test
    fun valuesStayInsideTheFrameAndUseDotDecimals() {
        val outside = FrameBox(-10f, -10f, 1300f, 740f, 0.5f, 2, 1280, 720)
        val text = java.util.Locale.getDefault().let { saved ->
            java.util.Locale.setDefault(java.util.Locale.GERMANY) // decimal comma locale must not leak in
            try { YoloLabels.format(listOf(outside)) } finally { java.util.Locale.setDefault(saved) }
        }
        assertEquals("2 0.500000 0.500000 1.000000 1.000000\n", text)
    }

    @Test
    fun classesFileListsNamesInIdOrder() {
        assertEquals("D00\nD10\nD20\nD40\n", YoloLabels.classesFile(listOf("D00", "D10", "D20", "D40")))
    }
}
