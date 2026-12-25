package com.roadai.live

import java.util.Locale

/**
 * Pre-labels for training data, in YOLO txt format: one line per box, "class cx cy w h", each value a
 * fraction of the frame size. It is the format the training notebooks write, so a saved clean frame can
 * join a dataset once a person has reviewed its boxes (the model's boxes are a starting point, not truth).
 */
object YoloLabels {

    fun format(boxes: List<FrameBox>): String = buildString {
        for (b in boxes) {
            val x1 = b.xMin.coerceIn(0f, 1f)
            val y1 = b.yMin.coerceIn(0f, 1f)
            val x2 = b.xMax.coerceIn(0f, 1f)
            val y2 = b.yMax.coerceIn(0f, 1f)
            append(String.format(Locale.ROOT, "%d %.6f %.6f %.6f %.6f\n", b.cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        }
    }

    /** classes.txt: class names in id order, as labelling tools (CVAT, Label Studio) import them. */
    fun classesFile(classNames: List<String>): String = classNames.joinToString("\n", postfix = "\n")
}
