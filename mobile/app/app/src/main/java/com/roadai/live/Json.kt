package com.roadai.live

import java.util.Locale

/**
 * Minimal JSON encoder for the event log. Maps keep their insertion order (readable events), or
 * sorted keys for canonical text that ids are derived from. Pure Kotlin, so it is unit-tested on the JVM.
 */
object Json {
    fun encode(value: Any?, sortKeys: Boolean = false): String = StringBuilder().also { write(it, value, sortKeys) }.toString()

    private fun write(sb: StringBuilder, v: Any?, sort: Boolean) {
        when (v) {
            null -> sb.append("null")
            is String -> string(sb, v)
            is Boolean, is Int, is Long, is Short, is Byte -> sb.append(v)
            is Float -> number(sb, v.toDouble())
            is Double -> number(sb, v)
            is Map<*, *> -> {
                val entries = if (sort) v.entries.sortedBy { it.key.toString() } else v.entries
                sb.append('{')
                entries.forEachIndexed { i, e ->
                    if (i > 0) sb.append(',')
                    string(sb, e.key.toString())
                    sb.append(':')
                    write(sb, e.value, sort)
                }
                sb.append('}')
            }
            is Iterable<*> -> list(sb, v.toList(), sort)
            is Array<*> -> list(sb, v.toList(), sort)
            is IntArray -> list(sb, v.toList(), sort)
            is LongArray -> list(sb, v.toList(), sort)
            is FloatArray -> list(sb, v.toList(), sort)
            is DoubleArray -> list(sb, v.toList(), sort)
            else -> string(sb, v.toString())
        }
    }

    private fun list(sb: StringBuilder, items: List<*>, sort: Boolean) {
        sb.append('[')
        items.forEachIndexed { i, item ->
            if (i > 0) sb.append(',')
            write(sb, item, sort)
        }
        sb.append(']')
    }

    private fun number(sb: StringBuilder, d: Double) {
        if (d.isNaN() || d.isInfinite()) sb.append("null") else sb.append(d.toString())
    }

    private fun string(sb: StringBuilder, s: String) {
        sb.append('"')
        for (c in s) {
            when {
                c == '"' -> sb.append("\\\"")
                c == '\\' -> sb.append("\\\\")
                c == '\n' -> sb.append("\\n")
                c == '\r' -> sb.append("\\r")
                c == '\t' -> sb.append("\\t")
                c < ' ' -> sb.append(String.format(Locale.ROOT, "\\u%04x", c.code))
                else -> sb.append(c)
            }
        }
        sb.append('"')
    }
}
