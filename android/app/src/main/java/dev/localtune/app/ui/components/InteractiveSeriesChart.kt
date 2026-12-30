// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Removed @Immutable from LineSeries (contains List), replaced Canvas with drawWithCache, removed Pair allocations, reused Paths via rewind(), deferred reveal animation to draw clipRect, and added tabular numerals.

package dev.localtune.app.ui.components

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.localtune.app.ui.theme.TabularLabelStyle
import dev.localtune.app.ui.theme.TabularMonoSmallStyle
import dev.localtune.app.ui.theme.TabularSmallStyle
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

// Intentionally not @Immutable: contains List<Double>; Strong Skipping uses O(1) === checks.
data class LineSeries(
    val name: String,
    val values: List<Double>,
    val color: Color
)

@Composable
fun InteractiveMetricLineChart(
    title: String,
    subtitle: String,
    values: List<Double>,
    color: Color,
    modifier: Modifier = Modifier,
    seriesLabel: String = title,
    valueFormatter: (Double) -> String = { String.format(Locale.US, "%.3f", it) }
) {
    InteractiveSeriesChart(
        title = title,
        subtitle = subtitle,
        series = listOf(LineSeries(seriesLabel, values, color)),
        modifier = modifier,
        valueFormatter = valueFormatter
    )
}

@Composable
fun InteractiveComparisonChart(
    title: String,
    subtitle: String,
    baselineName: String,
    baselineValues: List<Double>,
    candidateName: String,
    candidateValues: List<Double>,
    baselineColor: Color,
    candidateColor: Color,
    modifier: Modifier = Modifier,
    valueFormatter: (Double) -> String = { String.format(Locale.US, "%.3f", it) }
) {
    InteractiveSeriesChart(
        title = title,
        subtitle = subtitle,
        series = listOf(
            LineSeries(baselineName, baselineValues, baselineColor),
            LineSeries(candidateName, candidateValues, candidateColor)
        ),
        modifier = modifier,
        valueFormatter = valueFormatter
    )
}

@Composable
private fun InteractiveSeriesChart(
    title: String,
    subtitle: String,
    series: List<LineSeries>,
    modifier: Modifier = Modifier,
    valueFormatter: (Double) -> String
) {
    val chartSeries = remember(series) {
        series.map { s ->
            val finite = s.values.filter { it.isFinite() }
            s.copy(values = downsampleEvenly(finite, maxPoints = 360))
        }
    }
    val maxLen = chartSeries.maxOfOrNull { it.values.size } ?: 0
    val onSurfaceColor = MaterialTheme.colorScheme.onSurface
    val surfaceColor = MaterialTheme.colorScheme.surface
    val axisLabelArgb = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.88f).toArgb()
    val gridColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.24f)
    val outlineSubtle = MaterialTheme.colorScheme.outlineVariant

    var zoomX by remember(title, maxLen) { mutableFloatStateOf(1f) }
    var panNorm by remember(title, maxLen) { mutableFloatStateOf(0f) }
    var selectedGlobalIndex by remember(title, maxLen) { mutableIntStateOf(-1) }

    // Kept as State<Float> so reveal animation only invalidates Draw phase via clipRect.
    val revealState = animateFloatAsState(
        targetValue = 1f,
        animationSpec = tween(durationMillis = 480),
        label = "chartReveal"
    )

    val visibleCount = if (maxLen <= 0) 0 else max(8, (maxLen / zoomX).roundToInt())
    val maxStart = max(0, maxLen - visibleCount)
    val startIndex = (panNorm * maxStart).roundToInt().coerceIn(0, maxStart)
    val endIndex = min(maxLen, startIndex + visibleCount)

    val yAxisPaint = remember {
        android.graphics.Paint().apply {
            textSize = 24f
            textAlign = android.graphics.Paint.Align.RIGHT
            typeface = android.graphics.Typeface.MONOSPACE
            isAntiAlias = true
        }
    }
    val xAxisPaint = remember {
        android.graphics.Paint().apply {
            textSize = 22f
            textAlign = android.graphics.Paint.Align.CENTER
            typeface = android.graphics.Typeface.MONOSPACE
            isAntiAlias = true
        }
    }

    val shape = RoundedCornerShape(18.dp)
    val linePaths = remember(chartSeries.size) { List(chartSeries.size) { Path() } }
    val fillPaths = remember(chartSeries.size) { List(chartSeries.size) { Path() } }

    Column(
        modifier = modifier
            .border(1.dp, outlineSubtle, shape)
            .background(
                brush = Brush.verticalGradient(
                    listOf(
                        MaterialTheme.colorScheme.surface,
                        MaterialTheme.colorScheme.surfaceContainerLow
                    )
                ),
                shape = shape
            )
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.Top
        ) {
            Column(
                verticalArrangement = Arrangement.spacedBy(2.dp),
                modifier = Modifier
                    .weight(1f)
                    .padding(end = 8.dp)
            ) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Column(
                horizontalAlignment = Alignment.End,
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                chartSeries.forEachIndexed { idx, s ->
                    val value = s.values.lastOrNull()?.let(valueFormatter) ?: "N/A"
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                        modifier = Modifier
                            .background(s.color.copy(alpha = 0.1f), RoundedCornerShape(6.dp))
                            .padding(horizontal = 6.dp, vertical = 2.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .background(
                                    color = s.color,
                                    shape = if (idx == 0) CircleShape else RoundedCornerShape(1.5.dp)
                                )
                        )
                        Text(
                            text = "${s.name}: $value",
                            style = TabularLabelStyle,
                            color = s.color,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }

        if (maxLen <= 1 || endIndex <= startIndex) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(148.dp)
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(12.dp)),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = if (maxLen == 1) "Single sample observed — need at least 2 steps to plot."
                    else "No finite samples available for this series.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        } else {
            val windowSeries = remember(chartSeries, startIndex, endIndex) {
                chartSeries.map { s ->
                    val safeEnd = min(endIndex, s.values.size)
                    val slice = if (safeEnd <= startIndex) emptyList() else s.values.subList(startIndex, safeEnd)
                    s.copy(values = slice)
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(216.dp)
                    .pointerInput(maxLen) {
                        detectHorizontalDragGestures { _, dragAmount ->
                            if (maxLen <= 1) return@detectHorizontalDragGestures
                            val nextVisible = max(8, (maxLen / zoomX).roundToInt())
                            val nextMaxStart = max(0, maxLen - nextVisible)
                            if (nextMaxStart == 0) return@detectHorizontalDragGestures

                            val delta = -dragAmount / size.width.coerceAtLeast(1)
                            panNorm = (panNorm + delta / zoomX).coerceIn(0f, 1f)
                        }
                    }
                    .pointerInput(maxLen) {
                        detectTapGestures(
                            onDoubleTap = {
                                zoomX = when {
                                    zoomX < 1.5f -> 2f
                                    zoomX < 3.5f -> 4f
                                    else -> 1f
                                }
                                if (zoomX == 1f) panNorm = 0f
                                selectedGlobalIndex = -1
                            },
                            onTap = { offset ->
                                if (maxLen <= 1) return@detectTapGestures
                                val dynamicVisible = max(8, (maxLen / zoomX).roundToInt())
                                val dynamicMaxStart = max(0, maxLen - dynamicVisible)
                                val dynamicStart = (panNorm * dynamicMaxStart).roundToInt().coerceIn(0, dynamicMaxStart)
                                val dynamicEnd = min(maxLen, dynamicStart + dynamicVisible)
                                if (dynamicEnd <= dynamicStart) return@detectTapGestures
                                val leftPad = 76f
                                val rightPad = 14f
                                val chartWidth = (size.width - leftPad - rightPad).coerceAtLeast(1f)
                                val local = ((offset.x - leftPad) / chartWidth).coerceIn(0f, 1f)
                                val idxInWindow = (local * (dynamicEnd - dynamicStart - 1).coerceAtLeast(0)).roundToInt()
                                selectedGlobalIndex = (dynamicStart + idxInWindow).coerceIn(0, maxLen - 1)
                            }
                        )
                    }
                    .drawWithCache {
                        val leftPad = 76f
                        val rightPad = 14f
                        val topPad = 18f
                        val bottomPad = 36f
                        val chartWidth = (size.width - leftPad - rightPad).coerceAtLeast(1f)
                        val chartHeight = (size.height - topPad - bottomPad).coerceAtLeast(1f)

                        var maxValue = Double.NEGATIVE_INFINITY
                        var minValue = Double.POSITIVE_INFINITY
                        for (sIdx in windowSeries.indices) {
                            val vals = windowSeries[sIdx].values
                            for (i in vals.indices) {
                                val v = vals[i]
                                if (v > maxValue) maxValue = v
                                if (v < minValue) minValue = v
                            }
                        }
                        if (!maxValue.isFinite() || !minValue.isFinite()) {
                            maxValue = 1.0
                            minValue = 0.0
                        }
                        val range = max(1e-9, maxValue - minValue)

                        val lineStroke = Stroke(width = 3.2f, cap = StrokeCap.Round)
                        val fillBrushes = Array(windowSeries.size) { sIdx ->
                            val c = windowSeries[sIdx].color
                            Brush.verticalGradient(
                                colors = listOf(c.copy(alpha = 0.18f), Color.Transparent),
                                startY = topPad,
                                endY = topPad + chartHeight
                            )
                        }
                        val endXs = FloatArray(windowSeries.size)
                        val endYs = FloatArray(windowSeries.size)
                        val hasCurve = BooleanArray(windowSeries.size)

                        for (sIdx in windowSeries.indices) {
                            val vals = windowSeries[sIdx].values
                            val count = vals.size
                            if (count < 2) {
                                hasCurve[sIdx] = false
                                continue
                            }
                            hasCurve[sIdx] = true
                            val lp = linePaths[sIdx]
                            val fp = fillPaths[sIdx]
                            lp.rewind()
                            fp.rewind()

                            val lastIdx = count - 1
                            val invLast = 1f / lastIdx.toFloat()
                            val useBezier = count <= 220

                            val x0 = leftPad
                            val y0 = topPad + chartHeight * (1f - ((vals[0] - minValue) / range).toFloat())
                            lp.moveTo(x0, y0)
                            fp.moveTo(x0, topPad + chartHeight)
                            fp.lineTo(x0, y0)

                            if (useBezier) {
                                val tension = 0.2f // t = 0.4 / 2
                                for (i in 1 until count) {
                                    val i0 = if (i - 2 < 0) 0 else i - 2
                                    val i1 = i - 1
                                    val i3 = if (i + 1 > lastIdx) lastIdx else i + 1

                                    val p0x = leftPad + chartWidth * i0 * invLast
                                    val p0y = topPad + chartHeight * (1f - ((vals[i0] - minValue) / range).toFloat())
                                    val p1x = leftPad + chartWidth * i1 * invLast
                                    val p1y = topPad + chartHeight * (1f - ((vals[i1] - minValue) / range).toFloat())
                                    val p2x = leftPad + chartWidth * i * invLast
                                    val p2y = topPad + chartHeight * (1f - ((vals[i] - minValue) / range).toFloat())
                                    val p3x = leftPad + chartWidth * i3 * invLast
                                    val p3y = topPad + chartHeight * (1f - ((vals[i3] - minValue) / range).toFloat())

                                    val c1x = p1x + (p2x - p0x) * tension
                                    val c1y = p1y + (p2y - p0y) * tension
                                    val c2x = p2x - (p3x - p1x) * tension
                                    val c2y = p2y - (p3y - p1y) * tension

                                    lp.cubicTo(c1x, c1y, c2x, c2y, p2x, p2y)
                                    fp.cubicTo(c1x, c1y, c2x, c2y, p2x, p2y)
                                }
                            } else {
                                for (i in 1 until count) {
                                    val px = leftPad + chartWidth * i * invLast
                                    val py = topPad + chartHeight * (1f - ((vals[i] - minValue) / range).toFloat())
                                    lp.lineTo(px, py)
                                    fp.lineTo(px, py)
                                }
                            }

                            val lastX = leftPad + chartWidth
                            val lastY = topPad + chartHeight * (1f - ((vals[lastIdx] - minValue) / range).toFloat())
                            endXs[sIdx] = lastX
                            endYs[sIdx] = lastY
                            fp.lineTo(lastX, topPad + chartHeight)
                            fp.close()
                        }

                        val yLabels = Array(5) { i ->
                            val fraction = 1f - i / 4f
                            valueFormatter(minValue + fraction * range)
                        }
                        val xLabels = Array(5) { i ->
                            val fraction = i / 4f
                            val stepNum = startIndex + ((endIndex - startIndex - 1).toFloat() * fraction).roundToInt()
                            "s$stepNum"
                        }

                        onDrawBehind {
                            for (i in 0..4) {
                                val y = topPad + chartHeight * i / 4f
                                drawLine(
                                    color = gridColor,
                                    start = Offset(leftPad, y),
                                    end = Offset(size.width - rightPad, y),
                                    strokeWidth = 1f
                                )
                            }

                            drawIntoCanvas { canvas ->
                                yAxisPaint.color = axisLabelArgb
                                for (i in 0..4) {
                                    val y = topPad + chartHeight * i / 4f + 8f
                                    canvas.nativeCanvas.drawText(yLabels[i], leftPad - 8f, y, yAxisPaint)
                                }

                                xAxisPaint.color = axisLabelArgb
                                for (i in 0..4) {
                                    val x = leftPad + chartWidth * (i / 4f)
                                    canvas.nativeCanvas.drawText(xLabels[i], x, size.height - 6f, xAxisPaint)
                                }
                            }

                            val reveal = revealState.value
                            val clipRight = leftPad + chartWidth * reveal + 10f
                            clipRect(
                                left = leftPad - 4f,
                                top = 0f,
                                right = clipRight,
                                bottom = size.height
                            ) {
                                for (sIdx in windowSeries.indices) {
                                    if (!hasCurve[sIdx]) continue
                                    val sColor = windowSeries[sIdx].color
                                    drawPath(path = fillPaths[sIdx], brush = fillBrushes[sIdx])
                                    drawPath(path = linePaths[sIdx], color = sColor, style = lineStroke)
                                    if (reveal >= 0.98f) {
                                        val cx = endXs[sIdx]
                                        val cy = endYs[sIdx]
                                        if (sIdx == 0) {
                                            drawCircle(color = sColor.copy(alpha = 0.28f), radius = 8f, center = Offset(cx, cy))
                                            drawCircle(color = sColor, radius = 4.2f, center = Offset(cx, cy))
                                        } else {
                                            drawRect(
                                                color = sColor,
                                                topLeft = Offset(cx - 4.2f, cy - 4.2f),
                                                size = Size(8.4f, 8.4f)
                                            )
                                        }
                                    }
                                }
                            }

                            val selIdx = selectedGlobalIndex
                            if (selIdx in startIndex until endIndex) {
                                val local = selIdx - startIndex
                                val span = (endIndex - startIndex - 1).coerceAtLeast(1)
                                val x = leftPad + chartWidth * local / span.toFloat()
                                drawLine(
                                    color = onSurfaceColor.copy(alpha = 0.42f),
                                    start = Offset(x, topPad),
                                    end = Offset(x, topPad + chartHeight),
                                    strokeWidth = 1.5f
                                )
                                for (sIdx in windowSeries.indices) {
                                    val vals = windowSeries[sIdx].values
                                    if (vals.isEmpty()) continue
                                    val safeLocal = local.coerceIn(0, vals.lastIndex)
                                    val norm = ((vals[safeLocal] - minValue) / range).toFloat()
                                    val y = topPad + chartHeight * (1f - norm)
                                    val sColor = windowSeries[sIdx].color
                                    drawCircle(color = surfaceColor, radius = 7f, center = Offset(x, y))
                                    drawCircle(color = sColor, radius = 4.5f, center = Offset(x, y))
                                }
                            }
                        }
                    }
            )
        }

        val zoomLabel = "Zoom ${String.format(Locale.US, "%.1f", zoomX)}x"
        val rangeLabel = if (maxLen > 0) "s$startIndex\u2013s$endIndex / $maxLen" else "No data"
        val selectedLabel = if (selectedGlobalIndex >= 0) {
            val valuesText = chartSeries.mapNotNull { s ->
                if (selectedGlobalIndex in s.values.indices) {
                    "${s.name} ${valueFormatter(s.values[selectedGlobalIndex])}"
                } else {
                    null
                }
            }
            if (valuesText.isNotEmpty()) {
                "Step $selectedGlobalIndex \u2022 ${valuesText.joinToString(" \u00b7 ")}"
            } else {
                "Step $selectedGlobalIndex"
            }
        } else {
            "Tap to inspect \u2022 Drag to pan \u2022 Double-tap to zoom"
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(zoomLabel, style = TabularMonoSmallStyle, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(rangeLabel, style = TabularMonoSmallStyle, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Text(
            text = selectedLabel,
            style = TabularSmallStyle,
            color = if (selectedGlobalIndex >= 0) MaterialTheme.colorScheme.primary
            else MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

private fun downsampleEvenly(values: List<Double>, maxPoints: Int): List<Double> {
    if (values.size <= maxPoints || maxPoints < 3) return values

    val sampled = ArrayList<Double>(maxPoints)
    val lastIndex = values.lastIndex
    for (i in 0 until maxPoints) {
        val srcIdx = ((i.toDouble() / (maxPoints - 1).toDouble()) * lastIndex.toDouble())
            .roundToInt()
            .coerceIn(0, lastIndex)
        sampled.add(values[srcIdx])
    }
    return sampled
}
