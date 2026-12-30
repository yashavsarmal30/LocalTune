// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Replaced Canvas nodes with drawWithCache, adopted LocalSemanticColors for WCAG contrast, added tabular numerals, and kept Paint objects cached outside draw loops.

package dev.localtune.app.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import dev.localtune.app.model.RssPoint
import dev.localtune.app.model.StepMetric
import dev.localtune.app.ui.theme.LocalSemanticColors
import dev.localtune.app.ui.theme.TabularLabelStyle
import dev.localtune.app.ui.theme.TabularMonoSmallStyle
import dev.localtune.app.ui.theme.TabularSmallStyle
import dev.localtune.app.ui.theme.TabularTitleStyle
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.max

@Immutable
private data class DynamicPhase(
    val index: Int,
    val label: String,
    val startStep: Int,
    val endStep: Int,
    val avgRssMb: Double?,
    val avgLoss: Double?,
    val avgPpl: Double?,
    val avgLr: Double?,
    val lossDeltaVariance: Double?,
    val barColor: Color
)

@Composable
fun MemoryWaterfallChart(
    modifier: Modifier = Modifier,
    metrics: List<StepMetric>,
    rssPoints: List<RssPoint>
) {
    val semantic = LocalSemanticColors.current
    val primaryColor = MaterialTheme.colorScheme.primary
    val phasePalette = remember(semantic, primaryColor) {
        listOf(
            semantic.neutral,
            primaryColor,
            semantic.ppl,
            semantic.success,
            semantic.lr,
            semantic.compare,
            semantic.rss,
            semantic.amber
        )
    }
    val phases = remember(metrics, rssPoints, phasePalette) {
        buildDynamicPhases(
            metrics = metrics,
            rssPoints = rssPoints,
            palette = phasePalette
        )
    }

    val surfaceColor = MaterialTheme.colorScheme.surface
    val lowSurfaceColor = MaterialTheme.colorScheme.surfaceContainerLow
    val outlineSubtle = MaterialTheme.colorScheme.outlineVariant
    val onSurfaceArgb = MaterialTheme.colorScheme.onSurface.toArgb()
    val onSurfaceVariantArgb = MaterialTheme.colorScheme.onSurfaceVariant.toArgb()
    val primaryArgb = MaterialTheme.colorScheme.primary.toArgb()
    val connectorColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.5f)
    val heatLow = MaterialTheme.colorScheme.surfaceContainerHigh
    val shape = RoundedCornerShape(18.dp)

    val valuePaint = remember {
        android.graphics.Paint().apply {
            textSize = 23f
            textAlign = android.graphics.Paint.Align.CENTER
            typeface = android.graphics.Typeface.MONOSPACE
            isAntiAlias = true
        }
    }
    val labelPaint = remember {
        android.graphics.Paint().apply {
            textSize = 21f
            textAlign = android.graphics.Paint.Align.CENTER
            typeface = android.graphics.Typeface.MONOSPACE
            isAntiAlias = true
        }
    }

    if (phases.isEmpty()) {
        Column(
            modifier = modifier
                .border(1.dp, outlineSubtle, shape)
                .background(surfaceColor, shape)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = "Observed Memory Dynamics",
                style = MaterialTheme.typography.titleLarge,
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = "Not enough local samples to build windowed memory phases yet.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Text(
                text = "Include rss.csv alongside train.log for observed RSS phase breakdowns.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.primary
            )
        }
        return
    }

    val rssValues = remember(phases) { phases.mapNotNull { it.avgRssMb } }
    val maxVal = (rssValues.maxOrNull() ?: 1.0).toFloat()
    val minVal = (rssValues.minOrNull() ?: 0.0).toFloat()
    val span = max(1f, maxVal - minVal)
    var selectedBarIndex by remember(phases) { mutableIntStateOf(phases.lastIndex) }

    val firstRss = phases.firstOrNull { it.avgRssMb != null }?.avgRssMb
    val lastRss = phases.lastOrNull { it.avgRssMb != null }?.avgRssMb
    val summaryLine = if (firstRss != null && lastRss != null && firstRss > 0.0) {
        val deltaPct = ((lastRss - firstRss) / firstRss) * 100.0
        "Observed RSS: ${format1(firstRss)} MB \u2192 ${format1(lastRss)} MB \u2022 ${formatSigned1(deltaPct)}% \u2022 Tap a phase"
    } else {
        "rss.csv not present for this run. Tap a phase to inspect loss and LR windows."
    }

    Column(
        modifier = modifier
            .border(1.dp, outlineSubtle, shape)
            .background(
                brush = Brush.verticalGradient(listOf(surfaceColor, lowSurfaceColor)),
                shape = shape
            )
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(
                text = "Observed Memory Dynamics",
                style = MaterialTheme.typography.titleLarge,
                color = MaterialTheme.colorScheme.onSurface
            )
            Text(
                text = summaryLine,
                style = TabularSmallStyle,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(210.dp)
                .pointerInput(phases) {
                    detectTapGestures { offset ->
                        val totalW = size.width.toFloat()
                        val barSpacing = 10f
                        val barW = (totalW - barSpacing * (phases.size + 1)) / phases.size
                        val tappedIdx = ((offset.x - barSpacing) / (barW + barSpacing))
                            .toInt()
                            .coerceIn(0, phases.lastIndex)
                        selectedBarIndex = if (selectedBarIndex == tappedIdx) -1 else tappedIdx
                    }
                }
                .drawWithCache {
                    val barCount = phases.size
                    val totalW = size.width
                    val totalH = size.height
                    val barSpacing = 10f
                    val labelH = 42f
                    val valueH = 30f
                    val chartH = (totalH - labelH - valueH).coerceAtLeast(1f)
                    val barW = ((totalW - barSpacing * (barCount + 1)) / barCount).coerceAtLeast(4f)
                    val dashEffect = PathEffect.dashPathEffect(floatArrayOf(12f, 10f), 0f)
                    val selectionStroke = Stroke(width = 3f)
                    val lowPressure = (minVal + span * 0.2f).coerceAtMost(maxVal)
                    val thresholdY = valueH + chartH * (1f - ((lowPressure - minVal) / span))
                    val barCorner = CornerRadius(8f, 8f)
                    val selCorner = CornerRadius(10f, 10f)
                    val valueLabels = Array(barCount) { i ->
                        phases[i].avgRssMb?.let { formatInt(it) } ?: "N/A"
                    }

                    onDrawBehind {
                        val sel = selectedBarIndex
                        for (i in phases.indices) {
                            val stage = phases[i]
                            val rss = stage.avgRssMb?.toFloat()
                            val frac = if (rss != null) ((rss - minVal) / span).coerceIn(0f, 1f) else 0f
                            val barH = (chartH * frac).coerceAtLeast(6f)
                            val x = barSpacing + i * (barW + barSpacing)
                            val y = valueH + (chartH - barH)
                            val isSelected = i == sel

                            drawRoundRect(
                                color = if (isSelected) stage.barColor else stage.barColor.copy(alpha = 0.72f),
                                topLeft = Offset(x, y),
                                size = Size(barW, barH),
                                cornerRadius = barCorner
                            )

                            if (isSelected) {
                                drawRoundRect(
                                    color = stage.barColor,
                                    topLeft = Offset(x - 2f, y - 2f),
                                    size = Size(barW + 4f, barH + 2f),
                                    cornerRadius = selCorner,
                                    style = selectionStroke
                                )
                            }

                            if (i < phases.lastIndex) {
                                val nextVal = phases[i + 1].avgRssMb?.toFloat()
                                val nextFrac = if (nextVal != null) ((nextVal - minVal) / span).coerceIn(0f, 1f) else 0f
                                val nextH = (chartH * nextFrac).coerceAtLeast(6f)
                                val nextX = barSpacing + (i + 1) * (barW + barSpacing)
                                val startY = y + barH * 0.5f
                                val endY = valueH + (chartH - nextH) + nextH * 0.5f
                                drawLine(
                                    color = connectorColor,
                                    start = Offset(x + barW, startY),
                                    end = Offset(nextX, endY),
                                    strokeWidth = 1.5f,
                                    cap = StrokeCap.Round
                                )
                            }

                            drawIntoCanvas { canvas ->
                                valuePaint.color = onSurfaceArgb
                                valuePaint.alpha = if (isSelected) 255 else 200
                                valuePaint.isFakeBoldText = isSelected
                                canvas.nativeCanvas.drawText(
                                    valueLabels[i],
                                    x + barW * 0.5f,
                                    y - 8f,
                                    valuePaint
                                )

                                labelPaint.color = if (isSelected) primaryArgb else onSurfaceVariantArgb
                                labelPaint.isFakeBoldText = isSelected
                                canvas.nativeCanvas.drawText(
                                    stage.label,
                                    x + barW * 0.5f,
                                    totalH - 6f,
                                    labelPaint
                                )
                            }
                        }

                        if (rssValues.isNotEmpty()) {
                            drawLine(
                                color = semantic.amber.copy(alpha = 0.65f),
                                start = Offset(0f, thresholdY),
                                end = Offset(totalW, thresholdY),
                                strokeWidth = 1.5f,
                                pathEffect = dashEffect
                            )
                        }
                    }
                }
        )

        AnimatedVisibility(
            visible = selectedBarIndex in phases.indices,
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val sel = phases.getOrNull(selectedBarIndex)
            if (sel != null) {
                val base = phases.firstOrNull { it.avgRssMb != null }?.avgRssMb
                val selRss = sel.avgRssMb
                val deltaPct = if (base != null && selRss != null && base > 0.0) {
                    ((selRss - base) / base) * 100.0
                } else {
                    null
                }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(sel.barColor.copy(alpha = 0.12f), RoundedCornerShape(12.dp))
                        .border(0.5.dp, sel.barColor.copy(alpha = 0.25f), RoundedCornerShape(12.dp))
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = "Phase ${sel.label} \u2022 step ${sel.startStep}\u2013${sel.endStep}",
                            style = TabularLabelStyle,
                            color = sel.barColor
                        )
                        if (deltaPct != null) {
                            Text(
                                text = "${formatSigned1(deltaPct)}% vs first phase",
                                style = TabularSmallStyle,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                    Text(
                        text = sel.avgRssMb?.let { "${format1(it)} MB" } ?: "RSS N/A",
                        style = TabularTitleStyle,
                        color = sel.barColor
                    )
                }
            }
        }

        phases.getOrNull(selectedBarIndex)?.let { sel ->
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                PhaseChip(
                    title = "Loss",
                    value = sel.avgLoss?.let { format3(it) } ?: "N/A",
                    color = semantic.loss,
                    modifier = Modifier.weight(1f)
                )
                PhaseChip(
                    title = "PPL",
                    value = sel.avgPpl?.let { format2(it) } ?: "N/A",
                    color = semantic.ppl,
                    modifier = Modifier.weight(1f)
                )
                PhaseChip(
                    title = "LR",
                    value = sel.avgLr?.let { format6(it) } ?: "N/A",
                    color = semantic.lr,
                    modifier = Modifier.weight(1f)
                )
                PhaseChip(
                    title = "Var",
                    value = sel.lossDeltaVariance?.let { format4(it) } ?: "N/A",
                    color = semantic.amber,
                    modifier = Modifier.weight(1f)
                )
            }
        }

        Text(
            text = "LR / Loss Volatility Heatstrip (tap to focus phase)",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(64.dp)
                .pointerInput(phases) {
                    detectTapGestures { offset ->
                        val cellW = (size.width / phases.size).coerceAtLeast(1)
                        val idx = (offset.x / cellW).toInt().coerceIn(0, phases.lastIndex)
                        selectedBarIndex = idx
                    }
                }
                .drawWithCache {
                    val lrVals = phases.mapNotNull { it.avgLr }
                    val varVals = phases.mapNotNull { it.lossDeltaVariance }
                    val minLr = lrVals.minOrNull() ?: 0.0
                    val maxLr = lrVals.maxOrNull() ?: 1.0
                    val minVar = varVals.minOrNull() ?: 0.0
                    val maxVar = varVals.maxOrNull() ?: 1.0
                    val w = size.width / phases.size
                    val h = size.height
                    val cellW = (w - 4f).coerceAtLeast(1f)
                    val cellH = (h * 0.5f - 3f).coerceAtLeast(1f)
                    val topColors = Array(phases.size) { i ->
                        lerp(heatLow, semantic.ppl, normalize(phases[i].avgLr, minLr, maxLr).toFloat())
                    }
                    val bottomColors = Array(phases.size) { i ->
                        lerp(heatLow, semantic.amber, normalize(phases[i].lossDeltaVariance, minVar, maxVar).toFloat())
                    }
                    val cellCorner = CornerRadius(6f, 6f)
                    val selCorner = CornerRadius(8f, 8f)
                    val selStroke = Stroke(width = 2f)

                    onDrawBehind {
                        val sel = selectedBarIndex
                        for (i in phases.indices) {
                            val x = i * w
                            drawRoundRect(
                                color = topColors[i],
                                topLeft = Offset(x + 2f, 2f),
                                size = Size(cellW, cellH),
                                cornerRadius = cellCorner
                            )
                            drawRoundRect(
                                color = bottomColors[i],
                                topLeft = Offset(x + 2f, h * 0.5f + 1f),
                                size = Size(cellW, cellH),
                                cornerRadius = cellCorner
                            )
                            if (i == sel) {
                                drawRoundRect(
                                    color = phases[i].barColor,
                                    topLeft = Offset(x + 1f, 1f),
                                    size = Size((w - 2f).coerceAtLeast(1f), h - 2f),
                                    cornerRadius = selCorner,
                                    style = selStroke
                                )
                            }
                        }
                    }
                }
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            LegendCell(color = semantic.ppl, label = "Higher LR")
            LegendCell(color = semantic.amber, label = "Higher Volatility")
            LegendCell(
                color = phases.getOrNull(selectedBarIndex)?.barColor ?: MaterialTheme.colorScheme.primary,
                label = "Selected"
            )
        }
    }
}

@Composable
private fun LegendCell(color: Color, label: String) {
    Row(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .width(12.dp)
                .height(4.dp)
                .background(color, RoundedCornerShape(2.dp))
        )
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

@Composable
private fun PhaseChip(
    title: String,
    value: String,
    color: Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .background(color.copy(alpha = 0.11f), RoundedCornerShape(10.dp))
            .border(0.5.dp, color.copy(alpha = 0.2f), RoundedCornerShape(10.dp))
            .padding(horizontal = 8.dp, vertical = 6.dp),
        verticalArrangement = Arrangement.spacedBy(1.dp)
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.labelSmall,
            color = color
        )
        Text(
            text = value,
            style = TabularMonoSmallStyle,
            color = color,
            maxLines = 1
        )
    }
}

private fun buildDynamicPhases(
    metrics: List<StepMetric>,
    rssPoints: List<RssPoint>,
    palette: List<Color>
): List<DynamicPhase> {
    val n = max(metrics.size, rssPoints.size)
    if (n < 3) return emptyList()

    val targetWindows = when {
        n >= 180 -> 8
        n >= 120 -> 7
        n >= 60 -> 6
        n >= 30 -> 5
        else -> 4
    }

    val windowSize = ceil(n / targetWindows.toDouble()).toInt().coerceAtLeast(1)
    val phases = mutableListOf<DynamicPhase>()
    var idx = 0
    var phaseIdx = 0
    while (idx < n) {
        val endExclusive = (idx + windowSize).coerceAtMost(n)
        val metricSlice = metrics.subList(idx.coerceAtMost(metrics.size), endExclusive.coerceAtMost(metrics.size))
        val rssSlice = rssPoints.subList(idx.coerceAtMost(rssPoints.size), endExclusive.coerceAtMost(rssPoints.size))
            .map { it.rssMb }
            .filter { it.isFinite() }

        val losses = metricSlice.mapNotNull { it.loss }.filter { it.isFinite() }
        val deltas = losses.zipWithNext { a, b -> b - a }
        val variance = deltas.takeIf { it.size >= 2 }?.let { sampleVariance(it) }

        val startStep = metrics.getOrNull(idx)?.step ?: (idx + 1)
        val endStep = metrics.getOrNull((endExclusive - 1).coerceAtLeast(0))?.step ?: endExclusive

        phases += DynamicPhase(
            index = phaseIdx,
            label = "P${phaseIdx + 1}",
            startStep = startStep,
            endStep = endStep,
            avgRssMb = rssSlice.takeIf { it.isNotEmpty() }?.average(),
            avgLoss = losses.takeIf { it.isNotEmpty() }?.average(),
            avgPpl = metricSlice.mapNotNull { it.ppl }.filter { it.isFinite() }.takeIf { it.isNotEmpty() }?.average(),
            avgLr = metricSlice.mapNotNull { it.lr }.filter { it.isFinite() }.takeIf { it.isNotEmpty() }?.average(),
            lossDeltaVariance = variance,
            barColor = palette[phaseIdx % palette.size]
        )

        idx = endExclusive
        phaseIdx += 1
    }

    return phases
}

private fun sampleVariance(values: List<Double>): Double {
    if (values.size < 2) return 0.0
    val mean = values.average()
    val sum = values.sumOf { v ->
        val d = v - mean
        d * d
    }
    return sum / (values.size - 1).toDouble()
}

private fun normalize(value: Double?, min: Double, max: Double): Double {
    if (value == null || !value.isFinite()) return 0.0
    val span = (max - min).takeIf { it > 1e-12 } ?: return 0.0
    return ((value - min) / span).coerceIn(0.0, 1.0)
}

private fun formatInt(v: Double): String = String.format(Locale.US, "%.0f", v)
private fun format1(v: Double): String = String.format(Locale.US, "%.1f", v)
private fun format2(v: Double): String = String.format(Locale.US, "%.2f", v)
private fun format3(v: Double): String = String.format(Locale.US, "%.3f", v)
private fun format4(v: Double): String = String.format(Locale.US, "%.4f", v)
private fun format6(v: Double): String = String.format(Locale.US, "%.6f", v)
private fun formatSigned1(v: Double): String = if (v >= 0.0) "+${format1(v)}" else format1(v)
