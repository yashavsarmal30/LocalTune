// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Replaced Canvas with drawWithCache, added tabular numerals, and guarded non-finite values.

package dev.localtune.app.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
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
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import dev.localtune.app.ui.theme.TabularSmallStyle
import dev.localtune.app.ui.theme.TabularTitleStyle
import java.util.Locale
import kotlin.math.max

@Composable
fun MetricLineChart(
    title: String,
    subtitle: String,
    values: List<Double>,
    color: Color,
    modifier: Modifier = Modifier,
    valueFormatter: (Double) -> String = { String.format(Locale.US, "%.3f", it) }
) {
    val cleanValues = remember(values) { values.filter { it.isFinite() } }
    val gridColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.25f)
    val outlineSubtle = MaterialTheme.colorScheme.outlineVariant
    val shape = RoundedCornerShape(18.dp)

    Column(
        modifier = modifier
            .border(1.dp, outlineSubtle, shape)
            .background(
                brush = Brush.verticalGradient(
                    listOf(
                        color.copy(alpha = 0.06f),
                        MaterialTheme.colorScheme.surface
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
            Column(verticalArrangement = Arrangement.spacedBy(2.dp), modifier = Modifier.weight(1f)) {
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
            Text(
                text = cleanValues.lastOrNull()?.let(valueFormatter) ?: "N/A",
                style = TabularTitleStyle,
                color = color,
                textAlign = TextAlign.End
            )
        }

        if (cleanValues.isEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(140.dp)
                    .background(color.copy(alpha = 0.05f), RoundedCornerShape(12.dp)),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "No finite samples",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        } else {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(176.dp)
                    .drawWithCache {
                        val maxValue = cleanValues.maxOrNull() ?: 1.0
                        val minValue = cleanValues.minOrNull() ?: 0.0
                        val range = max(1e-9, maxValue - minValue)

                        val leftPad = 10f
                        val rightPad = 10f
                        val topPad = 12f
                        val bottomPad = 18f
                        val chartWidth = (size.width - leftPad - rightPad).coerceAtLeast(1f)
                        val chartHeight = (size.height - topPad - bottomPad).coerceAtLeast(1f)
                        val lastIndex = cleanValues.lastIndex

                        val linePath = Path()
                        val fillPath = Path()
                        var lastX = leftPad
                        var lastY = topPad + chartHeight * 0.5f

                        for (i in cleanValues.indices) {
                            val x = leftPad + if (lastIndex == 0) {
                                chartWidth * 0.5f
                            } else {
                                chartWidth * i / lastIndex.toFloat()
                            }
                            val norm = ((cleanValues[i] - minValue) / range).toFloat()
                            val y = topPad + chartHeight * (1f - norm)
                            if (i == 0) {
                                linePath.moveTo(x, y)
                                fillPath.moveTo(x, topPad + chartHeight)
                                fillPath.lineTo(x, y)
                            } else {
                                linePath.lineTo(x, y)
                                fillPath.lineTo(x, y)
                            }
                            lastX = x
                            lastY = y
                        }
                        fillPath.lineTo(lastX, topPad + chartHeight)
                        fillPath.close()

                        val fillBrush = Brush.verticalGradient(
                            colors = listOf(color.copy(alpha = 0.24f), Color.Transparent),
                            startY = topPad,
                            endY = topPad + chartHeight
                        )
                        val lineStroke = Stroke(width = 3.2f, cap = StrokeCap.Round)
                        val lastCenter = Offset(lastX, lastY)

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
                            if (cleanValues.size >= 2) {
                                drawPath(path = fillPath, brush = fillBrush)
                                drawPath(path = linePath, color = color, style = lineStroke)
                            }
                            drawCircle(color = color, radius = 5f, center = lastCenter)
                            drawRect(
                                color = color.copy(alpha = 0.05f),
                                topLeft = Offset(0f, topPad + chartHeight),
                                size = Size(size.width, bottomPad)
                            )
                        }
                    }
            )
        }

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(
                text = if (cleanValues.isNotEmpty()) "Start ${valueFormatter(cleanValues.first())}" else "No data",
                style = TabularSmallStyle,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Text(
                text = "Points ${cleanValues.size}",
                style = TabularSmallStyle,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
    }
}
