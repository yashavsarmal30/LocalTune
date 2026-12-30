// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Upgraded with top accent hairline, tabular numerals, tonal delta pill, drawWithCache sparkline (zero Canvas node), and phase-deferred graphicsLayer highlight animation.

package dev.localtune.app.ui.components

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.localtune.app.ui.theme.TabularLabelStyle
import dev.localtune.app.ui.theme.TabularTitleStyle
import kotlin.math.max

@Composable
fun MetricCard(
    label: String,
    value: String,
    accent: Color,
    modifier: Modifier = Modifier,
    deltaText: String? = null,
    deltaTint: Color = accent,
    isLiveHighlight: Boolean = false,
    sparklineValues: List<Double> = emptyList()
) {
    // Kept as State<Float> (not delegated) so highlight animation never recomposes card content.
    val highlightState = animateFloatAsState(
        targetValue = if (isLiveHighlight) 1f else 0f,
        animationSpec = tween(durationMillis = 320, easing = FastOutSlowInEasing),
        label = "metricHighlight"
    )

    val cleanSparkline = remember(sparklineValues) {
        sparklineValues.filter { it.isFinite() }
    }

    val shape = RoundedCornerShape(16.dp)
    val surfaceColor = MaterialTheme.colorScheme.surface
    val subtleBorderColor = MaterialTheme.colorScheme.outlineVariant

    Column(
        modifier = modifier
            .graphicsLayer {
                val scale = 1f + (0.012f * highlightState.value)
                scaleX = scale
                scaleY = scale
            }
            .clip(shape)
            .drawWithCache {
                val cornerPx = 16.dp.toPx()
                val strokePx = 1.dp.toPx()
                val accentBarH = 3.dp.toPx()
                val corner = CornerRadius(cornerPx, cornerPx)
                val accentBrush = Brush.horizontalGradient(
                    colors = listOf(accent.copy(alpha = 0.85f), accent.copy(alpha = 0.25f))
                )
                val baseWash = Brush.verticalGradient(
                    colors = listOf(accent.copy(alpha = 0.05f), surfaceColor)
                )

                onDrawBehind {
                    val h = highlightState.value
                    drawRect(brush = baseWash)
                    if (h > 0.01f) {
                        drawRect(color = accent.copy(alpha = 0.07f * h))
                    }
                    drawRect(
                        brush = accentBrush,
                        topLeft = Offset.Zero,
                        size = Size(size.width, accentBarH)
                    )
                    drawRoundRect(
                        color = if (h > 0.01f) accent.copy(alpha = 0.25f + 0.35f * h) else subtleBorderColor,
                        cornerRadius = corner,
                        style = Stroke(width = strokePx)
                    )
                }
            }
            .heightIn(min = 112.dp)
            .padding(start = 14.dp, end = 14.dp, top = 13.dp, bottom = 12.dp),
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge,
            color = accent,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        Text(
            text = value,
            style = TabularTitleStyle,
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        if (!deltaText.isNullOrBlank()) {
            Text(
                text = deltaText,
                style = TabularLabelStyle,
                color = deltaTint,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier
                    .background(deltaTint.copy(alpha = 0.12f), RoundedCornerShape(6.dp))
                    .border(0.5.dp, deltaTint.copy(alpha = 0.22f), RoundedCornerShape(6.dp))
                    .padding(horizontal = 6.dp, vertical = 2.dp)
            )
        } else {
            Spacer(modifier = Modifier.height(18.dp))
        }

        if (cleanSparkline.size >= 3) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 2.dp)
                    .height(28.dp)
                    .drawWithCache {
                        val maxV = cleanSparkline.maxOrNull() ?: 1.0
                        val minV = cleanSparkline.minOrNull() ?: 0.0
                        val range = max(1e-9, maxV - minV)
                        val w = size.width
                        val h = size.height
                        val padY = 3f
                        val plotH = (h - padY * 2f).coerceAtLeast(1f)
                        val denom = (cleanSparkline.size - 1).toFloat()

                        val linePath = Path()
                        val fillPath = Path()

                        var prevX = 0f
                        var prevY = 0f
                        for (i in cleanSparkline.indices) {
                            val x = w * i / denom
                            val norm = ((cleanSparkline[i] - minV) / range).toFloat()
                            val y = padY + plotH * (1f - norm)
                            if (i == 0) {
                                linePath.moveTo(x, y)
                                fillPath.moveTo(x, h)
                                fillPath.lineTo(x, y)
                            } else {
                                val cpX = (prevX + x) * 0.5f
                                linePath.cubicTo(cpX, prevY, cpX, y, x, y)
                                fillPath.cubicTo(cpX, prevY, cpX, y, x, y)
                            }
                            prevX = x
                            prevY = y
                        }
                        fillPath.lineTo(prevX, h)
                        fillPath.close()

                        val fillBrush = Brush.verticalGradient(
                            colors = listOf(accent.copy(alpha = 0.22f), Color.Transparent),
                            startY = 0f,
                            endY = h
                        )
                        val lineStroke = Stroke(width = 2.2f, cap = StrokeCap.Round)
                        val endCenter = Offset(prevX, prevY)

                        onDrawBehind {
                            drawPath(path = fillPath, brush = fillBrush)
                            drawPath(path = linePath, color = accent.copy(alpha = 0.88f), style = lineStroke)
                            drawCircle(color = accent, radius = 3.4f, center = endCenter)
                        }
                    }
            )
        }
    }
}
