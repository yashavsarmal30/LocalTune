// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 LocalTune Contributors

package dev.localtune.app.ui.components

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * Geometric LocalTune emblem matching ic_launcher_foreground.xml (108x108 normalized coordinates),
 * rendered via drawWithCache inside a tonal container with zero bitmap or Canvas node overhead.
 */
@Composable
fun LocalTuneMark(
    modifier: Modifier = Modifier,
    size: Dp = 36.dp,
    containerColor: Color = MaterialTheme.colorScheme.primaryContainer,
    borderColor: Color = MaterialTheme.colorScheme.primary.copy(alpha = 0.28f),
    ringColor: Color = MaterialTheme.colorScheme.primary.copy(alpha = 0.28f),
    forkColor: Color = MaterialTheme.colorScheme.onPrimaryContainer,
    pulseColor: Color = MaterialTheme.colorScheme.primary
) {
    val corner = RoundedCornerShape(size * 0.28f)
    Box(
        modifier = modifier
            .size(size)
            .clip(corner)
            .background(containerColor)
            .border(1.dp, borderColor, corner)
            .drawWithCache {
                val scale = this.size.minDimension / 108f
                val forkPath = Path().apply {
                    moveTo(43f * scale, 30f * scale)
                    lineTo(43f * scale, 48f * scale)
                    cubicTo(
                        43f * scale, 56f * scale,
                        47.9f * scale, 61f * scale,
                        54f * scale, 61f * scale
                    )
                    cubicTo(
                        60.1f * scale, 61f * scale,
                        65f * scale, 56f * scale,
                        65f * scale, 48f * scale
                    )
                    lineTo(65f * scale, 30f * scale)
                    moveTo(54f * scale, 61f * scale)
                    lineTo(54f * scale, 78f * scale)
                }
                val wavePath = Path().apply {
                    moveTo(31f * scale, 47f * scale)
                    lineTo(45f * scale, 47f * scale)
                    lineTo(49.5f * scale, 38f * scale)
                    lineTo(58.5f * scale, 54f * scale)
                    lineTo(63f * scale, 47f * scale)
                    lineTo(77f * scale, 47f * scale)
                }
                val forkStroke = Stroke(
                    width = 6.4f * scale,
                    cap = StrokeCap.Round,
                    join = StrokeJoin.Round
                )
                val waveStroke = Stroke(
                    width = 4.2f * scale,
                    cap = StrokeCap.Round,
                    join = StrokeJoin.Round
                )
                val ringStroke = Stroke(width = 2.8f * scale)
                val center = Offset(this.size.width / 2f, this.size.height / 2f)
                val ringRadius = 38f * scale
                val nodeCenter = Offset(54f * scale, 79f * scale)
                val nodeRadius = 4.6f * scale

                onDrawBehind {
                    drawCircle(
                        color = ringColor,
                        radius = ringRadius,
                        center = center,
                        style = ringStroke
                    )
                    drawPath(path = forkPath, color = forkColor, style = forkStroke)
                    drawPath(path = wavePath, color = pulseColor, style = waveStroke)
                    drawCircle(color = pulseColor, radius = nodeRadius, center = nodeCenter)
                }
            }
    )
}

@Composable
fun OfflineBadge(modifier: Modifier = Modifier) {
    val bgColor = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.72f)
    val fgColor = MaterialTheme.colorScheme.onSecondaryContainer
    val borderColor = MaterialTheme.colorScheme.secondary.copy(alpha = 0.25f)

    Row(
        modifier = modifier
            .semantics(mergeDescendants = true) {
                contentDescription = "Offline mode: no network access"
            }
            .clip(RoundedCornerShape(50))
            .background(bgColor)
            .border(1.dp, borderColor, RoundedCornerShape(50))
            .padding(horizontal = 8.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Icon(
            imageVector = Icons.Rounded.Lock,
            contentDescription = null,
            tint = fgColor,
            modifier = Modifier.size(11.dp)
        )
        Text(
            text = "OFFLINE",
            style = MaterialTheme.typography.labelSmall,
            color = fgColor,
            maxLines = 1
        )
    }
}

/**
 * Compact tonal capsule segmented bar for 2-5 static sub-tabs.
 * Uses a standard Row (never LazyRow) to avoid virtualization overhead for small bounded sets.
 */
@Composable
fun <T> SegmentedPillBar(
    options: List<T>,
    selectedOption: T,
    labelProvider: (T) -> String,
    onSelect: (T) -> Unit,
    modifier: Modifier = Modifier
) {
    val trackShape = RoundedCornerShape(14.dp)
    val pillShape = RoundedCornerShape(10.dp)

    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(trackShape)
            .background(MaterialTheme.colorScheme.surfaceContainerHigh)
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, trackShape)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        options.forEach { option ->
            val isSelected = option == selectedOption
            val alphaState = animateFloatAsState(
                targetValue = if (isSelected) 1f else 0f,
                animationSpec = tween(durationMillis = 180, easing = FastOutSlowInEasing),
                label = "pillSelection"
            )
            val activeSurface = MaterialTheme.colorScheme.surface
            val activeBorder = MaterialTheme.colorScheme.outline.copy(alpha = 0.55f)
            val textColor = if (isSelected) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .heightIn(min = 36.dp)
                    .clip(pillShape)
                    .semantics {
                        selected = isSelected
                    }
                    .clickable(role = Role.Tab) { onSelect(option) }
                    .graphicsLayer {
                        val s = 0.985f + (0.015f * alphaState.value)
                        scaleX = s
                        scaleY = s
                    }
                    .drawWithCache {
                        val corner = 10.dp.toPx()
                        val strokeW = 1.dp.toPx()
                        onDrawBehind {
                            val a = alphaState.value
                            if (a > 0.01f) {
                                drawRoundRect(
                                    color = activeSurface.copy(alpha = a),
                                    cornerRadius = androidx.compose.ui.geometry.CornerRadius(corner, corner)
                                )
                                drawRoundRect(
                                    color = activeBorder.copy(alpha = a * activeBorder.alpha),
                                    cornerRadius = androidx.compose.ui.geometry.CornerRadius(corner, corner),
                                    style = Stroke(width = strokeW)
                                )
                            }
                        }
                    }
                    .padding(horizontal = 6.dp, vertical = 6.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = labelProvider(option),
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium,
                    color = textColor,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}
