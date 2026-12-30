// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Split Session sub-tabs (Overview, Charts, Timeline, Logs), replaced Canvas progress ring with drawWithCache + phase-deferred animation, added tabular hero summary strip and recent events preview, and migrated to LocalSemanticColors.

package dev.localtune.app.ui

import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ShowChart
import androidx.compose.material.icons.rounded.Terminal
import androidx.compose.material.icons.rounded.Timeline
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.localtune.app.model.RunEvent
import dev.localtune.app.model.RunSnapshot
import dev.localtune.app.model.RunStatus
import dev.localtune.app.model.SessionSubTab
import dev.localtune.app.ui.components.InteractiveMetricLineChart
import dev.localtune.app.ui.components.MetricCard
import dev.localtune.app.ui.components.StatusPill
import dev.localtune.app.ui.components.TerminalLogView
import dev.localtune.app.ui.theme.LocalSemanticColors
import dev.localtune.app.ui.theme.TabularBodyStyle
import dev.localtune.app.ui.theme.TabularDisplayStyle
import dev.localtune.app.ui.theme.TabularLabelStyle
import dev.localtune.app.ui.theme.TabularSmallStyle
import kotlinx.coroutines.delay

@Composable
internal fun SessionOverviewSubTab(
    snapshot: RunSnapshot,
    onOpenSubTab: (SessionSubTab) -> Unit
) {
    val semantic = LocalSemanticColors.current
    val metrics = snapshot.metrics
    val last = metrics.lastOrNull()
    val prev = metrics.dropLast(1).lastOrNull()

    val lossSeries = remember(metrics) { metrics.mapNotNull { it.loss } }
    val pplSeries = remember(metrics) { metrics.mapNotNull { it.ppl } }
    val lrSeries = remember(metrics) { metrics.mapNotNull { it.lr } }
    val rssSeries = remember(snapshot.rssPoints) { snapshot.rssPoints.map { it.rssMb } }
    val recentEvents = remember(snapshot.events) { snapshot.events.takeLast(5).reversed() }

    var pulse by remember(snapshot.runId) { mutableStateOf(false) }
    var seenStep by remember(snapshot.runId) { mutableIntStateOf(-1) }

    LaunchedEffect(last?.step) {
        val step = last?.step ?: return@LaunchedEffect
        if (step != seenStep) {
            seenStep = step
            pulse = true
            delay(650)
            pulse = false
        }
    }

    val total = snapshot.summary.totalSteps ?: last?.totalSteps
    val stepText = when {
        total != null && last != null -> "Step ${last.step} / $total"
        last != null -> "Step ${last.step}"
        else -> "No steps"
    }
    val progress = if (total != null && total > 0 && last != null) {
        (last.step.toFloat() / total.toFloat()).coerceIn(0f, 1f)
    } else {
        0f
    }
    val pctText = if (total != null && total > 0 && last != null) {
        "${(progress * 100f).toInt()}%"
    } else {
        "N/A"
    }

    val lossDelta = deltaInfo(last?.loss, prev?.loss, lowerIsBetter = true, semantic = semantic)
    val pplDelta = deltaInfo(last?.ppl, prev?.ppl, lowerIsBetter = true, semantic = semantic)
    val lrDelta = deltaInfo(last?.lr, prev?.lr, lowerIsBetter = false, semantic = semantic)

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "session_hero", contentType = "hero_card") {
            SessionHeroCard(
                snapshot = snapshot,
                stepText = stepText,
                progress = progress,
                pctText = pctText,
                parsedSteps = metrics.size
            )
        }

        item(key = "session_metrics", contentType = "metric_grid") {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                MetricRowPair(
                    left = { m ->
                        MetricCard(
                            label = "Loss",
                            value = last?.loss?.let(::format3) ?: "N/A",
                            deltaText = lossDelta?.text,
                            deltaTint = lossDelta?.tint ?: semantic.loss,
                            accent = semantic.loss,
                            modifier = m,
                            isLiveHighlight = pulse,
                            sparklineValues = lossSeries.takeLast(30)
                        )
                    },
                    right = { m ->
                        MetricCard(
                            label = "PPL",
                            value = last?.ppl?.let(::format2) ?: "N/A",
                            deltaText = pplDelta?.text,
                            deltaTint = pplDelta?.tint ?: semantic.ppl,
                            accent = semantic.ppl,
                            modifier = m,
                            isLiveHighlight = pulse,
                            sparklineValues = pplSeries.takeLast(30)
                        )
                    }
                )
                MetricRowPair(
                    left = { m ->
                        MetricCard(
                            label = "LR",
                            value = last?.lr?.let(::format6) ?: "N/A",
                            deltaText = lrDelta?.text,
                            deltaTint = lrDelta?.tint ?: semantic.lr,
                            accent = semantic.lr,
                            modifier = m,
                            isLiveHighlight = pulse,
                            sparklineValues = lrSeries.takeLast(30)
                        )
                    },
                    right = { m ->
                        MetricCard(
                            label = "Peak RSS",
                            value = snapshot.summary.maxTrainRssMb?.let { "${format1(it)} MB" }
                                ?: rssSeries.maxOrNull()?.let { "${format1(it)} MB" }
                                ?: "N/A",
                            accent = semantic.rss,
                            modifier = m,
                            isLiveHighlight = pulse,
                            sparklineValues = rssSeries.takeLast(30)
                        )
                    }
                )
            }
        }

        item(key = "session_loss_preview", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Loss Trend",
                subtitle = "Drag to pan, tap to inspect, double-tap to zoom",
                values = lossSeries,
                color = semantic.loss,
                valueFormatter = ::format3
            )
        }

        item(key = "session_shortcuts", contentType = "action_strip") {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                QuickJumpPill(
                    label = "Charts",
                    icon = Icons.Rounded.ShowChart,
                    onClick = { onOpenSubTab(SessionSubTab.CHARTS) },
                    modifier = Modifier.weight(1f)
                )
                QuickJumpPill(
                    label = "Timeline",
                    icon = Icons.Rounded.Timeline,
                    onClick = { onOpenSubTab(SessionSubTab.TIMELINE) },
                    modifier = Modifier.weight(1f)
                )
                QuickJumpPill(
                    label = "Logs",
                    icon = Icons.Rounded.Terminal,
                    onClick = { onOpenSubTab(SessionSubTab.LOGS) },
                    modifier = Modifier.weight(1f)
                )
            }
        }

        item(key = "session_recent_events", contentType = "timeline_preview") {
            RecentEventsCard(
                events = recentEvents,
                totalEvents = snapshot.events.size,
                onViewAll = { onOpenSubTab(SessionSubTab.TIMELINE) }
            )
        }
    }
}

@Composable
private fun SessionHeroCard(
    snapshot: RunSnapshot,
    stepText: String,
    progress: Float,
    pctText: String,
    parsedSteps: Int
) {
    // Keep as State<Float> so arc animation executes strictly in Draw phase.
    val animatedProgressState = animateFloatAsState(
        targetValue = progress.coerceIn(0f, 1f),
        animationSpec = tween(durationMillis = 520, easing = FastOutSlowInEasing),
        label = "sessionProgress"
    )

    val primaryColor = MaterialTheme.colorScheme.primary
    val secondaryColor = MaterialTheme.colorScheme.secondary
    val trackColor = MaterialTheme.colorScheme.surfaceContainerHighest
    val ringHaloColor = primaryColor.copy(alpha = 0.14f)
    val shape = RoundedCornerShape(22.dp)

    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = shape,
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(
                    Brush.verticalGradient(
                        listOf(
                            primaryColor.copy(alpha = 0.06f),
                            MaterialTheme.colorScheme.surface
                        )
                    )
                )
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top
            ) {
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .padding(end = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        text = snapshot.runName,
                        style = MaterialTheme.typography.headlineSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = "${if (snapshot.status == RunStatus.RUNNING) "Local file polling" else "Local snapshot"} \u2022 Updated ${formatTime(snapshot.updatedAtMs)}",
                        style = TabularSmallStyle,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                StatusPill(snapshot.status)
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp),
                contentAlignment = Alignment.Center
            ) {
                Box(
                    modifier = Modifier
                        .size(132.dp)
                        .drawWithCache {
                            val strokePx = 11.dp.toPx()
                            val inset = strokePx * 0.5f + 2.dp.toPx()
                            val arcSize = Size(
                                (size.width - inset * 2f).coerceAtLeast(1f),
                                (size.height - inset * 2f).coerceAtLeast(1f)
                            )
                            val topLeft = Offset(inset, inset)
                            val ringStroke = Stroke(width = strokePx, cap = StrokeCap.Round)
                            val haloStroke = Stroke(width = 1.dp.toPx())
                            val center = Offset(size.width * 0.5f, size.height * 0.5f)
                            val haloRadius = (size.minDimension * 0.5f - 1.dp.toPx()).coerceAtLeast(1f)
                            val sweepBrush = Brush.sweepGradient(
                                colors = listOf(
                                    primaryColor,
                                    secondaryColor,
                                    primaryColor.copy(alpha = 0.85f)
                                ),
                                center = center
                            )

                            onDrawBehind {
                                drawCircle(
                                    color = ringHaloColor,
                                    radius = haloRadius,
                                    center = center,
                                    style = haloStroke
                                )
                                drawArc(
                                    color = trackColor,
                                    startAngle = -90f,
                                    sweepAngle = 360f,
                                    useCenter = false,
                                    topLeft = topLeft,
                                    size = arcSize,
                                    style = ringStroke
                                )
                                val sweep = animatedProgressState.value * 360f
                                if (sweep > 0.5f) {
                                    rotate(degrees = -90f, pivot = center) {
                                        drawArc(
                                            brush = sweepBrush,
                                            startAngle = 0f,
                                            sweepAngle = sweep,
                                            useCenter = false,
                                            topLeft = topLeft,
                                            size = arcSize,
                                            style = ringStroke
                                        )
                                    }
                                }
                            }
                        },
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            text = pctText,
                            style = TabularDisplayStyle,
                            color = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            text = stepText,
                            style = TabularSmallStyle,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1
                        )
                    }
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                HeroStatColumn(
                    label = "Steps Parsed",
                    value = parsedSteps.toString(),
                    modifier = Modifier.weight(1f)
                )
                HeroStatColumn(
                    label = "Tokens",
                    value = formatCompactCount(snapshot.summary.totalTokens),
                    modifier = Modifier.weight(1f)
                )
                HeroStatColumn(
                    label = "Final EMA",
                    value = snapshot.summary.finalEmaLoss?.let(::format4) ?: "N/A",
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }
}

@Composable
private fun HeroStatColumn(
    label: String,
    value: String,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1
        )
        Text(
            text = value,
            style = TabularBodyStyle,
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 1
        )
    }
}

@Composable
private fun QuickJumpPill(
    label: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val shape = RoundedCornerShape(12.dp)
    TextButton(
        onClick = onClick,
        shape = shape,
        modifier = modifier
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
            .background(MaterialTheme.colorScheme.surface, shape)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(16.dp)
        )
        Spacer(Modifier.width(5.dp))
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 1
        )
    }
}

@Composable
private fun RecentEventsCard(
    events: List<RunEvent>,
    totalEvents: Int,
    onViewAll: () -> Unit
) {
    val semantic = LocalSemanticColors.current
    val shape = RoundedCornerShape(18.dp)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
            .background(MaterialTheme.colorScheme.surface, shape)
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Recent Events",
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = totalEvents.toString(),
                    style = TabularLabelStyle,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier
                        .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(6.dp))
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                )
            }
            if (totalEvents > 0) {
                TextButton(onClick = onViewAll) {
                    Text("View all")
                }
            }
        }

        if (events.isEmpty()) {
            Text(
                text = "No events parsed yet.",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        } else {
            events.forEachIndexed { idx, event ->
                val color = eventTypeColor(event.type, semantic)
                TimelineRow(
                    event = event,
                    color = color,
                    isLast = idx == events.lastIndex,
                    maxLines = 2
                )
            }
        }
    }
}

@Composable
internal fun SessionChartsSubTab(snapshot: RunSnapshot) {
    val semantic = LocalSemanticColors.current
    val metrics = snapshot.metrics

    val lossSeries = remember(metrics) { metrics.mapNotNull { it.loss } }
    val pplSeries = remember(metrics) { metrics.mapNotNull { it.ppl } }
    val lrSeries = remember(metrics) { metrics.mapNotNull { it.lr } }
    val rssSeries = remember(snapshot.rssPoints) { snapshot.rssPoints.map { it.rssMb } }
    val lossVarianceSeries = remember(lossSeries) { rollingLossDeltaVariance(lossSeries, window = 10) }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "chart_loss", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Loss",
                subtitle = "Drag to pan, tap to inspect, double-tap to zoom/reset",
                values = lossSeries,
                color = semantic.loss,
                valueFormatter = ::format3
            )
        }

        item(key = "chart_variance", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Loss Delta Variance",
                subtitle = "Rolling stability indicator across recent steps",
                values = lossVarianceSeries,
                color = semantic.amber,
                seriesLabel = "Variance",
                valueFormatter = ::format4
            )
        }

        item(key = "chart_ppl", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Perplexity",
                subtitle = "Lower indicates lower uncertainty on observed batches",
                values = pplSeries,
                color = semantic.ppl,
                valueFormatter = ::format2
            )
        }

        item(key = "chart_lr", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Learning Rate",
                subtitle = "Observed optimizer schedule",
                values = lrSeries,
                color = semantic.lr,
                valueFormatter = ::format6
            )
        }

        item(key = "chart_rss", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Observed RSS (MB)",
                subtitle = "Parsed resident set size samples",
                values = rssSeries,
                color = semantic.rss,
                valueFormatter = ::format1
            )
        }
    }
}

@Composable
internal fun SessionTimelineSubTab(snapshot: RunSnapshot) {
    val semantic = LocalSemanticColors.current
    val events = remember(snapshot.events) { snapshot.events.reversed() }

    if (events.isEmpty()) {
        CenteredEmptyState(message = "No lifecycle events parsed from train.log yet.")
        return
    }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        item(key = "timeline_header", contentType = "section_header") {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 4.dp, vertical = 2.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Event Timeline",
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Text(
                    text = "${events.size} events",
                    style = TabularLabelStyle,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier
                        .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(8.dp))
                        .padding(horizontal = 8.dp, vertical = 3.dp)
                )
            }
        }

        itemsIndexed(
            items = events,
            key = { _, event -> event.id },
            contentType = { _, event -> event.type.name }
        ) { idx, event ->
            val color = eventTypeColor(event.type, semantic)
            val shape = RoundedCornerShape(14.dp)
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
                    .background(MaterialTheme.colorScheme.surface, shape)
                    .padding(horizontal = 12.dp, vertical = 10.dp)
            ) {
                TimelineRow(
                    event = event,
                    color = color,
                    isLast = idx == events.lastIndex,
                    maxLines = 4
                )
            }
        }
    }
}

@Composable
private fun TimelineRow(
    event: RunEvent,
    color: androidx.compose.ui.graphics.Color,
    isLast: Boolean,
    maxLines: Int
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
        verticalAlignment = Alignment.Top
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier
                .width(12.dp)
                .padding(top = 4.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(9.dp)
                    .clip(CircleShape)
                    .background(color)
            )
            if (!isLast) {
                Spacer(Modifier.height(4.dp))
                Box(
                    modifier = Modifier
                        .width(2.dp)
                        .height(22.dp)
                        .background(color.copy(alpha = 0.28f), RoundedCornerShape(1.dp))
                )
            }
        }

        Column(
            verticalArrangement = Arrangement.spacedBy(4.dp),
            modifier = Modifier.weight(1f)
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                BadgePill(text = event.type.name, color = color)
                if (event.step != null) {
                    Text(
                        text = "step ${event.step}",
                        style = TabularLabelStyle,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            Text(
                text = event.message,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = maxLines,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
internal fun SessionLogsSubTab(snapshot: RunSnapshot) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .padding(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 12.dp)
    ) {
        TerminalLogView(logs = snapshot.logTail, modifier = Modifier.fillMaxSize())
    }
}
