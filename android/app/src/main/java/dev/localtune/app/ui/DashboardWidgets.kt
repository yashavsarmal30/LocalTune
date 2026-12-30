// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Extracted shared tonal cards, badges, empty states, tabular formatters, and theme-aware semantic color helpers from DashboardScreen.kt.

package dev.localtune.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.localtune.app.model.EventType
import dev.localtune.app.model.StepMetric
import dev.localtune.app.ui.components.LocalTuneMark
import dev.localtune.app.ui.components.OfflineBadge
import dev.localtune.app.ui.theme.SemanticColors
import dev.localtune.app.ui.theme.TabularBodyStyle
import dev.localtune.app.ui.theme.TabularMonoSmallStyle
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

private val dateFormatThreadLocal = object : ThreadLocal<SimpleDateFormat>() {
    override fun initialValue(): SimpleDateFormat {
        return SimpleDateFormat("MM-dd HH:mm:ss", Locale.getDefault())
    }
}

internal data class DeltaDisplay(
    val text: String,
    val tint: Color
)

@Composable
internal fun SectionCard(
    title: String,
    body: String,
    modifier: Modifier = Modifier,
    leadingIcon: ImageVector? = null,
    leadingTint: Color = MaterialTheme.colorScheme.primary,
    trailing: @Composable (() -> Unit)? = null,
    content: @Composable (() -> Unit)? = null
) {
    val shape = RoundedCornerShape(18.dp)
    Card(
        modifier = modifier
            .fillMaxWidth()
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = shape
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (leadingIcon != null) {
                    Box(
                        modifier = Modifier
                            .size(34.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(leadingTint.copy(alpha = 0.12f))
                            .border(1.dp, leadingTint.copy(alpha = 0.22f), RoundedCornerShape(10.dp)),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = leadingIcon,
                            contentDescription = null,
                            tint = leadingTint,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                }
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.weight(1f)
                )
                if (trailing != null) {
                    trailing()
                }
            }
            Text(
                text = body,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            if (content != null) {
                content()
            }
        }
    }
}

@Composable
internal fun EmptyStateCard(
    title: String,
    message: String,
    modifier: Modifier = Modifier,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null
) {
    SectionCard(
        title = title,
        body = message,
        modifier = modifier
    ) {
        if (actionLabel != null && onAction != null) {
            Button(onClick = onAction, modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                Text(actionLabel, modifier = Modifier.padding(start = 8.dp))
            }
        }
    }
}

@Composable
internal fun SessionEmptyState(
    title: String,
    message: String,
    onPickDirectory: () -> Unit,
    onOpenPrivacy: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(20.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        val shape = RoundedCornerShape(24.dp)
        Card(
            modifier = Modifier
                .fillMaxWidth()
                .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            shape = shape
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 22.dp, vertical = 26.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                LocalTuneMark(size = 56.dp)
                OfflineBadge()
                Text(
                    text = title,
                    style = MaterialTheme.typography.headlineSmall,
                    color = MaterialTheme.colorScheme.onSurface,
                    textAlign = TextAlign.Center
                )
                Text(
                    text = message,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                Spacer(Modifier.height(4.dp))
                Button(
                    onClick = onPickDirectory,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                    Text("Open Local Run Folder", modifier = Modifier.padding(start = 8.dp))
                }
                OutlinedButton(
                    onClick = onOpenPrivacy,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Rounded.Lock, contentDescription = null, modifier = Modifier.size(18.dp))
                    Text("Review Privacy & Legal", modifier = Modifier.padding(start = 8.dp))
                }
            }
        }
    }
}

@Composable
internal fun CenteredEmptyState(
    message: String,
    modifier: Modifier = Modifier,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        val shape = RoundedCornerShape(20.dp)
        Card(
            modifier = Modifier
                .fillMaxWidth()
                .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            shape = shape
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 22.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                LocalTuneMark(size = 42.dp)
                Text(
                    text = message,
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                if (actionLabel != null && onAction != null) {
                    Button(onClick = onAction) {
                        Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                        Text(actionLabel, modifier = Modifier.padding(start = 8.dp))
                    }
                }
            }
        }
    }
}

@Composable
internal fun KeyValueRow(
    label: String,
    value: String,
    monospace: Boolean = false
) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        Text(
            text = value,
            style = if (monospace) TabularMonoSmallStyle else TabularBodyStyle,
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
internal fun BadgePill(
    text: String,
    color: Color,
    modifier: Modifier = Modifier
) {
    val shape = RoundedCornerShape(7.dp)
    Text(
        text = text,
        style = MaterialTheme.typography.labelSmall,
        color = color,
        maxLines = 1,
        modifier = modifier
            .clip(shape)
            .background(color.copy(alpha = 0.13f))
            .border(0.5.dp, color.copy(alpha = 0.28f), shape)
            .padding(horizontal = 7.dp, vertical = 3.dp)
    )
}

@Composable
internal fun MetricRowPair(
    left: @Composable (Modifier) -> Unit,
    right: @Composable (Modifier) -> Unit,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        left(Modifier.weight(1f))
        right(Modifier.weight(1f))
    }
}

internal fun eventTypeColor(type: EventType, semantic: SemanticColors): Color = when (type) {
    EventType.INFO -> semantic.success
    EventType.EVAL -> semantic.ppl
    EventType.CHECKPOINT -> semantic.amber
    EventType.CLEANUP -> semantic.neutral
    EventType.RSS -> semantic.rss
    EventType.ENERGY -> semantic.compare
    EventType.WARNING -> semantic.amber
    EventType.ERROR -> semantic.loss
}

internal fun formatTime(ms: Long): String {
    if (ms <= 0L) return "N/A"
    return dateFormatThreadLocal.get()?.format(Date(ms)) ?: "N/A"
}

internal fun format1(v: Double): String = String.format(Locale.US, "%.1f", v)
internal fun format2(v: Double): String = String.format(Locale.US, "%.2f", v)
internal fun format3(v: Double): String = String.format(Locale.US, "%.3f", v)
internal fun format4(v: Double): String = String.format(Locale.US, "%.4f", v)
internal fun format6(v: Double): String = String.format(Locale.US, "%.6f", v)

internal fun formatCompactCount(value: Long?): String {
    if (value == null) return "N/A"
    return when {
        value >= 1_000_000_000L -> String.format(Locale.US, "%.2fB", value / 1_000_000_000.0)
        value >= 1_000_000L -> String.format(Locale.US, "%.2fM", value / 1_000_000.0)
        value >= 10_000L -> String.format(Locale.US, "%.1fK", value / 1_000.0)
        else -> value.toString()
    }
}

internal fun deltaInfo(
    current: Double?,
    previous: Double?,
    lowerIsBetter: Boolean,
    semantic: SemanticColors
): DeltaDisplay? {
    if (current == null || previous == null || !current.isFinite() || !previous.isFinite()) return null
    val delta = current - previous
    val sign = if (delta >= 0.0) "+" else ""
    if (abs(delta) < 1e-12) {
        return DeltaDisplay(text = "\u2022 0.0000 vs prev", tint = semantic.neutral)
    }
    val improved = if (lowerIsBetter) delta < 0.0 else delta > 0.0
    val arrow = if (improved) "\u25b2" else "\u25bc"
    val tint = if (improved) semantic.success else semantic.loss
    return DeltaDisplay(text = "$arrow $sign${format4(delta)} vs prev", tint = tint)
}

internal fun diffText(
    primary: Double?,
    compare: Double?,
    lowerIsBetter: Boolean,
    suffix: String = ""
): String {
    if (primary == null || compare == null || !primary.isFinite() || !compare.isFinite()) return "N/A"
    val delta = primary - compare
    if (abs(delta) < 1e-12) return "Tie (0.000$suffix)"
    val primaryBetter = if (lowerIsBetter) primary < compare else primary > compare
    val winner = if (primaryBetter) "Primary" else "Compare"
    val arrow = if (primaryBetter) "\u25b2" else "\u25bc"
    val sign = if (delta >= 0.0) "+" else ""
    return "$arrow $winner ($sign${format3(delta)}$suffix)"
}

internal fun alignSeries(
    first: List<StepMetric>,
    second: List<StepMetric>,
    selector: (StepMetric) -> Double?
): Pair<List<Double>, List<Double>> {
    val firstMap = first.mapNotNull { m -> selector(m)?.takeIf { it.isFinite() }?.let { m.step to it } }.toMap()
    val secondMap = second.mapNotNull { m -> selector(m)?.takeIf { it.isFinite() }?.let { m.step to it } }.toMap()

    val commonSteps = firstMap.keys.intersect(secondMap.keys).toList().sorted()
    val a = commonSteps.mapNotNull { firstMap[it] }
    val b = commonSteps.mapNotNull { secondMap[it] }
    return a to b
}

internal fun rollingLossDeltaVariance(lossSeries: List<Double>, window: Int): List<Double> {
    if (lossSeries.size < 3) return emptyList()
    val deltas = lossSeries.zipWithNext { a, b -> b - a }
    if (deltas.size < 2) return emptyList()
    val safeWindow = window.coerceAtLeast(2)
    return deltas.indices.map { idx ->
        val start = (idx - safeWindow + 1).coerceAtLeast(0)
        val slice = deltas.subList(start, idx + 1)
        val mean = slice.average()
        if (slice.size > 1) {
            slice.sumOf { d ->
                val diff = d - mean
                diff * diff
            } / (slice.size - 1).toDouble()
        } else {
            0.0
        }
    }
}

internal fun inferModelBadge(name: String, semantic: SemanticColors): Pair<String, Color> {
    val lower = name.lowercase(Locale.US)
    return when {
        "gemma" in lower && "1b" in lower -> "Gemma 1B" to semantic.success
        "gemma" in lower && "270" in lower -> "Gemma 270M" to semantic.success
        "gemma" in lower -> "Gemma" to semantic.success
        "gpt2" in lower && "medium" in lower -> "GPT-2 M" to semantic.ppl
        "gpt2" in lower && "large" in lower -> "GPT-2 L" to semantic.ppl
        "gpt2" in lower -> "GPT-2" to semantic.ppl
        "qwen" in lower -> "Qwen" to semantic.compare
        "llama" in lower -> "Llama" to semantic.ppl
        "lora" in lower -> "LoRA" to semantic.rss
        else -> "Local Run" to semantic.neutral
    }
}
