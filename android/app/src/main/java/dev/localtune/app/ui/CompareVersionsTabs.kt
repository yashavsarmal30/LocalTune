// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Split Compare, Versions, and Privacy & Legal screens with LocalSemanticColors, accessible Primary/Compare tags, non-color-only delta symbols, LocalTuneMark hero, and tabular numerals.

package dev.localtune.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CompareArrows
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.localtune.app.model.RunHandle
import dev.localtune.app.model.RunSnapshot
import dev.localtune.app.ui.components.InteractiveComparisonChart
import dev.localtune.app.ui.components.LocalTuneMark
import dev.localtune.app.ui.components.MetricCard
import dev.localtune.app.ui.components.OfflineBadge
import dev.localtune.app.ui.theme.LocalSemanticColors
import dev.localtune.app.ui.theme.TabularSmallStyle

@Composable
internal fun CompareTab(
    primary: RunSnapshot?,
    compare: RunSnapshot?,
    compareName: String?,
    onPickDirectory: () -> Unit
) {
    if (primary == null || compare == null) {
        CenteredEmptyState(
            message = "Select both Primary and Compare local runs to view side-by-side analytics.",
            actionLabel = if (primary == null) "Open Local Folder" else null,
            onAction = if (primary == null) onPickDirectory else null
        )
        return
    }

    val semantic = LocalSemanticColors.current
    val primaryColor = MaterialTheme.colorScheme.primary
    val compareColor = semantic.compare

    val (lossA, lossB) = remember(primary.metrics, compare.metrics) {
        alignSeries(primary.metrics, compare.metrics) { it.loss }
    }
    val (pplA, pplB) = remember(primary.metrics, compare.metrics) {
        alignSeries(primary.metrics, compare.metrics) { it.ppl }
    }
    val rssA = remember(primary.rssPoints) { primary.rssPoints.map { it.rssMb } }
    val rssB = remember(compare.rssPoints) { compare.rssPoints.map { it.rssMb } }

    val finalLossA = lossA.lastOrNull()
    val finalLossB = lossB.lastOrNull()
    val finalPplA = pplA.lastOrNull()
    val finalPplB = pplB.lastOrNull()
    val peakRssA = primary.summary.maxTrainRssMb ?: rssA.maxOrNull()
    val peakRssB = compare.summary.maxTrainRssMb ?: rssB.maxOrNull()

    val comparisons = listOfNotNull(
        finalLossA?.let { a -> finalLossB?.let { b -> a < b } },
        finalPplA?.let { a -> finalPplB?.let { b -> a < b } },
        peakRssA?.let { a -> peakRssB?.let { b -> a < b } }
    )
    val primaryLeads = comparisons.count { it }
    val compareSummary = when {
        comparisons.isEmpty() -> "Insufficient overlapping metrics to rank runs."
        primaryLeads * 2 > comparisons.size -> "Primary leads on $primaryLeads of ${comparisons.size} comparable metrics."
        primaryLeads * 2 < comparisons.size -> "Compare leads on ${comparisons.size - primaryLeads} of ${comparisons.size} comparable metrics."
        else -> "Runs are evenly split across comparable metrics."
    }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "compare_summary", contentType = "summary_card") {
            SectionCard(
                title = "Run Comparison",
                body = compareSummary,
                leadingIcon = Icons.Rounded.CompareArrows,
                leadingTint = compareColor
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    BadgePill(text = "Primary", color = primaryColor)
                    Text(
                        text = primary.runName,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    BadgePill(text = "Compare", color = compareColor)
                    Text(
                        text = compareName ?: compare.runName,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }

        item(key = "compare_metrics", contentType = "metric_grid") {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                MetricRowPair(
                    left = { m ->
                        MetricCard(
                            label = "Final Loss \u0394",
                            value = diffText(finalLossA, finalLossB, lowerIsBetter = true),
                            accent = semantic.loss,
                            modifier = m
                        )
                    },
                    right = { m ->
                        MetricCard(
                            label = "Final PPL \u0394",
                            value = diffText(finalPplA, finalPplB, lowerIsBetter = true),
                            accent = semantic.ppl,
                            modifier = m
                        )
                    }
                )
                MetricRowPair(
                    left = { m ->
                        MetricCard(
                            label = "Peak RSS \u0394",
                            value = diffText(peakRssA, peakRssB, lowerIsBetter = true, suffix = " MB"),
                            accent = semantic.rss,
                            modifier = m
                        )
                    },
                    right = { m ->
                        MetricCard(
                            label = "Common Steps",
                            value = minOf(lossA.size, lossB.size).toString(),
                            accent = semantic.lr,
                            modifier = m
                        )
                    }
                )
            }
        }

        item(key = "compare_loss_chart", contentType = "chart") {
            InteractiveComparisonChart(
                title = "Loss Overlay",
                subtitle = "Primary vs Compare (aligned by step)",
                baselineName = "Primary",
                baselineValues = lossA,
                candidateName = "Compare",
                candidateValues = lossB,
                baselineColor = primaryColor,
                candidateColor = compareColor,
                valueFormatter = ::format3
            )
        }

        item(key = "compare_ppl_chart", contentType = "chart") {
            InteractiveComparisonChart(
                title = "PPL Overlay",
                subtitle = "Primary vs Compare (lower is better)",
                baselineName = "Primary",
                baselineValues = pplA,
                candidateName = "Compare",
                candidateValues = pplB,
                baselineColor = primaryColor,
                candidateColor = compareColor,
                valueFormatter = ::format2
            )
        }

        item(key = "compare_rss_chart", contentType = "chart") {
            InteractiveComparisonChart(
                title = "RSS Memory Overlay",
                subtitle = "Observed memory profile (lower is better)",
                baselineName = "Primary",
                baselineValues = rssA,
                candidateName = "Compare",
                candidateValues = rssB,
                baselineColor = primaryColor,
                candidateColor = compareColor,
                valueFormatter = ::format1
            )
        }
    }
}

@Composable
internal fun VersionsTab(
    runs: List<RunHandle>,
    selectedRunId: String?,
    compareRunId: String?,
    onSelect: (String) -> Unit,
    onSelectCompare: (String?) -> Unit,
    onPickDirectory: () -> Unit
) {
    if (runs.isEmpty()) {
        CenteredEmptyState(
            message = "No run versions discovered. Select a local folder containing train.log.",
            actionLabel = "Open Local Folder",
            onAction = onPickDirectory
        )
        return
    }

    val semantic = LocalSemanticColors.current
    val primaryColor = MaterialTheme.colorScheme.primary
    val compareColor = semantic.compare

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        items(
            items = runs,
            key = { it.id },
            contentType = { "run_version" }
        ) { run ->
            val selected = run.id == selectedRunId
            val compared = run.id == compareRunId
            val accentColor = when {
                selected -> primaryColor
                compared -> compareColor
                else -> MaterialTheme.colorScheme.outlineVariant
            }
            val (badge, badgeColor) = inferModelBadge(run.name, semantic)
            val shape = RoundedCornerShape(16.dp)

            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = shape,
                modifier = Modifier
                    .fillMaxWidth()
                    .border(
                        width = 1.dp,
                        color = accentColor.copy(alpha = if (selected || compared) 0.55f else 1f),
                        shape = shape
                    )
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(IntrinsicSize.Min)
                ) {
                    Box(
                        modifier = Modifier
                            .width(5.dp)
                            .fillMaxHeight()
                            .background(
                                accentColor,
                                RoundedCornerShape(topStart = 16.dp, bottomStart = 16.dp)
                            )
                    )

                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 12.dp, top = 12.dp, end = 12.dp, bottom = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = run.name,
                                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f)
                            )
                            BadgePill(text = badge, color = badgeColor)
                        }

                        Row(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Updated ${formatTime(run.lastModifiedMs)}",
                                style = TabularSmallStyle,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            if (run.rssCsvUri != null) {
                                BadgePill(text = "RSS", color = semantic.rss)
                            }
                            if (run.metricsNdjsonUri != null) {
                                BadgePill(text = "NDJSON", color = semantic.success)
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            RoleActionButton(
                                active = selected,
                                activeText = "Primary",
                                inactiveText = "Set Primary",
                                color = primaryColor,
                                onClick = { onSelect(run.id) },
                                modifier = Modifier.weight(1f)
                            )
                            RoleActionButton(
                                active = compared,
                                activeText = "Compare",
                                inactiveText = "Set Compare",
                                color = compareColor,
                                onClick = { onSelectCompare(if (compared) null else run.id) },
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun RoleActionButton(
    active: Boolean,
    activeText: String,
    inactiveText: String,
    color: Color,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val shape = RoundedCornerShape(10.dp)
    TextButton(
        onClick = onClick,
        shape = shape,
        modifier = modifier
            .background(
                color = if (active) color.copy(alpha = 0.13f) else MaterialTheme.colorScheme.surfaceContainerLow,
                shape = shape
            )
            .border(
                width = 1.dp,
                color = if (active) color.copy(alpha = 0.35f) else MaterialTheme.colorScheme.outlineVariant,
                shape = shape
            )
    ) {
        if (active) {
            Icon(
                imageVector = Icons.Rounded.Check,
                contentDescription = null,
                tint = color,
                modifier = Modifier.size(15.dp)
            )
            Spacer(Modifier.width(5.dp))
        }
        Text(
            text = if (active) activeText else inactiveText,
            style = MaterialTheme.typography.labelLarge,
            color = if (active) color else MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1
        )
    }
}

@Composable
internal fun PrivacyLegalTab() {
    val semantic = LocalSemanticColors.current
    val heroShape = RoundedCornerShape(20.dp)

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "privacy_hero", contentType = "hero_card") {
            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .border(1.dp, MaterialTheme.colorScheme.outlineVariant, heroShape),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = heroShape
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    horizontalArrangement = Arrangement.spacedBy(14.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    LocalTuneMark(size = 44.dp)
                    Column(
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Text(
                            text = "100% On-Device & Offline",
                            style = MaterialTheme.typography.titleLarge,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            text = "All log reading and chart rendering stay strictly inside your device.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(2.dp))
                        OfflineBadge()
                    }
                }
            }
        }

        item(key = "privacy_guarantees", contentType = "info_card") {
            SectionCard(
                title = "Local-Only Guarantees",
                body = "Verified in AndroidManifest.xml and backup rules.",
                leadingIcon = Icons.Rounded.VerifiedUser,
                leadingTint = semantic.success
            ) {
                KeyValueRow("Network permissions", "None (no INTERNET / ACCESS_NETWORK_STATE)")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("Cleartext traffic", "Disabled")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("Cloud backup", "Disabled (allowBackup=false)")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("Device transfer", "Excluded via data_extraction_rules.xml")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("Storage access", "Read-only Storage Access Framework grants")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("Telemetry / Demo bridges", "None")
            }
        }

        item(key = "privacy_build", contentType = "summary_card") {
            SectionCard(
                title = "Application Build Info",
                body = "Offline visualizer and SDK host shell targeting arm64-v8a.",
                leadingIcon = Icons.Rounded.Info,
                leadingTint = MaterialTheme.colorScheme.primary
            ) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Package ID", "dev.localtune.app", monospace = true)
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Version", "0.1.0", monospace = true)
                    }
                }
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Target ABI", "arm64-v8a", monospace = true)
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Min / Target SDK", "29 / 35", monospace = true)
                    }
                }
            }
        }

        item(key = "privacy_legal", contentType = "info_card") {
            SectionCard(
                title = "Open-Source Notices",
                body = "LocalTune is licensed under the Apache License, Version 2.0 (Copyright 2026 Yash Avsarmal). See THIRD_PARTY_NOTICES.md for bundled dependency notices."
            )
        }
    }
}
