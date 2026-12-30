// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Split Home sub-tabs (Library, Data, Recipe, Fit Check) with LocalSemanticColors, tabular numerals, balanced 2-column metric rows, and edge-to-edge padding.

package dev.localtune.app.ui

import android.net.Uri
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Storage
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.localtune.app.model.RunHandle
import dev.localtune.app.model.RunSnapshot
import dev.localtune.app.ui.components.InteractiveMetricLineChart
import dev.localtune.app.ui.components.MemoryWaterfallChart
import dev.localtune.app.ui.components.MetricCard
import dev.localtune.app.ui.theme.LocalSemanticColors
import dev.localtune.app.ui.theme.TabularLabelStyle
import dev.localtune.app.ui.theme.TabularMonoSmallStyle
import dev.localtune.app.ui.theme.TabularSmallStyle
import dev.localtune.app.ui.theme.TabularTitleStyle

@Composable
internal fun LibraryTab(
    runs: List<RunHandle>,
    selectedRunId: String?,
    onPickDirectory: () -> Unit,
    onSelectRun: (String) -> Unit
) {
    val semantic = LocalSemanticColors.current

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        item(key = "library_header", contentType = "info_card") {
            SectionCard(
                title = "Local Model & Run Library",
                body = "LocalTune operates strictly offline. Model weights, adapters, and training logs stay on this device with no remote catalog or download client.",
                leadingIcon = Icons.Rounded.FolderOpen
            ) {
                Button(onClick = onPickDirectory, modifier = Modifier.fillMaxWidth()) {
                    Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                    Text("Scan Local Folder", modifier = Modifier.padding(start = 8.dp))
                }
            }
        }

        if (runs.isEmpty()) {
            item(key = "library_empty", contentType = "empty_card") {
                EmptyStateCard(
                    title = "No local runs indexed",
                    message = "Select a folder containing train.log (and optional rss.csv or metrics.ndjson) via Android Storage Access Framework."
                )
            }
        } else {
            item(key = "library_count", contentType = "section_header") {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 4.dp, vertical = 2.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "Indexed Runs",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface
                    )
                    Text(
                        text = "${runs.size} local",
                        style = TabularLabelStyle,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier
                            .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(8.dp))
                            .padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
            }

            items(
                items = runs,
                key = { it.id },
                contentType = { "library_item" }
            ) { run ->
                val isSelected = run.id == selectedRunId
                val (badge, badgeColor) = inferModelBadge(run.name, semantic)
                val borderColor = if (isSelected) {
                    MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                } else {
                    MaterialTheme.colorScheme.outlineVariant
                }
                val shape = RoundedCornerShape(16.dp)

                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(shape)
                        .border(1.dp, borderColor, shape)
                        .clickable { onSelectRun(run.id) },
                    colors = CardDefaults.cardColors(
                        containerColor = if (isSelected) {
                            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.28f)
                        } else {
                            MaterialTheme.colorScheme.surface
                        }
                    ),
                    shape = shape
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(
                            modifier = Modifier.weight(1f),
                            verticalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = run.name,
                                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f, fill = false)
                                )
                                if (isSelected) {
                                    BadgePill(text = "Active", color = MaterialTheme.colorScheme.primary)
                                }
                            }
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                BadgePill(text = badge, color = badgeColor)
                                if (run.rssCsvUri != null) {
                                    BadgePill(text = "RSS", color = semantic.rss)
                                }
                                if (run.metricsNdjsonUri != null) {
                                    BadgePill(text = "NDJSON", color = semantic.success)
                                }
                            }
                            Text(
                                text = "Updated ${formatTime(run.lastModifiedMs)}",
                                style = TabularSmallStyle,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Icon(
                            imageVector = Icons.Rounded.ChevronRight,
                            contentDescription = "Open run session",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
internal fun DataTab(
    selectedRootUri: Uri?,
    runs: List<RunHandle>,
    onPickDirectory: () -> Unit,
    onClearSelection: () -> Unit
) {
    val semantic = LocalSemanticColors.current
    val rssCount = remember(runs) { runs.count { it.rssCsvUri != null } }
    val ndjsonCount = remember(runs) { runs.count { it.metricsNdjsonUri != null } }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        item(key = "data_source", contentType = "info_card") {
            SectionCard(
                title = "Local Data & Artifacts",
                body = "Access uses Android Storage Access Framework (read-only grants). No broad storage permissions are requested and no records leave the device.",
                leadingIcon = Icons.Rounded.Storage,
                trailing = {
                    BadgePill(
                        text = if (selectedRootUri != null) "Active" else "Unset",
                        color = if (selectedRootUri != null) semantic.success else semantic.neutral
                    )
                }
            ) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = onPickDirectory, modifier = Modifier.weight(1f)) {
                        Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                        Text("Choose Folder", modifier = Modifier.padding(start = 8.dp))
                    }
                    if (selectedRootUri != null) {
                        OutlinedButton(onClick = onClearSelection) {
                            Text("Clear")
                        }
                    }
                }
            }
        }

        item(key = "data_counts", contentType = "stat_strip") {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                CompactCountCard("Runs", runs.size, MaterialTheme.colorScheme.primary, Modifier.weight(1f))
                CompactCountCard("RSS Logs", rssCount, semantic.rss, Modifier.weight(1f))
                CompactCountCard("NDJSON", ndjsonCount, semantic.success, Modifier.weight(1f))
            }
        }

        item(key = "data_summary", contentType = "summary_card") {
            SectionCard(
                title = "Current Grant Status",
                body = if (selectedRootUri != null) {
                    "Read-only folder grant active on this device."
                } else {
                    "No folder selected yet."
                }
            ) {
                KeyValueRow("Folder URI", selectedRootUri?.toString() ?: "Not selected", monospace = true)
            }
        }

        item(key = "data_formats", contentType = "info_card") {
            SectionCard(
                title = "Supported Read-Only Files",
                body = "Files are parsed locally on a background IO dispatcher with bounded line buffers."
            ) {
                KeyValueRow("train.log", "Step loss, perplexity, LR, events, RSS summary")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("rss.csv", "Observed resident set size series (MB)")
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                KeyValueRow("metrics.ndjson", "Structured step telemetry merged by step")
            }
        }
    }
}

@Composable
private fun CompactCountCard(
    label: String,
    count: Int,
    accent: androidx.compose.ui.graphics.Color,
    modifier: Modifier = Modifier
) {
    val shape = RoundedCornerShape(14.dp)
    Column(
        modifier = modifier
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
            .background(MaterialTheme.colorScheme.surface, shape)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1
        )
        Text(
            text = count.toString(),
            style = TabularTitleStyle,
            color = accent,
            maxLines = 1
        )
    }
}

@Composable
internal fun RecipeTab(
    snapshot: RunSnapshot?,
    onPickDirectory: () -> Unit
) {
    if (snapshot == null) {
        CenteredEmptyState(
            message = "Select a local run to inspect parsed recipe parameters.",
            actionLabel = "Open Local Folder",
            onAction = onPickDirectory
        )
        return
    }

    val lastMetric = snapshot.metrics.lastOrNull()
    val sourceFormat = lastMetric?.source ?: "Not detected"
    val totalSteps = snapshot.summary.totalSteps ?: lastMetric?.totalSteps

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        item(key = "recipe_overview", contentType = "summary_card") {
            SectionCard(
                title = "Observed Run Recipe",
                body = "Values below are parsed directly from the selected local logs. In-app recipe editing activates when connected to the native LocalTune engine on-device.",
                leadingIcon = Icons.Rounded.Tune,
                trailing = {
                    BadgePill(text = sourceFormat, color = MaterialTheme.colorScheme.primary)
                }
            ) {
                KeyValueRow("Run", snapshot.runName)
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Total steps", totalSteps?.toString() ?: "N/A")
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Total tokens", formatCompactCount(snapshot.summary.totalTokens))
                    }
                }
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow("Latest LR", lastMetric?.lr?.let(::format6) ?: "N/A", monospace = true)
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        KeyValueRow(
                            "Final EMA loss",
                            snapshot.summary.finalEmaLoss?.let(::format4) ?: "N/A",
                            monospace = true
                        )
                    }
                }
            }
        }

        item(key = "recipe_parsed_header", contentType = "section_header") {
            Text(
                text = "Parsed Key-Value Hints",
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.padding(horizontal = 4.dp, vertical = 2.dp)
            )
        }

        if (snapshot.recipeHints.isEmpty()) {
            item(key = "recipe_empty", contentType = "empty_card") {
                EmptyStateCard(
                    title = "No recipe parameters found in log",
                    message = "The selected train.log did not expose key=value hyperparameter headers."
                )
            }
        } else {
            items(
                items = snapshot.recipeHints,
                key = { it.key },
                contentType = { "recipe_hint" }
            ) { hint ->
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = MaterialTheme.colorScheme.surface,
                    modifier = Modifier
                        .fillMaxWidth()
                        .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(12.dp))
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = hint.key,
                            style = TabularMonoSmallStyle,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            text = hint.value,
                            style = TabularMonoSmallStyle.copy(fontWeight = FontWeight.SemiBold),
                            color = MaterialTheme.colorScheme.onSurface
                        )
                    }
                }
            }
        }
    }
}

@Composable
internal fun FitCheckTab(
    snapshot: RunSnapshot?,
    onPickDirectory: () -> Unit
) {
    if (snapshot == null) {
        CenteredEmptyState(
            message = "Select a local run to review observed RSS memory readings.",
            actionLabel = "Open Local Folder",
            onAction = onPickDirectory
        )
        return
    }

    val semantic = LocalSemanticColors.current
    val peakRss = remember(snapshot.summary, snapshot.rssPoints) {
        snapshot.summary.maxTrainRssMb ?: snapshot.rssPoints.maxOfOrNull { it.rssMb }
    }
    val rssSeries = remember(snapshot.rssPoints) { snapshot.rssPoints.map { it.rssMb } }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "fit_notice", contentType = "info_card") {
            SectionCard(
                title = "Fit Check (Observed Telemetry)",
                body = "All numbers below are observed from local train.log and rss.csv files. Pre-flight native memory probing is not simulated in this build.",
                leadingIcon = Icons.Rounded.Memory,
                leadingTint = semantic.rss
            )
        }

        item(key = "fit_cards", contentType = "metric_grid") {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                MetricRowPair(
                    left = { m ->
                        MetricCard(
                            label = "Max Init RSS",
                            value = snapshot.summary.maxInitRssMb?.let { "${format1(it)} MB" } ?: "N/A",
                            accent = semantic.neutral,
                            modifier = m
                        )
                    },
                    right = { m ->
                        MetricCard(
                            label = "Max Train RSS",
                            value = snapshot.summary.maxTrainRssMb?.let { "${format1(it)} MB" } ?: "N/A",
                            accent = semantic.rss,
                            modifier = m
                        )
                    }
                )
                MetricRowPair(
                    left = { m ->
                        MetricCard(
                            label = "Max Step-End RSS",
                            value = snapshot.summary.maxStepEndRssMb?.let { "${format1(it)} MB" } ?: "N/A",
                            accent = semantic.ppl,
                            modifier = m
                        )
                    },
                    right = { m ->
                        MetricCard(
                            label = "Peak Observed",
                            value = peakRss?.let { "${format1(it)} MB" } ?: "N/A",
                            accent = semantic.amber,
                            modifier = m,
                            sparklineValues = rssSeries.takeLast(30)
                        )
                    }
                )
            }
        }

        item(key = "fit_waterfall", contentType = "chart") {
            MemoryWaterfallChart(
                modifier = Modifier.fillMaxWidth(),
                metrics = snapshot.metrics,
                rssPoints = snapshot.rssPoints
            )
        }

        item(key = "fit_rss_chart", contentType = "chart") {
            InteractiveMetricLineChart(
                title = "Observed RSS Series (MB)",
                subtitle = "Parsed resident set size samples over time",
                values = rssSeries,
                color = semantic.rss,
                valueFormatter = ::format1
            )
        }
    }
}
