// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Upgraded console card styling, replaced bounded LazyRow with horizontally scrollable Row, added tabular counts, clear/search icons, and severity color strips with accessible text tags.

package dev.localtune.app.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Terminal
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.localtune.app.ui.theme.MonoFontFamily
import dev.localtune.app.ui.theme.TabularLabelStyle
import dev.localtune.app.ui.theme.TabularMonoSmallStyle
import dev.localtune.app.ui.theme.TerminalBackground
import dev.localtune.app.ui.theme.TerminalBorder
import dev.localtune.app.ui.theme.TerminalHeader
import dev.localtune.app.ui.theme.TerminalMutedText

@Immutable
private data class LogChip(val label: String, val filter: String)

@Immutable
private data class LogLineItem(val id: Int, val text: String, val kind: Int)

private val logChips = listOf(
    LogChip("All", ""),
    LogChip("Train", "[train]"),
    LogChip("Eval", "[eval]"),
    LogChip("Ckpt", "[checkpoint]"),
    LogChip("RSS", "[rss"),
    LogChip("Energy", "[energy]"),
    LogChip("Warn", "warn"),
    LogChip("Error", "error")
)

private const val MAX_VISIBLE_LOG_LINES = 500

@Composable
fun TerminalLogView(
    logs: List<String>,
    modifier: Modifier = Modifier
) {
    var filter by remember { mutableStateOf("") }
    var selectedChip by remember { mutableStateOf("") }
    val chipScrollState = rememberScrollState()

    val chipCounts = remember(logs) {
        logChips.associate { chip ->
            val count = if (chip.filter.isBlank()) {
                logs.size
            } else {
                logs.count { it.contains(chip.filter, ignoreCase = true) }
            }
            chip.label to count
        }
    }

    val shown = remember(logs, selectedChip, filter) {
        when {
            selectedChip.isNotBlank() -> logs.filter { it.contains(selectedChip, ignoreCase = true) }
            filter.isNotBlank() -> logs.filter { it.contains(filter, ignoreCase = true) }
            else -> logs
        }
    }

    val visibleItems = remember(shown) {
        val tail = shown.takeLast(MAX_VISIBLE_LOG_LINES)
        val baseOffset = (shown.size - tail.size).coerceAtLeast(0)
        tail.mapIndexed { idx, line ->
            LogLineItem(
                id = baseOffset + idx,
                text = line,
                kind = classifyLineKind(line)
            )
        }
    }

    // Derived state tracks chipScrollState internally (no snapshot property as remember key).
    val leftOverflow by remember {
        derivedStateOf { chipScrollState.value > 0 }
    }
    val rightOverflow by remember {
        derivedStateOf { chipScrollState.value < chipScrollState.maxValue }
    }

    val surfaceColor = MaterialTheme.colorScheme.surface
    val chipSelectedBg = MaterialTheme.colorScheme.primary
    val chipSelectedText = MaterialTheme.colorScheme.onPrimary
    val chipUnselectedBg = MaterialTheme.colorScheme.surfaceContainerHigh
    val chipUnselectedText = MaterialTheme.colorScheme.onSurfaceVariant
    val chipBorder = MaterialTheme.colorScheme.outlineVariant

    Column(
        modifier = modifier
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(18.dp))
            .background(surfaceColor, RoundedCornerShape(18.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Terminal,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(18.dp)
                )
                Text(
                    text = "Local Run Log",
                    style = MaterialTheme.typography.titleLarge,
                    color = MaterialTheme.colorScheme.onSurface
                )
            }
            Text(
                text = "${shown.size} / ${logs.size} lines",
                style = TabularLabelStyle,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            )
        }

        // Static 8-item chip strip uses horizontalScroll Row instead of LazyRow.
        Box(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(chipScrollState),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                logChips.forEach { chip ->
                    val count = chipCounts[chip.label] ?: 0
                    val isSelected = selectedChip == chip.filter
                    val bgColor = if (isSelected) chipSelectedBg else chipUnselectedBg
                    val textColor = if (isSelected) chipSelectedText else chipUnselectedText
                    val pillShape = RoundedCornerShape(18.dp)

                    Row(
                        modifier = Modifier
                            .clip(pillShape)
                            .background(bgColor)
                            .border(
                                width = 1.dp,
                                color = if (isSelected) chipSelectedBg else chipBorder,
                                shape = pillShape
                            )
                            .clickable {
                                selectedChip = if (isSelected) "" else chip.filter
                                if (!isSelected) filter = ""
                            }
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = chip.label,
                            style = MaterialTheme.typography.labelLarge,
                            color = textColor,
                            maxLines = 1
                        )
                        Text(
                            text = count.toString(),
                            style = TabularLabelStyle,
                            color = if (isSelected) textColor.copy(alpha = 0.88f)
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1
                        )
                    }
                }
            }

            if (leftOverflow) {
                Box(
                    modifier = Modifier
                        .align(Alignment.CenterStart)
                        .width(20.dp)
                        .height(30.dp)
                        .background(
                            Brush.horizontalGradient(
                                colors = listOf(surfaceColor, Color.Transparent)
                            )
                        )
                )
            }
            if (rightOverflow) {
                Box(
                    modifier = Modifier
                        .align(Alignment.CenterEnd)
                        .width(20.dp)
                        .height(30.dp)
                        .background(
                            Brush.horizontalGradient(
                                colors = listOf(Color.Transparent, surfaceColor)
                            )
                        )
                )
            }
        }

        OutlinedTextField(
            value = filter,
            onValueChange = {
                filter = it
                selectedChip = ""
            },
            label = { Text("Filter local lines") },
            placeholder = { Text("loss / eval / rss / warning") },
            leadingIcon = {
                Icon(
                    imageVector = Icons.Rounded.Search,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp)
                )
            },
            trailingIcon = if (filter.isNotEmpty()) {
                {
                    IconButton(onClick = { filter = "" }) {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = "Clear filter",
                            modifier = Modifier.size(18.dp)
                        )
                    }
                }
            } else {
                null
            },
            shape = RoundedCornerShape(12.dp),
            singleLine = true,
            modifier = Modifier.fillMaxWidth()
        )

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .clip(RoundedCornerShape(14.dp))
                .border(1.dp, TerminalBorder, RoundedCornerShape(14.dp))
                .background(TerminalBackground)
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(TerminalHeader)
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "train.log tail \u2022 read-only",
                    style = TabularMonoSmallStyle,
                    color = TerminalMutedText
                )
                Text(
                    text = if (shown.size > MAX_VISIBLE_LOG_LINES) "latest $MAX_VISIBLE_LOG_LINES"
                    else "showing ${visibleItems.size}",
                    style = TabularMonoSmallStyle,
                    color = TerminalMutedText
                )
            }
            HorizontalDivider(color = TerminalBorder, thickness = 1.dp)

            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                if (visibleItems.isEmpty()) {
                    item(key = -1, contentType = "empty_log") {
                        Text(
                            text = "No matching local log lines.",
                            style = TabularMonoSmallStyle,
                            color = TerminalMutedText,
                            modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp)
                        )
                    }
                } else {
                    items(
                        items = visibleItems,
                        key = { it.id },
                        contentType = { it.kind }
                    ) { entry ->
                        val accent = colorForKind(entry.kind)
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(IntrinsicSize.Min)
                                .padding(vertical = 1.dp),
                            horizontalArrangement = Arrangement.spacedBy(7.dp),
                            verticalAlignment = Alignment.Top
                        ) {
                            Box(
                                modifier = Modifier
                                    .width(3.dp)
                                    .fillMaxHeight()
                                    .background(accent.copy(alpha = 0.85f), RoundedCornerShape(2.dp))
                            )
                            Text(
                                text = tagForKind(entry.kind),
                                style = MaterialTheme.typography.labelSmall.copy(
                                    fontFamily = MonoFontFamily,
                                    fontWeight = FontWeight.Bold
                                ),
                                color = accent,
                                modifier = Modifier
                                    .width(30.dp)
                                    .padding(top = 1.dp)
                            )
                            Text(
                                text = entry.text,
                                style = TabularMonoSmallStyle,
                                color = if (entry.kind == 6 || entry.kind == 7) accent else Color(0xFFDCE8EC),
                                modifier = Modifier.weight(1f)
                            )
                        }
                    }
                }
            }
        }
    }
}

private fun classifyLineKind(line: String): Int {
    val lower = line.lowercase()
    return when {
        "[train]" in lower || "[step " in lower -> 1
        "[eval]" in lower -> 2
        "[checkpoint]" in lower -> 3
        "[rss" in lower || "memory" in lower -> 4
        "[energy]" in lower || "sleep" in lower -> 5
        "error" in lower || "failed" in lower -> 6
        "warn" in lower || "\u26a0" in line -> 7
        else -> 0
    }
}

private fun tagForKind(kind: Int): String = when (kind) {
    1 -> "TRN"
    2 -> "EVL"
    3 -> "CKP"
    4 -> "RSS"
    5 -> "NRG"
    6 -> "ERR"
    7 -> "WRN"
    else -> "LOG"
}

private fun colorForKind(kind: Int): Color = when (kind) {
    1 -> Color(0xFF7CE6AE)
    2 -> Color(0xFF6DD4E8)
    3 -> Color(0xFFF3C86A)
    4 -> Color(0xFFCBB2F5)
    5 -> Color(0xFFF5B27A)
    6 -> Color(0xFFFF8F8F)
    7 -> Color(0xFFFFD485)
    else -> Color(0xFF8AA4AC)
}
