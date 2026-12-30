// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Redesigned DashboardScreen shell with LocalTuneMark + OfflineBadge TopAppBar, 5-destination Material 3 bottom NavigationBar, SegmentedPillBar sub-navigation for Home/Session, LocalSemanticColors, and clean modular split into HomeTabs/SessionTabs/CompareVersionsTabs/DashboardWidgets.

package dev.localtune.app.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Analytics
import androidx.compose.material.icons.outlined.CompareArrows
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Shield
import androidx.compose.material.icons.rounded.Analytics
import androidx.compose.material.icons.rounded.CompareArrows
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import dev.localtune.app.model.AppDestination
import dev.localtune.app.model.HomeSubTab
import dev.localtune.app.model.RunHandle
import dev.localtune.app.model.SessionSubTab
import dev.localtune.app.ui.components.LocalTuneMark
import dev.localtune.app.ui.components.OfflineBadge
import dev.localtune.app.ui.components.SegmentedPillBar
import dev.localtune.app.ui.theme.LocalSemanticColors
import dev.localtune.app.viewmodel.ExperimentViewModel

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DashboardScreen(
    viewModel: ExperimentViewModel,
    modifier: Modifier = Modifier
) {
    val ui by viewModel.uiState.collectAsStateWithLifecycle()

    val picker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { uri: Uri? ->
        if (uri != null) viewModel.onDirectoryPicked(uri)
    }

    val openFolder: () -> Unit = { picker.launch(null) }

    val showRunSelector = ui.runHandles.isNotEmpty() && when (ui.activeDestination) {
        AppDestination.SESSION,
        AppDestination.COMPARE,
        AppDestination.VERSIONS -> true
        AppDestination.HOME -> ui.activeHomeSubTab == HomeSubTab.RECIPE ||
            ui.activeHomeSubTab == HomeSubTab.FIT_CHECK
        AppDestination.PRIVACY -> false
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(
                brush = Brush.verticalGradient(
                    listOf(
                        MaterialTheme.colorScheme.background,
                        MaterialTheme.colorScheme.surfaceContainerLow,
                        MaterialTheme.colorScheme.background
                    )
                )
            )
    ) {
        Scaffold(
            modifier = Modifier.fillMaxSize(),
            containerColor = Color.Transparent,
            topBar = {
                Column {
                    TopAppBar(
                        colors = TopAppBarDefaults.topAppBarColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLow.copy(alpha = 0.94f)
                        ),
                        title = {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                LocalTuneMark(size = 36.dp)
                                Column(verticalArrangement = Arrangement.spacedBy(1.dp)) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                                    ) {
                                        Text(
                                            text = "LocalTune",
                                            style = MaterialTheme.typography.headlineSmall,
                                            color = MaterialTheme.colorScheme.onSurface,
                                            maxLines = 1
                                        )
                                        OfflineBadge()
                                    }
                                    Text(
                                        text = ui.snapshot?.runName ?: "No local run loaded",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        },
                        actions = {
                            IconButton(onClick = openFolder) {
                                Icon(
                                    imageVector = Icons.Rounded.FolderOpen,
                                    contentDescription = "Open local folder"
                                )
                            }
                            IconButton(onClick = viewModel::refreshNow) {
                                Icon(
                                    imageVector = Icons.Rounded.Refresh,
                                    contentDescription = "Refresh local runs"
                                )
                            }
                        }
                    )
                    HorizontalDivider(
                        color = MaterialTheme.colorScheme.outlineVariant,
                        thickness = 0.5.dp
                    )
                }
            },
            bottomBar = {
                Column {
                    HorizontalDivider(
                        color = MaterialTheme.colorScheme.outlineVariant,
                        thickness = 0.5.dp
                    )
                    NavigationBar(
                        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                        tonalElevation = 0.dp
                    ) {
                        AppDestination.entries.forEach { destination ->
                            val selected = destination == ui.activeDestination
                            NavigationBarItem(
                                selected = selected,
                                onClick = { viewModel.selectDestination(destination) },
                                icon = {
                                    Icon(
                                        imageVector = destinationIcon(destination, selected),
                                        contentDescription = destination.title
                                    )
                                },
                                label = {
                                    Text(
                                        text = destination.title,
                                        style = MaterialTheme.typography.labelMedium,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                },
                                colors = NavigationBarItemDefaults.colors(
                                    selectedIconColor = MaterialTheme.colorScheme.onPrimaryContainer,
                                    selectedTextColor = MaterialTheme.colorScheme.primary,
                                    indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                                    unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                    unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            )
                        }
                    }
                }
            }
        ) { innerPadding ->
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
            ) {
                if (ui.isLoading) {
                    LinearProgressIndicator(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(2.dp)
                    )
                }

                if (showRunSelector) {
                    RunSelectorBar(
                        runs = ui.runHandles,
                        selectedRunId = ui.selectedRunId,
                        compareRunId = ui.compareRunId,
                        showCompareSelector = ui.activeDestination == AppDestination.COMPARE ||
                            ui.activeDestination == AppDestination.VERSIONS,
                        onSelectRun = viewModel::selectRun,
                        onSelectCompareRun = viewModel::selectComparisonRun
                    )
                }

                if (ui.error != null) {
                    val errorShape = RoundedCornerShape(12.dp)
                    Surface(
                        color = MaterialTheme.colorScheme.errorContainer,
                        shape = errorShape,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 6.dp)
                            .border(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.28f), errorShape)
                    ) {
                        Row(
                            modifier = Modifier.padding(start = 12.dp, end = 6.dp, top = 6.dp, bottom = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.ErrorOutline,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onErrorContainer,
                                modifier = Modifier.size(18.dp)
                            )
                            Text(
                                text = ui.error ?: "",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                                modifier = Modifier.weight(1f)
                            )
                            TextButton(onClick = viewModel::clearError) {
                                Text("Dismiss", color = MaterialTheme.colorScheme.onErrorContainer)
                            }
                        }
                    }
                }

                AnimatedContent(
                    targetState = ui.activeDestination,
                    label = "destinationSwitch",
                    transitionSpec = { fadeIn() togetherWith fadeOut() },
                    modifier = Modifier.weight(1f)
                ) { destination ->
                    when (destination) {
                        AppDestination.HOME -> Column(modifier = Modifier.fillMaxSize()) {
                            SegmentedPillBar(
                                options = HomeSubTab.entries,
                                selectedOption = ui.activeHomeSubTab,
                                labelProvider = { it.title },
                                onSelect = viewModel::selectHomeSubTab,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                            )
                            AnimatedContent(
                                targetState = ui.activeHomeSubTab,
                                label = "homeSubTabSwitch",
                                transitionSpec = { fadeIn() togetherWith fadeOut() },
                                modifier = Modifier.weight(1f)
                            ) { subTab ->
                                when (subTab) {
                                    HomeSubTab.LIBRARY -> LibraryTab(
                                        runs = ui.runHandles,
                                        selectedRunId = ui.selectedRunId,
                                        onPickDirectory = openFolder,
                                        onSelectRun = { runId ->
                                            viewModel.selectRun(runId)
                                            viewModel.selectSessionSubTab(SessionSubTab.OVERVIEW)
                                        }
                                    )
                                    HomeSubTab.DATA -> DataTab(
                                        selectedRootUri = ui.selectedRootUri,
                                        runs = ui.runHandles,
                                        onPickDirectory = openFolder,
                                        onClearSelection = viewModel::clearSelection
                                    )
                                    HomeSubTab.RECIPE -> RecipeTab(
                                        snapshot = ui.snapshot,
                                        onPickDirectory = openFolder
                                    )
                                    HomeSubTab.FIT_CHECK -> FitCheckTab(
                                        snapshot = ui.snapshot,
                                        onPickDirectory = openFolder
                                    )
                                }
                            }
                        }

                        AppDestination.SESSION -> Column(modifier = Modifier.fillMaxSize()) {
                            SegmentedPillBar(
                                options = SessionSubTab.entries,
                                selectedOption = ui.activeSessionSubTab,
                                labelProvider = { it.title },
                                onSelect = viewModel::selectSessionSubTab,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                            )
                            val activeSnapshot = ui.snapshot
                            if (activeSnapshot == null) {
                                SessionEmptyState(
                                    title = "No active session loaded",
                                    message = "LocalTune runs 100% offline with zero demo data or synthetic metrics. Select a local run folder containing train.log to inspect real telemetry.",
                                    onPickDirectory = openFolder,
                                    onOpenPrivacy = { viewModel.selectDestination(AppDestination.PRIVACY) },
                                    modifier = Modifier.weight(1f)
                                )
                            } else {
                                AnimatedContent(
                                    targetState = ui.activeSessionSubTab,
                                    label = "sessionSubTabSwitch",
                                    transitionSpec = { fadeIn() togetherWith fadeOut() },
                                    modifier = Modifier.weight(1f)
                                ) { subTab ->
                                    when (subTab) {
                                        SessionSubTab.OVERVIEW -> SessionOverviewSubTab(
                                            snapshot = activeSnapshot,
                                            onOpenSubTab = viewModel::selectSessionSubTab
                                        )
                                        SessionSubTab.CHARTS -> SessionChartsSubTab(snapshot = activeSnapshot)
                                        SessionSubTab.TIMELINE -> SessionTimelineSubTab(snapshot = activeSnapshot)
                                        SessionSubTab.LOGS -> SessionLogsSubTab(snapshot = activeSnapshot)
                                    }
                                }
                            }
                        }

                        AppDestination.COMPARE -> CompareTab(
                            primary = ui.snapshot,
                            compare = ui.compareSnapshot,
                            compareName = ui.runHandles.firstOrNull { it.id == ui.compareRunId }?.name,
                            onPickDirectory = openFolder
                        )

                        AppDestination.VERSIONS -> VersionsTab(
                            runs = ui.runHandles,
                            selectedRunId = ui.selectedRunId,
                            compareRunId = ui.compareRunId,
                            onSelect = viewModel::selectRun,
                            onSelectCompare = viewModel::selectComparisonRun,
                            onPickDirectory = openFolder
                        )

                        AppDestination.PRIVACY -> PrivacyLegalTab()
                    }
                }
            }
        }
    }
}

private fun destinationIcon(destination: AppDestination, selected: Boolean): ImageVector = when (destination) {
    AppDestination.HOME -> if (selected) Icons.Rounded.Home else Icons.Outlined.Home
    AppDestination.SESSION -> if (selected) Icons.Rounded.Analytics else Icons.Outlined.Analytics
    AppDestination.COMPARE -> if (selected) Icons.Rounded.CompareArrows else Icons.Outlined.CompareArrows
    AppDestination.VERSIONS -> if (selected) Icons.Rounded.History else Icons.Outlined.History
    AppDestination.PRIVACY -> if (selected) Icons.Rounded.Shield else Icons.Outlined.Shield
}

@Composable
private fun RunSelectorBar(
    runs: List<RunHandle>,
    selectedRunId: String?,
    compareRunId: String?,
    showCompareSelector: Boolean,
    onSelectRun: (String) -> Unit,
    onSelectCompareRun: (String?) -> Unit
) {
    val semantic = LocalSemanticColors.current
    val primaryColor = MaterialTheme.colorScheme.primary
    val compareColor = semantic.compare

    var primaryExpanded by remember { mutableStateOf(false) }
    var compareExpanded by remember { mutableStateOf(false) }

    val selected = remember(runs, selectedRunId) { runs.firstOrNull { it.id == selectedRunId } }
    val compare = remember(runs, compareRunId) { runs.firstOrNull { it.id == compareRunId } }
    val shape = RoundedCornerShape(14.dp)

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 12.dp, top = 8.dp, end = 12.dp, bottom = 2.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(shape)
                .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
                .background(MaterialTheme.colorScheme.surface)
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { primaryExpanded = true }
                    .padding(horizontal = 12.dp, vertical = 9.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                BadgePill(text = "Primary", color = primaryColor)
                Text(
                    text = selected?.name ?: "Select a run",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                Icon(
                    imageVector = Icons.Rounded.ExpandMore,
                    contentDescription = "Choose primary run",
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(18.dp)
                )
            }

            if (showCompareSelector) {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant, thickness = 0.5.dp)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(enabled = runs.size >= 2) { compareExpanded = true }
                        .padding(horizontal = 12.dp, vertical = 9.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    BadgePill(text = "Compare", color = compareColor)
                    Text(
                        text = compare?.name ?: "None selected",
                        style = MaterialTheme.typography.bodyMedium,
                        color = if (compare != null) MaterialTheme.colorScheme.onSurface
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    Icon(
                        imageVector = Icons.Rounded.ExpandMore,
                        contentDescription = "Choose comparison run",
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(18.dp)
                    )
                }
            }
        }

        DropdownMenu(expanded = primaryExpanded, onDismissRequest = { primaryExpanded = false }) {
            runs.take(60).forEach { run ->
                DropdownMenuItem(
                    text = {
                        Text(
                            text = run.name,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.width(260.dp)
                        )
                    },
                    onClick = {
                        primaryExpanded = false
                        onSelectRun(run.id)
                    }
                )
            }
        }

        DropdownMenu(expanded = compareExpanded, onDismissRequest = { compareExpanded = false }) {
            DropdownMenuItem(
                text = { Text("None") },
                onClick = {
                    compareExpanded = false
                    onSelectCompareRun(null)
                }
            )
            runs.take(60).forEach { run ->
                DropdownMenuItem(
                    text = {
                        Text(
                            text = run.name,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.width(260.dp)
                        )
                    },
                    onClick = {
                        compareExpanded = false
                        onSelectCompareRun(run.id)
                    }
                )
            }
        }
    }
}
