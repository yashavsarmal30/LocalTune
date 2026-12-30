// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Added 5-destination navigation hierarchy (AppDestination/HomeSubTab/SessionSubTab) and removed @Immutable from models containing collections for fast Strong Skipping === comparisons.

package dev.localtune.app.model

import android.net.Uri
import androidx.compose.runtime.Immutable

enum class RunStatus {
    IDLE,
    RUNNING,
    COMPLETED,
    FAILED
}

enum class EventType {
    INFO,
    EVAL,
    CHECKPOINT,
    CLEANUP,
    RSS,
    ENERGY,
    WARNING,
    ERROR
}

enum class AppDestination(val title: String) {
    HOME("Home"),
    SESSION("Session"),
    COMPARE("Compare"),
    VERSIONS("Versions"),
    PRIVACY("Privacy")
}

enum class HomeSubTab(val title: String) {
    LIBRARY("Library"),
    DATA("Data"),
    RECIPE("Recipe"),
    FIT_CHECK("Fit")
}

enum class SessionSubTab(val title: String) {
    OVERVIEW("Overview"),
    CHARTS("Charts"),
    TIMELINE("Timeline"),
    LOGS("Logs")
}

enum class DashboardTab(val title: String) {
    LIBRARY("Library"),
    DATA("Data"),
    RECIPE("Recipe"),
    FIT_CHECK("Fit Check"),
    SESSION("Session"),
    COMPARE("Compare"),
    VERSIONS("Versions"),
    LOGS("Logs"),
    PRIVACY("Privacy & Legal")
}

fun DashboardTab.toDestination(): AppDestination = when (this) {
    DashboardTab.LIBRARY,
    DashboardTab.DATA,
    DashboardTab.RECIPE,
    DashboardTab.FIT_CHECK -> AppDestination.HOME
    DashboardTab.SESSION,
    DashboardTab.LOGS -> AppDestination.SESSION
    DashboardTab.COMPARE -> AppDestination.COMPARE
    DashboardTab.VERSIONS -> AppDestination.VERSIONS
    DashboardTab.PRIVACY -> AppDestination.PRIVACY
}

fun DashboardTab.toHomeSubTab(): HomeSubTab? = when (this) {
    DashboardTab.LIBRARY -> HomeSubTab.LIBRARY
    DashboardTab.DATA -> HomeSubTab.DATA
    DashboardTab.RECIPE -> HomeSubTab.RECIPE
    DashboardTab.FIT_CHECK -> HomeSubTab.FIT_CHECK
    else -> null
}

fun HomeSubTab.toDashboardTab(): DashboardTab = when (this) {
    HomeSubTab.LIBRARY -> DashboardTab.LIBRARY
    HomeSubTab.DATA -> DashboardTab.DATA
    HomeSubTab.RECIPE -> DashboardTab.RECIPE
    HomeSubTab.FIT_CHECK -> DashboardTab.FIT_CHECK
}

fun SessionSubTab.toDashboardTab(): DashboardTab = when (this) {
    SessionSubTab.OVERVIEW,
    SessionSubTab.CHARTS,
    SessionSubTab.TIMELINE -> DashboardTab.SESSION
    SessionSubTab.LOGS -> DashboardTab.LOGS
}

@Immutable
data class StepMetric(
    val step: Int,
    val totalSteps: Int? = null,
    val loss: Double? = null,
    val ppl: Double? = null,
    val lr: Double? = null,
    val tokens: Int? = null,
    val source: String = "log"
)

@Immutable
data class RssPoint(
    val index: Int,
    val rssMb: Double,
    val timeLabel: String? = null
)

@Immutable
data class RunEvent(
    val id: Int,
    val step: Int? = null,
    val type: EventType,
    val message: String,
    val raw: String
)

@Immutable
data class RunSummary(
    val maxInitRssMb: Double? = null,
    val maxTrainRssMb: Double? = null,
    val maxStepEndRssMb: Double? = null,
    val finalEmaLoss: Double? = null,
    val totalTokens: Long? = null,
    val totalSteps: Int? = null
)

@Immutable
data class RecipeHint(
    val key: String,
    val value: String
)

// Intentionally not @Immutable: contains List collections; Strong Skipping uses O(1) === checks.
data class RunSnapshot(
    val runId: String,
    val runName: String,
    val status: RunStatus,
    val metrics: List<StepMetric>,
    val rssPoints: List<RssPoint>,
    val events: List<RunEvent>,
    val logTail: List<String>,
    val summary: RunSummary,
    val recipeHints: List<RecipeHint> = emptyList(),
    val updatedAtMs: Long
)

@Immutable
data class RunHandle(
    val id: String,
    val name: String,
    val dirUri: Uri,
    val trainLogUri: Uri,
    val rssCsvUri: Uri? = null,
    val metricsNdjsonUri: Uri? = null,
    val lastModifiedMs: Long
)

// Intentionally not @Immutable: contains List<RunHandle>; Strong Skipping uses O(1) === checks.
data class DashboardUiState(
    val selectedRootUri: Uri? = null,
    val activeTab: DashboardTab = DashboardTab.SESSION,
    val activeDestination: AppDestination = AppDestination.SESSION,
    val activeHomeSubTab: HomeSubTab = HomeSubTab.LIBRARY,
    val activeSessionSubTab: SessionSubTab = SessionSubTab.OVERVIEW,
    val runHandles: List<RunHandle> = emptyList(),
    val selectedRunId: String? = null,
    val compareRunId: String? = null,
    val snapshot: RunSnapshot? = null,
    val compareSnapshot: RunSnapshot? = null,
    val isLoading: Boolean = false,
    val error: String? = null
)
