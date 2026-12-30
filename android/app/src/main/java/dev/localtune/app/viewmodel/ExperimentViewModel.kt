// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Rebranded to dev.localtune.app, removed demo mode and fake metrics, enforced IO-only disk access, bounded SAF traversal, and atomic StateFlow updates.

package dev.localtune.app.viewmodel

import android.app.Application
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import dev.localtune.app.data.TrainingLogParser
import dev.localtune.app.model.AppDestination
import dev.localtune.app.model.DashboardTab
import dev.localtune.app.model.DashboardUiState
import dev.localtune.app.model.HomeSubTab
import dev.localtune.app.model.RunHandle
import dev.localtune.app.model.RunSnapshot
import dev.localtune.app.model.RunStatus
import dev.localtune.app.model.SessionSubTab
import dev.localtune.app.model.StepMetric
import dev.localtune.app.model.toDashboardTab
import dev.localtune.app.model.toDestination
import dev.localtune.app.model.toHomeSubTab
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException

class ExperimentViewModel(application: Application) : AndroidViewModel(application) {

    private val resolver = application.contentResolver
    private val _uiState = MutableStateFlow(DashboardUiState())
    val uiState: StateFlow<DashboardUiState> = _uiState.asStateFlow()

    private var scanJob: Job? = null
    private var pollingJob: Job? = null

    init {
        viewModelScope.launch(Dispatchers.IO) {
            val prefs = getApplication<Application>().getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val rawUri = prefs.getString(KEY_LAST_ROOT_URI, null)
            if (!rawUri.isNullOrBlank()) {
                val uri = Uri.parse(rawUri)
                _uiState.update { it.copy(selectedRootUri = uri, isLoading = true) }
                scanRuns(uri)
            }
        }
    }

    fun selectTab(tab: DashboardTab) {
        _uiState.update { state ->
            val destination = tab.toDestination()
            val homeSub = tab.toHomeSubTab() ?: state.activeHomeSubTab
            val sessionSub = when (tab) {
                DashboardTab.LOGS -> SessionSubTab.LOGS
                DashboardTab.SESSION -> if (state.activeSessionSubTab == SessionSubTab.LOGS) {
                    SessionSubTab.OVERVIEW
                } else {
                    state.activeSessionSubTab
                }
                else -> state.activeSessionSubTab
            }
            state.copy(
                activeTab = tab,
                activeDestination = destination,
                activeHomeSubTab = homeSub,
                activeSessionSubTab = sessionSub
            )
        }
    }

    fun selectDestination(destination: AppDestination) {
        _uiState.update { state ->
            val nextTab = when (destination) {
                AppDestination.HOME -> state.activeHomeSubTab.toDashboardTab()
                AppDestination.SESSION -> state.activeSessionSubTab.toDashboardTab()
                AppDestination.COMPARE -> DashboardTab.COMPARE
                AppDestination.VERSIONS -> DashboardTab.VERSIONS
                AppDestination.PRIVACY -> DashboardTab.PRIVACY
            }
            state.copy(
                activeDestination = destination,
                activeTab = nextTab
            )
        }
    }

    fun selectHomeSubTab(subTab: HomeSubTab) {
        _uiState.update { state ->
            state.copy(
                activeDestination = AppDestination.HOME,
                activeHomeSubTab = subTab,
                activeTab = subTab.toDashboardTab()
            )
        }
    }

    fun selectSessionSubTab(subTab: SessionSubTab) {
        _uiState.update { state ->
            state.copy(
                activeDestination = AppDestination.SESSION,
                activeSessionSubTab = subTab,
                activeTab = subTab.toDashboardTab()
            )
        }
    }

    fun clearError() {
        _uiState.update { it.copy(error = null) }
    }

    fun clearSelection() {
        scanJob?.cancel()
        pollingJob?.cancel()
        viewModelScope.launch(Dispatchers.IO) {
            getApplication<Application>()
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .remove(KEY_LAST_ROOT_URI)
                .apply()
        }
        _uiState.update {
            DashboardUiState(
                activeTab = it.activeTab,
                activeDestination = it.activeDestination,
                activeHomeSubTab = it.activeHomeSubTab,
                activeSessionSubTab = it.activeSessionSubTab
            )
        }
    }

    fun onDirectoryPicked(uri: Uri) {
        try {
            resolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        } catch (_: SecurityException) {
            // Some document providers do not persist grants; still attempt immediate local read.
        }

        viewModelScope.launch(Dispatchers.IO) {
            getApplication<Application>()
                .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_LAST_ROOT_URI, uri.toString())
                .apply()
        }

        pollingJob?.cancel()
        _uiState.update {
            it.copy(
                selectedRootUri = uri,
                error = null,
                isLoading = true,
                runHandles = emptyList(),
                selectedRunId = null,
                compareRunId = null,
                snapshot = null,
                compareSnapshot = null
            )
        }
        scanRuns(uri)
    }

    fun refreshNow() {
        val root = _uiState.value.selectedRootUri ?: return
        scanRuns(root)
    }

    fun selectRun(runId: String) {
        _uiState.update { state ->
            val adjustedCompare = state.compareRunId?.takeIf { it != runId }
            state.copy(
                selectedRunId = runId,
                compareRunId = adjustedCompare,
                compareSnapshot = if (adjustedCompare == null) null else state.compareSnapshot
            )
        }
        startPolling(runId)
    }

    fun selectComparisonRun(runId: String?) {
        _uiState.update { state ->
            val nextCompare = runId?.takeIf { it != state.selectedRunId }
            state.copy(
                compareRunId = nextCompare,
                compareSnapshot = if (nextCompare == null) null else state.compareSnapshot
            )
        }
        _uiState.value.selectedRunId?.let(::startPolling)
    }

    private fun scanRuns(rootUri: Uri) {
        scanJob?.cancel()
        scanJob = viewModelScope.launch(Dispatchers.IO) {
            try {
                val root = DocumentFile.fromTreeUri(getApplication(), rootUri)
                if (root == null || !root.exists() || !root.isDirectory) {
                    _uiState.update {
                        it.copy(
                            isLoading = false,
                            error = "Cannot open selected local folder. Re-select a folder with read access."
                        )
                    }
                    return@launch
                }

                val runs = discoverRuns(root)
                currentCoroutineContext().ensureActive()

                var activeId: String? = null
                _uiState.update { state ->
                    activeId = when {
                        runs.isEmpty() -> null
                        state.selectedRunId != null && runs.any { it.id == state.selectedRunId } -> state.selectedRunId
                        else -> runs.first().id
                    }
                    val compareId = when {
                        runs.isEmpty() -> null
                        state.compareRunId != null &&
                            runs.any { it.id == state.compareRunId } &&
                            state.compareRunId != activeId -> state.compareRunId
                        else -> runs.firstOrNull { it.id != activeId }?.id
                    }
                    state.copy(
                        isLoading = false,
                        runHandles = runs,
                        selectedRunId = activeId,
                        compareRunId = compareId,
                        snapshot = if (activeId == null) null else state.snapshot,
                        compareSnapshot = if (compareId == null) null else state.compareSnapshot,
                        error = if (runs.isEmpty()) "No train.log found under this local folder." else null
                    )
                }

                val nextRunId = activeId
                if (nextRunId != null) {
                    startPolling(nextRunId)
                } else {
                    pollingJob?.cancel()
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: SecurityException) {
                _uiState.update {
                    it.copy(
                        isLoading = false,
                        error = "Permission revoked for the selected folder. Please choose it again."
                    )
                }
            } catch (_: IOException) {
                _uiState.update {
                    it.copy(
                        isLoading = false,
                        error = "Failed to read local run directory."
                    )
                }
            }
        }
    }

    private fun startPolling(runId: String) {
        pollingJob?.cancel()
        pollingJob = viewModelScope.launch(Dispatchers.IO) {
            while (true) {
                currentCoroutineContext().ensureActive()
                val state = _uiState.value
                if (state.selectedRunId != runId) break
                val run = state.runHandles.firstOrNull { it.id == runId } ?: break

                val snapshot = try {
                    parseRunSnapshot(run)
                } catch (ce: CancellationException) {
                    throw ce
                } catch (_: Exception) {
                    _uiState.update {
                        if (it.selectedRunId == runId) {
                            it.copy(error = "Unable to read logs for ${run.name}.")
                        } else {
                            it
                        }
                    }
                    break
                }

                val compareRun = state.compareRunId
                    ?.takeIf { it != runId }
                    ?.let { compareId -> state.runHandles.firstOrNull { it.id == compareId } }

                val compareSnapshot = compareRun?.let { candidate ->
                    runCatching { parseRunSnapshot(candidate) }.getOrNull()
                }

                _uiState.update { current ->
                    if (current.selectedRunId != runId) {
                        current
                    } else {
                        current.copy(
                            snapshot = snapshot,
                            compareSnapshot = compareSnapshot
                        )
                    }
                }

                val delayMs = if (snapshot.status == RunStatus.RUNNING) POLL_FAST_MS else POLL_SLOW_MS
                delay(delayMs)
            }
        }
    }

    private suspend fun discoverRuns(root: DocumentFile): List<RunHandle> {
        val runs = mutableListOf<RunHandle>()
        var visitedDirs = 0

        suspend fun walk(dir: DocumentFile, relPath: String, depth: Int) {
            currentCoroutineContext().ensureActive()
            if (depth > MAX_SCAN_DEPTH || visitedDirs >= MAX_DIRS_VISITED || runs.size >= MAX_RUNS) return
            if (!dir.isDirectory) return
            visitedDirs++

            val children = runCatching { dir.listFiles().toList() }.getOrDefault(emptyList())
            if (children.isEmpty()) return

            val train = children.firstOrNull { it.isFile && it.name == "train.log" }
            if (train != null) {
                val rss = children.firstOrNull { it.isFile && it.name == "rss.csv" }
                val ndjson = children.firstOrNull {
                    it.isFile && (it.name == "metrics.ndjson" || it.name == "metrics.jsonl")
                }
                val runName = if (relPath.isBlank()) {
                    dir.name ?: "run"
                } else {
                    relPath
                }
                val lastModified = listOfNotNull(
                    train.lastModified(),
                    rss?.lastModified(),
                    ndjson?.lastModified()
                ).maxOrNull() ?: 0L

                runs += RunHandle(
                    id = dir.uri.toString(),
                    name = runName,
                    dirUri = dir.uri,
                    trainLogUri = train.uri,
                    rssCsvUri = rss?.uri,
                    metricsNdjsonUri = ndjson?.uri,
                    lastModifiedMs = lastModified
                )
            }

            for (child in children) {
                if (runs.size >= MAX_RUNS || visitedDirs >= MAX_DIRS_VISITED) break
                if (child.isDirectory) {
                    val childName = child.name ?: "folder"
                    val nextPath = if (relPath.isBlank()) childName else "$relPath/$childName"
                    walk(child, nextPath, depth + 1)
                }
            }
        }

        walk(root, "", 0)
        return runs.sortedByDescending { it.lastModifiedMs }
    }

    private suspend fun parseRunSnapshot(run: RunHandle): RunSnapshot = withContext(Dispatchers.IO) {
        val logLines = readLastLines(run.trainLogUri, MAX_LOG_LINES)
        val parsedLog = TrainingLogParser.parseTrainLog(logLines)

        val rssPoints = run.rssCsvUri
            ?.let { runCatching { readLastLines(it, MAX_RSS_LINES) }.getOrNull() }
            ?.let { TrainingLogParser.parseRssCsv(it) }
            ?: emptyList()

        val ndjsonMetrics = run.metricsNdjsonUri
            ?.let { runCatching { readLastLines(it, MAX_NDJSON_LINES) }.getOrNull() }
            ?.let { TrainingLogParser.parseMetricsNdjson(it) }
            ?: emptyList()

        val mergedMetrics = mergeMetrics(parsedLog.metrics, ndjsonMetrics)

        RunSnapshot(
            runId = run.id,
            runName = run.name,
            status = if (ndjsonMetrics.isNotEmpty() && parsedLog.status == RunStatus.IDLE) {
                RunStatus.RUNNING
            } else {
                parsedLog.status
            },
            metrics = mergedMetrics,
            rssPoints = rssPoints,
            events = parsedLog.events.takeLast(MAX_EVENT_LINES),
            logTail = logLines.takeLast(MAX_LOG_TAIL_LINES),
            summary = parsedLog.summary,
            recipeHints = parsedLog.recipeHints,
            updatedAtMs = System.currentTimeMillis()
        )
    }

    private fun mergeMetrics(logMetrics: List<StepMetric>, ndjsonMetrics: List<StepMetric>): List<StepMetric> {
        if (ndjsonMetrics.isEmpty()) return logMetrics
        if (logMetrics.isEmpty()) return ndjsonMetrics

        val map = linkedMapOf<Int, StepMetric>()
        for (m in logMetrics) {
            map[m.step] = m
        }
        for (m in ndjsonMetrics) {
            val cur = map[m.step]
            map[m.step] = if (cur == null) {
                m
            } else {
                StepMetric(
                    step = m.step,
                    totalSteps = m.totalSteps ?: cur.totalSteps,
                    loss = m.loss ?: cur.loss,
                    ppl = m.ppl ?: cur.ppl,
                    lr = m.lr ?: cur.lr,
                    tokens = m.tokens ?: cur.tokens,
                    source = "merge"
                )
            }
        }
        return map.values.sortedBy { it.step }
    }

    private fun readLastLines(uri: Uri, maxLines: Int): List<String> {
        val deque = ArrayDeque<String>(maxLines.coerceAtMost(4096))
        resolver.openInputStream(uri)?.bufferedReader()?.useLines { sequence ->
            sequence.forEach { rawLine ->
                val line = if (rawLine.length > MAX_LINE_CHARS) {
                    rawLine.substring(0, MAX_LINE_CHARS)
                } else {
                    rawLine
                }
                if (deque.size == maxLines) {
                    deque.removeFirst()
                }
                deque.addLast(line)
            }
        }
        return deque.toList()
    }

    override fun onCleared() {
        scanJob?.cancel()
        pollingJob?.cancel()
        super.onCleared()
    }

    companion object {
        private const val PREFS_NAME = "localtune_app"
        private const val KEY_LAST_ROOT_URI = "last_root_uri"

        private const val MAX_SCAN_DEPTH = 6
        private const val MAX_DIRS_VISITED = 500
        private const val MAX_RUNS = 100
        private const val MAX_LINE_CHARS = 2048
        private const val MAX_LOG_LINES = 20000
        private const val MAX_LOG_TAIL_LINES = 1000
        private const val MAX_RSS_LINES = 12000
        private const val MAX_NDJSON_LINES = 20000
        private const val MAX_EVENT_LINES = 500

        private const val POLL_FAST_MS = 1500L
        private const val POLL_SLOW_MS = 3500L
    }
}
