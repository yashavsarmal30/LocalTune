// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Rebranded to dev.localtune.app, precompiled NDJSON regexes, guarded non-finite values, added read-only recipe hint parsing, and removed legacy assumptions.

package dev.localtune.app.data

import dev.localtune.app.model.EventType
import dev.localtune.app.model.RecipeHint
import dev.localtune.app.model.RssPoint
import dev.localtune.app.model.RunEvent
import dev.localtune.app.model.RunStatus
import dev.localtune.app.model.RunSummary
import dev.localtune.app.model.StepMetric

object TrainingLogParser {

    data class ParsedTrainLog(
        val metrics: List<StepMetric>,
        val events: List<RunEvent>,
        val summary: RunSummary,
        val status: RunStatus,
        val recipeHints: List<RecipeHint> = emptyList()
    )

    private data class MutableMetric(
        val step: Int,
        var totalSteps: Int? = null,
        var loss: Double? = null,
        var ppl: Double? = null,
        var lr: Double? = null,
        var tokens: Int? = null,
        var source: String = "log"
    ) {
        fun toImmutable(): StepMetric {
            return StepMetric(
                step = step,
                totalSteps = totalSteps,
                loss = loss,
                ppl = ppl,
                lr = lr,
                tokens = tokens,
                source = source
            )
        }
    }

    private val trainBracketPattern = Regex(
        """\[Train\].*?global\s+(\d+)/(\d+).*?\|\s*lr\s*([-+0-9.eE]+)\s*\|\s*loss\s*([-+0-9.eE]+)\s*\|\s*ppl\s*([-+0-9.eE]+).*?tokens\s+(\d+)"""
    )

    private val stepBracketPattern = Regex(
        """\[Step\s+(\d+)\]\s+Loss=([-+0-9.eE]+)\s+PPL=([-+0-9.eE]+)\s+LR=([-+0-9.eE]+)"""
    )

    private val rssSummaryPattern = Regex(
        """\[RSSSummary\]\s+MaxRSS\((init|train|step_end)\)\s*=\s*([-+0-9.eE]+)\s*MB"""
    )

    private val finalEmaPattern = Regex(
        """(?:final\s*ema|ema)\s*loss[:]?\s*([-+0-9.eE]+)""",
        RegexOption.IGNORE_CASE
    )
    private val totalTokensPattern = Regex(
        """(?:total\s*tokens|tokens|\u603btokens)[:]?\s*(\d+)""",
        RegexOption.IGNORE_CASE
    )
    private val totalStepsPattern = Regex(
        """(?:total\s*steps|steps|\u603b\u6b65\u6570)[:]?\s*(\d+)""",
        RegexOption.IGNORE_CASE
    )
    private val stepInEventPattern = Regex("""(?:global\s+|step=)(\d+)""")

    // Safe read-only parameter extraction for the Recipe tab (no executable strings).
    private val recipeKeyPattern = Regex(
        """\b(lora_r|lora_rank|lora_alpha|lora_dropout|learning_rate|lr|batch_size|micro_batch_size|grad_accum|seq_len|max_seq_len|max_steps|epochs|warmup_steps|weight_decay|optimizer|precision)\s*[:=]\s*([A-Za-z0-9._eE+-]{1,32})""",
        RegexOption.IGNORE_CASE
    )

    // Precompiled NDJSON field matchers avoid compiling Regex per log line.
    private val ndjsonStepPattern = Regex(""""step"\s*:\s*([-+0-9]+)""")
    private val ndjsonTotalStepsPattern = Regex(""""total_steps"\s*:\s*([-+0-9]+)""")
    private val ndjsonTokensPattern = Regex(""""tokens"\s*:\s*([-+0-9]+)""")
    private val ndjsonLossPattern = Regex(""""loss"\s*:\s*([-+0-9.eE]+)""")
    private val ndjsonPplPattern = Regex(""""ppl"\s*:\s*([-+0-9.eE]+)""")
    private val ndjsonLrPattern = Regex(""""lr"\s*:\s*([-+0-9.eE]+)""")

    private const val COMPLETE_LOCALIZED_MARKER = "\u8bad\u7ec3\u5b8c\u6210"

    fun parseTrainLog(lines: List<String>): ParsedTrainLog {
        val metrics = linkedMapOf<Int, MutableMetric>()
        val events = mutableListOf<RunEvent>()
        val recipeMap = linkedMapOf<String, String>()

        var maxInitRss: Double? = null
        var maxTrainRss: Double? = null
        var maxStepEndRss: Double? = null
        var finalEmaLoss: Double? = null
        var totalTokens: Long? = null
        var totalSteps: Int? = null

        var hasCompletionMarker = false
        var hasFailureMarker = false
        var nextEventId = 0

        for (line in lines) {
            parseTrainLine(line, metrics)

            val rssMatch = rssSummaryPattern.find(line)
            if (rssMatch != null) {
                val group = rssMatch.groupValues[1]
                val value = rssMatch.groupValues[2].toFiniteDoubleOrNull()
                if (value != null) {
                    when (group) {
                        "init" -> maxInitRss = value
                        "train" -> maxTrainRss = value
                        "step_end" -> maxStepEndRss = value
                    }
                }
            }

            finalEmaPattern.find(line)?.groupValues?.getOrNull(1)?.toFiniteDoubleOrNull()?.let {
                finalEmaLoss = it
            }
            totalTokensPattern.find(line)?.groupValues?.getOrNull(1)?.toLongOrNull()?.let {
                totalTokens = it
            }
            totalStepsPattern.find(line)?.groupValues?.getOrNull(1)?.toIntOrNull()?.let {
                totalSteps = it
            }

            extractRecipeHints(line, recipeMap)

            val lower = line.lowercase()
            if (
                "training completed" in lower ||
                "lora training completed" in lower ||
                COMPLETE_LOCALIZED_MARKER in line
            ) {
                hasCompletionMarker = true
            }
            if ("error" in lower || "failed" in lower) {
                hasFailureMarker = true
            }

            classifyEvent(line)?.let { type ->
                val step = stepInEventPattern.find(line)?.groupValues?.getOrNull(1)?.toIntOrNull()
                events += RunEvent(
                    id = nextEventId++,
                    step = step,
                    type = type,
                    message = line,
                    raw = line
                )
            }
        }

        val mergedMetrics = metrics.values
            .map { it.toImmutable() }
            .sortedBy { it.step }

        val status = when {
            hasFailureMarker -> RunStatus.FAILED
            hasCompletionMarker -> RunStatus.COMPLETED
            mergedMetrics.isNotEmpty() -> RunStatus.RUNNING
            else -> RunStatus.IDLE
        }

        val summary = RunSummary(
            maxInitRssMb = maxInitRss,
            maxTrainRssMb = maxTrainRss,
            maxStepEndRssMb = maxStepEndRss,
            finalEmaLoss = finalEmaLoss,
            totalTokens = totalTokens,
            totalSteps = totalSteps
        )

        val hints = recipeMap.entries.map { (k, v) -> RecipeHint(key = k, value = v) }

        return ParsedTrainLog(
            metrics = mergedMetrics,
            events = events,
            summary = summary,
            status = status,
            recipeHints = hints
        )
    }

    private fun extractRecipeHints(line: String, target: MutableMap<String, String>) {
        if (target.size >= MAX_RECIPE_HINTS) return
        // Skip step telemetry lines so per-step LR values do not masquerade as recipe config.
        if (line.startsWith("[Train]") || line.startsWith("[Step ")) return
        for (match in recipeKeyPattern.findAll(line)) {
            val key = match.groupValues[1].lowercase()
            val value = match.groupValues[2]
            if (key !in target && target.size < MAX_RECIPE_HINTS) {
                target[key] = value
            }
        }
    }

    private fun parseTrainLine(line: String, metrics: MutableMap<Int, MutableMetric>) {
        trainBracketPattern.find(line)?.let { match ->
            val step = match.groupValues[1].toIntOrNull() ?: return@let
            val total = match.groupValues[2].toIntOrNull()
            val lr = match.groupValues[3].toFiniteDoubleOrNull()
            val loss = match.groupValues[4].toFiniteDoubleOrNull()
            val ppl = match.groupValues[5].toFiniteDoubleOrNull()
            val tokens = match.groupValues[6].toIntOrNull()
            val metric = metrics.getOrPut(step) { MutableMetric(step) }
            metric.totalSteps = total ?: metric.totalSteps
            metric.lr = lr ?: metric.lr
            metric.loss = loss ?: metric.loss
            metric.ppl = ppl ?: metric.ppl
            metric.tokens = tokens ?: metric.tokens
            metric.source = "train_log"
            return
        }

        stepBracketPattern.find(line)?.let { match ->
            val step = match.groupValues[1].toIntOrNull() ?: return@let
            val loss = match.groupValues[2].toFiniteDoubleOrNull()
            val ppl = match.groupValues[3].toFiniteDoubleOrNull()
            val lr = match.groupValues[4].toFiniteDoubleOrNull()
            val metric = metrics.getOrPut(step) { MutableMetric(step) }
            metric.loss = loss ?: metric.loss
            metric.ppl = ppl ?: metric.ppl
            metric.lr = lr ?: metric.lr
            metric.source = "step_log"
        }
    }

    private fun classifyEvent(line: String): EventType? {
        val lower = line.lowercase()
        return when {
            "[eval]" in lower -> EventType.EVAL
            "[checkpoint]" in lower -> EventType.CHECKPOINT
            "[memcleanup]" in lower -> EventType.CLEANUP
            "[rsssummary]" in lower || "[rssstep]" in lower -> EventType.RSS
            "[energy]" in lower || "sleep_ms" in lower -> EventType.ENERGY
            "\u26a0" in line || "warn" in lower -> EventType.WARNING
            "error" in lower || "failed" in lower -> EventType.ERROR
            "[train]" in lower || "[step " in lower -> EventType.INFO
            else -> null
        }
    }

    fun parseRssCsv(lines: List<String>): List<RssPoint> {
        if (lines.isEmpty()) return emptyList()
        val header = lines.first().split(',').map { it.trim() }
        val hasHeader = header.any { it.equals("rss_mb", ignoreCase = true) }

        val rssIndex = if (hasHeader) {
            header.indexOfFirst { it.equals("rss_mb", ignoreCase = true) }.coerceAtLeast(0)
        } else {
            2
        }
        val tickIndex = if (hasHeader) {
            header.indexOfFirst { it.equals("tick", ignoreCase = true) || it.equals("step", ignoreCase = true) }
        } else {
            0
        }
        val tsIndex = if (hasHeader) {
            header.indexOfFirst { it.equals("timestamp", ignoreCase = true) }
        } else {
            -1
        }

        val start = if (hasHeader) 1 else 0
        val points = mutableListOf<RssPoint>()

        for (i in start until lines.size) {
            val row = lines[i]
            if (row.isBlank()) continue
            val cols = row.split(',')
            val index = if (tickIndex in cols.indices) {
                cols[tickIndex].trim().toIntOrNull() ?: points.size
            } else {
                points.size
            }
            val rss = if (rssIndex in cols.indices) {
                cols[rssIndex].trim().toFiniteDoubleOrNull()
            } else {
                null
            }
            if (rss != null) {
                val ts = if (tsIndex in cols.indices) cols[tsIndex].trim().ifEmpty { null } else null
                points += RssPoint(index = index, rssMb = rss, timeLabel = ts)
            }
        }

        return points
    }

    fun parseMetricsNdjson(lines: List<String>): List<StepMetric> {
        val metrics = mutableListOf<StepMetric>()

        for (line in lines) {
            val trimmed = line.trim()
            if (trimmed.isEmpty() || !trimmed.startsWith("{")) continue

            val step = ndjsonStepPattern.find(trimmed)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: continue
            val metric = StepMetric(
                step = step,
                totalSteps = ndjsonTotalStepsPattern.find(trimmed)?.groupValues?.getOrNull(1)?.toIntOrNull(),
                loss = ndjsonLossPattern.find(trimmed)?.groupValues?.getOrNull(1)?.toFiniteDoubleOrNull(),
                ppl = ndjsonPplPattern.find(trimmed)?.groupValues?.getOrNull(1)?.toFiniteDoubleOrNull(),
                lr = ndjsonLrPattern.find(trimmed)?.groupValues?.getOrNull(1)?.toFiniteDoubleOrNull(),
                tokens = ndjsonTokensPattern.find(trimmed)?.groupValues?.getOrNull(1)?.toIntOrNull(),
                source = "ndjson"
            )
            metrics += metric
        }

        return metrics.sortedBy { it.step }
    }

    private fun String.toFiniteDoubleOrNull(): Double? {
        val parsed = toDoubleOrNull() ?: return null
        return if (parsed.isFinite()) parsed else null
    }

    private const val MAX_RECIPE_HINTS = 16
}
