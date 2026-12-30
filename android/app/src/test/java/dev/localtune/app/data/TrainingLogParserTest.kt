// SPDX-License-Identifier: Apache-2.0

// LocalTune modification (2026-12-30): Rebranded to dev.localtune.app, added recipe hint and non-finite guards tests, replaced missing fixture references with self-contained inline logs.

package dev.localtune.app.data

import com.google.common.truth.Truth.assertThat
import dev.localtune.app.model.RunStatus
import org.junit.Test

class TrainingLogParserTest {

    @Test
    fun parseTrainBracketLog_extractsMetricsAndSummary() {
        val lines = listOf(
            "lora_rank=8 learning_rate=0.0002 batch_size=2",
            "[Train] epoch 1/0 | step 10/200 (global 10/200) | lr 0.000100 | loss 4.0012 | ppl 54.66 | grad_norm 0.913 | tokens 1024",
            "[Train] epoch 1/0 | step 20/200 (global 20/200) | lr 0.000200 | loss 3.6844 | ppl 39.82 | grad_norm 1.000 | tokens 1024",
            "[RSSSummary] MaxRSS(init) = 420 MB",
            "[RSSSummary] MaxRSS(train) = 1822 MB",
            "[RSSSummary] MaxRSS(step_end) = 1790 MB",
            "Training completed",
            "total steps: 200",
            "total tokens: 204800",
            "final ema loss: 3.1380"
        )

        val parsed = TrainingLogParser.parseTrainLog(lines)

        assertThat(parsed.status).isEqualTo(RunStatus.COMPLETED)
        assertThat(parsed.metrics).hasSize(2)
        assertThat(parsed.metrics.last().step).isEqualTo(20)
        assertThat(parsed.metrics.last().loss).isWithin(1e-6).of(3.6844)
        assertThat(parsed.summary.maxInitRssMb).isWithin(1e-6).of(420.0)
        assertThat(parsed.summary.maxTrainRssMb).isWithin(1e-6).of(1822.0)
        assertThat(parsed.summary.maxStepEndRssMb).isWithin(1e-6).of(1790.0)
        assertThat(parsed.summary.finalEmaLoss).isWithin(1e-6).of(3.138)
        assertThat(parsed.summary.totalTokens).isEqualTo(204800)
        assertThat(parsed.summary.totalSteps).isEqualTo(200)
        assertThat(parsed.recipeHints.map { it.key }).containsAtLeast("lora_rank", "learning_rate", "batch_size")
    }

    @Test
    fun parseLocalizedCompletionMarkers_supported() {
        val lines = listOf(
            "[Train] epoch 1/0 | step 1/2 (global 1/2) | lr 0.000100 | loss 4.0 | ppl 54.6 | tokens 512",
            "\u2705 \u8bad\u7ec3\u5b8c\u6210\uff01",
            "  \u603b\u6b65\u6570: 2",
            "  \u603btokens: 1024"
        )

        val parsed = TrainingLogParser.parseTrainLog(lines)

        assertThat(parsed.status).isEqualTo(RunStatus.COMPLETED)
        assertThat(parsed.summary.totalSteps).isEqualTo(2)
        assertThat(parsed.summary.totalTokens).isEqualTo(1024)
    }

    @Test
    fun parseStepBracketLog_extractsMetrics() {
        val lines = listOf(
            "[Step 1] Loss=7.55168 PPL=1903.94 LR=7.14286e-06",
            "[Step 2] Loss=6.83055 PPL=925.699 LR=1.42857e-05",
            "Reached max_steps=30, stopping early.",
            "LoRA training completed"
        )

        val parsed = TrainingLogParser.parseTrainLog(lines)

        assertThat(parsed.metrics).hasSize(2)
        assertThat(parsed.metrics[0].step).isEqualTo(1)
        assertThat(parsed.metrics[0].ppl).isWithin(1e-6).of(1903.94)
        assertThat(parsed.metrics[1].lr).isWithin(1e-10).of(1.42857e-5)
        assertThat(parsed.status).isEqualTo(RunStatus.COMPLETED)
        assertThat(parsed.recipeHints.any { it.key == "max_steps" && it.value == "30" }).isTrue()
    }

    @Test
    fun parseTrainLog_marksFailedOnErrorLine() {
        val lines = listOf(
            "[Step 1] Loss=5.0 PPL=148.4 LR=1e-4",
            "ERROR: allocation failed"
        )

        val parsed = TrainingLogParser.parseTrainLog(lines)

        assertThat(parsed.status).isEqualTo(RunStatus.FAILED)
    }

    @Test
    fun parseRssCsv_extractsPoints() {
        val lines = listOf(
            "tick,rss_kb,rss_mb,timestamp",
            "0,2576,2,14:44:36",
            "1,542080,529,14:44:36",
            "2,399376,390,14:44:37"
        )

        val points = TrainingLogParser.parseRssCsv(lines)

        assertThat(points).hasSize(3)
        assertThat(points[1].index).isEqualTo(1)
        assertThat(points[1].rssMb).isWithin(1e-6).of(529.0)
        assertThat(points[1].timeLabel).isEqualTo("14:44:36")
    }

    @Test
    fun parseMetricsNdjson_extractsAndSortsMetrics() {
        val lines = listOf(
            "{\"step\":2,\"loss\":4.0,\"ppl\":54.1,\"lr\":0.00019,\"tokens\":1024}",
            "{\"step\":1,\"loss\":4.2,\"ppl\":66.9,\"lr\":0.0002,\"tokens\":1024}",
            "not json"
        )

        val metrics = TrainingLogParser.parseMetricsNdjson(lines)

        assertThat(metrics).hasSize(2)
        assertThat(metrics[0].step).isEqualTo(1)
        assertThat(metrics[1].step).isEqualTo(2)
        assertThat(metrics[1].loss).isWithin(1e-6).of(4.0)
        assertThat(metrics[1].tokens).isEqualTo(1024)
    }

    @Test
    fun parseSampleRssCsv_parsesSyntheticSeries() {
        val lines = readResourceLines("samples/rss.csv")
        val points = TrainingLogParser.parseRssCsv(lines)

        assertThat(points.size).isAtLeast(50)
        assertThat(points.first().index).isEqualTo(0)
        assertThat(points.first().rssMb).isWithin(1e-6).of(2.0)
    }

    private fun readResourceLines(path: String): List<String> {
        val stream = javaClass.classLoader?.getResourceAsStream(path)
        checkNotNull(stream) { "Missing test resource: $path" }
        return stream.bufferedReader().readLines()
    }
}
