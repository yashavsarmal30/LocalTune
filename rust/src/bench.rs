// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust offline benchmark harness (`localtune.bench.v1`) and planner sweep
//! (`localtune.memory_matrix.v1`), compatible with `benchmarks/bench_compare.py`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::budget::{evaluate_budget, BudgetRequest};
use crate::gpt2::{Gpt2Model, LoraConfig};
use crate::inspector::{inspect_model_dir, ModelInspection};
use crate::journal::{CheckpointJournal, JournalGeneration};
use crate::json_escape;
use crate::jsonl::DataObjective;
use crate::optim::{Adam, AdamConfig};
use std::fs;
use std::time::Instant;

/// Configuration for a pure-Rust GPT-2 benchmark run.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Local GPT-2 model directory path.
    pub model_dir: std::path::PathBuf,
    /// Sequence length per step (`<= max_position_embeddings`).
    pub seq_len: usize,
    /// LoRA rank (`>= 1`).
    pub lora_rank: usize,
    /// LoRA alpha (`> 0`).
    pub lora_alpha: f32,
    /// Number of warmup steps excluded from timing percentiles.
    pub warmup_iters: usize,
    /// Number of measured steps.
    pub measure_iters: usize,
    /// Whether to run an atomic `CheckpointJournal` write/verify/load/erase roundtrip.
    pub check_journal: bool,
    /// Optional explicit RAM budget for admission sanity check.
    pub max_total_bytes: u64,
}

/// Percentile summary in milliseconds.
#[derive(Debug, Clone)]
pub struct StepStatsMs {
    /// Minimum latency (ms).
    pub min: f64,
    /// Median latency (ms).
    pub p50: f64,
    /// 95th percentile latency (ms).
    pub p95: f64,
    /// Maximum latency (ms).
    pub max: f64,
    /// Arithmetic mean latency (ms).
    pub mean: f64,
}

/// Journal roundtrip benchmark outcome.
#[derive(Debug, Clone, Default)]
pub struct JournalBench {
    /// Whether journal check ran.
    pub checked: bool,
    /// Whether roundtrip succeeded.
    pub ok: bool,
    /// Snapshot tensor count.
    pub tensor_count: usize,
    /// Serialized `state.bin` byte count.
    pub state_bytes: u64,
    /// Write + atomic commit latency (ms).
    pub write_ms: f64,
    /// Verify + reload latency (ms).
    pub verify_load_ms: f64,
    /// Confirmed erase latency (ms).
    pub erase_ms: f64,
}

/// Complete `localtune.bench.v1` report produced by the pure-Rust engine.
#[derive(Debug, Clone)]
pub struct BenchReport {
    /// Sanitized model directory basename (never a raw absolute path).
    pub model_label: String,
    /// Normalized model family.
    pub family: &'static str,
    /// Vocabulary size.
    pub vocab_size: i64,
    /// Hidden width.
    pub hidden_size: i64,
    /// Number of layers.
    pub num_hidden_layers: i64,
    /// Number of attention heads.
    pub num_attention_heads: i64,
    /// Maximum context length.
    pub max_position_embeddings: i64,
    /// Total tensor bytes reported by inspector.
    pub total_tensor_bytes: u64,
    /// Estimated FP32 bytes reported by inspector.
    pub estimated_fp32_bytes: u64,
    /// Warmup steps executed.
    pub warmup_iters: usize,
    /// Measured steps executed.
    pub measure_iters: usize,
    /// Sequence length used.
    pub seq_len: usize,
    /// LoRA rank used.
    pub lora_rank: usize,
    /// LoRA alpha used.
    pub lora_alpha: f32,
    /// Cold inspect duration (ms).
    pub cold_inspect_ms: f64,
    /// Cold weight load + LoRA init duration (ms).
    pub cold_load_ms: f64,
    /// LoRA initialization duration (ms; folded into cold load for pure-Rust loader).
    pub lora_init_ms: f64,
    /// Trainable LoRA tensor count.
    pub trainable_tensors: usize,
    /// Trainable LoRA scalar parameter count.
    pub trainable_params: usize,
    /// Final SFT step loss.
    pub final_loss: f32,
    /// Step latency statistics (ms).
    pub step_ms: StepStatsMs,
    /// Tokens per second derived from mean step latency.
    pub tokens_per_sec: f64,
    /// Measured process peak working-set / RSS high-water mark in bytes (`0` if unsupported by OS).
    pub peak_rss_bytes: u64,
    /// Optional journal roundtrip benchmark.
    pub journal: JournalBench,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn compute_stats(samples: &[f64]) -> StepStatsMs {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sum: f64 = sorted.iter().sum();
    let mean = if sorted.is_empty() {
        0.0
    } else {
        sum / (sorted.len() as f64)
    };
    StepStatsMs {
        min: sorted.first().copied().unwrap_or(0.0),
        p50: percentile_sorted(&sorted, 0.50),
        p95: percentile_sorted(&sorted, 0.95),
        max: sorted.last().copied().unwrap_or(0.0),
        mean,
    }
}

/// Run an offline pure-Rust SFT LoRA benchmark on a local GPT-2 model directory.
pub fn run_gpt2_bench(cfg: &BenchConfig) -> Result<BenchReport, (i32, String)> {
    if cfg.seq_len < 2 || cfg.lora_rank == 0 || cfg.measure_iters == 0 {
        return Err((
            2,
            "seq_len >= 2, lora_rank >= 1, and measure_iters >= 1 are required".to_string(),
        ));
    }
    if !cfg.lora_alpha.is_finite() || cfg.lora_alpha <= 0.0 {
        return Err((2, "lora_alpha must be finite and positive".to_string()));
    }

    let t_ins = Instant::now();
    let info = inspect_model_dir(&cfg.model_dir).map_err(|e| (e.exit_code, e.message))?;
    let cold_inspect_ms = t_ins.elapsed().as_secs_f64() * 1000.0;

    if info.family != "gpt2" {
        return Err((
            3,
            "pure-Rust bench currently supports gpt2 model directories".to_string(),
        ));
    }
    if (cfg.seq_len as i64) >= info.max_position_embeddings {
        return Err((
            2,
            "seq_len + 1 exceeds model max_position_embeddings".to_string(),
        ));
    }

    let max_bytes = if cfg.max_total_bytes > 0 {
        cfg.max_total_bytes
    } else {
        info.estimated_fp32_bytes
            .max(info.total_tensor_bytes)
            .saturating_add(64 * 1024 * 1024)
    };
    let lora_cfg = LoraConfig {
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha,
        seed: 42,
    };

    let t_load = Instant::now();
    let mut model =
        Gpt2Model::from_model_dir(&cfg.model_dir, lora_cfg, max_bytes).map_err(|e| (2, e))?;
    let cold_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let base_before = model.frozen_base_digest();

    let snaps = model.snapshot_adapters();
    let trainable_tensors = snaps.len();
    let trainable_params: usize = snaps.iter().map(|s| s.data.len()).sum();

    let mut optim = Adam::new(AdamConfig::default());
    let vocab = info.vocab_size as usize;
    let input_ids: Vec<usize> = (0..cfg.seq_len).map(|i| i % vocab).collect();
    let targets: Vec<i64> = (1..=cfg.seq_len).map(|i| (i % vocab) as i64).collect();

    for _ in 0..cfg.warmup_iters {
        let loss = model
            .train_step(&mut optim, &input_ids, &targets)
            .map_err(|e| (6, e))?;
        if !loss.is_finite() {
            return Err((6, "non-finite loss during benchmark warmup".to_string()));
        }
    }

    let mut step_samples = Vec::with_capacity(cfg.measure_iters);
    let mut final_loss = 0.0_f32;
    for _ in 0..cfg.measure_iters {
        let t0 = Instant::now();
        let loss = model
            .train_step(&mut optim, &input_ids, &targets)
            .map_err(|e| (6, e))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !loss.is_finite() {
            return Err((6, "non-finite loss during benchmark".to_string()));
        }
        final_loss = loss;
        step_samples.push(elapsed_ms);
    }

    if model.frozen_base_digest() != base_before {
        return Err((
            6,
            "frozen base digest mutated during benchmark run".to_string(),
        ));
    }

    let step_ms = compute_stats(&step_samples);
    let tokens_per_sec = if step_ms.mean > 0.0 {
        (cfg.seq_len as f64) / (step_ms.mean / 1000.0)
    } else {
        0.0
    };

    let journal = if cfg.check_journal {
        run_journal_roundtrip(&model, &optim, &info.fingerprint)?
    } else {
        JournalBench::default()
    };
    let peak_rss_bytes = crate::platform::peak_rss_bytes();

    let model_label = cfg
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("synthetic")
        .to_string();

    Ok(BenchReport {
        model_label,
        family: info.family,
        vocab_size: info.vocab_size,
        hidden_size: info.hidden_size,
        num_hidden_layers: info.num_hidden_layers,
        num_attention_heads: info.num_attention_heads,
        max_position_embeddings: info.max_position_embeddings,
        total_tensor_bytes: info.total_tensor_bytes,
        estimated_fp32_bytes: info.estimated_fp32_bytes,
        warmup_iters: cfg.warmup_iters,
        measure_iters: cfg.measure_iters,
        seq_len: cfg.seq_len,
        lora_rank: cfg.lora_rank,
        lora_alpha: cfg.lora_alpha,
        cold_inspect_ms,
        cold_load_ms,
        lora_init_ms: 0.0,
        trainable_tensors,
        trainable_params,
        final_loss,
        step_ms,
        tokens_per_sec,
        peak_rss_bytes,
        journal,
    })
}

fn run_journal_roundtrip(
    model: &Gpt2Model,
    optim: &Adam,
    fingerprint: &str,
) -> Result<JournalBench, (i32, String)> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "localtune_rs_bench_{}_{}",
        std::process::id(),
        stamp
    ));
    let journal = CheckpointJournal::new(&tmp);
    journal.initialize_and_recover()?;

    let adapter_tensors = model.snapshot_adapters();
    let adam_slots = optim.export_slots();
    let tensor_count = adapter_tensors.len();
    let gen = JournalGeneration {
        schema: "localtune.journal.v1".to_string(),
        generation: 1,
        parent_generation: 0,
        model_fingerprint: fingerprint.to_string(),
        objective: "sft".to_string(),
        lifecycle: "paused".to_string(),
        global_step: optim.step_num(),
        epoch: 0,
        sampler_cursor: 0,
        rng_seed: 42,
        adam_step: optim.step_num(),
        grad_accumulation_steps: 1,
        has_eval_loss: false,
        eval_loss: 0.0,
        adapter_tensors,
        adam_slots,
        sampler_order: vec![0, 1],
    };

    let tw = Instant::now();
    journal.commit_generation(&gen, true)?;
    let write_ms = tw.elapsed().as_secs_f64() * 1000.0;

    let tv = Instant::now();
    let loaded = journal.load_current(fingerprint)?;
    let verify_load_ms = tv.elapsed().as_secs_f64() * 1000.0;
    let state_bytes = fs::metadata(tmp.join("gen-1").join("state.bin"))
        .map(|m| m.len())
        .unwrap_or(0);

    if loaded.adapter_tensors.len() != tensor_count {
        let _ = fs::remove_dir_all(&tmp);
        return Err((5, "journal roundtrip tensor count mismatch".to_string()));
    }

    let te = Instant::now();
    journal.delete_all(true)?;
    let erase_ms = te.elapsed().as_secs_f64() * 1000.0;

    Ok(JournalBench {
        checked: true,
        ok: true,
        tensor_count,
        state_bytes,
        write_ms,
        verify_load_ms,
        erase_ms,
    })
}

/// Format a [`BenchReport`] as `localtune.bench.v1` JSON compatible with `bench_compare.py`.
pub fn format_bench_json(r: &BenchReport) -> String {
    let journal_json = if r.journal.checked {
        format!(
            "{{\"checked\":true,\"ok\":{},\"tensor_count\":{},\"state_bytes\":{},\"write_ms\":{:.4},\"verify_load_ms\":{:.4},\"erase_ms\":{:.4}}}",
            r.journal.ok,
            r.journal.tensor_count,
            r.journal.state_bytes,
            r.journal.write_ms,
            r.journal.verify_load_ms,
            r.journal.erase_ms
        )
    } else {
        "{\"checked\":false}".to_string()
    };
    format!(
        "{{\n  \"schema\": \"localtune.bench.v1\",\n  \"status\": \"ok\",\n  \"backend\": \"rust-cpu\",\n  \"synthetic_host_disclaimer\": \"Host synthetic pure-Rust benchmark; does not represent physical mobile device or real pretrained model performance.\",\n  \"model_label\": \"{}\",\n  \"family\": \"{}\",\n  \"vocab_size\": {},\n  \"hidden_size\": {},\n  \"num_hidden_layers\": {},\n  \"num_attention_heads\": {},\n  \"max_position_embeddings\": {},\n  \"total_tensor_bytes\": {},\n  \"estimated_fp32_bytes\": {},\n  \"config\": {{\"objective\":\"sft\",\"warmup_iters\":{},\"measure_iters\":{},\"seq_len\":{},\"lora_rank\":{},\"lora_alpha\":{:.4},\"check_journal\":{},\"blas_enabled\":false,\"autograd_engine_enabled\":true}},\n  \"setup\": {{\"cold_inspect_ms\":{:.4},\"cold_load_ms\":{:.4},\"lora_init_ms\":{:.4}}},\n  \"peak_rss_bytes\": {},\n  \"objectives\": {{\n    \"sft\": {{\n      \"cold_load_ms\": {:.4},\n      \"lora_init_ms\": {:.4},\n      \"ref_score_ms\": 0.0,\n      \"trainable_tensors\": {},\n      \"trainable_params\": {},\n      \"tokens_per_iter\": {},\n      \"warmup_iters\": {},\n      \"measure_iters\": {},\n      \"failed_iters\": 0,\n      \"final_loss\": {:.6},\n      \"step_ms\": {{\"min\":{:.4},\"p50\":{:.4},\"p95\":{:.4},\"max\":{:.4},\"mean\":{:.4}}},\n      \"tokens_per_sec\": {:.2},\n      \"peak_rss_bytes\": {}\n    }}\n  }},\n  \"journal\": {journal_json}\n}}",
        json_escape(&r.model_label),
        r.family,
        r.vocab_size,
        r.hidden_size,
        r.num_hidden_layers,
        r.num_attention_heads,
        r.max_position_embeddings,
        r.total_tensor_bytes,
        r.estimated_fp32_bytes,
        r.warmup_iters,
        r.measure_iters,
        r.seq_len,
        r.lora_rank,
        r.lora_alpha,
        r.journal.checked,
        r.cold_inspect_ms,
        r.cold_load_ms,
        r.lora_init_ms,
        r.peak_rss_bytes,
        r.cold_load_ms,
        r.lora_init_ms,
        r.trainable_tensors,
        r.trainable_params,
        r.seq_len,
        r.warmup_iters,
        r.measure_iters,
        r.final_loss,
        r.step_ms.min,
        r.step_ms.p50,
        r.step_ms.p95,
        r.step_ms.max,
        r.step_ms.mean,
        r.tokens_per_sec,
        r.peak_rss_bytes
    )
}

/// Emit a synthetic `localtune.memory_matrix.v1` JSON sweep across edge host tiers.
pub fn run_memory_matrix_json(streamed: bool) -> String {
    let mib = 1024_u64 * 1024_u64;
    let tiers: [(&str, &str, i64, i64, i64, u64); 4] = [
        ("tiny-gpt2-synthetic", "gpt2", 64, 2, 128, mib),
        ("gpt2-small-tier", "gpt2", 768, 12, 50_257, 500 * mib),
        ("qwen-0.5b-tier", "qwen", 896, 24, 151_936, 1024 * mib),
        ("llama-1b-tier", "llama", 2048, 16, 128_256, 2400 * mib),
    ];
    let mut rows = Vec::new();
    for (name, family, h, layers, vocab, base_bytes) in tiers {
        let model = ModelInspection {
            model_type: family.to_string(),
            family,
            tie_word_embeddings: true,
            has_tokenizer_json: true,
            has_vocab_merges: false,
            has_sharded_index: false,
            has_single_safetensors: true,
            hidden_size: h,
            num_hidden_layers: layers,
            num_attention_heads: 8,
            num_key_value_heads: 4,
            vocab_size: vocab,
            max_position_embeddings: 2048,
            shard_count: 1,
            tensor_count: 1,
            total_tensor_bytes: base_bytes,
            estimated_fp32_bytes: base_bytes,
            dtypes: vec!["F32".to_string()],
            fingerprint: "0".repeat(64),
        };
        for obj in [DataObjective::Sft, DataObjective::Dpo, DataObjective::Kto] {
            let req = BudgetRequest {
                objective: obj,
                lora_rank: 4,
                sequence_length: 128,
                batch_size: 1,
                grad_accumulation_steps: 1,
                max_threads: 1,
                streamed_attention: streamed,
                streamed_head_loss: streamed,
                cached_reference_logps: streamed,
                user_cap_bytes: 0,
                available_memory_bytes: 8 * 1024 * mib,
                available_disk_bytes: 16 * 1024 * mib,
            };
            let bd = evaluate_budget(&model, &req);
            rows.push(format!(
                "    {{\"tier\":\"{name}\",\"family\":\"{family}\",\"objective\":\"{}\",\"admitted\":{},\"limiting_resource\":\"{}\",\"predicted_peak_bytes\":{},\"checkpoint_disk_bytes\":{}}}",
                obj.as_str(),
                bd.admitted,
                bd.limiting_resource,
                bd.stages.predicted_peak_bytes,
                bd.stages.checkpoint_disk_bytes
            ));
        }
    }
    format!(
        "{{\n  \"schema\": \"localtune.memory_matrix.v1\",\n  \"synthetic_model_disclaimer\": \"Synthetic planning estimates only; not real device RSS measurements.\",\n  \"streamed\": {streamed},\n  \"rows\": [\n{}\n  ]\n}}",
        rows.join(",\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpt2::Gpt2Config;
    use std::collections::BTreeMap;
    use std::path::Path;

    fn write_tiny_gpt2_dir(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        let cfg = "{\"model_type\":\"gpt2\",\"vocab_size\":16,\"n_embd\":8,\"n_layer\":2,\"n_head\":2,\"n_positions\":16,\"layer_norm_epsilon\":1e-5}\n";
        fs::write(dir.join("config.json"), cfg).unwrap();
        let vocab = "{\"a\":0,\"b\":1,\"c\":2,\"d\":3,\"e\":4,\"f\":5,\"g\":6,\"h\":7,\"i\":8,\"j\":9,\"k\":10,\"l\":11,\"m\":12,\"n\":13,\"o\":14,\"p\":15}\n";
        fs::write(dir.join("vocab.json"), vocab).unwrap();
        fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();

        let g = Gpt2Config {
            vocab_size: 16,
            hidden_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            max_position_embeddings: 16,
            layer_norm_eps: 1e-5,
        };
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            tensors.insert(name, (shape, vec![val; n]));
        };
        add(
            "wte.weight".to_string(),
            vec![g.vocab_size, g.hidden_size],
            0.02,
        );
        add(
            "wpe.weight".to_string(),
            vec![g.max_position_embeddings, g.hidden_size],
            0.01,
        );
        for i in 0..g.num_hidden_layers {
            let p = format!("h.{i}");
            add(format!("{p}.ln_1.weight"), vec![g.hidden_size], 1.0);
            add(format!("{p}.ln_1.bias"), vec![g.hidden_size], 0.0);
            add(
                format!("{p}.attn.c_attn.weight"),
                vec![g.hidden_size, 3 * g.hidden_size],
                0.02,
            );
            add(
                format!("{p}.attn.c_attn.bias"),
                vec![3 * g.hidden_size],
                0.0,
            );
            add(
                format!("{p}.attn.c_proj.weight"),
                vec![g.hidden_size, g.hidden_size],
                0.02,
            );
            add(format!("{p}.attn.c_proj.bias"), vec![g.hidden_size], 0.0);
            add(format!("{p}.ln_2.weight"), vec![g.hidden_size], 1.0);
            add(format!("{p}.ln_2.bias"), vec![g.hidden_size], 0.0);
            add(
                format!("{p}.mlp.c_fc.weight"),
                vec![g.hidden_size, 4 * g.hidden_size],
                0.02,
            );
            add(format!("{p}.mlp.c_fc.bias"), vec![4 * g.hidden_size], 0.0);
            add(
                format!("{p}.mlp.c_proj.weight"),
                vec![4 * g.hidden_size, g.hidden_size],
                0.02,
            );
            add(format!("{p}.mlp.c_proj.bias"), vec![g.hidden_size], 0.0);
        }
        add("ln_f.weight".to_string(), vec![g.hidden_size], 1.0);
        add("ln_f.bias".to_string(), vec![g.hidden_size], 0.0);

        let mut payload = Vec::new();
        let mut header_entries = Vec::new();
        for (name, (shape, data)) in &tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let s_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{s_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", header_entries.join(","));
        let mut file_bytes = Vec::with_capacity(8 + header.len() + payload.len());
        file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        file_bytes.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
    }

    #[test]
    fn gpt2_bench_emits_valid_schema_and_journal_roundtrip() {
        let dir = std::env::temp_dir().join(format!("lt_rs_bench_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write_tiny_gpt2_dir(&dir);

        let report = run_gpt2_bench(&BenchConfig {
            model_dir: dir.clone(),
            seq_len: 4,
            lora_rank: 2,
            lora_alpha: 4.0,
            warmup_iters: 1,
            measure_iters: 3,
            check_journal: true,
            max_total_bytes: 0,
        })
        .unwrap();
        let json = format_bench_json(&report);
        assert!(json.contains("\"schema\": \"localtune.bench.v1\""));
        assert!(json.contains("\"backend\": \"rust-cpu\""));
        assert!(report.final_loss.is_finite());
        assert!(report.step_ms.mean >= 0.0 && report.tokens_per_sec.is_finite());
        if cfg!(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "android",
            target_os = "macos"
        )) {
            assert!(report.peak_rss_bytes > 0);
        }
        assert!(report.journal.checked && report.journal.ok && report.journal.state_bytes > 0);

        let matrix = run_memory_matrix_json(true);
        assert!(matrix.contains("\"schema\": \"localtune.memory_matrix.v1\""));
        assert!(matrix.contains("\"llama-1b-tier\""));
        let _ = fs::remove_dir_all(&dir);
    }
}
