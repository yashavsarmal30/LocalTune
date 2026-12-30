// SPDX-License-Identifier: Apache-2.0
//! Unified pure-Rust model-family and objective dispatcher across `gpt2`,
//! `llama`, `gemma`, `qwen` (SFT) plus `dpo` and `kto` (GPT-2).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use crate::budget::{evaluate_budget, BudgetRequest};
use crate::gemma::GemmaModel;
use crate::gpt2::{Gpt2Model, LoraConfig};
use crate::inspector::inspect_model_dir;
use crate::journal::{CheckpointJournal, JournalGeneration};
use crate::jsonl::DataObjective;
use crate::llama::LlamaModel;
use crate::optim::{Adam, AdamConfig};
use crate::preference::{dpo_step_gpt2, kto_step_gpt2, DpoPair, KtoExample, RefScoreCache};
use crate::qwen::QwenModel;
use std::path::Path;

/// Summary returned by unified multi-family pure-Rust dispatch.
#[derive(Debug, Clone)]
pub struct DispatchSummary {
    /// Model family (`gpt2`, `llama`, `gemma`, `qwen`).
    pub family: &'static str,
    /// Objective (`sft`, `dpo`, `kto`).
    pub objective: &'static str,
    /// Backend tag (`"rust-cpu"`).
    pub backend: &'static str,
    /// Final optimizer step loss.
    pub final_loss: f32,
    /// Verified frozen-base SHA-256 digest before and after steps.
    pub frozen_base_digest: String,
    /// Active checkpoint generation (`0` if `job_dir` was `None`).
    pub generation: u64,
    /// Completed optimizer steps in this dispatch call.
    pub steps: usize,
}

/// Request options for unified SFT dispatch over any supported family.
#[derive(Debug, Clone)]
pub struct SftDispatchRequest<'a> {
    /// Local model directory containing `config.json` + SafeTensors weights.
    pub model_dir: &'a Path,
    /// Tokenized input IDs (`>= 2`).
    pub input_ids: &'a [usize],
    /// Masked target IDs (same length as `input_ids`; negative values ignored).
    pub targets: &'a [i64],
    /// Optional durable checkpoint journal directory.
    pub job_dir: Option<&'a Path>,
    /// LoRA configuration.
    pub lora: LoraConfig,
    /// Optimizer configuration.
    pub adam: AdamConfig,
    /// Number of training updates (`>= 1`).
    pub steps: usize,
    /// Explicit available RAM bytes for no-load admission.
    pub available_memory_bytes: u64,
    /// Explicit free disk bytes for no-load admission (`0` disables disk check).
    pub available_disk_bytes: u64,
}

fn check_admission(
    model_dir: &Path,
    objective: DataObjective,
    seq_len: usize,
    lora_rank: usize,
    available_memory_bytes: u64,
    available_disk_bytes: u64,
) -> Result<crate::inspector::ModelInspection, (i32, String)> {
    let info = inspect_model_dir(model_dir).map_err(|e| (e.exit_code, e.message))?;
    let bd = evaluate_budget(
        &info,
        &BudgetRequest {
            objective,
            lora_rank: lora_rank as i32,
            sequence_length: seq_len as i32,
            batch_size: 1,
            grad_accumulation_steps: 1,
            max_threads: 1,
            streamed_attention: true,
            streamed_head_loss: true,
            cached_reference_logps: true,
            user_cap_bytes: 0,
            available_memory_bytes,
            available_disk_bytes,
        },
    );
    if !bd.admitted {
        return Err((4, format!("{} ({})", bd.reason, bd.limiting_resource)));
    }
    Ok(info)
}

/// Dispatch SFT LoRA training over `gpt2`, `llama`, `gemma`, or `qwen` with
/// zero-load admission checks and frozen-base SHA-256 verification.
pub fn dispatch_sft_any_family(
    req: &SftDispatchRequest<'_>,
) -> Result<DispatchSummary, (i32, String)> {
    if req.steps == 0 || req.input_ids.len() < 2 || req.input_ids.len() != req.targets.len() {
        return Err((
            2,
            "steps >= 1 and matching input_ids/targets (>= 2) required".to_string(),
        ));
    }
    let info = check_admission(
        req.model_dir,
        DataObjective::Sft,
        req.input_ids.len(),
        req.lora.rank,
        req.available_memory_bytes,
        req.available_disk_bytes,
    )?;
    let max_bytes = info
        .estimated_fp32_bytes
        .max(info.total_tensor_bytes)
        .saturating_add(64 * 1024 * 1024);

    let mut optim = Adam::new(req.adam);
    let (final_loss, digest, adapters) = match info.family {
        "gpt2" => {
            let mut m = Gpt2Model::from_model_dir(req.model_dir, req.lora, max_bytes)
                .map_err(|e| (2, e))?;
            let before = m.frozen_base_digest();
            let mut last = 0.0_f32;
            for _ in 0..req.steps {
                last = m
                    .train_step(&mut optim, req.input_ids, req.targets)
                    .map_err(|e| (6, e))?;
            }
            if m.frozen_base_digest() != before || !m.all_frozen_grads_none() {
                return Err((6, "frozen base invariant violated".to_string()));
            }
            (last, before, m.snapshot_adapters())
        }
        "llama" => {
            let mut m = LlamaModel::from_model_dir(req.model_dir, req.lora, max_bytes)
                .map_err(|e| (2, e))?;
            let before = m.frozen_base_digest();
            let mut last = 0.0_f32;
            for _ in 0..req.steps {
                last = m
                    .train_step(&mut optim, req.input_ids, req.targets)
                    .map_err(|e| (6, e))?;
            }
            if m.frozen_base_digest() != before || !m.all_frozen_grads_none() {
                return Err((6, "frozen base invariant violated".to_string()));
            }
            (last, before, m.snapshot_adapters())
        }
        "gemma" => {
            let mut m = GemmaModel::from_model_dir(req.model_dir, req.lora, max_bytes)
                .map_err(|e| (2, e))?;
            let before = m.frozen_base_digest();
            let mut last = 0.0_f32;
            for _ in 0..req.steps {
                last = m
                    .train_step(&mut optim, req.input_ids, req.targets)
                    .map_err(|e| (6, e))?;
            }
            if m.frozen_base_digest() != before || !m.all_frozen_grads_none() {
                return Err((6, "frozen base invariant violated".to_string()));
            }
            (last, before, m.snapshot_adapters())
        }
        "qwen" => {
            let mut m = QwenModel::from_model_dir(req.model_dir, req.lora, max_bytes)
                .map_err(|e| (2, e))?;
            let before = m.frozen_base_digest();
            let mut last = 0.0_f32;
            for _ in 0..req.steps {
                last = m
                    .train_step(&mut optim, req.input_ids, req.targets)
                    .map_err(|e| (6, e))?;
            }
            if m.frozen_base_digest() != before || !m.all_frozen_grads_none() {
                return Err((6, "frozen base invariant violated".to_string()));
            }
            (last, before, m.snapshot_adapters())
        }
        _ => {
            return Err((
                3,
                "unsupported model family for pure-Rust SFT dispatch".to_string(),
            ))
        }
    };

    if !final_loss.is_finite() {
        return Err((6, "non-finite final SFT loss".to_string()));
    }

    let generation = if let Some(jdir) = req.job_dir {
        let journal = CheckpointJournal::new(jdir);
        journal.initialize_and_recover()?;
        let gen = JournalGeneration {
            schema: "localtune.journal.v1".to_string(),
            generation: 1,
            parent_generation: 0,
            model_fingerprint: info.fingerprint,
            objective: "sft".to_string(),
            lifecycle: "candidate".to_string(),
            global_step: req.steps as u64,
            epoch: 0,
            sampler_cursor: req.steps as u64,
            rng_seed: req.lora.seed,
            adam_step: optim.step_num(),
            grad_accumulation_steps: 1,
            has_eval_loss: false,
            eval_loss: 0.0,
            adapter_tensors: adapters,
            adam_slots: optim.export_slots(),
            sampler_order: vec![0],
        };
        journal.commit_generation(&gen, true)?;
        1
    } else {
        0
    };

    Ok(DispatchSummary {
        family: info.family,
        objective: "sft",
        backend: "rust-cpu",
        final_loss,
        frozen_base_digest: digest,
        generation,
        steps: req.steps,
    })
}

/// Dispatch DPO LoRA optimization on a local GPT-2 model with input-keyed
/// reference caching and no-load budget admission.
pub fn dispatch_dpo_gpt2(
    model_dir: &Path,
    pairs: &[DpoPair],
    lora: LoraConfig,
    adam: AdamConfig,
    beta: f32,
    available_memory_bytes: u64,
) -> Result<DispatchSummary, (i32, String)> {
    if pairs.is_empty() {
        return Err((2, "DPO dispatch requires at least one pair".to_string()));
    }
    let max_seq = pairs
        .iter()
        .map(|p| p.chosen_input_ids.len().max(p.rejected_input_ids.len()))
        .max()
        .unwrap_or(2);
    let info = check_admission(
        model_dir,
        DataObjective::Dpo,
        max_seq,
        lora.rank,
        available_memory_bytes,
        0,
    )?;
    if info.family != "gpt2" {
        return Err((
            3,
            "pure-Rust DPO dispatch currently supports gpt2".to_string(),
        ));
    }
    let max_bytes = info
        .estimated_fp32_bytes
        .max(info.total_tensor_bytes)
        .saturating_add(64 * 1024 * 1024);
    let mut model = Gpt2Model::from_model_dir(model_dir, lora, max_bytes).map_err(|e| (2, e))?;
    let before = model.frozen_base_digest();
    let mut optim = Adam::new(adam);
    let mut cache = RefScoreCache::new();
    let mut last_loss = 0.0_f32;
    for pair in pairs {
        let m =
            dpo_step_gpt2(&mut model, &mut optim, &mut cache, pair, beta).map_err(|e| (6, e))?;
        last_loss = m.loss;
    }
    if model.frozen_base_digest() != before || !model.all_frozen_grads_none() {
        return Err((6, "frozen base invariant violated during DPO".to_string()));
    }
    Ok(DispatchSummary {
        family: info.family,
        objective: "dpo",
        backend: "rust-cpu",
        final_loss: last_loss,
        frozen_base_digest: before,
        generation: 0,
        steps: pairs.len(),
    })
}

/// Hyperparameters for KTO dispatch.
#[derive(Debug, Clone, Copy)]
pub struct KtoHyperparams {
    /// Inverse temperature `beta`.
    pub beta: f32,
    /// Desirable weight `lambda_des`.
    pub lambda_des: f32,
    /// Undesirable weight `lambda_und`.
    pub lambda_und: f32,
}

/// Dispatch KTO LoRA optimization on a local GPT-2 model with detached KL
/// baseline, singleton-tail support, and no-load budget admission.
pub fn dispatch_kto_gpt2(
    model_dir: &Path,
    batch: &[KtoExample],
    lora: LoraConfig,
    adam: AdamConfig,
    kto: KtoHyperparams,
    available_memory_bytes: u64,
) -> Result<DispatchSummary, (i32, String)> {
    if batch.is_empty() {
        return Err((2, "KTO dispatch requires at least one example".to_string()));
    }
    let max_seq = batch.iter().map(|e| e.input_ids.len()).max().unwrap_or(2);
    let info = check_admission(
        model_dir,
        DataObjective::Kto,
        max_seq,
        lora.rank,
        available_memory_bytes,
        0,
    )?;
    if info.family != "gpt2" {
        return Err((
            3,
            "pure-Rust KTO dispatch currently supports gpt2".to_string(),
        ));
    }
    let max_bytes = info
        .estimated_fp32_bytes
        .max(info.total_tensor_bytes)
        .saturating_add(64 * 1024 * 1024);
    let mut model = Gpt2Model::from_model_dir(model_dir, lora, max_bytes).map_err(|e| (2, e))?;
    let before = model.frozen_base_digest();
    let mut optim = Adam::new(adam);
    let mut cache = RefScoreCache::new();
    let m = kto_step_gpt2(
        &mut model,
        &mut optim,
        &mut cache,
        batch,
        kto.beta,
        kto.lambda_des,
        kto.lambda_und,
    )
    .map_err(|e| (6, e))?;
    if model.frozen_base_digest() != before || !model.all_frozen_grads_none() {
        return Err((6, "frozen base invariant violated during KTO".to_string()));
    }
    Ok(DispatchSummary {
        family: info.family,
        objective: "kto",
        backend: "rust-cpu",
        final_loss: m.loss,
        frozen_base_digest: before,
        generation: 0,
        steps: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;

    fn write_safetensors(dir: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
        let mut payload = Vec::new();
        let mut entries = Vec::new();
        for (name, (shape, data)) in tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let s = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{s}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut raw = Vec::with_capacity(8 + header.len() + payload.len());
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(header.as_bytes());
        raw.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), raw).unwrap();
    }

    fn insert(
        map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        k: &str,
        shape: Vec<usize>,
        v: f32,
    ) {
        let n: usize = shape.iter().product();
        map.insert(k.to_string(), (shape, vec![v; n]));
    }

    #[test]
    fn dispatches_gpt2_dpo_kto_and_budget_refusal() {
        let dir = std::env::temp_dir().join(format!("lt_rs_disp_gpt2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), "{\"model_type\":\"gpt2\",\"vocab_size\":16,\"n_embd\":8,\"n_layer\":1,\"n_head\":2,\"n_positions\":16}\n").unwrap();
        fs::write(dir.join("vocab.json"), "{\"a\":0,\"b\":1}\n").unwrap();
        fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
        let mut t = BTreeMap::new();
        insert(&mut t, "wte.weight", vec![16, 8], 0.02);
        insert(&mut t, "wpe.weight", vec![16, 8], 0.01);
        insert(&mut t, "h.0.ln_1.weight", vec![8], 1.0);
        insert(&mut t, "h.0.ln_1.bias", vec![8], 0.0);
        insert(&mut t, "h.0.attn.c_attn.weight", vec![8, 24], 0.02);
        insert(&mut t, "h.0.attn.c_attn.bias", vec![24], 0.0);
        insert(&mut t, "h.0.attn.c_proj.weight", vec![8, 8], 0.02);
        insert(&mut t, "h.0.attn.c_proj.bias", vec![8], 0.0);
        insert(&mut t, "h.0.ln_2.weight", vec![8], 1.0);
        insert(&mut t, "h.0.ln_2.bias", vec![8], 0.0);
        insert(&mut t, "h.0.mlp.c_fc.weight", vec![8, 32], 0.02);
        insert(&mut t, "h.0.mlp.c_fc.bias", vec![32], 0.0);
        insert(&mut t, "h.0.mlp.c_proj.weight", vec![32, 8], 0.02);
        insert(&mut t, "h.0.mlp.c_proj.bias", vec![8], 0.0);
        insert(&mut t, "ln_f.weight", vec![8], 1.0);
        insert(&mut t, "ln_f.bias", vec![8], 0.0);
        write_safetensors(&dir, &t);

        let refused = dispatch_sft_any_family(&SftDispatchRequest {
            model_dir: &dir,
            input_ids: &[0, 1, 2],
            targets: &[-100, 1, 2],
            job_dir: None,
            lora: LoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 7,
            },
            adam: AdamConfig::default(),
            steps: 1,
            available_memory_bytes: 1024,
            available_disk_bytes: 0,
        })
        .unwrap_err();
        assert_eq!(refused.0, 4);

        let gib2 = 2 * 1024 * 1024 * 1024;
        let sft = dispatch_sft_any_family(&SftDispatchRequest {
            model_dir: &dir,
            input_ids: &[0, 1, 2],
            targets: &[-100, 1, 2],
            job_dir: None,
            lora: LoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 7,
            },
            adam: AdamConfig::default(),
            steps: 1,
            available_memory_bytes: gib2,
            available_disk_bytes: 0,
        })
        .unwrap();
        assert_eq!(sft.family, "gpt2");
        assert!(sft.final_loss.is_finite());

        let dpo = dispatch_dpo_gpt2(
            &dir,
            &[DpoPair {
                example_id: "p1".to_string(),
                chosen_input_ids: vec![0, 1, 2],
                chosen_target_ids: vec![-100, 1, 2],
                rejected_input_ids: vec![0, 1, 3],
                rejected_target_ids: vec![-100, 1, 3],
            }],
            LoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 7,
            },
            AdamConfig::default(),
            0.1,
            gib2,
        )
        .unwrap();
        assert_eq!(dpo.objective, "dpo");
        assert!(dpo.final_loss.is_finite());

        let kto = dispatch_kto_gpt2(
            &dir,
            &[KtoExample {
                example_id: "k1".to_string(),
                input_ids: vec![0, 1, 2],
                target_ids: vec![-100, 1, 2],
                desirable: true,
            }],
            LoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 7,
            },
            AdamConfig::default(),
            KtoHyperparams {
                beta: 0.1,
                lambda_des: 1.0,
                lambda_und: 1.0,
            },
            gib2,
        )
        .unwrap();
        assert_eq!(kto.objective, "kto");
        assert!(kto.final_loss.is_finite());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dispatches_llama_sft_safely() {
        let dir = std::env::temp_dir().join(format!("lt_rs_disp_llama_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            "{\"model_type\":\"llama\",\"vocab_size\":16,\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"max_position_embeddings\":16,\"tie_word_embeddings\":true,\"attention_bias\":false,\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0}\n",
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), "{}\n").unwrap();
        let mut t = BTreeMap::new();
        insert(&mut t, "model.embed_tokens.weight", vec![16, 8], 0.02);
        insert(
            &mut t,
            "model.layers.0.input_layernorm.weight",
            vec![8],
            1.0,
        );
        insert(
            &mut t,
            "model.layers.0.post_attention_layernorm.weight",
            vec![8],
            1.0,
        );
        insert(
            &mut t,
            "model.layers.0.self_attn.q_proj.weight",
            vec![8, 8],
            0.02,
        );
        insert(
            &mut t,
            "model.layers.0.self_attn.k_proj.weight",
            vec![8, 8],
            0.02,
        );
        insert(
            &mut t,
            "model.layers.0.self_attn.v_proj.weight",
            vec![8, 8],
            0.02,
        );
        insert(
            &mut t,
            "model.layers.0.self_attn.o_proj.weight",
            vec![8, 8],
            0.02,
        );
        insert(
            &mut t,
            "model.layers.0.mlp.gate_proj.weight",
            vec![16, 8],
            0.02,
        );
        insert(
            &mut t,
            "model.layers.0.mlp.up_proj.weight",
            vec![16, 8],
            0.02,
        );
        insert(
            &mut t,
            "model.layers.0.mlp.down_proj.weight",
            vec![8, 16],
            0.02,
        );
        insert(&mut t, "model.norm.weight", vec![8], 1.0);
        write_safetensors(&dir, &t);

        let res = dispatch_sft_any_family(&SftDispatchRequest {
            model_dir: &dir,
            input_ids: &[0, 1, 2],
            targets: &[-100, 1, 2],
            job_dir: None,
            lora: LoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 7,
            },
            adam: AdamConfig::default(),
            steps: 1,
            available_memory_bytes: 2 * 1024 * 1024 * 1024,
            available_disk_bytes: 0,
        })
        .unwrap();
        assert_eq!(res.family, "llama");
        assert!(res.final_loss.is_finite());
        let _ = fs::remove_dir_all(&dir);
    }
}
