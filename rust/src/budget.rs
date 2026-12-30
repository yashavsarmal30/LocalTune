// SPDX-License-Identifier: Apache-2.0
//! Overflow-checked stage-wise memory and disk admission planner (`#![forbid(unsafe_code)]`).
//!
//! Mirrors `localtune::runtime::evaluate_budget` for edge devices and PCs
//! (Windows, macOS, Linux, Android arm64) before loading model weights.

#![forbid(unsafe_code)]

use crate::inspector::ModelInspection;
use crate::jsonl::DataObjective;

const MIB: u64 = 1024 * 1024;
const MIN_OS_RESERVE_BYTES: u64 = 512 * MIB;

/// Budget planning request parameters.
#[derive(Debug, Clone)]
pub struct BudgetRequest {
    /// Training objective (`sft_lora`, `dpo_lora`, `kto_lora`).
    pub objective: DataObjective,
    /// LoRA rank.
    pub lora_rank: i32,
    /// Sequence length in tokens.
    pub sequence_length: i32,
    /// Micro-batch size.
    pub batch_size: i32,
    /// Gradient accumulation steps.
    pub grad_accumulation_steps: i32,
    /// Worker thread count.
    pub max_threads: i32,
    /// Whether streamed attention is enabled.
    pub streamed_attention: bool,
    /// Whether streamed LM-head loss is enabled.
    pub streamed_head_loss: bool,
    /// Whether preference reference log-probs are cached.
    pub cached_reference_logps: bool,
    /// Optional explicit user memory cap (`0` = use available OS memory).
    pub user_cap_bytes: u64,
    /// Observed host available memory in bytes.
    pub available_memory_bytes: u64,
    /// Observed free disk space in bytes.
    pub available_disk_bytes: u64,
}

/// Per-stage memory and disk estimate in bytes.
#[derive(Debug, Clone, Default)]
pub struct StageBreakdown {
    /// Base model weight residency.
    pub base_weights_bytes: u64,
    /// LoRA adapters + gradients + Adam moments.
    pub lora_state_bytes: u64,
    /// Forward/backward activation estimate.
    pub activation_bytes: u64,
    /// Logits scratch buffer estimate.
    pub logits_scratch_bytes: u64,
    /// Reference model / branch overhead for DPO/KTO.
    pub reference_bytes: u64,
    /// Runtime workspace & thread scratch.
    pub workspace_bytes: u64,
    /// Peak cold-load estimate.
    pub cold_load_peak_bytes: u64,
    /// Peak steady-state training step estimate.
    pub train_step_peak_bytes: u64,
    /// Estimated checkpoint disk requirement (2x safety factor).
    pub checkpoint_disk_bytes: u64,
    /// OS headroom reserve.
    pub os_reserve_bytes: u64,
    /// Effective admitted ceiling after reserve.
    pub effective_limit_bytes: u64,
    /// Overall predicted peak bytes.
    pub predicted_peak_bytes: u64,
}

/// Admission decision emitted before any tensor weights are loaded.
#[derive(Debug, Clone)]
pub struct BudgetDecision {
    /// `true` if admitted within RAM and disk budgets.
    pub admitted: bool,
    /// Limiting resource tag (`none`, `memory_cap`, `os_headroom`, `disk_space`, `missing_telemetry`, `overflow`, `invalid_request`).
    pub limiting_resource: &'static str,
    /// Human-readable reason.
    pub reason: String,
    /// Suggested mitigation when refused.
    pub alternative: String,
    /// Full stage-wise breakdown.
    pub stages: StageBreakdown,
}

fn refuse(
    resource: &'static str,
    reason: impl Into<String>,
    alternative: impl Into<String>,
    stages: StageBreakdown,
) -> BudgetDecision {
    BudgetDecision {
        admitted: false,
        limiting_resource: resource,
        reason: reason.into(),
        alternative: alternative.into(),
        stages,
    }
}

/// Evaluate whether a planned job fits safely on this host/edge device.
pub fn evaluate_budget(model: &ModelInspection, req: &BudgetRequest) -> BudgetDecision {
    if model.hidden_size <= 0 || model.num_hidden_layers <= 0 || model.vocab_size <= 0 {
        return refuse(
            "invalid_request",
            "model dimensions must be positive before budgeting",
            "inspect a valid model directory first",
            StageBreakdown::default(),
        );
    }
    if req.lora_rank <= 0
        || req.sequence_length <= 0
        || req.batch_size <= 0
        || req.grad_accumulation_steps <= 0
        || req.max_threads <= 0
    {
        return refuse(
            "invalid_request",
            "rank, sequence_length, batch_size, grad_accumulation_steps, and max_threads must be positive",
            "adjust plan parameters to positive integers",
            StageBreakdown::default(),
        );
    }
    if req.user_cap_bytes == 0 && req.available_memory_bytes == 0 {
        return refuse(
            "missing_telemetry",
            "neither explicit max_memory_bytes cap nor OS memory telemetry was available",
            "pass --available-memory-bytes or set max_memory_bytes in config",
            StageBreakdown::default(),
        );
    }

    let layers = model.num_hidden_layers as u64;
    let h = model.hidden_size as u64;
    let v = model.vocab_size as u64;
    let r = req.lora_rank as u64;
    let s = req.sequence_length as u64;
    let b = req.batch_size as u64;
    let t = req.max_threads as u64;

    let targets: u64 = match model.family {
        "gpt2" => 2,
        "llama" => 4,
        _ => 7,
    };
    let mult: u64 = if model.family == "gpt2" { 4 } else { 2 };

    let checked_stages = (|| -> Option<(StageBreakdown, bool)> {
        let mut st = StageBreakdown {
            base_weights_bytes: model.total_tensor_bytes.max(model.estimated_fp32_bytes),
            ..StageBreakdown::default()
        };

        let lora_params = r
            .checked_mul(h.checked_add(mult.checked_mul(h)?)?)?
            .checked_mul(targets)?
            .checked_mul(layers)?;
        // weights + grads + Adam m + Adam v (FP32 = 16 bytes/param)
        st.lora_state_bytes = lora_params.checked_mul(16)?;

        let branch_mult: u64 = match req.objective {
            DataObjective::Sft => 1,
            DataObjective::Dpo | DataObjective::Kto => 2,
        };
        let attn_bytes = if req.streamed_attention {
            b.checked_mul(s)?.checked_mul(h)?.checked_mul(12)?
        } else {
            b.checked_mul(s)?
                .checked_mul(s)?
                .checked_mul(model.num_attention_heads.max(1) as u64)?
                .checked_mul(8)?
        };
        st.activation_bytes = layers
            .checked_mul(b.checked_mul(s)?.checked_mul(h)?.checked_mul(16)?)?
            .checked_add(attn_bytes)?
            .checked_mul(branch_mult)?;

        st.logits_scratch_bytes = if req.streamed_head_loss {
            b.checked_mul(v)?.checked_mul(16)?
        } else {
            b.checked_mul(s)?
                .checked_mul(v)?
                .checked_mul(4)?
                .checked_mul(branch_mult)?
        };

        st.reference_bytes = match req.objective {
            DataObjective::Sft => 0,
            DataObjective::Dpo | DataObjective::Kto => {
                if req.cached_reference_logps {
                    b.checked_mul(64)?
                } else {
                    st.base_weights_bytes
                }
            }
        };

        st.workspace_bytes = (64 * MIB).checked_add(t.checked_mul(16 * MIB)?)?;
        st.cold_load_peak_bytes = st
            .base_weights_bytes
            .checked_add(st.lora_state_bytes)?
            .checked_add(st.workspace_bytes)?;
        st.train_step_peak_bytes = st
            .base_weights_bytes
            .checked_add(st.lora_state_bytes)?
            .checked_add(st.activation_bytes)?
            .checked_add(st.logits_scratch_bytes)?
            .checked_add(st.reference_bytes)?
            .checked_add(st.workspace_bytes)?;
        st.predicted_peak_bytes = st.cold_load_peak_bytes.max(st.train_step_peak_bytes);
        st.checkpoint_disk_bytes = st.lora_state_bytes.checked_mul(2)?.max(MIB);

        // Effective limit = min(user_cap, available - max(512 MiB, 20% available)).
        let mut limit = u64::MAX;
        let mut cap_from_user = false;
        if req.user_cap_bytes > 0 {
            limit = req.user_cap_bytes;
            cap_from_user = true;
        }
        if req.available_memory_bytes > 0 {
            st.os_reserve_bytes = (req.available_memory_bytes / 5).max(MIN_OS_RESERVE_BYTES);
            let headroom = req
                .available_memory_bytes
                .saturating_sub(st.os_reserve_bytes);
            if headroom < limit {
                limit = headroom;
                cap_from_user = false;
            }
        }
        st.effective_limit_bytes = limit;
        Some((st, cap_from_user))
    })();

    let Some((stages, cap_from_user)) = checked_stages else {
        return refuse(
            "overflow",
            "memory estimate overflowed u64 arithmetic",
            "reduce sequence_length, batch_size, or lora_rank",
            StageBreakdown::default(),
        );
    };

    if stages.predicted_peak_bytes > stages.effective_limit_bytes {
        let limiting = if cap_from_user {
            "memory_cap"
        } else {
            "os_headroom"
        };
        return refuse(
            limiting,
            format!(
                "predicted peak {} bytes exceeds effective limit {} bytes",
                stages.predicted_peak_bytes, stages.effective_limit_bytes
            ),
            "lower sequence_length, lora_rank, or batch_size, or use streamed attention/head loss",
            stages,
        );
    }

    if req.available_disk_bytes > 0 && stages.checkpoint_disk_bytes > req.available_disk_bytes {
        return refuse(
            "disk_space",
            format!(
                "checkpoint staging requires {} bytes but only {} bytes are free",
                stages.checkpoint_disk_bytes, req.available_disk_bytes
            ),
            "free disk space or choose another --job volume",
            stages,
        );
    }

    BudgetDecision {
        admitted: true,
        limiting_resource: "none",
        reason: "within memory and disk limits".to_string(),
        alternative: String::new(),
        stages,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * MIB;

    fn sample_model(base_bytes: u64) -> ModelInspection {
        ModelInspection {
            model_type: "gpt2".to_string(),
            family: "gpt2",
            tie_word_embeddings: true,
            has_tokenizer_json: true,
            has_vocab_merges: false,
            has_sharded_index: false,
            has_single_safetensors: true,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            num_key_value_heads: 12,
            vocab_size: 50_257,
            max_position_embeddings: 1024,
            shard_count: 1,
            tensor_count: 1,
            total_tensor_bytes: base_bytes,
            estimated_fp32_bytes: base_bytes,
            dtypes: vec!["F32".to_string()],
            fingerprint: "0".repeat(64),
        }
    }

    fn sample_request(user_cap_bytes: u64, available_memory_bytes: u64) -> BudgetRequest {
        BudgetRequest {
            objective: DataObjective::Sft,
            lora_rank: 4,
            sequence_length: 128,
            batch_size: 1,
            grad_accumulation_steps: 1,
            max_threads: 1,
            streamed_attention: true,
            streamed_head_loss: true,
            cached_reference_logps: false,
            user_cap_bytes,
            available_memory_bytes,
            available_disk_bytes: 0,
        }
    }

    #[test]
    fn twenty_percent_os_headroom_reserve_and_admission() {
        // 10 GiB available -> 20% reserve is 2 GiB (> 512 MiB floor), leaving 8 GiB headroom.
        let model = sample_model(512 * MIB);
        let d = evaluate_budget(&model, &sample_request(0, 10 * GIB));
        assert!(d.admitted);
        assert_eq!(d.limiting_resource, "none");
        assert_eq!(d.stages.os_reserve_bytes, 2 * GIB);
        assert_eq!(d.stages.effective_limit_bytes, 8 * GIB);

        // ~8.4 GiB peak fits under a 10% reserve (9 GiB headroom) but must be refused under 20% (8 GiB headroom).
        let big_model = sample_model(8500 * MIB);
        let refused = evaluate_budget(&big_model, &sample_request(0, 10 * GIB));
        assert!(!refused.admitted);
        assert_eq!(refused.limiting_resource, "os_headroom");
        assert_eq!(refused.stages.os_reserve_bytes, 2 * GIB);
        assert_eq!(refused.stages.effective_limit_bytes, 8 * GIB);
    }

    #[test]
    fn os_headroom_vs_memory_cap_limiting_resource_tags() {
        let model = sample_model(512 * MIB);

        // Tighter OS headroom (1 GiB - 512 MiB floor = 512 MiB) beats larger user cap (700 MiB).
        let by_headroom = evaluate_budget(&model, &sample_request(700 * MIB, GIB));
        assert!(!by_headroom.admitted);
        assert_eq!(by_headroom.limiting_resource, "os_headroom");
        assert_eq!(by_headroom.stages.os_reserve_bytes, MIN_OS_RESERVE_BYTES);
        assert_eq!(by_headroom.stages.effective_limit_bytes, 512 * MIB);

        // Tighter explicit user cap (600 MiB) beats larger OS headroom (8 GiB).
        let by_cap = evaluate_budget(&model, &sample_request(600 * MIB, 10 * GIB));
        assert!(!by_cap.admitted);
        assert_eq!(by_cap.limiting_resource, "memory_cap");
        assert_eq!(by_cap.stages.os_reserve_bytes, 2 * GIB);
        assert_eq!(by_cap.stages.effective_limit_bytes, 600 * MIB);

        // Tie (headroom == user cap == 512 MiB) keeps "memory_cap", matching C++ strict `<`.
        let tie = evaluate_budget(&model, &sample_request(512 * MIB, GIB));
        assert!(!tie.admitted);
        assert_eq!(tie.limiting_resource, "memory_cap");
        assert_eq!(tie.stages.effective_limit_bytes, 512 * MIB);

        // User cap alone with no OS memory telemetry stays "memory_cap" with zero reserve.
        let cap_only = evaluate_budget(&model, &sample_request(512 * MIB, 0));
        assert!(!cap_only.admitted);
        assert_eq!(cap_only.limiting_resource, "memory_cap");
        assert_eq!(cap_only.stages.os_reserve_bytes, 0);
        assert_eq!(cap_only.stages.effective_limit_bytes, 512 * MIB);
    }

    #[test]
    fn refuses_with_os_headroom_when_available_memory_within_reserve() {
        let model = sample_model(512 * MIB);

        for (user_cap, avail) in [(0, 512 * MIB), (0, 256 * MIB), (512 * MIB, 256 * MIB)] {
            let d = evaluate_budget(&model, &sample_request(user_cap, avail));
            assert!(!d.admitted);
            assert_eq!(d.limiting_resource, "os_headroom");
            assert_eq!(d.stages.os_reserve_bytes, MIN_OS_RESERVE_BYTES);
            assert_eq!(d.stages.effective_limit_bytes, 0);
        }
    }
}
