// SPDX-License-Identifier: Apache-2.0
//! DPO and KTO preference trainers with input-keyed reference score caching.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;

use crate::gpt2::Gpt2Model;
use crate::losses::{dpo_loss, kto_batch_kl_baseline, kto_loss, DpoOutput, KtoOutput};
use crate::optim::Adam;
use crate::sha256::sha256_hex;

/// Target value ignored when summing sequence log-probabilities.
pub const IGNORE_INDEX: i64 = -100;

struct CacheEntry {
    model_fingerprint: String,
    ref_logp: f32,
}

/// Reference log-probability cache keyed by canonical SHA-256 of
/// `(example_id, input_ids, target_ids, model_fingerprint)`.
///
/// Any change to prompt tokens, target tokens, example identifier, or base model
/// fingerprint produces a distinct key so stale reference scores are never reused.
#[derive(Default)]
pub struct RefScoreCache {
    entries: BTreeMap<String, CacheEntry>,
    hits: u64,
    misses: u64,
}

impl RefScoreCache {
    /// Create an empty cache with zero hit/miss counters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute the canonical length-prefixed SHA-256 key for a reference score entry.
    pub fn cache_key(
        example_id: &str,
        input_ids: &[usize],
        target_ids: &[i64],
        model_fingerprint: &str,
    ) -> String {
        let mut buf = Vec::with_capacity(
            64 + example_id.len()
                + input_ids.len() * 8
                + target_ids.len() * 8
                + model_fingerprint.len(),
        );
        buf.extend_from_slice(b"localtune.ref_score_cache.v1\0");
        buf.extend_from_slice(&(example_id.len() as u64).to_le_bytes());
        buf.extend_from_slice(example_id.as_bytes());
        buf.extend_from_slice(&(input_ids.len() as u64).to_le_bytes());
        for &id in input_ids {
            buf.extend_from_slice(&(id as u64).to_le_bytes());
        }
        buf.extend_from_slice(&(target_ids.len() as u64).to_le_bytes());
        for &t in target_ids {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        buf.extend_from_slice(&(model_fingerprint.len() as u64).to_le_bytes());
        buf.extend_from_slice(model_fingerprint.as_bytes());
        sha256_hex(&buf)
    }

    /// Look up a cached reference log-probability, updating hit or miss counters.
    pub fn get(
        &mut self,
        example_id: &str,
        input_ids: &[usize],
        target_ids: &[i64],
        model_fingerprint: &str,
    ) -> Option<f32> {
        let key = Self::cache_key(example_id, input_ids, target_ids, model_fingerprint);
        match self.entries.get(&key) {
            Some(entry) if entry.model_fingerprint == model_fingerprint => {
                self.hits += 1;
                Some(entry.ref_logp)
            }
            _ => {
                self.misses += 1;
                None
            }
        }
    }

    /// Store a finite reference log-probability under its canonical input-derived key.
    pub fn insert(
        &mut self,
        example_id: &str,
        input_ids: &[usize],
        target_ids: &[i64],
        model_fingerprint: &str,
        ref_logp: f32,
    ) -> Result<(), String> {
        if !ref_logp.is_finite() {
            return Err(format!(
                "ref_score_cache: cannot insert non-finite value {ref_logp}"
            ));
        }
        let key = Self::cache_key(example_id, input_ids, target_ids, model_fingerprint);
        self.entries.insert(
            key,
            CacheEntry {
                model_fingerprint: model_fingerprint.to_string(),
                ref_logp,
            },
        );
        Ok(())
    }

    /// Remove all cached entries associated with `model_fingerprint`, returning the count evicted.
    pub fn invalidate_model(&mut self, model_fingerprint: &str) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|_, entry| entry.model_fingerprint != model_fingerprint);
        before - self.entries.len()
    }

    /// Return the number of stored cache entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return total cache hit count since creation.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Return total cache miss count since creation.
    pub fn misses(&self) -> u64 {
        self.misses
    }
}

/// One Direct Preference Optimization (DPO) training pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpoPair {
    /// Stable identifier used to key the reference score cache.
    pub example_id: String,
    /// Token ids for the chosen sequence.
    pub chosen_input_ids: Vec<usize>,
    /// Target token ids aligned to `chosen_input_ids` (`IGNORE_INDEX` masks prompt/pad tokens).
    pub chosen_target_ids: Vec<i64>,
    /// Token ids for the rejected sequence.
    pub rejected_input_ids: Vec<usize>,
    /// Target token ids aligned to `rejected_input_ids` (`IGNORE_INDEX` masks prompt/pad tokens).
    pub rejected_target_ids: Vec<i64>,
}

/// Telemetry returned by [`dpo_step_gpt2`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpoStepMetrics {
    /// Exact DPO loss `-log(sigmoid(margin))`.
    pub loss: f32,
    /// Implicit chosen reward `beta * (pi_chosen_logp - ref_chosen_logp)`.
    pub reward_chosen: f32,
    /// Implicit rejected reward `beta * (pi_rejected_logp - ref_rejected_logp)`.
    pub reward_rejected: f32,
    /// Preference margin `reward_chosen - reward_rejected`.
    pub margin: f32,
    /// Whether `margin > 0.0`.
    pub accurate: bool,
    /// Current policy summed log-prob for the chosen targets.
    pub pi_chosen_logp: f32,
    /// Current policy summed log-prob for the rejected targets.
    pub pi_rejected_logp: f32,
    /// Cached base-model summed log-prob for the chosen targets.
    pub ref_chosen_logp: f32,
    /// Cached base-model summed log-prob for the rejected targets.
    pub ref_rejected_logp: f32,
    /// Pre-clip global L2 gradient norm reported by [`Adam::update`].
    pub grad_norm: f32,
    /// Number of reference cache hits during this step.
    pub cache_hits: u64,
    /// Number of reference cache misses during this step.
    pub cache_misses: u64,
}

/// One Kahneman-Tversky Optimization (KTO) training example.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KtoExample {
    /// Stable identifier used to key the reference score cache.
    pub example_id: String,
    /// Input token ids for the sequence.
    pub input_ids: Vec<usize>,
    /// Target token ids aligned to `input_ids` (`IGNORE_INDEX` masks prompt/pad tokens).
    pub target_ids: Vec<i64>,
    /// `true` for desirable responses, `false` for undesirable responses.
    pub desirable: bool,
}

/// Telemetry returned by [`kto_step_gpt2`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KtoStepMetrics {
    /// Mean weighted KTO loss across the batch.
    pub loss: f32,
    /// Mean signed KTO margin across the batch.
    pub mean_margin: f32,
    /// Detached non-negative KL baseline `max(mean(pi_logp - ref_logp), 0.0)`.
    pub z_ref: f32,
    /// Pre-clip global L2 gradient norm reported by [`Adam::update`].
    pub grad_norm: f32,
    /// Number of examples in the processed batch.
    pub batch_size: usize,
    /// Number of reference cache hits during this step.
    pub cache_hits: u64,
    /// Number of reference cache misses during this step.
    pub cache_misses: u64,
}

fn eval_ref_logp_cached(
    model: &mut Gpt2Model,
    ref_cache: &mut RefScoreCache,
    cache_id: &str,
    input_ids: &[usize],
    target_ids: &[i64],
    model_fingerprint: &str,
) -> Result<f32, String> {
    if let Some(cached) = ref_cache.get(cache_id, input_ids, target_ids, model_fingerprint) {
        return Ok(cached);
    }
    let ref_logp = model.eval_logp_sum_no_lora(input_ids, target_ids, IGNORE_INDEX)?;
    ref_cache.insert(cache_id, input_ids, target_ids, model_fingerprint, ref_logp)?;
    Ok(ref_logp)
}

fn validate_sequence(input_ids: &[usize], target_ids: &[i64], label: &str) -> Result<(), String> {
    if input_ids.is_empty() {
        return Err(format!("{label}: input_ids must not be empty"));
    }
    if target_ids.len() != input_ids.len() {
        return Err(format!(
            "{label}: target_ids len {} != input_ids len {}",
            target_ids.len(),
            input_ids.len()
        ));
    }
    if target_ids.iter().all(|&t| t == IGNORE_INDEX) {
        return Err(format!("{label}: no active target tokens"));
    }
    Ok(())
}

fn dpo_cache_id(example_id: &str, side: &str) -> String {
    format!("dpo:{}:{side}:{example_id}", example_id.len())
}

fn kto_cache_id(example_id: &str) -> String {
    format!("kto:{}:{example_id}", example_id.len())
}

/// Execute one DPO LoRA optimization step on a [`Gpt2Model`] using cached base reference scores.
///
/// Reference log-probabilities are evaluated under `Tape::with_no_grad` with LoRA `B` zeroed and
/// stored in `ref_cache` under a canonical SHA-256 input key. Policy gradients flow through exact
/// chain-rule weighting of `log_prob_sum_masked`'s logit gradient, and frozen base weights are
/// verified to receive zero gradients.
pub fn dpo_step_gpt2(
    model: &mut Gpt2Model,
    optim: &mut Adam,
    ref_cache: &mut RefScoreCache,
    pair: &DpoPair,
    beta: f32,
) -> Result<DpoStepMetrics, String> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(format!("dpo_step_gpt2: invalid beta {beta}"));
    }
    validate_sequence(
        &pair.chosen_input_ids,
        &pair.chosen_target_ids,
        "dpo chosen",
    )?;
    validate_sequence(
        &pair.rejected_input_ids,
        &pair.rejected_target_ids,
        "dpo rejected",
    )?;

    let hits_before = ref_cache.hits();
    let misses_before = ref_cache.misses();
    let model_fp = model.frozen_base_digest();

    let res = (|| -> Result<DpoStepMetrics, String> {
        let ref_chosen = eval_ref_logp_cached(
            model,
            ref_cache,
            &dpo_cache_id(&pair.example_id, "chosen"),
            &pair.chosen_input_ids,
            &pair.chosen_target_ids,
            &model_fp,
        )?;
        let ref_rejected = eval_ref_logp_cached(
            model,
            ref_cache,
            &dpo_cache_id(&pair.example_id, "rejected"),
            &pair.rejected_input_ids,
            &pair.rejected_target_ids,
            &model_fp,
        )?;

        // Compute detached current-policy log-probs so chosen and rejected can backpropagate
        // sequentially while clearing activations between sequences.
        let pi_chosen = model.eval_logp_sum_no_grad(
            &pair.chosen_input_ids,
            &pair.chosen_target_ids,
            IGNORE_INDEX,
        )?;
        let pi_rejected = model.eval_logp_sum_no_grad(
            &pair.rejected_input_ids,
            &pair.rejected_target_ids,
            IGNORE_INDEX,
        )?;

        let out: DpoOutput = dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta);
        if !out.loss.is_finite() || !out.d_pi_chosen.is_finite() || !out.d_pi_rejected.is_finite() {
            return Err("dpo_step_gpt2: non-finite DPO loss or gradient".to_string());
        }

        model.zero_grads();
        model.accumulate_weighted_logp_grad(
            &pair.chosen_input_ids,
            &pair.chosen_target_ids,
            IGNORE_INDEX,
            out.d_pi_chosen,
        )?;
        model.accumulate_weighted_logp_grad(
            &pair.rejected_input_ids,
            &pair.rejected_target_ids,
            IGNORE_INDEX,
            out.d_pi_rejected,
        )?;
        let grad_norm = model.step_and_clear(optim)?;

        Ok(DpoStepMetrics {
            loss: out.loss,
            reward_chosen: out.reward_chosen,
            reward_rejected: out.reward_rejected,
            margin: out.margin,
            accurate: out.accurate,
            pi_chosen_logp: pi_chosen,
            pi_rejected_logp: pi_rejected,
            ref_chosen_logp: ref_chosen,
            ref_rejected_logp: ref_rejected,
            grad_norm,
            cache_hits: ref_cache.hits() - hits_before,
            cache_misses: ref_cache.misses() - misses_before,
        })
    })();

    if res.is_err() {
        model.zero_grads();
        model.clear_non_leaf();
    }
    res
}

/// Execute one KTO LoRA optimization step on a [`Gpt2Model`] over a non-empty batch.
///
/// The batch KL baseline `z_ref` is computed via [`kto_batch_kl_baseline`] strictly detached
/// (`z_ref >= 0.0`, zero gradient w.r.t. `z_ref`), supporting singleton and regrouped tail batches.
/// Gradients are averaged across the batch and accumulated with `clear_non_leaf()` between examples.
pub fn kto_step_gpt2(
    model: &mut Gpt2Model,
    optim: &mut Adam,
    ref_cache: &mut RefScoreCache,
    batch: &[KtoExample],
    beta: f32,
    lambda_des: f32,
    lambda_und: f32,
) -> Result<KtoStepMetrics, String> {
    if batch.is_empty() {
        return Err("kto_step_gpt2: batch must not be empty".to_string());
    }
    if !beta.is_finite() || beta <= 0.0 {
        return Err(format!("kto_step_gpt2: invalid beta {beta}"));
    }
    if !lambda_des.is_finite() || lambda_des <= 0.0 {
        return Err(format!("kto_step_gpt2: invalid lambda_des {lambda_des}"));
    }
    if !lambda_und.is_finite() || lambda_und <= 0.0 {
        return Err(format!("kto_step_gpt2: invalid lambda_und {lambda_und}"));
    }
    for (idx, ex) in batch.iter().enumerate() {
        validate_sequence(&ex.input_ids, &ex.target_ids, &format!("kto[{idx}]"))?;
    }

    let hits_before = ref_cache.hits();
    let misses_before = ref_cache.misses();
    let model_fp = model.frozen_base_digest();

    let res = (|| -> Result<KtoStepMetrics, String> {
        let mut ref_logps = Vec::with_capacity(batch.len());
        let mut pi_logps = Vec::with_capacity(batch.len());
        let mut kl_terms = Vec::with_capacity(batch.len());

        for ex in batch {
            let ref_logp = eval_ref_logp_cached(
                model,
                ref_cache,
                &kto_cache_id(&ex.example_id),
                &ex.input_ids,
                &ex.target_ids,
                &model_fp,
            )?;
            let pi_logp =
                model.eval_logp_sum_no_grad(&ex.input_ids, &ex.target_ids, IGNORE_INDEX)?;
            ref_logps.push(ref_logp);
            pi_logps.push(pi_logp);
            kl_terms.push(pi_logp - ref_logp);
        }

        let z_ref = kto_batch_kl_baseline(&kl_terms);
        if !z_ref.is_finite() || z_ref < 0.0 {
            return Err(format!("kto_step_gpt2: invalid detached z_ref {z_ref}"));
        }

        let inv_batch = 1.0_f32 / (batch.len() as f32);
        let mut loss_sum = 0.0_f64;
        let mut margin_sum = 0.0_f64;

        model.zero_grads();

        for ((ex, &pi_logp), &ref_logp) in batch.iter().zip(pi_logps.iter()).zip(ref_logps.iter()) {
            let out: KtoOutput = kto_loss(
                pi_logp,
                ref_logp,
                z_ref,
                ex.desirable,
                beta,
                lambda_des,
                lambda_und,
            );
            if !out.loss.is_finite() || !out.margin.is_finite() || !out.d_pi_logp.is_finite() {
                return Err("kto_step_gpt2: non-finite KTO loss or gradient".to_string());
            }
            loss_sum += f64::from(out.loss);
            margin_sum += f64::from(out.margin);

            model.accumulate_weighted_logp_grad(
                &ex.input_ids,
                &ex.target_ids,
                IGNORE_INDEX,
                out.d_pi_logp * inv_batch,
            )?;
        }

        let grad_norm = model.step_and_clear(optim)?;

        let denom = batch.len() as f64;
        Ok(KtoStepMetrics {
            loss: (loss_sum / denom) as f32,
            mean_margin: (margin_sum / denom) as f32,
            z_ref,
            grad_norm,
            batch_size: batch.len(),
            cache_hits: ref_cache.hits() - hits_before,
            cache_misses: ref_cache.misses() - misses_before,
        })
    })();

    if res.is_err() {
        model.zero_grads();
        model.clear_non_leaf();
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpt2::LoraConfig;
    use crate::optim::AdamConfig;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "localtune_pref_test_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
        let mut payload = Vec::new();
        let mut parts = Vec::with_capacity(tensors.len() + 1);
        parts.push("\"__metadata__\":{\"format\":\"pt\"}".to_string());
        for (name, (shape, vals)) in tensors {
            let start = payload.len();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", parts.join(","));
        let mut out = Vec::with_capacity(8 + header.len() + payload.len());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        fs::write(path, out).unwrap();
    }

    fn make_pattern(seed: u64, numel: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..numel)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
                bias + scale * (2.0 * u as f32 - 1.0)
            })
            .collect()
    }

    fn build_tiny_gpt2(label: &str) -> (TempDir, Gpt2Model) {
        let dir = TempDir::new(label);
        let vocab = 16usize;
        let hidden = 8usize;
        let layers = 2usize;
        let heads = 2usize;
        let max_pos = 16usize;
        let inter = 4 * hidden;

        let config = format!(
            "{{\n  \"model_type\": \"gpt2\",\n  \"vocab_size\": {vocab},\n  \"n_embd\": {hidden},\n  \"n_layer\": {layers},\n  \"n_head\": {heads},\n  \"n_positions\": {max_pos},\n  \"layer_norm_epsilon\": 1e-5\n}}\n"
        );
        fs::write(dir.path().join("config.json"), config).unwrap();

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        tensors.insert(
            "wte.weight".to_string(),
            (
                vec![vocab, hidden],
                make_pattern(1, vocab * hidden, 0.1, 0.0),
            ),
        );
        tensors.insert(
            "wpe.weight".to_string(),
            (
                vec![max_pos, hidden],
                make_pattern(2, max_pos * hidden, 0.05, 0.0),
            ),
        );
        for i in 0..layers {
            let s = 100 + (i as u64) * 20;
            tensors.insert(
                format!("h.{i}.ln_1.weight"),
                (vec![hidden], make_pattern(s + 1, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_1.bias"),
                (vec![hidden], make_pattern(s + 2, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.attn.c_attn.weight"),
                (
                    vec![hidden, 3 * hidden],
                    make_pattern(s + 3, hidden * 3 * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.attn.c_attn.bias"),
                (vec![3 * hidden], make_pattern(s + 4, 3 * hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.attn.c_proj.weight"),
                (
                    vec![hidden, hidden],
                    make_pattern(s + 5, hidden * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.attn.c_proj.bias"),
                (vec![hidden], make_pattern(s + 6, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_2.weight"),
                (vec![hidden], make_pattern(s + 7, hidden, 0.02, 1.0)),
            );
            tensors.insert(
                format!("h.{i}.ln_2.bias"),
                (vec![hidden], make_pattern(s + 8, hidden, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_fc.weight"),
                (
                    vec![hidden, inter],
                    make_pattern(s + 9, hidden * inter, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_fc.bias"),
                (vec![inter], make_pattern(s + 10, inter, 0.01, 0.0)),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_proj.weight"),
                (
                    vec![inter, hidden],
                    make_pattern(s + 11, inter * hidden, 0.1, 0.0),
                ),
            );
            tensors.insert(
                format!("h.{i}.mlp.c_proj.bias"),
                (vec![hidden], make_pattern(s + 12, hidden, 0.01, 0.0)),
            );
        }
        tensors.insert(
            "ln_f.weight".to_string(),
            (vec![hidden], make_pattern(900, hidden, 0.02, 1.0)),
        );
        tensors.insert(
            "ln_f.bias".to_string(),
            (vec![hidden], make_pattern(901, hidden, 0.01, 0.0)),
        );
        write_safetensors(&dir.path().join("model.safetensors"), &tensors);

        let lora = LoraConfig {
            rank: 2,
            alpha: 4.0,
            seed: 7,
        };
        let model = Gpt2Model::from_model_dir(dir.path(), lora, 16 * 1024 * 1024).unwrap();
        (dir, model)
    }

    fn bits_vec(data: &[f32]) -> Vec<u32> {
        data.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn ref_score_cache_hits_misses_and_stale_key_invalidation() {
        let mut cache = RefScoreCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);

        let ids = [1usize, 2, 3, 4];
        let tgts = [IGNORE_INDEX, 2i64, 3, 4];
        assert_eq!(cache.get("ex1", &ids, &tgts, "fp_a"), None);
        assert_eq!(cache.misses(), 1);

        assert!(cache.insert("ex1", &ids, &tgts, "fp_a", f32::NAN).is_err());
        cache.insert("ex1", &ids, &tgts, "fp_a", -3.25).unwrap();
        cache.insert("ex2", &ids, &tgts, "fp_b", -4.5).unwrap();
        assert_eq!(cache.len(), 2);

        // Exact key hits.
        assert_eq!(cache.get("ex1", &ids, &tgts, "fp_a"), Some(-3.25));
        assert_eq!(cache.hits(), 1);

        // Changing prompt, target, example id, or model fingerprint invalidates stale entries.
        assert_eq!(cache.get("ex1", &[1, 9, 3, 4], &tgts, "fp_a"), None);
        assert_eq!(
            cache.get("ex1", &ids, &[IGNORE_INDEX, 2, 8, 4], "fp_a"),
            None
        );
        assert_eq!(cache.get("ex1_edited", &ids, &tgts, "fp_a"), None);
        assert_eq!(cache.get("ex1", &ids, &tgts, "fp_b"), None);
        assert_eq!(cache.misses(), 5);

        // Explicit model invalidation removes only entries for the matching fingerprint.
        assert_eq!(cache.invalidate_model("fp_a"), 1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get("ex1", &ids, &tgts, "fp_a"), None);
        assert_eq!(cache.get("ex2", &ids, &tgts, "fp_b"), Some(-4.5));
        assert_eq!(cache.hits(), 2);
    }

    #[test]
    fn dpo_two_step_updates_adapters_preserves_base_and_reverses_margin() {
        let (_dir, mut model) = build_tiny_gpt2("dpo_two_step");
        let digest_before = model.frozen_base_digest();
        let mut optim = Adam::new(AdamConfig {
            lr: 5e-3,
            ..AdamConfig::default()
        });
        let mut cache = RefScoreCache::new();

        let pair = DpoPair {
            example_id: "pair_0".to_string(),
            chosen_input_ids: vec![1, 3, 5, 7],
            chosen_target_ids: vec![IGNORE_INDEX, 3, 5, 7],
            rejected_input_ids: vec![1, 3, 6, 8],
            rejected_target_ids: vec![IGNORE_INDEX, 3, 6, 8],
        };

        let m1 = dpo_step_gpt2(&mut model, &mut optim, &mut cache, &pair, 0.2).unwrap();
        assert!(m1.loss.is_finite() && (m1.loss - 2.0_f32.ln()).abs() < 1e-5);
        assert_eq!(m1.margin, 0.0);
        assert_eq!(m1.cache_hits, 0);
        assert_eq!(m1.cache_misses, 2);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);

        let snap1 = model.snapshot_adapters();
        for s in snap1.iter().filter(|s| s.name.ends_with(".lora_B.weight")) {
            assert!(s.data.iter().any(|&v| v != 0.0), "{} stayed zero", s.name);
        }

        let m2 = dpo_step_gpt2(&mut model, &mut optim, &mut cache, &pair, 0.2).unwrap();
        assert!(m2.loss.is_finite() && m2.loss < m1.loss);
        assert!(m2.margin > 0.0);
        assert!(m2.accurate);
        assert_eq!(m2.cache_hits, 2);
        assert_eq!(m2.cache_misses, 0);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);

        let snap2 = model.snapshot_adapters();
        for (s1, s2) in snap1.iter().zip(snap2.iter()) {
            if s1.name.ends_with(".lora_B.weight") {
                assert_ne!(
                    bits_vec(&s1.data),
                    bits_vec(&s2.data),
                    "{} did not update on step 2",
                    s1.name
                );
            }
        }

        // Reversal check: swapping chosen and rejected flips the sign of the margin.
        let mut eval_optim = Adam::new(AdamConfig {
            lr: 0.0,
            weight_decay: 0.0,
            ..AdamConfig::default()
        });
        let fwd = dpo_step_gpt2(&mut model, &mut eval_optim, &mut cache, &pair, 0.2).unwrap();
        model.load_adapters(&snap2).unwrap();
        let swapped = DpoPair {
            example_id: "pair_0_swapped".to_string(),
            chosen_input_ids: pair.rejected_input_ids.clone(),
            chosen_target_ids: pair.rejected_target_ids.clone(),
            rejected_input_ids: pair.chosen_input_ids.clone(),
            rejected_target_ids: pair.chosen_target_ids.clone(),
        };
        let rev = dpo_step_gpt2(&mut model, &mut eval_optim, &mut cache, &swapped, 0.2).unwrap();
        assert!(fwd.margin > 0.0 && rev.margin < 0.0);
        assert!(!rev.accurate);
        assert!((fwd.margin + rev.margin).abs() < 1e-5);
        assert_eq!(model.frozen_base_digest(), digest_before);
        assert!(model.all_frozen_grads_none());
    }

    #[test]
    fn kto_singleton_tail_and_batch_two_update_adapters_safely() {
        let (_dir, mut model) = build_tiny_gpt2("kto_steps");
        let digest_before = model.frozen_base_digest();
        let mut optim = Adam::new(AdamConfig {
            lr: 5e-3,
            ..AdamConfig::default()
        });
        let mut cache = RefScoreCache::new();

        // Empty batch and invalid hyperparameters rejected cleanly.
        assert!(kto_step_gpt2(&mut model, &mut optim, &mut cache, &[], 0.1, 1.0, 1.0).is_err());

        let ex_des = KtoExample {
            example_id: "kto_0".to_string(),
            input_ids: vec![1, 2, 4, 6],
            target_ids: vec![IGNORE_INDEX, 2, 4, 6],
            desirable: true,
        };
        let ex_und = KtoExample {
            example_id: "kto_1".to_string(),
            input_ids: vec![2, 5, 7, 9],
            target_ids: vec![IGNORE_INDEX, 5, 7, 9],
            desirable: false,
        };

        // Singleton tail batch (size 1).
        let s1 = kto_step_gpt2(
            &mut model,
            &mut optim,
            &mut cache,
            std::slice::from_ref(&ex_des),
            0.2,
            1.2,
            0.8,
        )
        .unwrap();
        assert_eq!(s1.batch_size, 1);
        assert!(s1.loss.is_finite() && s1.loss > 0.0);
        assert!(s1.z_ref.is_finite() && s1.z_ref >= 0.0);
        assert_eq!(s1.cache_hits, 0);
        assert_eq!(s1.cache_misses, 1);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);

        let snap1 = model.snapshot_adapters();
        for s in snap1.iter().filter(|s| s.name.ends_with(".lora_B.weight")) {
            assert!(s.data.iter().any(|&v| v != 0.0), "{} stayed zero", s.name);
        }

        // Batch size 2 combining desirable + undesirable examples.
        let s2 = kto_step_gpt2(
            &mut model,
            &mut optim,
            &mut cache,
            &[ex_des, ex_und],
            0.2,
            1.2,
            0.8,
        )
        .unwrap();
        assert_eq!(s2.batch_size, 2);
        assert!(s2.loss.is_finite() && s2.loss > 0.0);
        assert!(s2.z_ref.is_finite() && s2.z_ref >= 0.0);
        assert_eq!(s2.cache_hits, 1);
        assert_eq!(s2.cache_misses, 1);
        assert!(model.all_frozen_grads_none());
        assert_eq!(model.frozen_base_digest(), digest_before);

        let snap2 = model.snapshot_adapters();
        for (a, b) in snap1.iter().zip(snap2.iter()) {
            if a.name.ends_with(".lora_B.weight") {
                assert_ne!(
                    bits_vec(&a.data),
                    bits_vec(&b.data),
                    "{} did not update on batch size 2",
                    a.name
                );
            }
        }
    }
}
