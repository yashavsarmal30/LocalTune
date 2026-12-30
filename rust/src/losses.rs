// SPDX-License-Identifier: Apache-2.0
//! Numerically stable SFT, DPO, and KTO losses and analytical gradients
//! (`#![forbid(unsafe_code)]`).
//!
//! Intermediate reductions (`max`, `logsumexp`, `sigmoid`, softplus) are
//! evaluated in `f64` so extreme logits and margins stay finite and match
//! `LocalTune`'s acceptance tolerance (`abs(err) <= 1e-5 + 1e-4 * abs(ref)`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Output and analytical policy gradients for a single DPO preference pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpoOutput {
    /// Exact preference loss `-log(sigmoid(margin))`.
    pub loss: f32,
    /// Implicit chosen reward `beta * (pi_chosen - ref_chosen)`.
    pub reward_chosen: f32,
    /// Implicit rejected reward `beta * (pi_rejected - ref_rejected)`.
    pub reward_rejected: f32,
    /// Preference margin `reward_chosen - reward_rejected`.
    pub margin: f32,
    /// Whether `margin > 0.0`.
    pub accurate: bool,
    /// Gradient `d(loss) / d(pi_chosen)`.
    pub d_pi_chosen: f32,
    /// Gradient `d(loss) / d(pi_rejected)`.
    pub d_pi_rejected: f32,
}

/// Output and analytical policy gradient for a single KTO example.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KtoOutput {
    /// Weighted KTO loss `weight * (1 - sigmoid(margin))`.
    pub loss: f32,
    /// Signed KTO margin `sign * beta * (pi_logp - ref_logp - z_ref_detached)`.
    pub margin: f32,
    /// Gradient `d(loss) / d(pi_logp)` with `z_ref_detached` held strictly constant.
    pub d_pi_logp: f32,
}

/// Align HF-style causal LM logits `[S, V]` with next-token labels `[S]`.
///
/// Slices `logits[..(S - 1) * V]` against `labels[1..S]` with zero allocation
/// so callers can pass the returned slices straight into the shift-free
/// [`causal_lm_cross_entropy`] and [`log_prob_sum_masked`] kernels.
pub fn align_shifted_causal_lm<'a>(
    logits: &'a [f32],
    labels: &'a [i64],
    vocab: usize,
) -> Result<(&'a [f32], &'a [i64]), String> {
    if vocab == 0 {
        return Err("vocab must be positive".to_string());
    }
    let expected = labels
        .len()
        .checked_mul(vocab)
        .ok_or_else(|| "logits buffer size overflow".to_string())?;
    if logits.len() != expected {
        return Err("logits length must equal labels.len() * vocab".to_string());
    }
    if labels.len() < 2 {
        return Ok((&[], &[]));
    }
    let eff_len = labels.len() - 1;
    Ok((&logits[..eff_len * vocab], &labels[1..]))
}

fn validate_logits_targets(logits: &[f32], targets: &[i64], vocab: usize) -> Result<(), String> {
    if vocab == 0 {
        return Err("vocab must be positive".to_string());
    }
    let expected = targets
        .len()
        .checked_mul(vocab)
        .ok_or_else(|| "logits buffer size overflow".to_string())?;
    if logits.len() != expected {
        return Err("logits length must equal targets.len() * vocab".to_string());
    }
    Ok(())
}

fn validate_active_row(row: &[f32], target: i64, vocab: usize) -> Result<usize, String> {
    if target < 0 || (target as u64) >= (vocab as u64) {
        return Err("target token id out of vocabulary range".to_string());
    }
    if !row.iter().all(|v| v.is_finite()) {
        return Err("logits row contains non-finite value".to_string());
    }
    Ok(target as usize)
}

fn row_max_and_sum_exp(row: &[f32]) -> (f64, f64) {
    let mut max_val = f64::NEG_INFINITY;
    for &x in row {
        let xd = f64::from(x);
        if xd > max_val {
            max_val = xd;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in row {
        sum_exp += (f64::from(x) - max_val).exp();
    }
    (max_val, sum_exp)
}

fn neg_log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        (-x).exp().ln_1p()
    } else {
        -x + x.exp().ln_1p()
    }
}

fn sigmoid_minus_one(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        -z / (1.0 + z)
    } else {
        let z = x.exp();
        -1.0 / (1.0 + z)
    }
}

fn sigmoid_and_complement(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        let z = (-x).exp();
        let inv = 1.0 / (1.0 + z);
        (inv, z * inv)
    } else {
        let z = x.exp();
        let inv = 1.0 / (1.0 + z);
        (z * inv, inv)
    }
}

/// Shift-free causal LM mean cross-entropy loss and gradient w.r.t. `logits`.
///
/// Row `t` of `logits` (`logits[t * vocab .. (t + 1) * vocab]`) predicts
/// `targets[t]` directly; use [`align_shifted_causal_lm`] first for HF-style
/// shifted `logits[:-1]` vs `labels[1:]`. Rows whose target equals
/// `ignore_index` contribute zero loss and zero gradient. When all rows are
/// ignored (or `targets` is empty), returns `(0.0, vec![0.0; logits.len()])`.
pub fn causal_lm_cross_entropy(
    logits: &[f32],
    targets: &[i64],
    vocab: usize,
    ignore_index: i64,
) -> Result<(f32, Vec<f32>), String> {
    validate_logits_targets(logits, targets, vocab)?;

    let mut d_logits = vec![0.0f32; logits.len()];
    let mut valid_count = 0usize;
    let mut loss_sum = 0.0f64;

    for (t, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        let start = t * vocab;
        let row = &logits[start..start + vocab];
        let cls = validate_active_row(row, target, vocab)?;
        let (max_val, sum_exp) = row_max_and_sum_exp(row);
        let log_sum_exp = max_val + sum_exp.ln();
        loss_sum += log_sum_exp - f64::from(row[cls]);
        valid_count += 1;
    }

    if valid_count == 0 {
        return Ok((0.0, d_logits));
    }

    let inv_n = 1.0f64 / (valid_count as f64);
    for (t, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        let start = t * vocab;
        let row = &logits[start..start + vocab];
        let grad_row = &mut d_logits[start..start + vocab];
        let cls = target as usize;
        let (max_val, sum_exp) = row_max_and_sum_exp(row);
        let inv_sum = 1.0f64 / sum_exp;
        for v in 0..vocab {
            let p = (f64::from(row[v]) - max_val).exp() * inv_sum;
            let one_hot = if v == cls { 1.0f64 } else { 0.0f64 };
            grad_row[v] = ((p - one_hot) * inv_n) as f32;
        }
    }

    Ok(((loss_sum * inv_n) as f32, d_logits))
}

/// Shift-free summed masked sequence log-probability and gradient w.r.t. `logits`.
///
/// Row `t` of `logits` predicts `targets[t]` directly; use
/// [`align_shifted_causal_lm`] first for HF-style shifted sequences. Rows where
/// `targets[t] == ignore_index` contribute zero log-probability and zero
/// gradient. Returns `(0.0, vec![0.0; logits.len()])` when no active rows exist.
pub fn log_prob_sum_masked(
    logits: &[f32],
    targets: &[i64],
    vocab: usize,
    ignore_index: i64,
) -> Result<(f32, Vec<f32>), String> {
    validate_logits_targets(logits, targets, vocab)?;

    let mut d_logits = vec![0.0f32; logits.len()];
    let mut logp_sum = 0.0f64;

    for (t, &target) in targets.iter().enumerate() {
        if target == ignore_index {
            continue;
        }
        let start = t * vocab;
        let row = &logits[start..start + vocab];
        let grad_row = &mut d_logits[start..start + vocab];
        let cls = validate_active_row(row, target, vocab)?;
        let (max_val, sum_exp) = row_max_and_sum_exp(row);
        let log_sum_exp = max_val + sum_exp.ln();
        logp_sum += f64::from(row[cls]) - log_sum_exp;

        let inv_sum = 1.0f64 / sum_exp;
        for v in 0..vocab {
            let p = (f64::from(row[v]) - max_val).exp() * inv_sum;
            let one_hot = if v == cls { 1.0f64 } else { 0.0f64 };
            grad_row[v] = (one_hot - p) as f32;
        }
    }

    Ok((logp_sum as f32, d_logits))
}

/// Direct Preference Optimization (DPO) loss and exact policy log-prob gradients.
///
/// Uses the split softplus identity for `-log(sigmoid(margin))` in `f64` to
/// prevent overflow and cancellation at extreme margins. Returns `NaN` fields
/// if any input is non-finite or `beta <= 0.0`.
pub fn dpo_loss(
    pi_chosen: f32,
    pi_rejected: f32,
    ref_chosen: f32,
    ref_rejected: f32,
    beta: f32,
) -> DpoOutput {
    if !pi_chosen.is_finite()
        || !pi_rejected.is_finite()
        || !ref_chosen.is_finite()
        || !ref_rejected.is_finite()
        || !beta.is_finite()
        || beta <= 0.0
    {
        return DpoOutput {
            loss: f32::NAN,
            reward_chosen: f32::NAN,
            reward_rejected: f32::NAN,
            margin: f32::NAN,
            accurate: false,
            d_pi_chosen: f32::NAN,
            d_pi_rejected: f32::NAN,
        };
    }

    let b = f64::from(beta);
    let reward_chosen = b * (f64::from(pi_chosen) - f64::from(ref_chosen));
    let reward_rejected = b * (f64::from(pi_rejected) - f64::from(ref_rejected));
    let margin = reward_chosen - reward_rejected;
    let loss = neg_log_sigmoid(margin);
    let dloss_dmargin = sigmoid_minus_one(margin);
    let d_pi_chosen = dloss_dmargin * b;

    DpoOutput {
        loss: loss as f32,
        reward_chosen: reward_chosen as f32,
        reward_rejected: reward_rejected as f32,
        margin: margin as f32,
        accurate: margin > 0.0,
        d_pi_chosen: d_pi_chosen as f32,
        d_pi_rejected: (-d_pi_chosen) as f32,
    }
}

/// Kahneman-Tversky Optimization (KTO) loss and exact policy log-prob gradient.
///
/// `z_ref_detached` is treated strictly as a detached constant (zero gradient
/// flows into it), matching `LocalTune`'s `kto_loss_with_ref_logps_and_kl`
/// convention:
/// `loss = weight * (1 - sigmoid(sign * beta * (pi_logp - ref_logp - z_ref_detached)))`.
/// Returns `NaN` fields if any input is non-finite or `beta`, `lambda_des`, or
/// `lambda_und` is not strictly positive.
pub fn kto_loss(
    pi_logp: f32,
    ref_logp: f32,
    z_ref_detached: f32,
    desirable: bool,
    beta: f32,
    lambda_des: f32,
    lambda_und: f32,
) -> KtoOutput {
    if !pi_logp.is_finite()
        || !ref_logp.is_finite()
        || !z_ref_detached.is_finite()
        || !beta.is_finite()
        || !lambda_des.is_finite()
        || !lambda_und.is_finite()
        || beta <= 0.0
        || lambda_des <= 0.0
        || lambda_und <= 0.0
    {
        return KtoOutput {
            loss: f32::NAN,
            margin: f32::NAN,
            d_pi_logp: f32::NAN,
        };
    }

    let b = f64::from(beta);
    let sign = if desirable { 1.0f64 } else { -1.0f64 };
    let weight = if desirable {
        f64::from(lambda_des)
    } else {
        f64::from(lambda_und)
    };
    let logratio = f64::from(pi_logp) - f64::from(ref_logp);
    let margin = sign * b * (logratio - f64::from(z_ref_detached));
    let (sig, one_minus_sig) = sigmoid_and_complement(margin);
    let loss = weight * one_minus_sig;
    let d_pi_logp = -weight * sign * b * sig * one_minus_sig;

    KtoOutput {
        loss: loss as f32,
        margin: margin as f32,
        d_pi_logp: d_pi_logp as f32,
    }
}

/// Compute the detached KTO batch KL baseline `max(mean(kl_terms), 0.0)`.
///
/// Empty slices return `0.0`. Singleton and regrouped tail batches of any size
/// are handled safely. Returns `NaN` if any element or the mean is non-finite.
pub fn kto_batch_kl_baseline(kl_terms: &[f32]) -> f32 {
    if kl_terms.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &term in kl_terms {
        if !term.is_finite() {
            return f32::NAN;
        }
        sum += f64::from(term);
    }
    let mean = sum / (kl_terms.len() as f64);
    if !mean.is_finite() {
        return f32::NAN;
    }
    mean.max(0.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f64, label: &str) {
        let a = f64::from(actual);
        let err = (a - expected).abs();
        let tol = 1e-5 + 1e-4 * expected.abs();
        assert!(
            err <= tol,
            "{label}: actual={a}, expected={expected}, err={err}, tol={tol}"
        );
    }

    fn ce_f64(logits: &[f64], targets: &[i64], vocab: usize, ignore_index: i64) -> f64 {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for (t, &tgt) in targets.iter().enumerate() {
            if tgt == ignore_index {
                continue;
            }
            let row = &logits[t * vocab..(t + 1) * vocab];
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f64>().ln();
            sum += lse - row[tgt as usize];
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            sum / (count as f64)
        }
    }

    fn logp_sum_f64(logits: &[f64], targets: &[i64], vocab: usize, ignore_index: i64) -> f64 {
        let mut sum = 0.0f64;
        for (t, &tgt) in targets.iter().enumerate() {
            if tgt == ignore_index {
                continue;
            }
            let row = &logits[t * vocab..(t + 1) * vocab];
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|&x| (x - m).exp()).sum::<f64>().ln();
            sum += row[tgt as usize] - lse;
        }
        sum
    }

    #[test]
    fn shift_alignment_slices_without_copy() {
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let labels = vec![10, 0, 1];
        let (sl, st) = align_shifted_causal_lm(&logits, &labels, 2).unwrap();
        assert_eq!(sl, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(st, &[0, 1]);

        let (empty_l, empty_t) = align_shifted_causal_lm(&[1.0, 2.0], &[5], 2).unwrap();
        assert!(empty_l.is_empty());
        assert!(empty_t.is_empty());
    }

    #[test]
    fn cross_entropy_matches_finite_diff_and_extreme_logits() {
        let logits = vec![
            -0.5f32, 0.2, 0.7, -0.3, // active row 0
            999.0, 999.0, 999.0, 999.0, // ignored row 1
            0.4, -0.6, 0.1, 0.8, // active row 2
        ];
        let targets = vec![2i64, -100, 3];
        let (loss, grad) = causal_lm_cross_entropy(&logits, &targets, 4, -100).unwrap();

        let logits_f64: Vec<f64> = logits.iter().map(|&x| f64::from(x)).collect();
        assert_close(loss, ce_f64(&logits_f64, &targets, 4, -100), "ce_loss");

        let h = 1e-6f64;
        for i in 0..logits.len() {
            let mut plus = logits_f64.clone();
            let mut minus = logits_f64.clone();
            plus[i] += h;
            minus[i] -= h;
            let fd =
                (ce_f64(&plus, &targets, 4, -100) - ce_f64(&minus, &targets, 4, -100)) / (2.0 * h);
            assert_close(grad[i], fd, &format!("ce_grad[{i}]"));
        }

        // Exact power-of-2 black-box f32 finite-difference spot check on active row 0.
        let hf = 1.0f32 / 64.0;
        let mut plus_f = logits.clone();
        let mut minus_f = logits.clone();
        plus_f[2] += hf;
        minus_f[2] -= hf;
        let lp = causal_lm_cross_entropy(&plus_f, &targets, 4, -100)
            .unwrap()
            .0;
        let lm = causal_lm_cross_entropy(&minus_f, &targets, 4, -100)
            .unwrap()
            .0;
        assert_close(
            grad[2],
            f64::from(lp - lm) / (2.0 * f64::from(hf)),
            "ce_fd_f32",
        );

        // Ignored row has strictly zero gradient even with large logits.
        assert_eq!(&grad[4..8], &[0.0, 0.0, 0.0, 0.0]);

        // Max-subtraction stability at extreme magnitudes.
        let (big_loss, big_grad) =
            causal_lm_cross_entropy(&[1000.0, 1001.0, 999.0], &[1], 3, -100).unwrap();
        let (ref_loss, ref_grad) =
            causal_lm_cross_entropy(&[0.0, 1.0, -1.0], &[1], 3, -100).unwrap();
        assert_close(big_loss, f64::from(ref_loss), "ce_shift_invariance");
        for i in 0..3 {
            assert_close(big_grad[i], f64::from(ref_grad[i]), "ce_grad_shift");
        }

        // All ignored yields zero loss and zero grad.
        let (zero_loss, zero_grad) =
            causal_lm_cross_entropy(&[f32::NAN, 1.0], &[-100], 2, -100).unwrap();
        assert_eq!(zero_loss, 0.0);
        assert_eq!(zero_grad, vec![0.0, 0.0]);
    }

    #[test]
    fn log_prob_sum_masked_matches_finite_diff() {
        let logits = vec![
            0.3f32, -0.4, 0.2, // active
            10.0, -10.0, 5.0, // ignored
            -0.2, 0.5, 0.1, // active
        ];
        let targets = vec![0i64, -100, 1];
        let (logp, grad) = log_prob_sum_masked(&logits, &targets, 3, -100).unwrap();

        let logits_f64: Vec<f64> = logits.iter().map(|&x| f64::from(x)).collect();
        assert_close(
            logp,
            logp_sum_f64(&logits_f64, &targets, 3, -100),
            "logp_sum",
        );

        let h = 1e-6f64;
        for i in 0..logits.len() {
            let mut plus = logits_f64.clone();
            let mut minus = logits_f64.clone();
            plus[i] += h;
            minus[i] -= h;
            let fd = (logp_sum_f64(&plus, &targets, 3, -100)
                - logp_sum_f64(&minus, &targets, 3, -100))
                / (2.0 * h);
            assert_close(grad[i], fd, &format!("logp_grad[{i}]"));
        }

        assert_eq!(&grad[3..6], &[0.0, 0.0, 0.0]);

        // Out-of-range target rejected cleanly.
        assert!(log_prob_sum_masked(&[0.0, 1.0], &[2], 2, -100).is_err());
    }

    #[test]
    fn dpo_loss_matches_finite_diff_and_extreme_margins() {
        let pi_c = -12.4f32;
        let pi_r = -13.1f32;
        let ref_c = -12.9f32;
        let ref_r = -12.5f32;
        let beta = 0.2f32;

        let out = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta);
        assert!(out.accurate);
        assert_close(
            out.reward_chosen,
            f64::from(beta) * (f64::from(pi_c) - f64::from(ref_c)),
            "dpo_rc",
        );
        assert_close(
            out.reward_rejected,
            f64::from(beta) * (f64::from(pi_r) - f64::from(ref_r)),
            "dpo_rr",
        );

        let h = 1.0f32 / 64.0;
        let fd_c = (f64::from(dpo_loss(pi_c + h, pi_r, ref_c, ref_r, beta).loss)
            - f64::from(dpo_loss(pi_c - h, pi_r, ref_c, ref_r, beta).loss))
            / (2.0 * f64::from(h));
        let fd_r = (f64::from(dpo_loss(pi_c, pi_r + h, ref_c, ref_r, beta).loss)
            - f64::from(dpo_loss(pi_c, pi_r - h, ref_c, ref_r, beta).loss))
            / (2.0 * f64::from(h));
        assert_close(out.d_pi_chosen, fd_c, "dpo_d_pi_c");
        assert_close(out.d_pi_rejected, fd_r, "dpo_d_pi_r");
        assert_eq!(out.d_pi_chosen, -out.d_pi_rejected);

        // Extreme positive and negative margins remain finite.
        let pos = dpo_loss(1000.0, 0.0, 0.0, 0.0, 1.0);
        assert!(pos.loss.is_finite() && pos.loss == 0.0);
        assert!(pos.accurate);
        assert!(pos.d_pi_chosen.is_finite());

        let neg = dpo_loss(0.0, 1000.0, 0.0, 0.0, 1.0);
        assert!(neg.loss.is_finite() && (neg.loss - 1000.0).abs() < 1e-3);
        assert!(!neg.accurate);
        assert_close(neg.d_pi_chosen, -1.0, "dpo_neg_grad");

        // Invalid beta yields NaN without panicking.
        assert!(dpo_loss(0.0, 0.0, 0.0, 0.0, 0.0).loss.is_nan());
    }

    #[test]
    fn kto_loss_matches_finite_diff_reversal_and_detached_z_ref() {
        let pi = -4.2f32;
        let rf = -5.0f32;
        let z_ref = 0.35f32;
        let beta = 0.4f32;
        let l_des = 1.2f32;
        let l_und = 0.8f32;
        let h = 1.0f32 / 64.0;

        let des = kto_loss(pi, rf, z_ref, true, beta, l_des, l_und);
        let fd_des = (f64::from(kto_loss(pi + h, rf, z_ref, true, beta, l_des, l_und).loss)
            - f64::from(kto_loss(pi - h, rf, z_ref, true, beta, l_des, l_und).loss))
            / (2.0 * f64::from(h));
        assert_close(des.d_pi_logp, fd_des, "kto_des_grad");
        assert!(des.d_pi_logp < 0.0);

        let und = kto_loss(pi, rf, z_ref, false, beta, l_des, l_und);
        let fd_und = (f64::from(kto_loss(pi + h, rf, z_ref, false, beta, l_des, l_und).loss)
            - f64::from(kto_loss(pi - h, rf, z_ref, false, beta, l_des, l_und).loss))
            / (2.0 * f64::from(h));
        assert_close(und.d_pi_logp, fd_und, "kto_und_grad");
        // Undesirable example reverses both margin sign and gradient direction.
        assert!(und.d_pi_logp > 0.0);
        assert_close(und.margin, -f64::from(des.margin), "kto_margin_reversal");

        // Increasing z_ref_detached shifts margin downward for desirable samples,
        // and the returned gradient struct carries no z_ref derivative.
        let shifted = kto_loss(pi, rf, z_ref + 0.5, true, beta, l_des, l_und);
        assert!(shifted.margin < des.margin);
        assert!(shifted.loss > des.loss);

        // Extreme margins do not overflow or NaN.
        let ext_pos = kto_loss(1000.0, 0.0, 0.0, true, 1.0, 1.0, 1.0);
        assert!(ext_pos.loss.is_finite() && ext_pos.loss == 0.0);
        let ext_neg = kto_loss(-1000.0, 0.0, 0.0, true, 1.0, 1.0, 1.0);
        assert!(ext_neg.loss.is_finite() && (ext_neg.loss - 1.0).abs() < 1e-6);

        // Invalid weights/beta return NaN.
        assert!(kto_loss(0.0, 0.0, 0.0, true, 0.1, 0.0, 1.0).loss.is_nan());
    }

    #[test]
    fn kto_batch_kl_baseline_clamps_and_handles_tails() {
        assert_eq!(kto_batch_kl_baseline(&[]), 0.0);
        // Singleton positive and negative tail batches.
        assert_eq!(kto_batch_kl_baseline(&[0.75]), 0.75);
        assert_eq!(kto_batch_kl_baseline(&[-1.25]), 0.0);
        // Mixed negative mean clamps to 0.0.
        assert_eq!(kto_batch_kl_baseline(&[-2.0, 1.0, -0.5]), 0.0);
        // Regrouped 3-item positive batch averages accurately.
        assert_close(kto_batch_kl_baseline(&[0.5, 1.0, 1.5]), 1.0, "kl_mean");
        // Non-finite input propagates NaN.
        assert!(kto_batch_kl_baseline(&[0.5, f32::NAN]).is_nan());
        assert!(kto_batch_kl_baseline(&[f32::INFINITY]).is_nan());
    }
}
