// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Adam / AdamW optimizer with global L2 gradient clipping and checkpoint slots.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};

use crate::journal::AdamSlotSnapshot;

/// Hyperparameters for the [`Adam`] optimizer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamConfig {
    /// Learning rate step size.
    pub lr: f32,
    /// Exponential decay rate for the first moment estimate.
    pub beta1: f32,
    /// Exponential decay rate for the second moment estimate.
    pub beta2: f32,
    /// Small positive constant added to the denominator for numerical stability.
    pub eps: f32,
    /// Decoupled AdamW weight decay coefficient (`0.0` disables decay).
    pub weight_decay: f32,
    /// Maximum global L2 gradient norm before scaling (`<= 0.0` disables clipping).
    pub max_grad_norm: f32,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            lr: 2e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        }
    }
}

fn validate_config(cfg: &AdamConfig) -> Result<(), String> {
    if !cfg.lr.is_finite() || cfg.lr < 0.0 {
        return Err(format!("adam: invalid learning rate {}", cfg.lr));
    }
    if !cfg.beta1.is_finite() || !(0.0..1.0).contains(&cfg.beta1) {
        return Err(format!("adam: invalid beta1 {}", cfg.beta1));
    }
    if !cfg.beta2.is_finite() || !(0.0..1.0).contains(&cfg.beta2) {
        return Err(format!("adam: invalid beta2 {}", cfg.beta2));
    }
    if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
        return Err(format!("adam: invalid eps {}", cfg.eps));
    }
    if !cfg.weight_decay.is_finite() || cfg.weight_decay < 0.0 {
        return Err(format!("adam: invalid weight_decay {}", cfg.weight_decay));
    }
    if !cfg.max_grad_norm.is_finite() || cfg.max_grad_norm < 0.0 {
        return Err(format!("adam: invalid max_grad_norm {}", cfg.max_grad_norm));
    }
    Ok(())
}

/// Compute the global L2 norm across `grads` in `f64` and scale in place if it exceeds `max_norm`.
///
/// Returns the pre-clip global L2 norm. If any element is non-finite or the squared sum overflows,
/// gradients are left unmodified and the non-finite norm (`NaN` or `Inf`) is returned.
pub fn clip_grad_norm_l2(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
    let mut sum_sq = 0.0_f64;
    for g in grads.iter() {
        for &v in g.iter() {
            let vd = f64::from(v);
            sum_sq += vd * vd;
        }
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() {
        return norm as f32;
    }
    if max_norm.is_finite() && max_norm > 0.0 {
        let max_d = f64::from(max_norm);
        if norm > max_d {
            let scale = max_d / norm;
            for g in grads.iter_mut() {
                for v in g.iter_mut() {
                    *v = (f64::from(*v) * scale) as f32;
                }
            }
        }
    }
    norm as f32
}

#[derive(Debug, Clone)]
struct AdamSlot {
    m: Vec<f32>,
    v: Vec<f32>,
}

/// Stateful Adam / AdamW optimizer keyed by parameter name for deterministic checkpointing.
#[derive(Debug, Clone)]
pub struct Adam {
    cfg: AdamConfig,
    step: u64,
    slots: BTreeMap<String, AdamSlot>,
}

impl Adam {
    /// Construct a fresh optimizer with zero completed steps and empty moment slots.
    pub fn new(cfg: AdamConfig) -> Self {
        Self {
            cfg,
            step: 0,
            slots: BTreeMap::new(),
        }
    }

    /// Return a copy of the optimizer hyperparameters.
    pub fn config(&self) -> AdamConfig {
        self.cfg
    }

    /// Return the number of completed optimizer steps.
    pub fn step_num(&self) -> u64 {
        self.step
    }

    /// Override the optimizer bias-correction step counter.
    pub fn set_step(&mut self, step: u64) {
        self.step = step;
    }

    /// Validate gradients, clip by global L2 norm if configured, and apply one bias-corrected Adam step.
    ///
    /// Increments the internal step counter once and returns the pre-clip global L2 gradient norm.
    /// Validation errors leave parameters, moment slots, and `step` completely unchanged.
    pub fn update(&mut self, params: Vec<(&str, &mut [f32], &[f32])>) -> Result<f32, String> {
        validate_config(&self.cfg)?;
        let next_step = self
            .step
            .checked_add(1)
            .ok_or_else(|| "adam: step counter overflow".to_string())?;

        let mut seen = BTreeSet::new();
        let mut sum_sq = 0.0_f64;
        for &(name, ref data, grad) in &params {
            if !seen.insert(name) {
                return Err(format!("adam: duplicate parameter name '{name}'"));
            }
            if data.len() != grad.len() {
                return Err(format!(
                    "adam: parameter '{name}' data length {} != grad length {}",
                    data.len(),
                    grad.len()
                ));
            }
            if let Some(slot) = self.slots.get(name) {
                if slot.m.len() != data.len() || slot.v.len() != data.len() {
                    return Err(format!(
                        "adam: slot shape mismatch for '{name}' (slot m={} v={}, param={})",
                        slot.m.len(),
                        slot.v.len(),
                        data.len()
                    ));
                }
            }
            if data.iter().any(|v| !v.is_finite()) {
                return Err(format!("adam: non-finite parameter value in '{name}'"));
            }
            for &g in grad {
                if !g.is_finite() {
                    return Err(format!("adam: non-finite gradient in '{name}'"));
                }
                let gd = f64::from(g);
                sum_sq += gd * gd;
            }
        }

        let norm = sum_sq.sqrt();
        if !norm.is_finite() {
            return Err("adam: non-finite global gradient norm".to_string());
        }

        let clip_scale = if self.cfg.max_grad_norm > 0.0 && norm > f64::from(self.cfg.max_grad_norm)
        {
            f64::from(self.cfg.max_grad_norm) / norm
        } else {
            1.0
        };

        let lr = f64::from(self.cfg.lr);
        let beta1 = f64::from(self.cfg.beta1);
        let beta2 = f64::from(self.cfg.beta2);
        let one_minus_b1 = 1.0 - beta1;
        let one_minus_b2 = 1.0 - beta2;
        let eps = f64::from(self.cfg.eps);
        let wd = f64::from(self.cfg.weight_decay);
        let bc1 = 1.0 - beta1.powf(next_step as f64);
        let bc2 = 1.0 - beta2.powf(next_step as f64);

        for (name, data, grad) in params {
            let slot = self
                .slots
                .entry(name.to_string())
                .or_insert_with(|| AdamSlot {
                    m: vec![0.0; data.len()],
                    v: vec![0.0; data.len()],
                });
            for ((p, &raw_g), (m, v)) in data
                .iter_mut()
                .zip(grad.iter())
                .zip(slot.m.iter_mut().zip(slot.v.iter_mut()))
            {
                let g = f64::from(raw_g) * clip_scale;
                let m_new = beta1 * f64::from(*m) + one_minus_b1 * g;
                let v_new = beta2 * f64::from(*v) + one_minus_b2 * g * g;
                *m = m_new as f32;
                *v = v_new as f32;

                let m_hat = m_new / bc1;
                let v_hat = v_new / bc2;
                let mut p_val = f64::from(*p);
                if wd > 0.0 {
                    p_val *= 1.0 - lr * wd;
                }
                p_val -= lr * m_hat / (v_hat.sqrt() + eps);
                *p = p_val as f32;
            }
        }

        self.step = next_step;
        Ok(norm as f32)
    }

    /// Export all moment slots sorted deterministically by parameter name for `JLT1` serialization.
    pub fn export_slots(&self) -> Vec<AdamSlotSnapshot> {
        self.slots
            .iter()
            .map(|(name, slot)| AdamSlotSnapshot {
                name: name.clone(),
                m: slot.m.clone(),
                v: slot.v.clone(),
            })
            .collect()
    }

    /// Restore step counter and moment slots after validating lengths, uniqueness, and finiteness.
    pub fn import_slots(&mut self, step: u64, slots: &[AdamSlotSnapshot]) -> Result<(), String> {
        let mut next_slots = BTreeMap::new();
        for s in slots {
            if s.m.len() != s.v.len() {
                return Err(format!(
                    "adam: slot '{}' has mismatched m ({}) and v ({}) lengths",
                    s.name,
                    s.m.len(),
                    s.v.len()
                ));
            }
            if s.m.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "adam: slot '{}' m contains non-finite value",
                    s.name
                ));
            }
            if s.v.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err(format!(
                    "adam: slot '{}' v contains non-finite or negative value",
                    s.name
                ));
            }
            if next_slots
                .insert(
                    s.name.clone(),
                    AdamSlot {
                        m: s.m.clone(),
                        v: s.v.clone(),
                    },
                )
                .is_some()
            {
                return Err(format!("adam: duplicate slot name '{}'", s.name));
            }
        }
        self.step = step;
        self.slots = next_slots;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_localtune() {
        let cfg = AdamConfig::default();
        assert_eq!(cfg.lr, 2e-4);
        assert_eq!(cfg.beta1, 0.9);
        assert_eq!(cfg.beta2, 0.999);
        assert_eq!(cfg.eps, 1e-8);
        assert_eq!(cfg.weight_decay, 0.0);
        assert_eq!(cfg.max_grad_norm, 1.0);
    }

    #[test]
    fn analytical_two_step_adam_with_and_without_weight_decay() {
        for wd in [0.0_f32, 0.05_f32] {
            let cfg = AdamConfig {
                lr: 0.01,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: wd,
                max_grad_norm: 0.0,
            };
            let mut opt = Adam::new(cfg);
            let mut p = [1.5_f32, -2.0_f32];
            let g1 = [0.25_f32, -0.5_f32];
            let g2 = [-0.1_f32, 0.3_f32];

            let mut m = [0.0_f64; 2];
            let mut v = [0.0_f64; 2];
            let mut p_ref = [1.5_f64, -2.0_f64];

            for (step, g) in [g1, g2].iter().enumerate() {
                let t = (step + 1) as f64;
                let norm = opt.update(vec![("w", &mut p, g)]).unwrap();
                let expected_norm = ((g[0] as f64).powi(2) + (g[1] as f64).powi(2)).sqrt() as f32;
                assert!((norm - expected_norm).abs() < 1e-6);
                assert_eq!(opt.step_num(), (step + 1) as u64);

                let b1 = f64::from(cfg.beta1);
                let b2 = f64::from(cfg.beta2);
                let lr = f64::from(cfg.lr);
                let eps = f64::from(cfg.eps);
                let wd_d = f64::from(wd);
                let bc1 = 1.0 - b1.powf(t);
                let bc2 = 1.0 - b2.powf(t);
                for i in 0..2 {
                    let gi = f64::from(g[i]);
                    m[i] = b1 * m[i] + (1.0 - b1) * gi;
                    v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                    if wd_d > 0.0 {
                        p_ref[i] *= 1.0 - lr * wd_d;
                    }
                    p_ref[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                    assert!(
                        (p[i] - p_ref[i] as f32).abs() < 1e-6,
                        "wd={wd} step={t} idx={i}: got {} expected {}",
                        p[i],
                        p_ref[i]
                    );
                }
            }
        }
    }

    #[test]
    fn global_grad_norm_clipping_and_non_finite() {
        let mut g1 = [3.0_f32, 0.0_f32];
        let mut g2 = [0.0_f32, 4.0_f32];
        let norm = clip_grad_norm_l2(&mut [&mut g1, &mut g2], 10.0);
        assert!((norm - 5.0).abs() < 1e-6);
        assert_eq!(g1, [3.0, 0.0]);
        assert_eq!(g2, [0.0, 4.0]);

        let norm = clip_grad_norm_l2(&mut [&mut g1, &mut g2], 2.5);
        assert!((norm - 5.0).abs() < 1e-6);
        assert!((g1[0] - 1.5).abs() < 1e-6);
        assert!((g2[1] - 2.0).abs() < 1e-6);

        let mut g_nan = [1.0_f32, f32::NAN];
        let bad = clip_grad_norm_l2(&mut [&mut g_nan], 1.0);
        assert!(bad.is_nan());
        assert_eq!(g_nan[0], 1.0);

        let mut g_inf = [1.0_f32, f32::INFINITY];
        let inf = clip_grad_norm_l2(&mut [&mut g_inf], 1.0);
        assert!(inf.is_infinite());
        assert_eq!(g_inf[0], 1.0);

        let mut empty: [&mut [f32]; 0] = [];
        assert_eq!(clip_grad_norm_l2(&mut empty, 1.0), 0.0);
    }

    #[test]
    fn update_rejects_nan_and_leaves_state_unchanged() {
        let mut opt = Adam::new(AdamConfig::default());
        let mut p = [1.0_f32, 2.0_f32];
        let err = opt.update(vec![("w", &mut p, &[0.5, f32::NAN])]);
        assert!(err.is_err());
        assert_eq!(opt.step_num(), 0);
        assert_eq!(p, [1.0, 2.0]);
        assert!(opt.export_slots().is_empty());

        opt.update(vec![("w", &mut p, &[0.5, -0.25])]).unwrap();
        let saved = p;
        let saved_slots = opt.export_slots();
        let err = opt.update(vec![("w", &mut p, &[f32::INFINITY, 0.1])]);
        assert!(err.is_err());
        assert_eq!(opt.step_num(), 1);
        assert_eq!(p, saved);
        assert_eq!(opt.export_slots(), saved_slots);
    }

    #[test]
    fn export_import_slots_roundtrip_and_exact_resume_parity() {
        let cfg = AdamConfig {
            lr: 5e-3,
            weight_decay: 0.01,
            max_grad_norm: 0.5,
            ..AdamConfig::default()
        };
        let mut p_a = [0.2_f32, -0.4_f32];
        let mut p_b = [1.0_f32];
        let mut opt_full = Adam::new(cfg);

        // Pass params in reverse order to verify sorted export_slots ordering.
        opt_full
            .update(vec![
                ("z_param", &mut p_b, &[0.8]),
                ("a_param", &mut p_a, &[0.6, -0.2]),
            ])
            .unwrap();

        let exported = opt_full.export_slots();
        assert_eq!(exported.len(), 2);
        assert_eq!(exported[0].name, "a_param");
        assert_eq!(exported[1].name, "z_param");

        let mut p_a_resumed = p_a;
        let mut p_b_resumed = p_b;
        let mut opt_resumed = Adam::new(cfg);
        opt_resumed
            .import_slots(opt_full.step_num(), &exported)
            .unwrap();

        // Reject invalid import without overwriting existing optimizer state.
        let bad = vec![AdamSlotSnapshot {
            name: "a_param".to_string(),
            m: vec![0.0],
            v: vec![0.0, 1.0],
        }];
        assert!(opt_resumed.import_slots(99, &bad).is_err());
        assert_eq!(opt_resumed.step_num(), 1);
        assert_eq!(opt_resumed.export_slots(), exported);

        let g_a2 = [-0.3_f32, 0.7_f32];
        let g_b2 = [0.4_f32];
        let n1 = opt_full
            .update(vec![
                ("a_param", &mut p_a, &g_a2),
                ("z_param", &mut p_b, &g_b2),
            ])
            .unwrap();
        let n2 = opt_resumed
            .update(vec![
                ("a_param", &mut p_a_resumed, &g_a2),
                ("z_param", &mut p_b_resumed, &g_b2),
            ])
            .unwrap();

        assert_eq!(n1.to_bits(), n2.to_bits());
        assert_eq!(
            p_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_a_resumed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            p_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_b_resumed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(opt_full.export_slots(), opt_resumed.export_slots());
    }
}
