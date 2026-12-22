//! Per-edge Log-Domain Damped SP-y & Kuramoto XY oracle with fast early-exit (< 0.5 ms).

use crate::nogood::FastRng;

pub struct SatPhaseResult {
    pub polarities: Vec<i8>, pub sp_bias: Vec<f64>, pub kuramoto_order: f64,
    pub sp_residual: f64, pub polarized_frac: f64, pub sp_converged: bool,
    pub gate_open: bool, pub sp_iters: usize,
}

fn accum_var_logs(clause_lits: &[i32], eta: &[f64], log_p: &mut [f64], log_n: &mut [f64]) {
    log_p.fill(0.0); log_n.fill(0.0);
    for (occ, &lit) in clause_lits.iter().enumerate() {
        let (v, l1m) = ((lit.unsigned_abs() as usize) - 1, (-eta[occ].clamp(0.0, 0.999999)).ln_1p());
        if lit > 0 { log_p[v] += l1m; } else { log_n[v] += l1m; }
    }
}

fn survey_prop_per_edge(
    n_vars: usize, clause_ptr: &[u32], clause_lits: &[i32],
    max_iters: usize, damping: f64, tol: f64, seed: u64,
) -> (Vec<f64>, f64, bool, usize, bool) {
    let (m, n_occ) = (clause_ptr.len().saturating_sub(1), clause_lits.len());
    if n_vars == 0 || m == 0 || n_occ == 0 { return (vec![0.0; n_vars], 0.0, true, 0, false); }
    let eff_iters = if n_vars >= 200 { max_iters.min(8) } else { max_iters.max(1) };
    let mut rng = FastRng::new(seed);
    let mut eta: Vec<f64> = (0..n_occ).map(|_| 0.05 + 0.20 * rng.next_f64()).collect();
    let (mut eta_next, mut msg_log, mut log_p, mut log_n) =
        (vec![0.0; n_occ], vec![0.0; n_occ], vec![0.0; n_vars], vec![0.0; n_vars]);
    let (mut residual, mut first_res, mut converged, mut done, mut flat_abort) = (1.0f64, 1.0f64, false, 0usize, false);

    for it in 1..=eff_iters {
        done = it;
        accum_var_logs(clause_lits, &eta, &mut log_p, &mut log_n);
        for (occ, &lit) in clause_lits.iter().enumerate() {
            let v = (lit.unsigned_abs() as usize) - 1;
            let self_l1m = (-eta[occ].clamp(0.0, 0.999999)).ln_1p();
            let (lp, ln) = if lit > 0 { (log_p[v] - self_l1m, log_n[v]) } else { (log_n[v] - self_l1m, log_p[v]) };
            let (pu, ps, p0) = ((-ln.exp_m1()) * lp.exp(), (-lp.exp_m1()) * ln.exp(), (lp + ln).exp());
            msg_log[occ] = (pu / (pu + ps + p0).max(1e-15)).clamp(1e-15, 1.0).ln();
        }
        let mut max_diff = 0.0f64;
        for ci in 0..m {
            let (s, e) = (clause_ptr[ci] as usize, clause_ptr[ci + 1] as usize);
            let clause_sum: f64 = msg_log[s..e].iter().sum();
            for target in s..e {
                let log_prod = clause_sum - msg_log[target];
                let upd = damping * log_prod.exp().clamp(0.0, 0.999999) + (1.0 - damping) * eta[target];
                max_diff = max_diff.max((upd - eta[target]).abs());
                eta_next[target] = upd;
            }
        }
        eta.copy_from_slice(&eta_next);
        residual = max_diff;
        if it == 1 { first_res = residual.max(1e-9); }
        if residual < tol { converged = true; break; }
        if it == 4 && n_vars >= 200 && residual > 0.05 && residual > 0.75 * first_res { flat_abort = true; break; }
    }
    accum_var_logs(clause_lits, &eta, &mut log_p, &mut log_n);
    let bias: Vec<f64> = (0..n_vars).map(|v| {
        let (lp, ln) = (log_p[v], log_n[v]);
        let (wp, wn, w0) = ((-lp.exp_m1()) * ln.exp(), (-ln.exp_m1()) * lp.exp(), (lp + ln).exp());
        ((wp - wn) / (wp + wn + w0).max(1e-15)).clamp(-1.0, 1.0)
    }).collect();
    (bias, residual, converged, done, flat_abort)
}

pub fn run_sat_phase_oracle_core(
    n_vars: usize, clause_ptr: &[u32], clause_lits: &[i32],
    sp_iters: usize, kuramoto_steps: usize, seed: u64,
) -> SatPhaseResult {
    let (bias, residual, converged, done, flat_abort) =
        survey_prop_per_edge(n_vars, clause_ptr, clause_lits, sp_iters, 0.5, 1e-3, seed);
    let n_pol = bias.iter().filter(|&&b| b.abs() > 0.05).count();
    let inv_n = 1.0 / (n_vars.max(1) as f64);
    let pol_frac = (n_pol as f64) * inv_n;

    // Fast skip of Kuramoto when SP did not converge/polarize (< 0.5 ms total overhead)
    if flat_abort || (n_vars >= 200 && (residual >= 1e-2 || pol_frac <= 0.05)) {
        let polarities: Vec<i8> = bias.iter().map(|&b| if b >= 0.0 { 1 } else { -1 }).collect();
        return SatPhaseResult {
            polarities, sp_bias: bias, kuramoto_order: 0.0, sp_residual: residual,
            polarized_frac: pol_frac, sp_converged: converged, gate_open: false, sp_iters: done,
        };
    }

    let mut rng = FastRng::new(seed.wrapping_add(0xD1B5_4A32));
    let mut theta: Vec<f64> = (0..n_vars).map(|_| (rng.next_f64() * 2.0 - 1.0) * std::f64::consts::PI).collect();
    let m = clause_ptr.len().saturating_sub(1);
    let (mut pair_deg, mut torque) = (vec![1.0f64; n_vars], vec![0.0f64; n_vars]);
    for ci in 0..m {
        let (s, e) = (clause_ptr[ci] as usize, clause_ptr[ci + 1] as usize);
        if e > s + 1 { let add = (e - s - 1) as f64; for &lit in &clause_lits[s..e] { pair_deg[(lit.unsigned_abs() as usize) - 1] += add; } }
    }
    for _ in 0..kuramoto_steps.max(1) {
        torque.fill(0.0);
        for ci in 0..m {
            let (s, e) = (clause_ptr[ci] as usize, clause_ptr[ci + 1] as usize);
            for i in s..e {
                let (li, vi) = (clause_lits[i], (clause_lits[i].unsigned_abs() as usize) - 1);
                for &lj in &clause_lits[(i + 1)..e] {
                    let vj = (lj.unsigned_abs() as usize) - 1;
                    let dphi = (if (li > 0) == (lj > 0) { -1.0 } else { 1.0 }) * (theta[vj] - theta[vi]).sin();
                    torque[vi] += dphi; torque[vj] -= dphi;
                }
            }
        }
        for v in 0..n_vars {
            let field = -bias[v] * theta[v].sin() - 0.25 * (2.0 * theta[v]).sin();
            theta[v] = (theta[v] + 0.12 * (torque[v] / pair_deg[v] + field))
                .rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        }
    }
    let (mut j_cos, mut abs_j) = (0.0f64, 0.0f64);
    for ci in 0..m {
        let (s, e) = (clause_ptr[ci] as usize, clause_ptr[ci + 1] as usize);
        for i in s..e {
            let (li, vi) = (clause_lits[i], (clause_lits[i].unsigned_abs() as usize) - 1);
            for &lj in &clause_lits[(i + 1)..e] {
                let vj = (lj.unsigned_abs() as usize) - 1;
                j_cos += (if (li > 0) == (lj > 0) { -1.0 } else { 1.0 }) * (theta[vi] - theta[vj]).cos();
                abs_j += 1.0;
            }
        }
    }
    let coh = if abs_j > 0.0 { (0.5 * (1.0 + j_cos / abs_j)).clamp(0.0, 1.0) } else { 0.0 };
    let w_xy = 0.35 * coh;
    let polarities: Vec<i8> = (0..n_vars).map(|v| if (1.0 - w_xy) * bias[v] + w_xy * theta[v].cos() >= 0.0 { 1 } else { -1 }).collect();
    SatPhaseResult {
        polarities, sp_bias: bias, kuramoto_order: coh, sp_residual: residual,
        polarized_frac: pol_frac, sp_converged: converged, gate_open: residual < 1e-2 && pol_frac > 0.05, sp_iters: done,
    }
}
