//! Cross-platform Allostatic SAT Portfolio with wait-free unit ring & async SP-seeding.

use crate::kissat_bridge::{
    run_kissat_worker, solve_sat_native_core, KissatProfile, NativeSatResult, PaddedAtomicBool,
};
use crate::nogood::{pcore_pool, resolve_threads};
use crate::sat_oracle_core::run_sat_phase_oracle_core;
use crate::sat_unit_ring::UnitClauseRing;
use rayon::prelude::*;
use std::time::{Duration, Instant};

const PORTFOLIO_PROFILES: [KissatProfile; 5] = [
    KissatProfile {
        knee_enabled: true, lambda_base: 0.15, lambda_step: 0.05, lambda_max: 0.45,
        kuramoto_rephase: true, init_phase: true, solver_seed: 0,
    },
    KissatProfile {
        knee_enabled: true, lambda_base: 0.10, lambda_step: 0.03, lambda_max: 0.35,
        kuramoto_rephase: false, init_phase: true, solver_seed: 101,
    },
    KissatProfile {
        knee_enabled: true, lambda_base: 0.20, lambda_step: 0.07, lambda_max: 0.55,
        kuramoto_rephase: true, init_phase: true, solver_seed: 202,
    },
    KissatProfile {
        knee_enabled: true, lambda_base: 0.15, lambda_step: 0.05, lambda_max: 0.45,
        kuramoto_rephase: false, init_phase: false, solver_seed: 303,
    },
    KissatProfile {
        knee_enabled: false, lambda_base: 0.15, lambda_step: 0.05, lambda_max: 0.45,
        kuramoto_rephase: true, init_phase: true, solver_seed: 404,
    },
];

/// Run 1..N lock-free parallel kissat-hybrid workers with unit ring & async last-core SP seeding.
#[allow(clippy::too_many_arguments)]
pub fn solve_sat_portfolio_core(
    n_vars: usize, clause_ptr: &[u32], clause_lits: &[i32],
    time_limit_s: f64, use_sp_kuramoto: bool, use_knee_governor: bool,
    n_threads: usize, seed: u64, proof_path: Option<&str>,
) -> NativeSatResult {
    let threads = resolve_threads(n_threads);
    if threads == 1 {
        return solve_sat_native_core(
            n_vars, clause_ptr, clause_lits, time_limit_s, use_sp_kuramoto, use_knee_governor, seed, proof_path,
        );
    }

    let t_or = Instant::now();
    let phase_opt = if use_sp_kuramoto && n_vars <= 150 {
        Some(run_sat_phase_oracle_core(n_vars, clause_ptr, clause_lits, 16, 16, seed))
    } else {
        None
    };
    let oracle_time_s = t_or.elapsed().as_secs_f64();
    let async_sp_last = use_sp_kuramoto && threads >= 4 && n_vars > 150 && n_vars <= 600;
    let deadline = Instant::now() + Duration::from_secs_f64(time_limit_s.max(0.05));
    let stop_flag = PaddedAtomicBool::new(false);
    // Disable shared foreign unit ring when proof_path is requested so proofs are self-contained.
    let unit_ring = if proof_path.is_none() { Some(UnitClauseRing::new()) } else { None };
    let ph_slice = phase_opt.as_ref().filter(|po| po.gate_open).map(|po| po.polarities.as_slice());

    let outcomes: Vec<(usize, i32, Vec<i32>)> = pcore_pool(threads).install(|| {
        (0..threads)
            .into_par_iter()
            .map(|wid| {
                let mut prof = PORTFOLIO_PROFILES[wid % PORTFOLIO_PROFILES.len()];
                if wid >= PORTFOLIO_PROFILES.len() { prof.solver_seed = (wid as i32) * 101; }
                if !use_knee_governor { prof.knee_enabled = false; }
                if !use_sp_kuramoto { prof.kuramoto_rephase = false; }
                let local_sp = if async_sp_last && wid + 1 == threads && !stop_flag.load() {
                    Some(run_sat_phase_oracle_core(n_vars, clause_ptr, clause_lits, 12, 12, seed))
                } else {
                    None
                };
                if stop_flag.load() { return (wid, 0, Vec::new()); }
                let worker_ph = local_sp
                    .as_ref()
                    .filter(|po| po.gate_open)
                    .map(|po| po.polarities.as_slice())
                    .or(ph_slice);
                let tmp_p = proof_path.map(|p| format!("{p}.w{wid}.tmp"));
                let (rc, model) = run_kissat_worker(
                    n_vars, clause_ptr, clause_lits, deadline, prof,
                    worker_ph, Some(&stop_flag), unit_ring.as_ref(), tmp_p.as_deref(),
                );
                if rc == 10 || rc == 20 { stop_flag.set_true(); }
                (wid, rc, model)
            })
            .collect()
    });

    let mut chosen = (0usize, 0i32, Vec::new());
    for (wid, rc, model) in outcomes {
        if rc == 10 || rc == 20 { chosen = (wid, rc, model); break; }
    }
    if let Some(p) = proof_path {
        for wid in 0..threads {
            let tp = format!("{p}.w{wid}.tmp");
            if chosen.1 == 20 && wid == chosen.0 {
                if std::fs::rename(&tp, p).is_err() { let _ = std::fs::remove_file(&tp); }
            } else {
                let _ = std::fs::remove_file(&tp);
            }
        }
        if chosen.1 != 20 { let _ = std::fs::remove_file(p); }
    }
    let units_shared = unit_ring.map_or(0, |r| r.count());

    match phase_opt {
        Some(po) => NativeSatResult {
            status_code: chosen.1, assignment: chosen.2,
            sp_converged: po.sp_converged, sp_residual: po.sp_residual,
            kuramoto_order: po.kuramoto_order, polarized_frac: po.polarized_frac,
            gate_open: po.gate_open, oracle_time_s, winner_worker: chosen.0, units_shared,
        },
        None => NativeSatResult {
            status_code: chosen.1, assignment: chosen.2,
            sp_converged: false, sp_residual: 0.0, kuramoto_order: 0.0,
            polarized_frac: 0.0, gate_open: false, oracle_time_s, winner_worker: chosen.0, units_shared,
        },
    }
}
