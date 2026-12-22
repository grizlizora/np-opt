//! Lock-free native C/IPASIR bridge to per-instance kissat-hybrid (zero subprocess, zero disk).

use crate::sat_oracle_core::run_sat_phase_oracle_core;
use crate::sat_unit_ring::{on_learn_unit_cb, pop_shared_unit_cb, UnitClauseRing, WorkerShareView};
use std::ffi::{c_char, c_double, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[repr(C)]
struct Kissat { _private: [u8; 0] }

extern "C" {
    fn kissat_init() -> *mut Kissat;
    fn kissat_reserve(solver: *mut Kissat, max_var: c_int);
    fn kissat_set_option(solver: *mut Kissat, name: *const c_char, new_value: c_int) -> c_int;
    fn kissat_add(solver: *mut Kissat, lit: c_int);
    fn kissat_set_terminate(solver: *mut Kissat, state: *mut c_void, terminate: Option<extern "C" fn(*mut c_void) -> c_int>);
    fn kissat_set_unit_sharing(solver: *mut Kissat, state: *mut c_void, on_learn: Option<extern "C" fn(*mut c_void, c_int)>, pop_unit: Option<extern "C" fn(*mut c_void) -> c_int>);
    fn kissat_solve(solver: *mut Kissat) -> c_int;
    fn kissat_value(solver: *mut Kissat, lit: c_int) -> c_int;
    fn kissat_release(solver: *mut Kissat);
    fn kissat_config_knee(solver: *mut Kissat, enable: bool, base: c_double, step: c_double, max_l: c_double);
    fn kissat_set_kuramoto_rephase(solver: *mut Kissat, enable: bool);
    fn kissat_set_oracle_phases(solver: *mut Kissat, phases: *const i8, n_vars: c_uint);
    fn kissat_open_proof_file(solver: *mut Kissat, path: *const c_char, binary: bool) -> c_int;
    fn kissat_close_proof_file(solver: *mut Kissat);
}

#[derive(Clone, Copy)]
pub struct KissatProfile {
    pub knee_enabled: bool, pub lambda_base: f64, pub lambda_step: f64, pub lambda_max: f64,
    pub kuramoto_rephase: bool, pub init_phase: bool, pub solver_seed: i32,
}

#[repr(align(128))]
pub struct PaddedAtomicBool { flag: AtomicBool }

impl PaddedAtomicBool {
    pub fn new(v: bool) -> Self { Self { flag: AtomicBool::new(v) } }
    #[inline] pub fn load(&self) -> bool { self.flag.load(Ordering::Acquire) }
    #[inline] pub fn set_true(&self) { self.flag.store(true, Ordering::Release); }
}

struct TermState<'a> { deadline: Instant, checks: u32, stop_flag: Option<&'a PaddedAtomicBool> }

extern "C" fn terminate_cb(state: *mut c_void) -> c_int {
    let ts = unsafe { &mut *(state as *mut TermState<'_>) };
    if let Some(sf) = ts.stop_flag { if sf.load() { return 1; } }
    ts.checks = ts.checks.wrapping_add(1);
    if (ts.checks & 63) == 0 && Instant::now() >= ts.deadline { return 1; }
    0
}

pub struct NativeSatResult {
    pub status_code: i32, pub assignment: Vec<i32>, pub sp_converged: bool, pub sp_residual: f64,
    pub kuramoto_order: f64, pub polarized_frac: f64, pub gate_open: bool, pub oracle_time_s: f64,
    pub winner_worker: usize, pub units_shared: usize,
}

/// Run a single lock-free per-instance kissat-hybrid worker with optional ring & proof logging.
#[allow(clippy::too_many_arguments)]
pub fn run_kissat_worker(
    n_vars: usize, clause_ptr: &[u32], clause_lits: &[i32], deadline: Instant,
    profile: KissatProfile, oracle_phases: Option<&[i8]>,
    stop_flag: Option<&PaddedAtomicBool>, unit_ring: Option<&UnitClauseRing>, proof_path: Option<&str>,
) -> (i32, Vec<i32>) {
    let mut ts = TermState { deadline, checks: 0, stop_flag };
    let mut share_view = unit_ring.map(WorkerShareView::new);
    let (quiet_opt, phase_opt, seed_opt) = (CString::new("quiet").unwrap(), CString::new("phase").unwrap(), CString::new("seed").unwrap());
    let proof_c = proof_path.and_then(|p| CString::new(p).ok());
    unsafe {
        let solver = kissat_init();
        let mut proof_open = false;
        if let Some(ref c_pp) = proof_c { proof_open = kissat_open_proof_file(solver, c_pp.as_ptr(), false) != 0; }
        kissat_set_option(solver, quiet_opt.as_ptr(), 1);
        kissat_set_option(solver, phase_opt.as_ptr(), i32::from(profile.init_phase));
        if profile.solver_seed > 0 { kissat_set_option(solver, seed_opt.as_ptr(), profile.solver_seed as c_int); }
        kissat_reserve(solver, n_vars as c_int);
        kissat_config_knee(solver, profile.knee_enabled, profile.lambda_base, profile.lambda_step, profile.lambda_max); kissat_set_kuramoto_rephase(solver, profile.kuramoto_rephase);
        if let Some(ref mut sv) = share_view {
            kissat_set_unit_sharing(solver, (sv as *mut WorkerShareView<'_>).cast(), Some(on_learn_unit_cb), Some(pop_shared_unit_cb));
        } else { kissat_set_unit_sharing(solver, ptr::null_mut(), None, None); }
        for ci in 0..clause_ptr.len().saturating_sub(1) {
            for &lit in &clause_lits[(clause_ptr[ci] as usize)..(clause_ptr[ci + 1] as usize)] { kissat_add(solver, lit as c_int); }
            kissat_add(solver, 0);
        }
        if let Some(ph) = oracle_phases { kissat_set_oracle_phases(solver, ph.as_ptr(), n_vars as c_uint); }
        else { kissat_set_oracle_phases(solver, ptr::null(), 0); }
        kissat_set_terminate(solver, (&mut ts as *mut TermState<'_>).cast(), Some(terminate_cb));
        let (status, mut model) = (kissat_solve(solver), Vec::new());
        if status == 10 {
            model.reserve(n_vars);
            for v in 1..=(n_vars as c_int) { model.push(if kissat_value(solver, v) < 0 { -v } else { v }); }
        }
        if proof_open { kissat_close_proof_file(solver); }
        kissat_release(solver);
        if status != 20 { if let Some(pp) = proof_path { let _ = std::fs::remove_file(pp); } }
        (status, model)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_sat_native_core(
    n_vars: usize, clause_ptr: &[u32], clause_lits: &[i32],
    time_limit_s: f64, use_sp_kuramoto: bool, use_knee_governor: bool, seed: u64, proof_path: Option<&str>,
) -> NativeSatResult {
    let t_or = Instant::now();
    let phase_opt = if use_sp_kuramoto && n_vars <= 150 {
        Some(run_sat_phase_oracle_core(n_vars, clause_ptr, clause_lits, 16, 16, seed))
    } else { None };
    let oracle_time_s = t_or.elapsed().as_secs_f64();
    let deadline = Instant::now() + Duration::from_secs_f64(time_limit_s.max(0.05));
    let prof = KissatProfile {
        knee_enabled: use_knee_governor, lambda_base: 0.15, lambda_step: 0.05, lambda_max: 0.45,
        kuramoto_rephase: use_sp_kuramoto, init_phase: true, solver_seed: 0,
    };
    let ph_slice = phase_opt.as_ref().filter(|po| po.gate_open).map(|po| po.polarities.as_slice());
    let (rc, assignment) = run_kissat_worker(n_vars, clause_ptr, clause_lits, deadline, prof, ph_slice, None, None, proof_path);
    match phase_opt {
        Some(po) => NativeSatResult {
            status_code: rc, assignment, sp_converged: po.sp_converged, sp_residual: po.sp_residual,
            kuramoto_order: po.kuramoto_order, polarized_frac: po.polarized_frac,
            gate_open: po.gate_open, oracle_time_s, winner_worker: 0, units_shared: 0,
        },
        None => NativeSatResult {
            status_code: rc, assignment, sp_converged: false, sp_residual: 0.0,
            kuramoto_order: 0.0, polarized_frac: 0.0, gate_open: false, oracle_time_s, winner_worker: 0, units_shared: 0,
        },
    }
}
