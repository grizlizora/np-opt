//! Coarse-grained PyO3 bindings: lock-free SAT unit-sharing portfolio, Gauge/MERA/Quorum CVRP.

mod alpha_geom; mod boundary_tunnel; mod cvrp_apoptosis; pub mod cvrp_eax; mod cvrp_island;
mod cvrp_ls; mod cvrp_ruin; pub mod cvrp_scratch; pub mod cvrp_search; pub mod cvrp_split;
mod cvrp_swapstar; pub mod drat_verifier; pub mod eax; mod ffi_guard; pub mod fragment_dp; mod gauge_sectors; mod kissat_bridge;
mod mera_coarsen; mod mera_vcycle; pub mod nogood; mod physarum_csr; mod quorum_backbone;
pub mod sat_oracle_core; mod sat_portfolio; mod sat_unit_ring; pub mod sparse_graph; pub mod thermostat;
pub mod tsp_ops; mod tsp_search;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use crate::{
    cvrp_eax::cvrp_edge_crossover_scratch, cvrp_scratch::CvrpScratch, cvrp_search::solve_cvrp_core, drat_verifier::verify_drat_core,
    eax::eax_crossover, ffi_guard::{validate_cnf, validate_coords, validate_csr, validate_cvrp_demands, validate_cvrp_routes, validate_finite_slice, validate_pos_finite},
    gauge_sectors::run_gauge_sector_pass, mera_coarsen::run_mera_warmstart, nogood::{detect_pcores, pcore_pool, resolve_threads, FastRng},
    physarum_csr::run_physarum_on_csr, quorum_backbone::build_quorum_backbone,
    sat_oracle_core::run_sat_phase_oracle_core, sat_portfolio::solve_sat_portfolio_core,
    sparse_graph::{build_sparse_csr_graph, segments_cross_2d}, tsp_search::solve_tsp_core,
};

type CsrOut<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, f64);
type SatOut<'py> = (Bound<'py, PyArray1<i8>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyDict>);
type CvrpInputs<'a> = (usize, &'a [f64], &'a [i64], &'a [u32], &'a [u32]);
type CvrpElitesOut = (Vec<Vec<usize>>, f64, u64, Vec<Vec<Vec<usize>>>);

#[allow(clippy::too_many_arguments)]
fn parse_cvrp_inputs<'a>(coords: &'a PyReadonlyArray2<'a, f64>, demands: &'a PyReadonlyArray1<'a, i64>, capacity: i64, indptr: &'a PyReadonlyArray1<'a, u32>, indices: &'a PyReadonlyArray1<'a, u32>, budget: f64, bname: &str, sr: Option<&[Vec<usize>]>) -> PyResult<CvrpInputs<'a>> {
    let (n, c, d, ip, idx) = (validate_coords(coords)?, coords.as_slice()?, demands.as_slice()?, indptr.as_slice()?, indices.as_slice()?);
    validate_cvrp_demands(n, d, capacity)?; validate_csr(n, ip, idx)?; validate_pos_finite(budget, bname)?;
    if let Some(r) = sr { validate_cvrp_routes(n, r)?; } Ok((n, c, d, ip, idx))
}
fn routing_stats_dict<'py>(py: Python<'py>, it: u64, mv: u64, ng: u64, eax: u64) -> PyResult<Bound<'py, PyDict>> {
    let s = PyDict::new(py);
    s.set_item("iterations", it)?; s.set_item("moves_applied", mv)?; s.set_item("nogood_hits", ng)?; s.set_item("eax_applications", eax)?; Ok(s)
}
#[pyfunction] #[pyo3(signature = (coords, k=24, use_alpha_nearness=true, round_int=false))]
fn build_sparse_csr<'py>(py: Python<'py>, coords: PyReadonlyArray2<'py, f64>, k: usize, use_alpha_nearness: bool, round_int: bool) -> PyResult<CsrOut<'py>> {
    let (n, sl) = (validate_coords(&coords)?, coords.as_slice()?); let csr = py.allow_threads(|| build_sparse_csr_graph(sl, n, k, use_alpha_nearness, round_int));
    Ok((PyArray1::from_vec(py, csr.indptr), PyArray1::from_vec(py, csr.indices), PyArray1::from_vec(py, csr.distances), PyArray1::from_vec(py, csr.alpha_weights), csr.gromov_delta))
}
#[pyfunction] #[pyo3(signature = (indptr, indices, distances, n_nodes, max_iters=15, dt=0.25, jaccard_tol=0.95, seed=42, demands=None))]
#[allow(clippy::too_many_arguments)]
fn run_physarum_csr<'py>(py: Python<'py>, indptr: PyReadonlyArray1<'py, u32>, indices: PyReadonlyArray1<'py, u32>, distances: PyReadonlyArray1<'py, f64>, n_nodes: usize, max_iters: usize, dt: f64, jaccard_tol: f64, seed: u64, demands: Option<PyReadonlyArray1<'py, i64>>) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, f64)> {
    let (ip, idx, dist) = (indptr.as_slice()?, indices.as_slice()?, distances.as_slice()?);
    validate_csr(n_nodes, ip, idx)?; validate_finite_slice(dist, "distances")?; validate_pos_finite(dt, "dt")?; validate_pos_finite(jaccard_tol, "jaccard_tol")?;
    if dist.len() != idx.len() { return Err(PyValueError::new_err("distances len != indices len")); }
    let dem = match demands.as_ref() { Some(d) => { let s = d.as_slice()?; if s.len() != n_nodes { return Err(PyValueError::new_err("demands len != n_nodes")); } Some(s) } None => None };
    let (cond, iters, jacc) = py.allow_threads(|| run_physarum_on_csr(ip, idx, dist, n_nodes, dem, max_iters, dt, jaccard_tol, seed)); Ok((PyArray1::from_vec(py, cond), iters, jacc))
}
#[pyfunction] #[pyo3(signature = (coords, indptr, indices, round_int=false, time_limit_s=0.2, seed=42, use_dlb=true, use_nogood=true, use_eax=true, use_thermostat=true, n_threads=1, max_iters=0))]
#[allow(clippy::too_many_arguments)]
fn solve_tsp_rust<'py>(py: Python<'py>, coords: PyReadonlyArray2<'py, f64>, indptr: PyReadonlyArray1<'py, u32>, indices: PyReadonlyArray1<'py, u32>, round_int: bool, time_limit_s: f64, seed: u64, use_dlb: bool, use_nogood: bool, use_eax: bool, use_thermostat: bool, n_threads: usize, max_iters: u64) -> PyResult<(Vec<usize>, f64, Bound<'py, PyDict>)> {
    let (n, c, ip, idx) = (validate_coords(&coords)?, coords.as_slice()?, indptr.as_slice()?, indices.as_slice()?);
    validate_csr(n, ip, idx)?; validate_pos_finite(time_limit_s, "time_limit_s")?;
    let (tour, cost, st) = py.allow_threads(|| pcore_pool(0).install(|| solve_tsp_core(c, ip, idx, round_int, time_limit_s, seed, use_dlb, use_nogood, use_eax, use_thermostat, n_threads, max_iters)));
    Ok((tour, cost, routing_stats_dict(py, st.iterations, st.moves_applied, st.nogood_hits, st.eax_applications)?))
}
#[pyfunction] #[pyo3(signature = (coords, demands, capacity, indptr, indices, round_int=true, time_limit_s=0.3, seed=42, use_dlb=true, use_nogood=true, use_eax=true, use_thermostat=true, n_threads=1, max_iters=0, use_mera=true, seed_routes=None))]
#[allow(clippy::too_many_arguments)]
fn solve_cvrp_rust<'py>(py: Python<'py>, coords: PyReadonlyArray2<'py, f64>, demands: PyReadonlyArray1<'py, i64>, capacity: i64, indptr: PyReadonlyArray1<'py, u32>, indices: PyReadonlyArray1<'py, u32>, round_int: bool, time_limit_s: f64, seed: u64, use_dlb: bool, use_nogood: bool, use_eax: bool, use_thermostat: bool, n_threads: usize, max_iters: u64, use_mera: bool, seed_routes: Option<Vec<Vec<usize>>>) -> PyResult<(Vec<Vec<usize>>, f64, Bound<'py, PyDict>)> {
    let (_, c, d, ip, idx) = parse_cvrp_inputs(&coords, &demands, capacity, &indptr, &indices, time_limit_s, "time_limit_s", seed_routes.as_deref())?;
    let (routes, cost, st) = py.allow_threads(|| pcore_pool(0).install(|| solve_cvrp_core(c, d, capacity, ip, idx, round_int, time_limit_s, seed, use_dlb, use_nogood, use_eax, use_thermostat, n_threads, max_iters, use_mera, seed_routes.as_deref())));
    Ok((routes, cost, routing_stats_dict(py, st.iterations, st.moves_applied, st.nogood_hits, st.eax_applications)?))
}
#[pyfunction] #[pyo3(signature = (coords, demands, capacity, indptr, indices, round_int=true, budget_s=0.1, seed=42))]
#[allow(clippy::too_many_arguments)]
fn run_mera_warmstart_rust(py: Python<'_>, coords: PyReadonlyArray2<'_, f64>, demands: PyReadonlyArray1<'_, i64>, capacity: i64, indptr: PyReadonlyArray1<'_, u32>, indices: PyReadonlyArray1<'_, u32>, round_int: bool, budget_s: f64, seed: u64) -> PyResult<Vec<Vec<usize>>> {
    let (_, c, d, ip, idx) = parse_cvrp_inputs(&coords, &demands, capacity, &indptr, &indices, budget_s, "budget_s", None)?;
    Ok(py.allow_threads(|| pcore_pool(0).install(|| run_mera_warmstart(c, d, capacity, ip, idx, round_int, budget_s, seed))))
}
#[pyfunction] #[pyo3(signature = (coords, demands, capacity, indptr, indices, round_int=true, time_limit_s=0.3, seed=42, n_threads=1, use_mera=true, seed_routes=None))]
#[allow(clippy::too_many_arguments)]
fn solve_cvrp_elites_rust(py: Python<'_>, coords: PyReadonlyArray2<'_, f64>, demands: PyReadonlyArray1<'_, i64>, capacity: i64, indptr: PyReadonlyArray1<'_, u32>, indices: PyReadonlyArray1<'_, u32>, round_int: bool, time_limit_s: f64, seed: u64, n_threads: usize, use_mera: bool, seed_routes: Option<Vec<Vec<usize>>>) -> PyResult<CvrpElitesOut> {
    let (_, c, d, ip, idx) = parse_cvrp_inputs(&coords, &demands, capacity, &indptr, &indices, time_limit_s, "time_limit_s", seed_routes.as_deref())?;
    let (routes, cost, st) = py.allow_threads(|| pcore_pool(0).install(|| solve_cvrp_core(c, d, capacity, ip, idx, round_int, time_limit_s, seed, true, true, true, true, n_threads, 0, use_mera, seed_routes.as_deref())));
    Ok((routes, cost, st.iterations, st.elites))
}
#[pyfunction] #[pyo3(signature = (n_vars, clause_ptr, clause_lits, sp_iters=16, kuramoto_steps=16, seed=42))]
fn run_sat_phase_oracle_rust<'py>(py: Python<'py>, n_vars: usize, clause_ptr: PyReadonlyArray1<'py, u32>, clause_lits: PyReadonlyArray1<'py, i32>, sp_iters: usize, kuramoto_steps: usize, seed: u64) -> PyResult<SatOut<'py>> {
    validate_cnf(n_vars, &clause_ptr, &clause_lits)?;
    let (cp, cl) = (clause_ptr.as_slice()?, clause_lits.as_slice()?);
    let out = py.allow_threads(|| run_sat_phase_oracle_core(n_vars, cp, cl, sp_iters, kuramoto_steps, seed)); let info = PyDict::new(py);
    info.set_item("kuramoto_order", out.kuramoto_order)?; info.set_item("sp_residual", out.sp_residual)?; info.set_item("polarized_frac", out.polarized_frac)?;
    info.set_item("sp_converged", out.sp_converged)?; info.set_item("gate_open", out.gate_open)?; info.set_item("sp_iters", out.sp_iters)?;
    Ok((PyArray1::from_vec(py, out.polarities), PyArray1::from_vec(py, out.sp_bias), info))
}
#[pyfunction] #[pyo3(signature = (n_vars, clause_ptr, clause_lits, time_limit_s=5.0, use_sp_kuramoto=true, use_knee_governor=true, seed=42, n_threads=1, proof_path=None))]
#[allow(clippy::too_many_arguments)]
fn solve_sat_native_rust<'py>(py: Python<'py>, n_vars: usize, clause_ptr: PyReadonlyArray1<'py, u32>, clause_lits: PyReadonlyArray1<'py, i32>, time_limit_s: f64, use_sp_kuramoto: bool, use_knee_governor: bool, seed: u64, n_threads: usize, proof_path: Option<String>) -> PyResult<(i32, Vec<i32>, Bound<'py, PyDict>)> {
    validate_cnf(n_vars, &clause_ptr, &clause_lits)?; validate_pos_finite(time_limit_s, "time_limit_s")?;
    let (cp, cl) = (clause_ptr.as_slice()?, clause_lits.as_slice()?);
    let out = py.allow_threads(|| solve_sat_portfolio_core(n_vars, cp, cl, time_limit_s, use_sp_kuramoto, use_knee_governor, n_threads, seed, proof_path.as_deref())); let info = PyDict::new(py);
    info.set_item("sp_converged", out.sp_converged)?; info.set_item("sp_residual", out.sp_residual)?; info.set_item("kuramoto_order", out.kuramoto_order)?;
    info.set_item("polarized_frac", out.polarized_frac)?; info.set_item("phase_gate_open", out.gate_open)?; info.set_item("oracle_time_s", out.oracle_time_s)?;
    info.set_item("n_threads", resolve_threads(n_threads))?; info.set_item("winner_worker", out.winner_worker)?; info.set_item("units_shared", out.units_shared)?;
    Ok((out.status_code, out.assignment, info))
}
#[pyfunction]
fn verify_drat_rust(py: Python<'_>, n_vars: usize, clause_ptr: PyReadonlyArray1<'_, u32>, clause_lits: PyReadonlyArray1<'_, i32>, proof_path: String) -> PyResult<(bool, String)> {
    if n_vars == 0 || proof_path.is_empty() { return Err(PyValueError::new_err("n_vars > 0 and non-empty proof_path required")); }
    validate_cnf(n_vars, &clause_ptr, &clause_lits)?; let (cp, cl) = (clause_ptr.as_slice()?, clause_lits.as_slice()?); Ok(py.allow_threads(|| verify_drat_core(n_vars, cp, cl, &proof_path)))
}
#[pyfunction] #[pyo3(signature = (parent_a, parent_b, coords, round_int=false, seed=42))]
fn eax_crossover_tsp(parent_a: Vec<usize>, parent_b: Vec<usize>, coords: PyReadonlyArray2<'_, f64>, round_int: bool, seed: u64) -> PyResult<Vec<usize>> {
    let n = validate_coords(&coords)?;
    if parent_a.len() != n || parent_b.len() != n || parent_a.iter().chain(parent_b.iter()).any(|&v| v >= n) { return Err(PyValueError::new_err("invalid EAX parent tour dimensions")); }
    Ok(eax_crossover(&parent_a, &parent_b, coords.as_slice()?, round_int, &mut FastRng::new(seed)))
}
#[pyfunction] #[pyo3(signature = (pa, pb, coords, seed=42))]
fn cvrp_eax_giant(pa: Vec<Vec<usize>>, pb: Vec<Vec<usize>>, coords: PyReadonlyArray2<'_, f64>, seed: u64) -> PyResult<Vec<usize>> {
    let n = validate_coords(&coords)?;
    if pa.iter().chain(pb.iter()).flatten().any(|&v| v == 0 || v >= n) { return Err(PyValueError::new_err("invalid customer id in CVRP EAX")); }
    let mut sc = CvrpScratch::new(n); cvrp_edge_crossover_scratch(&pa, &pb, coords.as_slice()?, n, &mut FastRng::new(seed), &mut sc); Ok(sc.child_giant)
}
#[pyfunction]
fn quorum_backbone_summary(island_routes: Vec<Vec<Vec<usize>>>, coords: PyReadonlyArray2<'_, f64>, demands: PyReadonlyArray1<'_, i64>, capacity: i64, quorum_min: usize) -> PyResult<(usize, usize)> {
    let (n, c, d) = (validate_coords(&coords)?, coords.as_slice()?, demands.as_slice()?); validate_cvrp_demands(n, d, capacity)?;
    if island_routes.is_empty() || island_routes.iter().flatten().flatten().any(|&v| v == 0 || v >= n) { return Err(PyValueError::new_err("invalid island_routes")); }
    let refs: Vec<&[Vec<usize>]> = island_routes.iter().map(|r| r.as_slice()).collect(); let qb = build_quorum_backbone(&refs, &island_routes[0], c, d, capacity, quorum_min); Ok((qb.demands.len() - 1, qb.locked_edges))
}
#[pyfunction] #[pyo3(signature = (routes, coords, demands, capacity, round_int=true, threads=5, phase_shift=0.0, budget_s=0.1, seed=42))]
#[allow(clippy::too_many_arguments)]
fn gauge_sector_pass_rust(py: Python<'_>, routes: Vec<Vec<usize>>, coords: PyReadonlyArray2<'_, f64>, demands: PyReadonlyArray1<'_, i64>, capacity: i64, round_int: bool, threads: usize, phase_shift: f64, budget_s: f64, seed: u64) -> PyResult<(Vec<Vec<usize>>, f64)> {
    let (n, c, d) = (validate_coords(&coords)?, coords.as_slice()?, demands.as_slice()?); validate_cvrp_demands(n, d, capacity)?; validate_pos_finite(budget_s, "budget_s")?;
    if !phase_shift.is_finite() { return Err(PyValueError::new_err("phase_shift must be finite")); }
    if routes.iter().flatten().any(|&v| v == 0 || v >= n) { return Err(PyValueError::new_err("invalid customer id in gauge_sector_pass")); }
    let (nr, nc, _, _) = py.allow_threads(|| pcore_pool(0).install(|| run_gauge_sector_pass(&routes, c, d, capacity, round_int, resolve_threads(threads), phase_shift, budget_s, seed))); Ok((nr, nc))
}
#[pyfunction] fn detect_pcores_rust() -> usize { detect_pcores() }
#[pyfunction] #[allow(clippy::too_many_arguments)]
fn wedge_crossing_2d(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64, dx: f64, dy: f64) -> bool { segments_cross_2d(ax, ay, bx, by, cx, cy, dx, dy) }
#[pymodule]
fn np_opt_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [wrap_pyfunction!(build_sparse_csr, m)?, wrap_pyfunction!(run_physarum_csr, m)?, wrap_pyfunction!(solve_tsp_rust, m)?, wrap_pyfunction!(solve_cvrp_rust, m)?, wrap_pyfunction!(run_mera_warmstart_rust, m)?, wrap_pyfunction!(solve_cvrp_elites_rust, m)?, wrap_pyfunction!(run_sat_phase_oracle_rust, m)?, wrap_pyfunction!(solve_sat_native_rust, m)?, wrap_pyfunction!(verify_drat_rust, m)?, wrap_pyfunction!(wedge_crossing_2d, m)?, wrap_pyfunction!(eax_crossover_tsp, m)?, wrap_pyfunction!(cvrp_eax_giant, m)?, wrap_pyfunction!(quorum_backbone_summary, m)?, wrap_pyfunction!(gauge_sector_pass_rust, m)?, wrap_pyfunction!(detect_pcores_rust, m)?] { m.add_function(f)?; } Ok(())
}
