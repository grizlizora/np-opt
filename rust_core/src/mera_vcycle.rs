//! Warm-seeded String V-cycle MERA along current best CVRP routes.

use crate::cvrp_island::CvrpIsland;
use crate::mera_coarsen::uncoarsen_routes;
use crate::nogood::PaddedAtomicU64;
use crate::sparse_graph::build_sparse_csr_graph;
use crate::thermostat::fiedler_order_csr;
use std::time::{Duration, Instant};

type StringLevel = (Vec<f64>, Vec<i64>, Vec<Vec<usize>>, Vec<Vec<usize>>);

fn contract_route_strings(
    routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64, max_seg: usize, max_frac: f64,
) -> StringLevel {
    let max_load = ((capacity as f64) * max_frac).floor() as i64;
    let mut s_coords = vec![coords[0], coords[1]];
    let mut s_demands = vec![0i64];
    let mut members: Vec<Vec<usize>> = vec![vec![0usize]];
    let mut s_routes: Vec<Vec<usize>> = Vec::with_capacity(routes.len());

    for r in routes {
        let mut sr = Vec::new();
        let mut i = 0usize;
        while i < r.len() {
            let mut seg = vec![r[i]];
            let mut ld = demands[r[i]];
            let mut j = i + 1;
            while j < r.len() && seg.len() < max_seg && ld + demands[r[j]] <= max_load {
                seg.push(r[j]);
                ld += demands[r[j]];
                j += 1;
            }
            let (mut wx, mut wy, mut ws) = (0.0f64, 0.0f64, 0.0f64);
            for &c in &seg {
                let w = demands[c].max(1) as f64;
                wx += w * coords[2 * c];
                wy += w * coords[2 * c + 1];
                ws += w;
            }
            let sid = s_demands.len();
            s_coords.push(wx / ws.max(1.0));
            s_coords.push(wy / ws.max(1.0));
            s_demands.push(ld);
            members.push(seg);
            sr.push(sid);
            i = j;
        }
        if !sr.is_empty() { s_routes.push(sr); }
    }
    (s_coords, s_demands, members, s_routes)
}

/// Solve a reduced super-node CVRP strictly warm-seeded from `seed_routes` (no cold restart).
#[allow(clippy::too_many_arguments)]
pub fn solve_macro_warm(
    seed_routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    round_int: bool, budget_s: f64, seed: u64,
) -> Vec<Vec<usize>> {
    let dl = Instant::now() + Duration::from_secs_f64(budget_s.max(0.015));
    let k_min = ((demands.iter().sum::<i64>() + capacity - 1) / capacity).max(1) as usize;
    let csr = build_sparse_csr_graph(coords, demands.len(), 20, demands.len() <= 1500, round_int);
    let fiedler = fiedler_order_csr(&csr.indptr, &csr.indices, coords, round_int);
    let shared = PaddedAtomicU64::new(f64::INFINITY.to_bits());
    let mut isl = CvrpIsland::init(
        coords, demands, capacity, &csr.indptr, &csr.indices, round_int, dl, seed, true, k_min, Some(seed_routes), true,
    );
    isl.step_epoch(
        coords, demands, capacity, &csr.indptr, &csr.indices, &fiedler, round_int,
        dl, true, true, true, true, 0, &shared,
    );
    isl.best_routes
}

/// Mid-search V-cycle: contract 2..3-node route strings to <=420 super-nodes, warm-solve macro, uncoarsen.
#[allow(clippy::too_many_arguments)]
pub fn run_string_vcycle(
    routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    round_int: bool, budget_s: f64, seed: u64,
) -> Vec<Vec<usize>> {
    let (mut cur_r, mut cur_c, mut cur_d) = (routes.to_vec(), coords.to_vec(), demands.to_vec());
    let mut cur_m: Vec<Vec<usize>> = (0..demands.len()).map(|i| vec![i]).collect();

    let mut levels = 0usize;
    for level in 0..3 {
        if cur_d.len() <= 420 { break; }
        let max_seg = if level == 0 { 3 } else { 2 };
        let max_frac = if level == 0 { 0.60 } else if level == 1 { 0.78 } else { 0.92 };
        let (nc, nd, sub_m, nr) = contract_route_strings(&cur_r, &cur_c, &cur_d, capacity, max_seg, max_frac);
        if nd.len() >= (cur_d.len() * 90) / 100 { break; }
        let mut next_m: Vec<Vec<usize>> = Vec::with_capacity(sub_m.len());
        next_m.push(vec![0usize]);
        for grp in sub_m.iter().skip(1) {
            let mut flat = Vec::new();
            for &sid in grp { flat.extend_from_slice(&cur_m[sid]); }
            next_m.push(flat);
        }
        cur_c = nc; cur_d = nd; cur_m = next_m; cur_r = nr;
        levels += 1;
    }
    if levels == 0 { return routes.to_vec(); }

    let sr = solve_macro_warm(&cur_r, &cur_c, &cur_d, capacity, round_int, budget_s.clamp(0.025, 0.035), seed ^ 0x5B5B);
    uncoarsen_routes(&sr, &cur_m, coords, round_int)
}
