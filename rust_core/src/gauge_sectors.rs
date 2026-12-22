//! Lattice Gauge Shifting angular sector decomposition across P-cores (N >= 1500).

use crate::{
    cvrp_island::{fleet_guided_score, CvrpIsland},
    cvrp_split::{total_cost, total_overload},
    nogood::PaddedAtomicU64,
    sparse_graph::build_sparse_csr_graph,
    thermostat::fiedler_order_csr,
};
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::time::{Duration, Instant};

fn solve_one_sector(
    sec_routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    round_int: bool, dl: Instant, seed: u64,
) -> (Vec<Vec<usize>>, u64, u64) {
    let mut l2g = vec![0usize];
    let mut sub_coords = vec![coords[0], coords[1]];
    let mut sub_demands = vec![0i64];
    let mut sub_routes: Vec<Vec<usize>> = Vec::with_capacity(sec_routes.len());
    for r in sec_routes {
        let mut sr = Vec::with_capacity(r.len());
        for &g in r {
            let lid = l2g.len();
            l2g.push(g);
            sub_coords.push(coords[2 * g]);
            sub_coords.push(coords[2 * g + 1]);
            sub_demands.push(demands[g]);
            sr.push(lid);
        }
        if !sr.is_empty() { sub_routes.push(sr); }
    }
    let m = sub_demands.len();
    if m <= 4 || Instant::now() >= dl {
        return (sec_routes.to_vec(), 0, 0);
    }

    let k_min = ((sub_demands.iter().sum::<i64>() + capacity - 1) / capacity).max(1) as usize;
    let orig_cost = total_cost(&sub_routes, &sub_coords, round_int);
    let orig_score = fleet_guided_score(orig_cost, sub_routes.len(), k_min);

    let csr = build_sparse_csr_graph(&sub_coords, m, 20, m <= 1200, round_int);
    let fiedler = fiedler_order_csr(&csr.indptr, &csr.indices, &sub_coords, round_int);
    let shared = PaddedAtomicU64::new(orig_cost.to_bits());
    let mut isl = CvrpIsland::init(
        &sub_coords, &sub_demands, capacity, &csr.indptr, &csr.indices,
        round_int, dl, seed, true, k_min, Some(&sub_routes), true,
    );
    isl.step_epoch(
        &sub_coords, &sub_demands, capacity, &csr.indptr, &csr.indices, &fiedler,
        round_int, dl, true, true, true, true, 0, &shared,
    );

    if total_overload(&isl.best_routes, &sub_demands, capacity) == 0
        && (isl.best_score + 1e-9 < orig_score
            || (isl.best_cost + 1e-9 < orig_cost && isl.best_routes.len() <= sub_routes.len()))
    {
        let mapped: Vec<Vec<usize>> = isl
            .best_routes
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| r.iter().map(|&lid| l2g[lid]).collect())
            .collect();
        (mapped, isl.iters, isl.moves)
    } else {
        (sec_routes.to_vec(), isl.iters, isl.moves)
    }
}

/// Partition `best_routes` into `K = threads` disjoint shifted angular sectors, optimize in
/// parallel across all P-cores, and reassemble a strictly feasible global solution.
#[allow(clippy::too_many_arguments)]
pub fn run_gauge_sector_pass(
    best_routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    round_int: bool, threads: usize, phase_shift: f64, budget_s: f64, seed: u64,
) -> (Vec<Vec<usize>>, f64, u64, u64) {
    let k = threads.min(best_routes.len() / 2).max(1);
    if k < 2 || best_routes.len() < 4 {
        let c = total_cost(best_routes, coords, round_int);
        return (best_routes.to_vec(), c, 0, 0);
    }

    let (x0, y0) = (coords[0], coords[1]);
    let mut r_ang: Vec<(f64, usize)> = best_routes
        .iter()
        .enumerate()
        .map(|(ri, r)| {
            let (mut wx, mut wy, mut ws) = (0.0f64, 0.0f64, 0.0f64);
            for &c in r {
                let w = demands[c].max(1) as f64;
                wx += w * coords[2 * c];
                wy += w * coords[2 * c + 1];
                ws += w;
            }
            let ang = ((wy / ws.max(1.0) - y0).atan2(wx / ws.max(1.0) - x0) - phase_shift).rem_euclid(TAU);
            (ang, ri)
        })
        .collect();
    r_ang.sort_by(|a, b| a.0.total_cmp(&b.0));

    let total_cust: usize = best_routes.iter().map(|r| r.len()).sum();
    let target_per_sec = total_cust.div_ceil(k).max(1);
    let mut sectors: Vec<Vec<Vec<usize>>> = vec![Vec::new(); k];
    let (mut cur_s, mut cur_c) = (0usize, 0usize);
    for (_, ri) in r_ang {
        if cur_s + 1 < k && !sectors[cur_s].is_empty() && cur_c >= target_per_sec {
            cur_s += 1;
            cur_c = 0;
        }
        cur_c += best_routes[ri].len();
        sectors[cur_s].push(best_routes[ri].clone());
    }

    let dl = Instant::now() + Duration::from_secs_f64(budget_s.max(0.025));
    let solved: Vec<(Vec<Vec<usize>>, u64, u64)> = sectors
        .into_par_iter()
        .enumerate()
        .map(|(sid, sec)| solve_one_sector(&sec, coords, demands, capacity, round_int, dl, seed.wrapping_add((sid as u64).wrapping_mul(0x517C_C1B7))))
        .collect();
    let (mut merged, mut tot_it, mut tot_mv) = (Vec::with_capacity(best_routes.len()), 0u64, 0u64);
    for (sr, it, mv) in solved { merged.extend(sr); tot_it += it; tot_mv += mv; }
    let new_cost = total_cost(&merged, coords, round_int);
    (merged, new_cost, tot_it, tot_mv)
}
