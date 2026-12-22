//! Zero-allocation Vidal SWAP* with granular CSR route pruning, bbox & deadline guard.

use crate::cvrp_scratch::CvrpScratch;
use crate::cvrp_split::route_cost;
use crate::nogood::PaddedAtomicU64;
use crate::sparse_graph::edge_dist;
use std::time::Instant;

#[inline]
fn pen(load: i64, capacity: i64, penalty: f64) -> f64 {
    if load > capacity { penalty * ((load - capacity) as f64) } else { 0.0 }
}

pub fn route_bbox(route: &[usize], coords: &[f64]) -> [f64; 4] {
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &c in route {
        let (x, y) = (coords[2 * c], coords[2 * c + 1]);
        x0 = x0.min(x); x1 = x1.max(x); y0 = y0.min(y); y1 = y1.max(y);
    }
    [x0, x1, y0, y1]
}

#[inline]
fn bbox_overlap(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[1] && b[0] <= a[1] && a[2] <= b[3] && b[2] <= a[3]
}

fn top3_insertions(u: usize, target: &[usize], coords: &[f64], round_int: bool) -> [(f64, usize); 3] {
    let (mut best, m) = ([(f64::INFINITY, 0usize); 3], target.len());
    for pos in 0..=m {
        let (prev, next) = (if pos == 0 { 0 } else { target[pos - 1] }, if pos == m { 0 } else { target[pos] });
        let d = edge_dist(coords, prev, u, round_int) + edge_dist(coords, u, next, round_int) - edge_dist(coords, prev, next, round_int);
        if d < best[2].0 {
            best[2] = (d, pos);
            if best[2].0 < best[1].0 { best.swap(1, 2); }
            if best[1].0 < best[0].0 { best.swap(0, 1); }
        }
    }
    best
}

#[inline]
fn best_insert_after_remove(
    u: usize, rem_idx: usize, top3: &[(f64, usize); 3], target: &[usize], coords: &[f64], round_int: bool,
) -> (f64, usize) {
    let (m, prev) = (target.len(), if rem_idx == 0 { 0 } else { target[rem_idx - 1] });
    let next = if rem_idx + 1 == m { 0 } else { target[rem_idx + 1] };
    let mut best_d = edge_dist(coords, prev, u, round_int) + edge_dist(coords, u, next, round_int) - edge_dist(coords, prev, next, round_int);
    let mut best_pos = rem_idx;
    for &(d, pos) in top3 {
        if pos != rem_idx && pos != rem_idx + 1 && d < best_d {
            best_d = d; best_pos = if pos > rem_idx { pos - 1 } else { pos }; break;
        }
    }
    (best_d, best_pos)
}

/// Granular CSR-pruned Vidal SWAP* pass across bounding-box-overlapping route pairs.
#[allow(clippy::too_many_arguments)]
pub fn swap_star_pass(
    routes: &mut [Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    indptr: &[u32], indices: &[u32], penalty: f64, round_int: bool,
    moves: &PaddedAtomicU64, scratch: &mut CvrpScratch, mod_routes: &mut [bool], deadline: Instant,
) -> bool {
    let nr = routes.len();
    if nr < 2 { return false; }
    scratch.bboxes.clear(); scratch.loads.clear();
    let mut tot_r = 0.0;
    for r in routes.iter() {
        scratch.bboxes.push(route_bbox(r, coords));
        scratch.loads.push(r.iter().map(|&c| demands[c]).sum());
        tot_r += route_cost(r, coords, round_int);
    }
    let pen_cap = (0.25 * (tot_r / (nr as f64))).max(1.0);
    let (mut any_improved, mut nbrs) = (false, Vec::<usize>::with_capacity(16));

    for r1 in 0..nr {
        if routes[r1].is_empty() || Instant::now() >= deadline { break; }
        nbrs.clear();
        for &u in &routes[r1] {
            for &raw_v in &indices[(indptr[u] as usize)..(indptr[u + 1] as usize)] {
                let v = raw_v as usize;
                if v != 0 {
                    let r2 = scratch.loc[v].0;
                    if r2 > r1 && r2 < nr { nbrs.push(r2); }
                }
            }
        }
        nbrs.sort_unstable(); nbrs.dedup();
        for &r2 in &nbrs {
            if Instant::now() >= deadline { return any_improved; }
            if routes[r2].is_empty() || !bbox_overlap(&scratch.bboxes[r1], &scratch.bboxes[r2]) { continue; }
            scratch.t1_in_2.clear(); scratch.t2_in_1.clear();
            for &u in &routes[r1] { scratch.t1_in_2.push(top3_insertions(u, &routes[r2], coords, round_int)); }
            for &v in &routes[r2] { scratch.t2_in_1.push(top3_insertions(v, &routes[r1], coords, round_int)); }
            let (mut best_gain, mut best_mv) = (-1e-9f64, (0usize, 0usize, 0usize, 0usize));
            let base_pen = pen(scratch.loads[r1], capacity, penalty) + pen(scratch.loads[r2], capacity, penalty);

            for (i, &u) in routes[r1].iter().enumerate() {
                let (u_prev, u_next) = (if i == 0 { 0 } else { routes[r1][i - 1] }, if i + 1 == routes[r1].len() { 0 } else { routes[r1][i + 1] });
                let rem_u = edge_dist(coords, u_prev, u_next, round_int) - edge_dist(coords, u_prev, u, round_int) - edge_dist(coords, u, u_next, round_int);
                for (j, &v) in routes[r2].iter().enumerate() {
                    let (nl1, nl2) = (scratch.loads[r1] - demands[u] + demands[v], scratch.loads[r2] - demands[v] + demands[u]);
                    let d_pen = pen(nl1, capacity, penalty) + pen(nl2, capacity, penalty) - base_pen;
                    if d_pen > pen_cap { continue; }
                    let (v_prev, v_next) = (if j == 0 { 0 } else { routes[r2][j - 1] }, if j + 1 == routes[r2].len() { 0 } else { routes[r2][j + 1] });
                    let rem_v = edge_dist(coords, v_prev, v_next, round_int) - edge_dist(coords, v_prev, v, round_int) - edge_dist(coords, v, v_next, round_int);
                    let (ins_u, pos_u) = best_insert_after_remove(u, j, &scratch.t1_in_2[i], &routes[r2], coords, round_int);
                    let (ins_v, pos_v) = best_insert_after_remove(v, i, &scratch.t2_in_1[j], &routes[r1], coords, round_int);
                    let delta = rem_u + rem_v + ins_u + ins_v + d_pen;
                    if delta < best_gain { best_gain = delta; best_mv = (i, j, pos_v, pos_u); }
                }
            }
            if best_gain < -1e-9 {
                let (i, j, pos_v, pos_u) = best_mv;
                let (u, v) = (routes[r1].remove(i), routes[r2].remove(j));
                routes[r1].insert(pos_v, v); routes[r2].insert(pos_u, u);
                scratch.loads[r1] = scratch.loads[r1] - demands[u] + demands[v];
                scratch.loads[r2] = scratch.loads[r2] - demands[v] + demands[u];
                scratch.bboxes[r1] = route_bbox(&routes[r1], coords);
                scratch.bboxes[r2] = route_bbox(&routes[r2], coords);
                for (pi, &c) in routes[r1].iter().enumerate() { scratch.loc[c] = (r1, pi); }
                for (pi, &c) in routes[r2].iter().enumerate() { scratch.loc[c] = (r2, pi); }
                mod_routes[r1] = true; mod_routes[r2] = true;
                moves.fetch_add(1); any_improved = true;
            }
        }
    }
    any_improved
}
