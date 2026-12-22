//! Biological Apoptosis: weak-route dissolution + penalized reinsertion for fleet reduction.

use crate::cvrp_scratch::CvrpScratch;
use crate::nogood::FastRng;
use crate::sparse_graph::edge_dist;

/// Dissolve the lowest-load route (min load/capacity) and reinsert all its customers into
/// remaining routes using temporary capacity-penalized delta insertion (no new route created).
#[allow(clippy::too_many_arguments)]
pub fn apoptosis_dissolve_route(
    routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    round_int: bool, penalty: f64, k_min: usize, rng: &mut FastRng, scratch: &mut CvrpScratch,
) -> Option<Vec<Vec<usize>>> {
    if routes.len() <= k_min || routes.len() <= 2 { return None; }

    let (mut weak_idx, mut weak_score) = (0usize, f64::INFINITY);
    let inv_cap = 1.0 / (capacity.max(1) as f64);
    for (ri, r) in routes.iter().enumerate() {
        let ld: i64 = r.iter().map(|&c| demands[c]).sum();
        let ratio = (ld as f64) * inv_cap + 1e-4 * (r.len() as f64) + 1e-5 * rng.next_f64();
        if ratio < weak_score {
            weak_score = ratio;
            weak_idx = ri;
        }
    }

    scratch.removed.clear();
    scratch.removed.extend_from_slice(&routes[weak_idx]);
    scratch.removed.sort_by(|&a, &b| demands[b].cmp(&demands[a]));

    let mut out: Vec<Vec<usize>> = Vec::with_capacity(routes.len() - 1);
    scratch.loads.clear();
    for (ri, r) in routes.iter().enumerate() {
        if ri == weak_idx || r.is_empty() { continue; }
        let ld: i64 = r.iter().map(|&c| demands[c]).sum();
        out.push(r.clone());
        scratch.loads.push(ld);
    }
    if out.is_empty() { return None; }

    let pen = penalty.max(1.0);
    for idx in 0..scratch.removed.len() {
        let c = scratch.removed[idx];
        let dc = demands[c];
        let (mut best_sc, mut best_place) = (f64::INFINITY, (0usize, 0usize));
        for (ri, r) in out.iter().enumerate() {
            let old_ov = (scratch.loads[ri] - capacity).max(0);
            let new_ov = (scratch.loads[ri] + dc - capacity).max(0);
            let pen_delta = pen * ((new_ov - old_ov) as f64);
            let m = r.len();
            for pos in 0..=m {
                let prev = if pos == 0 { 0 } else { r[pos - 1] };
                let next = if pos == m { 0 } else { r[pos] };
                let d_dist = edge_dist(coords, prev, c, round_int)
                    + edge_dist(coords, c, next, round_int)
                    - edge_dist(coords, prev, next, round_int);
                let sc = d_dist + pen_delta;
                if sc < best_sc {
                    best_sc = sc;
                    best_place = (ri, pos);
                }
            }
        }
        out[best_place.0].insert(best_place.1, c);
        scratch.loads[best_place.0] += dc;
    }
    Some(out)
}
