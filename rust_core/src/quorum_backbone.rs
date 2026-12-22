//! Spin-Glass + Biology Quorum Backbone Locking across parallel CVRP islands.

use crate::mera_coarsen::uncoarsen_routes;
use crate::mera_vcycle::solve_macro_warm;
use std::collections::HashMap;

pub struct QuorumBackbone {
    pub coords: Vec<f64>,
    pub demands: Vec<i64>,
    pub members: Vec<Vec<usize>>,
    pub seed_routes: Vec<Vec<usize>>,
    pub locked_edges: usize,
}

/// Freeze customer edges agreed upon by >= quorum_min islands along `best_routes`.
pub fn build_quorum_backbone(
    island_routes: &[&[Vec<usize>]], best_routes: &[Vec<usize>],
    coords: &[f64], demands: &[i64], capacity: i64, quorum_min: usize,
) -> QuorumBackbone {
    let mut edge_freq: HashMap<(usize, usize), usize> = HashMap::with_capacity(demands.len() * 3);
    for routes in island_routes {
        for r in *routes {
            for w in r.windows(2) {
                let key = if w[0] < w[1] { (w[0], w[1]) } else { (w[1], w[0]) };
                *edge_freq.entry(key).or_insert(0) += 1;
            }
        }
    }

    let mut q_coords = vec![coords[0], coords[1]];
    let mut q_demands = vec![0i64];
    let mut members: Vec<Vec<usize>> = vec![vec![0usize]];
    let mut seed_routes: Vec<Vec<usize>> = Vec::with_capacity(best_routes.len());
    let mut locked_edges = 0usize;

    for r in best_routes {
        let mut qr = Vec::new();
        let mut i = 0usize;
        while i < r.len() {
            let mut seg = vec![r[i]];
            let mut ld = demands[r[i]];
            let mut j = i + 1;
            while j < r.len() {
                let (a, b) = (r[j - 1], r[j]);
                let key = if a < b { (a, b) } else { (b, a) };
                let freq = edge_freq.get(&key).copied().unwrap_or(0);
                if freq >= quorum_min && ld + demands[b] <= capacity {
                    seg.push(b);
                    ld += demands[b];
                    locked_edges += 1;
                    j += 1;
                } else {
                    break;
                }
            }
            let (mut wx, mut wy, mut ws) = (0.0f64, 0.0f64, 0.0f64);
            for &c in &seg {
                let w = demands[c].max(1) as f64;
                wx += w * coords[2 * c];
                wy += w * coords[2 * c + 1];
                ws += w;
            }
            let sid = q_demands.len();
            q_coords.push(wx / ws.max(1.0));
            q_coords.push(wy / ws.max(1.0));
            q_demands.push(ld);
            members.push(seg);
            qr.push(sid);
            i = j;
        }
        if !qr.is_empty() { seed_routes.push(qr); }
    }

    QuorumBackbone { coords: q_coords, demands: q_demands, members, seed_routes, locked_edges }
}

/// Lock >=4/5 consensus chains across islands, focus SWAP* + 6D PIMC on the frontier, uncoarsen.
#[allow(clippy::too_many_arguments)]
pub fn run_quorum_backbone_pass(
    island_routes: &[&[Vec<usize>]], best_routes: &[Vec<usize>],
    coords: &[f64], demands: &[i64], capacity: i64,
    round_int: bool, budget_s: f64, seed: u64,
) -> Option<(Vec<Vec<usize>>, usize)> {
    let n_isl = island_routes.len();
    if n_isl < 3 || demands.len() < 120 { return None; }
    let quorum_min = (n_isl * 4).div_ceil(5).max(2);
    let qb = build_quorum_backbone(island_routes, best_routes, coords, demands, capacity, quorum_min);
    if qb.locked_edges == 0 || qb.demands.len() >= (demands.len() * 92) / 100 {
        return None;
    }
    let solved = solve_macro_warm(
        &qb.seed_routes, &qb.coords, &qb.demands, capacity,
        round_int, budget_s.clamp(0.025, 0.055), seed ^ 0x7777,
    );
    let uncoarsened = uncoarsen_routes(&solved, &qb.members, coords, round_int);
    Some((uncoarsened, qb.locked_edges))
}
