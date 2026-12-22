//! Zero-allocation Spectral Fiedler LNS Ruin-and-Recreate via CvrpScratch.

use crate::cvrp_scratch::CvrpScratch;
use crate::nogood::{FastRng, NogoodFilter};
use crate::sparse_graph::edge_dist;

/// Zero-allocation Spectral Fiedler / Radial Ruin-and-Recreate using O(1) stamp resets.
#[allow(clippy::too_many_arguments)]
pub fn ruin_and_recreate(
    routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64,
    indptr: &[u32], indices: &[u32], fiedler: &[usize], round_int: bool,
    ruin_size: usize, use_spectral: bool, ng: Option<&mut NogoodFilter>,
    rng: &mut FastRng, scratch: &mut CvrpScratch,
) -> Vec<Vec<usize>> {
    let (n_nodes, n_cust) = (demands.len(), demands.len() - 1);
    let q = ruin_size.clamp(4, (n_cust / 2).max(4));
    let stamp = scratch.next_seen_stamp();
    scratch.removed.clear();

    if use_spectral && fiedler.len() == n_nodes {
        let start = rng.next_usize(n_nodes);
        for off in 0..n_nodes {
            let c = fiedler[(start + off) % n_nodes];
            if c != 0 && scratch.seen_stamp[c] != stamp {
                scratch.seen_stamp[c] = stamp;
                scratch.removed.push(c);
                if scratch.removed.len() >= q { break; }
            }
        }
    } else {
        let _ = ng;
        let seed_c = 1 + rng.next_usize(n_cust);
        scratch.seen_stamp[seed_c] = stamp;
        scratch.removed.push(seed_c);
        for &raw_v in &indices[(indptr[seed_c] as usize)..(indptr[seed_c + 1] as usize)] {
            let v = raw_v as usize;
            if v != 0 && scratch.seen_stamp[v] != stamp {
                scratch.seen_stamp[v] = stamp;
                scratch.removed.push(v);
                if scratch.removed.len() >= q { break; }
            }
        }
        while scratch.removed.len() < q {
            let c = 1 + rng.next_usize(n_cust);
            if scratch.seen_stamp[c] != stamp { scratch.seen_stamp[c] = stamp; scratch.removed.push(c); }
        }
    }

    let mut out: Vec<Vec<usize>> = Vec::with_capacity(routes.len() + 2);
    scratch.loads.clear();
    for r in routes {
        let mut nr = Vec::with_capacity(r.len());
        let mut ld = 0i64;
        for &c in r {
            if scratch.seen_stamp[c] != stamp { nr.push(c); ld += demands[c]; }
        }
        if !nr.is_empty() { out.push(nr); scratch.loads.push(ld); }
    }

    if rng.next_u64() & 1 == 0 {
        scratch.removed.sort_by(|&a, &b| demands[b].cmp(&demands[a]));
    } else {
        for i in (1..scratch.removed.len()).rev() {
            let j = rng.next_usize(i + 1);
            scratch.removed.swap(i, j);
        }
    }

    for idx in 0..scratch.removed.len() {
        let c = scratch.removed[idx];
        let (mut best_cost, mut best_place) = (f64::INFINITY, None);
        for (ri, r) in out.iter().enumerate() {
            if scratch.loads[ri] + demands[c] > capacity { continue; }
            let m = r.len();
            for pos in 0..=m {
                let (prev, next) = (if pos == 0 { 0 } else { r[pos - 1] }, if pos == m { 0 } else { r[pos] });
                let delta = edge_dist(coords, prev, c, round_int) + edge_dist(coords, c, next, round_int)
                    - edge_dist(coords, prev, next, round_int);
                if delta < best_cost { best_cost = delta; best_place = Some((ri, pos)); }
            }
        }
        if let Some((ri, pos)) = best_place {
            out[ri].insert(pos, c);
            scratch.loads[ri] += demands[c];
        } else {
            out.push(vec![c]);
            scratch.loads.push(demands[c]);
        }
    }
    out
}
