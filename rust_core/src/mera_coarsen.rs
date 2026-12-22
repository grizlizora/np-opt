//! Quantum MERA hierarchical coarsening (N -> ~400 super-nodes -> N) on Physarum/alpha CSR.

use crate::sparse_graph::edge_dist;

pub struct MeraSkeleton {
    pub coords: Vec<f64>,
    pub demands: Vec<i64>,
    pub members: Vec<Vec<usize>>,
}

fn coarsen_one_level(
    coords: &[f64], demands: &[i64], indptr: &[u32], indices: &[u32],
    members: &[Vec<usize>], capacity: i64, max_frac: f64,
) -> (Vec<f64>, Vec<i64>, Vec<Vec<usize>>) {
    let n = demands.len();
    let max_pair = ((capacity as f64) * max_frac).floor() as i64;
    let mut matched = vec![false; n];
    matched[0] = true;
    let mut new_coords = vec![coords[0], coords[1]];
    let mut new_demands = vec![0i64];
    let mut new_members = vec![vec![0usize]];

    for u in 1..n {
        if matched[u] { continue; }
        matched[u] = true;
        let mut partner = 0usize;
        for &raw_v in &indices[(indptr[u] as usize)..(indptr[u + 1] as usize)] {
            let v = raw_v as usize;
            if v != 0 && !matched[v] && demands[u] + demands[v] <= max_pair {
                partner = v;
                break;
            }
        }
        if partner != 0 {
            matched[partner] = true;
            let (du, dv) = (demands[u].max(1) as f64, demands[partner].max(1) as f64);
            let wsum = du + dv;
            new_coords.push((du * coords[2 * u] + dv * coords[2 * partner]) / wsum);
            new_coords.push((du * coords[2 * u + 1] + dv * coords[2 * partner + 1]) / wsum);
            new_demands.push(demands[u] + demands[partner]);
            let mut m = Vec::with_capacity(members[u].len() + members[partner].len());
            m.extend_from_slice(&members[u]);
            m.extend_from_slice(&members[partner]);
            new_members.push(m);
        } else {
            new_coords.push(coords[2 * u]);
            new_coords.push(coords[2 * u + 1]);
            new_demands.push(demands[u]);
            new_members.push(members[u].clone());
        }
    }
    (new_coords, new_demands, new_members)
}

/// Contract strongly coupled feasible pairs 1..3 RG levels until n_super <= target_super (~420).
pub fn build_mera_skeleton(
    coords: &[f64], demands: &[i64], indptr: &[u32], indices: &[u32],
    capacity: i64, target_super: usize, round_int: bool,
) -> MeraSkeleton {
    let n0 = demands.len();
    let mut cur_coords = coords.to_vec();
    let mut cur_demands = demands.to_vec();
    let mut cur_members: Vec<Vec<usize>> = (0..n0).map(|i| vec![i]).collect();
    let mut cur_ip = indptr.to_vec();
    let mut cur_idx = indices.to_vec();

    for level in 0..4 {
        if cur_demands.len() <= target_super { break; }
        let prev_n = cur_demands.len();
        let max_frac = if level == 0 { 0.45 } else if level == 1 { 0.65 } else { 0.80 };
        let (nc, nd, nm) = coarsen_one_level(
            &cur_coords, &cur_demands, &cur_ip, &cur_idx, &cur_members, capacity, max_frac,
        );
        if nc.len() / 2 > (prev_n * 88) / 100 { break; }
        cur_coords = nc;
        cur_demands = nd;
        cur_members = nm;
        if cur_demands.len() > target_super && level < 3 {
            let use_alpha = cur_demands.len() <= 1500;
            let csr = crate::sparse_graph::build_sparse_csr_graph(
                &cur_coords, cur_demands.len(), 16, use_alpha, round_int,
            );
            cur_ip = csr.indptr;
            cur_idx = csr.indices;
        }
    }
    MeraSkeleton { coords: cur_coords, demands: cur_demands, members: cur_members }
}

/// Uncoarsen super-node routes back to original customers with endpoint-continuous orientation.
pub fn uncoarsen_routes(
    super_routes: &[Vec<usize>], members: &[Vec<usize>], coords: &[f64], round_int: bool,
) -> Vec<Vec<usize>> {
    let mut out = Vec::with_capacity(super_routes.len());
    for sr in super_routes {
        let mut route = Vec::with_capacity(sr.len() * 2);
        let mut prev = 0usize;
        for &sid in sr {
            let grp = &members[sid];
            if grp.len() == 1 {
                route.push(grp[0]);
                prev = grp[0];
            } else {
                let d_fwd = edge_dist(coords, prev, grp[0], round_int);
                let d_rev = edge_dist(coords, prev, *grp.last().unwrap(), round_int);
                if d_fwd <= d_rev {
                    route.extend_from_slice(grp);
                    prev = *grp.last().unwrap();
                } else {
                    for &c in grp.iter().rev() { route.push(c); }
                    prev = grp[0];
                }
            }
        }
        if !route.is_empty() { out.push(route); }
    }
    out
}

/// Run MERA hierarchical coarsening -> solve ~420-node skeleton -> uncoarsen back to N nodes.
#[allow(clippy::too_many_arguments)]
pub fn run_mera_warmstart(
    coords: &[f64], demands: &[i64], capacity: i64, indptr: &[u32], indices: &[u32],
    round_int: bool, budget_s: f64, seed: u64,
) -> Vec<Vec<usize>> {
    let sk = build_mera_skeleton(coords, demands, indptr, indices, capacity, 420, round_int);
    let csr = crate::sparse_graph::build_sparse_csr_graph(&sk.coords, sk.demands.len(), 20, true, round_int);
    let (sr, _, _) = crate::cvrp_search::solve_cvrp_core(
        &sk.coords, &sk.demands, capacity, &csr.indptr, &csr.indices, round_int,
        budget_s.max(0.06), seed ^ 0xA5A5, true, true, true, true, 1, 0, false, None,
    );
    uncoarsen_routes(&sr, &sk.members, coords, round_int)
}
