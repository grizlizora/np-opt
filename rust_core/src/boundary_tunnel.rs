//! Scale-free 6D Multivector cluster coupling & 4-branch PIMC + Regret-2 boundary tunneling.

use crate::{
    cvrp_scratch::CvrpScratch, cvrp_split::route_cost, cvrp_swapstar::route_bbox,
    nogood::FastRng, sparse_graph::{edge_dist, wedge2d},
};

struct Cluster6D { routes: Vec<usize>, mv: [f64; 6], bbox: [f64; 4] }

fn median_route_edge(routes: &[Vec<usize>], coords: &[f64]) -> f64 {
    let mut lens = Vec::with_capacity(256);
    'outer: for r in routes {
        let mut prev = 0usize;
        for &c in r {
            let d = (coords[2 * c] - coords[2 * prev]).hypot(coords[2 * c + 1] - coords[2 * prev + 1]);
            if d > 0.0 { lens.push(d); if lens.len() >= 256 { break 'outer; } }
            prev = c;
        }
    }
    if lens.is_empty() { 1.0 } else { let mid = lens.len() / 2; lens.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)); lens[mid].max(1e-9) }
}
#[inline]
fn best_insert_pos(r: &[usize], c: usize, coords: &[f64], round_int: bool) -> (f64, usize) {
    let (mut bd, mut bpos) = (f64::INFINITY, 0usize);
    for pos in 0..=r.len() {
        let (p, nx) = (if pos == 0 { 0 } else { r[pos - 1] }, if pos == r.len() { 0 } else { r[pos] });
        let d = edge_dist(coords, p, c, round_int) + edge_dist(coords, c, nx, round_int) - edge_dist(coords, p, nx, round_int);
        if d < bd { bd = d; bpos = pos; }
    }
    (bd, bpos)
}

fn build_clusters_6d(routes: &[Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64, fiedler_rank: &[f64]) -> Vec<Cluster6D> {
    let (nr, n_cust): (usize, usize) = (routes.len(), routes.iter().map(|r| r.len()).sum());
    let k = (n_cust / 150).clamp(4, 12).min(nr.max(1));
    let mut r_ord: Vec<(f64, usize)> = (0..nr).map(|ri| (routes[ri].iter().map(|&c| fiedler_rank[c]).sum::<f64>() / (routes[ri].len().max(1) as f64), ri)).collect();
    r_ord.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut clusters, chunk, x0, y0) = (Vec::with_capacity(k), nr.div_ceil(k).max(1), coords[0], coords[1]);
    for grp in r_ord.chunks(chunk) {
        let r_ids: Vec<usize> = grp.iter().map(|&(_, ri)| ri).collect();
        let (mut cx, mut cy, mut bx, mut by, mut slack, mut fph, mut cnt) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f64);
        let mut bb = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        for &ri in &r_ids {
            let (rb, mut ld, mut prev) = (route_bbox(&routes[ri], coords), 0i64, 0usize);
            bb = [bb[0].min(rb[0]), bb[1].max(rb[1]), bb[2].min(rb[2]), bb[3].max(rb[3])];
            for &c in &routes[ri] {
                cx += coords[2 * c]; cy += coords[2 * c + 1];
                let (ex, ey) = (coords[2 * c] - coords[2 * prev], coords[2 * c + 1] - coords[2 * prev + 1]);
                let (el, ws) = (ex.hypot(ey).max(1e-9), if wedge2d(coords[2 * prev] - x0, coords[2 * prev + 1] - y0, ex, ey) >= 0.0 { 1.0 } else { -1.0 });
                bx += ws * (ex / el); by += ws * (ey / el); fph += fiedler_rank[c]; ld += demands[c]; cnt += 1.0; prev = c;
            }
            slack += ((capacity - ld).max(0) as f64) / (capacity.max(1) as f64);
        }
        let (inv, bn) = (1.0 / cnt.max(1.0), bx.hypot(by).max(1e-9));
        clusters.push(Cluster6D { routes: r_ids, bbox: bb, mv: [cx * inv, cy * inv, bx / bn, by / bn, slack / (grp.len().max(1) as f64), fph * inv] });
    }
    clusters
}
fn eval_pimc_branch(base_sub: &[Vec<usize>], base_loads: &[i64], order: &[usize], coords: &[f64], demands: &[i64], capacity: i64, round_int: bool) -> Option<(f64, Vec<Vec<usize>>)> {
    let (mut sub, mut loads) = (base_sub.to_vec(), base_loads.to_vec());
    for &c in order {
        let (mut bd, mut bslot) = (f64::INFINITY, None);
        for (idx_u, r) in sub.iter().enumerate() {
            if loads[idx_u] + demands[c] > capacity { continue; }
            let (d, pos) = best_insert_pos(r, c, coords, round_int);
            if d < bd { bd = d; bslot = Some((idx_u, pos)); }
        }
        let (idx_u, pos) = bslot?; sub[idx_u].insert(pos, c); loads[idx_u] += demands[c];
    }
    Some((sub.iter().map(|r| route_cost(r, coords, round_int)).sum(), sub))
}
fn eval_pimc_regret2(base_sub: &[Vec<usize>], base_loads: &[i64], ejected: &[usize], coords: &[f64], demands: &[i64], capacity: i64, round_int: bool) -> Option<(f64, Vec<Vec<usize>>)> {
    let (mut sub, mut loads, mut rem) = (base_sub.to_vec(), base_loads.to_vec(), ejected.to_vec());
    while !rem.is_empty() {
        let mut pick: Option<(f64, f64, usize, usize, usize)> = None;
        for (ri_rem, &c) in rem.iter().enumerate() {
            let (mut b1, mut b2, mut b1_slot) = (f64::INFINITY, f64::INFINITY, None);
            for (idx_u, r) in sub.iter().enumerate() {
                if loads[idx_u] + demands[c] > capacity { continue; }
                let (rb, rpos) = best_insert_pos(r, c, coords, round_int);
                if rb < b1 { b2 = b1; b1 = rb; b1_slot = Some((idx_u, rpos)); } else if rb < b2 { b2 = rb; }
            }
            let (idx_u, pos) = b1_slot?;
            let reg = if b2.is_finite() { b2 - b1 } else { f64::INFINITY };
            if pick.is_none_or(|(pr, pb1, _, _, _)| reg > pr || (reg == pr && b1 < pb1)) { pick = Some((reg, b1, ri_rem, idx_u, pos)); }
        }
        let (_, _, ri_rem, idx_u, pos) = pick?; let c = rem.swap_remove(ri_rem);
        sub[idx_u].insert(pos, c); loads[idx_u] += demands[c];
    }
    Some((sub.iter().map(|r| route_cost(r, coords, round_int)).sum(), sub))
}
/// Scale-free 4-branch PIMC + Regret-2 boundary tunneling across the highest-tension 6D cluster pair.
#[allow(clippy::too_many_arguments)]
pub fn boundary_tunnel_step(routes: &mut [Vec<usize>], coords: &[f64], demands: &[i64], capacity: i64, fiedler: &[usize], round_int: bool, rng: &mut FastRng, scratch: &mut CvrpScratch) -> bool {
    if routes.len() < 4 { return false; }
    let (n_nodes, inv_n, mut f_rank) = (demands.len(), 1.0 / (demands.len().max(1) as f64), vec![0.0f64; demands.len()]);
    for (pos, &nd) in fiedler.iter().enumerate() { if nd < n_nodes { f_rank[nd] = (pos as f64) * inv_n; } }
    let clusters = build_clusters_6d(routes, coords, demands, capacity, &f_rank); if clusters.len() < 2 { return false; }
    let (med_edge, mut best_t, mut pair) = (median_route_edge(routes, coords), f64::NEG_INFINITY, (0usize, 1usize));
    for i in 0..clusters.len() {
        for j in (i + 1)..clusters.len() {
            let (a, b) = (&clusters[i], &clusters[j]);
            let ov = a.bbox[0] <= b.bbox[1] && b.bbox[0] <= a.bbox[1] && a.bbox[2] <= b.bbox[3] && b.bbox[2] <= a.bbox[3];
            let t = (if ov { 1.5 } else { 0.0 }) + (-(a.mv[2] * b.mv[2] + a.mv[3] * b.mv[3])).max(0.0) + 0.6 * (1.0 - (a.mv[5] - b.mv[5]).abs())
                + 0.5 * (a.mv[4] + b.mv[4]) + 1.0 / (1.0 + (a.mv[0] - b.mv[0]).hypot(a.mv[1] - b.mv[1]) / med_edge) + 0.05 * rng.next_f64();
            if t > best_t { best_t = t; pair = (i, j); }
        }
    }
    let ((ca, cb), union_r) = ((&clusters[pair.0], &clusters[pair.1]), clusters[pair.0].routes.iter().chain(clusters[pair.1].routes.iter()).copied().collect::<Vec<_>>());
    let (mx, my) = (0.5 * (ca.mv[0] + cb.mv[0]), 0.5 * (ca.mv[1] + cb.mv[1]));
    let mut cand_c: Vec<(f64, usize)> = union_r.iter().flat_map(|&ri| routes[ri].iter().map(move |&c| ((coords[2 * c] - mx).hypot(coords[2 * c + 1] - my), c))).collect();
    let k_tun = (3 + rng.next_usize(4)).min(cand_c.len()); if k_tun < 3 { return false; }
    if k_tun < cand_c.len() { cand_c.select_nth_unstable_by(k_tun, |a, b| a.0.total_cmp(&b.0)); }
    cand_c[..k_tun].sort_by(|a, b| a.0.total_cmp(&b.0));
    let (stamp, mut ord) = (scratch.next_seen_stamp(), Vec::with_capacity(k_tun));
    for &(_, c) in cand_c.iter().take(k_tun) { if scratch.seen_stamp[c] != stamp { scratch.seen_stamp[c] = stamp; ord.push(c); } }
    let before_c: f64 = union_r.iter().map(|&ri| route_cost(&routes[ri], coords, round_int)).sum();
    let (mut base_sub, mut base_loads) = (Vec::with_capacity(union_r.len()), Vec::with_capacity(union_r.len()));
    for &ri in &union_r {
        let (mut nr, mut ld) = (Vec::with_capacity(routes[ri].len()), 0i64);
        for &c in &routes[ri] { if scratch.seen_stamp[c] != stamp { nr.push(c); ld += demands[c]; } }
        base_sub.push(nr); base_loads.push(ld);
    }
    let (mut best_c, mut best_sub) = (before_c - 1e-9, None);
    for branch in 0..4 {
        let res = if branch == 3 { eval_pimc_regret2(&base_sub, &base_loads, &ord, coords, demands, capacity, round_int) } else {
            if branch == 0 { ord.sort_by(|&a, &b| demands[b].cmp(&demands[a])); }
            else if branch == 1 { ord.sort_by(|&a, &b| (coords[2 * a] - mx).hypot(coords[2 * a + 1] - my).total_cmp(&(coords[2 * b] - mx).hypot(coords[2 * b + 1] - my))); }
            else { for i in (1..ord.len()).rev() { let j = rng.next_usize(i + 1); ord.swap(i, j); } }
            eval_pimc_branch(&base_sub, &base_loads, &ord, coords, demands, capacity, round_int)
        };
        if let Some((c, sub)) = res { if c < best_c { best_c = c; best_sub = Some(sub); } }
    }
    if let Some(sub) = best_sub { for (&ri, nr) in union_r.iter().zip(sub) { routes[ri] = nr; } true } else { false }
}
