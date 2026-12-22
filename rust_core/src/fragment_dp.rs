//! Credit-gated Exact Bitmask Chain-DP Recombiner (TSP/CVRP) & Harmonic Demand RRF.

use crate::{cvrp_split::{route_cost, total_overload}, nogood::FastRng, sparse_graph::edge_dist, tsp_ops::TspDist};

#[derive(Clone, Copy)]
pub struct CreditAccumulator { credit: u32, cost: u32 }
impl CreditAccumulator {
    pub fn new(cost: u32) -> Self { Self { credit: 0, cost: cost.max(1) } }
    #[inline] pub fn tick_ready(&mut self, earn: u32) -> bool { self.credit = self.credit.saturating_add(earn); if self.credit >= self.cost { self.credit -= self.cost; true } else { false } }
}
#[inline] fn ep(h: &[usize], t: &[usize], c: usize, rev: usize) -> (usize, usize) { if rev == 0 { (h[c], t[c]) } else { (t[c], h[c]) } }

fn run_bitmask_dp(m: usize, full: usize, allow: impl Fn(usize) -> bool, step: impl Fn(usize, usize, usize, usize) -> f64, dp: &mut [f64], par: &mut [u8]) {
    for mask in 1..full {
        if !allow(mask) { continue; }
        for u in 0..m { if (mask & (1 << u)) != 0 { for ou in 0..2 {
            let cur = dp[mask * 14 + u * 2 + ou]; if !cur.is_finite() { continue; }
            let mut r = full ^ mask;
            while r != 0 { let v = r.trailing_zeros() as usize; r &= r - 1; let nm = mask | (1 << v); if allow(nm) { for ov in 0..2 { let (cand, sl) = (cur + step(u, ou, v, ov), nm * 14 + v * 2 + ov); if cand < dp[sl] { dp[sl] = cand; par[sl] = (u * 2 + ou) as u8; } } } }
        } } }
    }
}

/// Exact Held-Karp bitmask DP over k <= 8 TSP tour chains (fixing chain 0 forward).
pub fn recombine_tsp_chains_dp(tour: &mut Vec<usize>, dist: &TspDist<'_>, rng: &mut FastRng, k_cuts: usize) -> bool {
    let (n, k) = (tour.len(), k_cuts.clamp(4, 8)); if n < k * 2 { return false; }
    let mut top = [(f64::NEG_INFINITY, 0usize); 3];
    for i in 0..n { let d = dist.d(tour[i], tour[(i + 1) % n]); if d > top[2].0 { top[2] = (d, (i + 1) % n); for j in (1..3).rev() { if top[j].0 > top[j - 1].0 { top.swap(j, j - 1); } else { break; } } } }
    let (mut cuts, mut nc) = ([0usize; 8], 0usize);
    for &(_, idx) in top.iter().take((k / 2).min(3)) { if !cuts[..nc].contains(&idx) { cuts[nc] = idx; nc += 1; } }
    for _ in 0..(k * 8) { if nc >= k { break; } let idx = rng.next_usize(n); if !cuts[..nc].contains(&idx) { cuts[nc] = idx; nc += 1; } }
    if nc < 4 { return false; } cuts[..nc].sort_unstable();
    let (mut heads, mut tails) = ([0usize; 8], [0usize; 8]);
    for c in 0..nc { heads[c] = tour[cuts[c]]; tails[c] = tour[(cuts[(c + 1) % nc] + n - 1) % n]; }
    let old_b: f64 = (0..nc).map(|c| dist.d(tails[c], heads[(c + 1) % nc])).sum();
    let (m, full, mut dp, mut par) = (nc - 1, (1usize << (nc - 1)) - 1, [f64::INFINITY; 128 * 14], [0u8; 128 * 14]);
    for j in 0..m { for o in 0..2 { dp[(1 << j) * 14 + j * 2 + o] = dist.d(tails[0], ep(&heads, &tails, j + 1, o).0); } }
    run_bitmask_dp(m, full, |_| true, |u, ou, v, ov| dist.d(ep(&heads, &tails, u + 1, ou).1, ep(&heads, &tails, v + 1, ov).0), &mut dp, &mut par);
    let (mut best, mut bu, mut bo) = (f64::INFINITY, 0usize, 0usize);
    for u in 0..m { for o in 0..2 { let c = dp[full * 14 + u * 2 + o] + dist.d(ep(&heads, &tails, u + 1, o).1, heads[0]); if c < best { (best, bu, bo) = (c, u, o); } } }
    if best + 1e-9 >= old_b { return false; }
    let (mut ord, mut oris, mut mask, mut cs) = ([0usize; 8], [0usize; 8], full, bu * 2 + bo);
    for pos in (1..nc).rev() { let (u, o) = (cs / 2, cs & 1); ord[pos] = u + 1; oris[pos] = o; cs = par[mask * 14 + cs] as usize; mask ^= 1 << u; }
    let mut out = Vec::with_capacity(n);
    for pos in 0..nc {
        let (c, a, b, st) = (ord[pos], cuts[ord[pos]], cuts[(ord[pos] + 1) % nc], out.len());
        if c + 1 < nc { out.extend_from_slice(&tour[a..b]); } else { out.extend_from_slice(&tour[a..]); out.extend_from_slice(&tour[..b]); }
        if oris[pos] == 1 { out[st..].reverse(); }
    }
    *tour = out; true
}

/// 8-iter sparse Jacobi harmonic demand excess L*phi = d_i - mean(d); empty if CV <= 0.30.
pub fn harmonic_demand_potential(indptr: &[u32], indices: &[u32], demands: &[i64]) -> Vec<f64> {
    let n = demands.len(); if n <= 3 || n > 601 || indptr.len() != n + 1 { return Vec::new(); }
    let mean = demands[1..].iter().sum::<i64>() as f64 / ((n - 1) as f64);
    let var = demands[1..].iter().map(|&d| { let z = d as f64 - mean; z * z }).sum::<f64>() / ((n - 1) as f64);
    if var.sqrt() / mean.max(1e-9) <= 0.30 { return Vec::new(); }
    let (mut phi, mut nxt) = (vec![0.0f64; n], vec![0.0f64; n]);
    for _ in 0..8 {
        for u in 1..n {
            let (mut sum, mut deg) = (0.0f64, 0.0f64);
            for &rv in &indices[(indptr[u] as usize)..(indptr[u + 1] as usize)] { let v = rv as usize; if v > 0 && v < n { sum += phi[v]; deg += 1.0; } }
            nxt[u] = if deg > 0.0 { 0.5 * phi[u] + 0.5 * ((demands[u] as f64 - mean + sum) / deg) } else { phi[u] };
        }
        let pm = nxt[1..].iter().sum::<f64>() / ((n - 1) as f64); for u in 1..n { phi[u] = nxt[u] - pm; }
    }
    phi
}

fn select_cvrp_routes(routes: &[Vec<usize>], coords: &[f64], phi: &[f64], rng: &mut FastRng) -> Vec<usize> {
    let nr = routes.len();
    let cent: Vec<(f64, f64, f64)> = routes.iter().map(|r| {
        if r.is_empty() { return (0.0, 0.0, 0.0); }
        let (inv, (sx, sy)) = (1.0 / (r.len() as f64), r.iter().fold((0.0, 0.0), |a, &c| (a.0 + coords[2 * c], a.1 + coords[2 * c + 1])));
        (sx * inv, sy * inv, if phi.is_empty() { 0.0 } else { r.iter().map(|&c| phi[c]).sum::<f64>() * inv })
    }).collect();
    let (r0, mut by_d) = (rng.next_usize(nr), Vec::with_capacity(nr)); let (x0, y0, p0) = cent[r0];
    by_d.extend((0..nr).filter(|&r| r != r0 && !routes[r].is_empty()).map(|r| (r, (cent[r].0 - x0).hypot(cent[r].1 - y0))));
    by_d.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (mut out, take) = (vec![r0], (if nr >= 3 && rng.next_usize(2) == 0 { 2 } else { 1 }).min(by_d.len()));
    if phi.is_empty() || by_d.len() <= 2 { out.extend(by_d.iter().take(take).map(|x| x.0)); } else {
        let mut by_h: Vec<(usize, f64)> = by_d.iter().map(|&(r, _)| (r, -(cent[r].2 - p0).abs())).collect();
        by_h.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut hr = vec![by_h.len(); nr]; for (rk, &(r, _)) in by_h.iter().enumerate() { hr[r] = rk; }
        let mut rrf: Vec<(usize, f64)> = by_d.iter().enumerate().map(|(dr, &(r, _))| (r, 1.0 / (60.0 + dr as f64) + 1.0 / (60.0 + hr[r] as f64))).collect();
        rrf.sort_by(|a, b| b.1.total_cmp(&a.1)); out.extend(rrf.iter().take(take).map(|x| x.0));
    }
    out
}

/// Exact multi-route CVRP chain-DP recombiner (k <= 7, guaranteed feasible & non-worsening).
pub fn recombine_cvrp_routes_dp_with_phi(routes: &mut Vec<Vec<usize>>, coords: &[f64], demands: &[i64], capacity: i64, round_int: bool, phi: &[f64], rng: &mut FastRng) -> bool {
    if routes.len() < 2 { return false; }
    let sel = select_cvrp_routes(routes, coords, phi, rng); if sel.len() < 2 { return false; }
    let (old_cost, max_per, mut frags) = (sel.iter().map(|&r| route_cost(&routes[r], coords, round_int)).sum::<f64>(), if sel.len() == 2 { 3 } else { 2 }, Vec::<&[usize]>::with_capacity(7));
    for &ri in &sel {
        let rt = &routes[ri]; if rt.is_empty() { continue; }
        let (mut cuts, mut nc) = ([0usize; 3], 0usize);
        if rt.len() >= 2 && frags.len() + 2 <= 7 {
            let splits = (max_per - 1).min(rt.len() - 1).min(7 - frags.len() - 1);
            let mut edges: Vec<(f64, usize)> = (0..rt.len() - 1).map(|i| (edge_dist(coords, rt[i], rt[i + 1], round_int), i + 1)).collect();
            edges.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, idx) in edges.iter().take(splits) { cuts[nc] = idx; nc += 1; } cuts[..nc].sort_unstable();
        }
        let mut prev = 0; for &c in &cuts[..nc] { frags.push(&rt[prev..c]); prev = c; } frags.push(&rt[prev..]);
    }
    let k = frags.len(); if !(2..=7).contains(&k) { return false; }
    let (mut heads, mut tails, mut fdem, mut icost) = ([0usize; 7], [0usize; 7], [0i64; 7], [0.0f64; 7]);
    for c in 0..k {
        heads[c] = frags[c][0]; tails[c] = *frags[c].last().unwrap(); fdem[c] = frags[c].iter().map(|&x| demands[x]).sum();
        if fdem[c] > capacity { return false; } icost[c] = frags[c].windows(2).map(|w| edge_dist(coords, w[0], w[1], round_int)).sum();
    }
    let (full, mut sdem, mut dp, mut par) = ((1usize << k) - 1, [0i64; 128], [f64::INFINITY; 128 * 14], [0u8; 128 * 14]);
    for mask in 1..=full { let lsb = mask.trailing_zeros() as usize; sdem[mask] = sdem[mask ^ (1 << lsb)] + fdem[lsb]; }
    for c in 0..k { for o in 0..2 { dp[(1 << c) * 14 + c * 2 + o] = edge_dist(coords, 0, ep(&heads, &tails, c, o).0, round_int) + icost[c]; } }
    run_bitmask_dp(k, full, |m| sdem[m] <= capacity, |u, ou, v, ov| edge_dist(coords, ep(&heads, &tails, u, ou).1, ep(&heads, &tails, v, ov).0, round_int) + icost[v], &mut dp, &mut par);
    let (mut rcost, mut rend, mut part, mut psub) = ([f64::INFINITY; 128], [0u8; 128], [f64::INFINITY; 128], [0u8; 128]);
    for sub in 1..=full { if sdem[sub] <= capacity { for u in 0..k { if (sub & (1 << u)) != 0 { for o in 0..2 { let c = dp[sub * 14 + u * 2 + o] + edge_dist(coords, ep(&heads, &tails, u, o).1, 0, round_int); if c < rcost[sub] { rcost[sub] = c; rend[sub] = (u * 2 + o) as u8; } } } } } }
    part[0] = 0.0;
    for mask in 1..=full { let mut sub = mask; while sub > 0 { if rcost[sub].is_finite() { let c = part[mask ^ sub] + rcost[sub]; if c < part[mask] { part[mask] = c; psub[mask] = sub as u8; } } sub = (sub - 1) & mask; } }
    if part[full] + 1e-9 >= old_cost { return false; }
    let (mut new_r, mut rem) = (Vec::with_capacity(sel.len()), full);
    while rem > 0 {
        let mut sub = psub[rem] as usize; rem ^= sub; let (mut chain, mut cs) = (Vec::with_capacity(k), rend[sub] as usize);
        while sub > 0 { let (u, o) = (cs / 2, cs & 1); chain.push((u, o)); cs = par[sub * 14 + cs] as usize; sub ^= 1 << u; }
        chain.reverse(); let mut rt = Vec::new();
        for (u, o) in chain { let st = rt.len(); rt.extend_from_slice(frags[u]); if o == 1 { rt[st..].reverse(); } }
        new_r.push(rt);
    }
    if new_r.len() > sel.len() || total_overload(&new_r, demands, capacity) != 0 { return false; }
    let mut del = sel; del.sort_unstable_by(|a, b| b.cmp(a)); for ri in del { routes.swap_remove(ri); } routes.extend(new_r); true
}
pub fn recombine_cvrp_routes_dp(routes: &mut Vec<Vec<usize>>, coords: &[f64], demands: &[i64], capacity: i64, round_int: bool, rng: &mut FastRng) -> bool { recombine_cvrp_routes_dp_with_phi(routes, coords, demands, capacity, round_int, &[], rng) }
