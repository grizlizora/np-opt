//! TSP L2 distance cache, construction, DLB 2-opt + Or-opt(1,2,3), and double-bridge.

use crate::nogood::{FastRng, PaddedAtomicU64};
use crate::sparse_graph::edge_dist;

pub struct TspDist<'a> { pub coords: &'a [f64], pub mat: Option<Vec<f64>>, pub n: usize, pub round_int: bool }

impl<'a> TspDist<'a> {
    pub fn new(coords: &'a [f64], round_int: bool) -> Self {
        let n = coords.len() / 2;
        let mat = if n <= 4096 {
            let mut m = vec![0.0; n * n];
            for i in 0..n { for j in (i + 1)..n { let d = edge_dist(coords, i, j, round_int); m[i * n + j] = d; m[j * n + i] = d; } }
            Some(m)
        } else { None };
        Self { coords, mat, n, round_int }
    }

    #[inline(always)]
    pub fn d(&self, i: usize, j: usize) -> f64 {
        if let Some(ref m) = self.mat { m[i * self.n + j] } else { edge_dist(self.coords, i, j, self.round_int) }
    }
}

pub fn tour_cost(tour: &[usize], dist: &TspDist<'_>) -> f64 {
    let n = tour.len();
    (0..n).map(|i| dist.d(tour[i], tour[(i + 1) % n])).sum()
}

pub fn nearest_neighbor_tour(
    n: usize, start: usize, dist: &TspDist<'_>, indptr: &[u32], indices: &[u32], rng: &mut FastRng,
) -> Vec<usize> {
    let (mut visited, mut tour, mut cur) = (vec![false; n], Vec::with_capacity(n), start % n);
    visited[cur] = true; tour.push(cur);
    for _ in 1..n {
        let (mut best_v, mut best_d) = (usize::MAX, f64::INFINITY);
        for &raw_v in &indices[(indptr[cur] as usize)..(indptr[cur + 1] as usize)] {
            let v = raw_v as usize;
            if !visited[v] {
                let d = dist.d(cur, v) * (1.0 + 0.02 * rng.next_f64());
                if d < best_d { (best_d, best_v) = (d, v); }
            }
        }
        if best_v == usize::MAX {
            for (v, &vis) in visited.iter().enumerate() {
                if !vis { let d = dist.d(cur, v); if d < best_d { (best_d, best_v) = (d, v); } }
            }
        }
        visited[best_v] = true; tour.push(best_v); cur = best_v;
    }
    tour
}

#[allow(clippy::too_many_arguments)]
pub fn two_opt_dlb(
    tour: &mut [usize], dist: &TspDist<'_>, indptr: &[u32], indices: &[u32],
    use_dlb: bool, moves: &PaddedAtomicU64,
) {
    let n = tour.len();
    let (mut pos, mut dlb) = (vec![0usize; n], vec![false; n]);
    for (idx, &node) in tour.iter().enumerate() { pos[node] = idx; }
    for _pass in 0..64 {
        let mut improved = false;
        for i in 0..n {
            let u = tour[i];
            if use_dlb && dlb[u] { continue; }
            let (u_next, mut found) = (tour[(i + 1) % n], false);
            let d_u = dist.d(u, u_next);
            for &raw_v in &indices[(indptr[u] as usize)..(indptr[u + 1] as usize)] {
                let (v, j) = (raw_v as usize, pos[raw_v as usize]);
                if j == i || (j + 1) % n == i || (i + 1) % n == j { continue; }
                let v_next = tour[(j + 1) % n];
                if dist.d(u, v) + dist.d(u_next, v_next) + 1e-9 < d_u + dist.d(v, v_next) {
                    let (lo, hi) = if i < j { (i + 1, j) } else { (j + 1, i) };
                    tour[lo..=hi].reverse();
                    for idx in lo..=hi { pos[tour[idx]] = idx; }
                    for &nd in &[u, u_next, v, v_next] { dlb[nd] = false; }
                    moves.fetch_add(1); improved = true; found = true; break;
                }
            }
            if !found {
                let max_seg = if n >= 6 { 3 } else { 1 };
                'or_opt: for seg_len in 1..=max_seg {
                    if i + seg_len > n { break; }
                    let (s0, sk) = (tour[i], tour[i + seg_len - 1]);
                    let (u_prev, u_aft) = (tour[(i + n - 1) % n], tour[(i + seg_len) % n]);
                    let rem = dist.d(u_prev, u_aft) - dist.d(u_prev, s0) - dist.d(sk, u_aft);
                    for &raw_v in &indices[(indptr[s0] as usize)..(indptr[s0 + 1] as usize)] {
                        let (v, j) = (raw_v as usize, pos[raw_v as usize]);
                        let rel = (j + n - i) % n;
                        if rel < seg_len || rel == n - 1 { continue; }
                        let v_next = tour[(j + 1) % n];
                        let dv = dist.d(v, v_next);
                        let ins_f = dist.d(v, s0) + dist.d(sk, v_next) - dv;
                        let ins_r = if seg_len > 1 { dist.d(v, sk) + dist.d(s0, v_next) - dv } else { f64::INFINITY };
                        let (ins, rev) = if ins_r < ins_f { (ins_r, true) } else { (ins_f, false) };
                        if rem + ins < -1e-9 {
                            if rev { tour[i..i + seg_len].reverse(); }
                            let (lo, hi) = if i < j {
                                tour[i..=j].rotate_left(seg_len); (i, j)
                            } else {
                                tour[j + 1..i + seg_len].rotate_right(seg_len); (j + 1, i + seg_len - 1)
                            };
                            for idx in lo..=hi { pos[tour[idx]] = idx; }
                            for &nd in &[u_prev, s0, sk, u_aft, v, v_next] { dlb[nd] = false; }
                            moves.fetch_add(1); improved = true; found = true; break 'or_opt;
                        }
                    }
                }
            }
            if !found && use_dlb { dlb[u] = true; }
        }
        if !improved { break; }
    }
}

pub fn double_bridge(tour: &[usize], rng: &mut FastRng) -> Vec<usize> {
    let n = tour.len();
    if n < 8 { return tour.to_vec(); }
    let mut cuts = [1 + rng.next_usize(n - 3), 1 + rng.next_usize(n - 3), 1 + rng.next_usize(n - 3)];
    cuts.sort_unstable();
    let (a, b) = (cuts[0], cuts[1].max(cuts[0] + 1).min(n - 2));
    let c = cuts[2].max(b + 1).min(n - 1);
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&tour[..a]); out.extend_from_slice(&tour[c..]);
    out.extend_from_slice(&tour[b..c]); out.extend_from_slice(&tour[a..b]);
    out
}
