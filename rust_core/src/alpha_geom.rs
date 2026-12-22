//! Binary-heap Held-Karp 1-tree alpha-nearness O(nk log n) & sampled Gromov delta.

use crate::nogood::FastRng;
use crate::sparse_graph::edge_dist;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

#[derive(Clone, Copy)]
struct OrdF64(f64);
impl PartialEq for OrdF64 { fn eq(&self, o: &Self) -> bool { self.0.to_bits() == o.0.to_bits() } }
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for OrdF64 { fn cmp(&self, o: &Self) -> Ordering { self.0.total_cmp(&o.0) } }

/// Build MST on nodes 1..n using BinaryHeap Prim + connect node 0 via 2 shortest edges (1-tree).
fn one_tree_prim(
    coords: &[f64], adj: &[Vec<(usize, f64)>], pi: &[f64], round_int: bool,
) -> (Vec<usize>, Vec<f64>, Vec<i32>, f64) {
    let n = adj.len();
    let (mut in_tree, mut parent, mut p_weight) = (vec![false; n], vec![1usize; n], vec![0.0f64; n]);
    let mut deg = vec![0i32; n];
    let mut heap: BinaryHeap<Reverse<(OrdF64, usize, usize)>> = BinaryHeap::new();
    in_tree[0] = true; // Node 0 added at end with 2 shortest edges
    let mut visited = 1usize;
    if n > 1 {
        in_tree[1] = true;
        visited = 2;
        for &(v, d) in &adj[1] {
            if v != 0 { heap.push(Reverse((OrdF64(d + pi[1] + pi[v]), v, 1))); }
        }
    }
    while visited < n {
        let mut chosen = None;
        while let Some(Reverse((OrdF64(w), v, u))) = heap.pop() {
            if !in_tree[v] { chosen = Some((w, v, u)); break; }
        }
        let (w, v, u) = match chosen {
            Some(x) => x,
            None => {
                let mut best = (f64::INFINITY, usize::MAX, 1usize);
                for cand in 1..n {
                    if !in_tree[cand] {
                        let d = edge_dist(coords, 1, cand, round_int) + pi[1] + pi[cand];
                        if d < best.0 { best = (d, cand, 1); }
                    }
                }
                if best.1 == usize::MAX { break; }
                best
            }
        };
        in_tree[v] = true;
        parent[v] = u;
        p_weight[v] = w;
        deg[u] += 1;
        deg[v] += 1;
        visited += 1;
        for &(nb, d) in &adj[v] {
            if !in_tree[nb] { heap.push(Reverse((OrdF64(d + pi[v] + pi[nb]), nb, v))); }
        }
    }
    // Connect depot 0 via its 2 shortest reduced-cost edges (true Held-Karp 1-tree)
    let mut d0: Vec<(f64, usize)> = adj[0].iter().map(|&(v, d)| (d + pi[0] + pi[v], v)).collect();
    if d0.len() < 2 {
        d0 = (1..n).map(|v| (edge_dist(coords, 0, v, round_int) + pi[0] + pi[v], v)).collect();
    }
    d0.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut second_edge0 = 0.0f64;
    for &(w, v) in d0.iter().take(2) {
        deg[0] += 1;
        deg[v] += 1;
        second_edge0 = w;
    }
    (parent, p_weight, deg, second_edge0)
}

/// Held-Karp subgradient ascent returning (pi, parent, p_weight, depth, second_edge0).
pub fn held_karp_one_tree(
    coords: &[f64], adj: &[Vec<(usize, f64)>], round_int: bool,
) -> (Vec<f64>, Vec<usize>, Vec<f64>, Vec<usize>, f64) {
    let n = adj.len();
    let mut pi = vec![0.0f64; n];
    if n <= 3 { return (pi, vec![0; n], vec![0.0; n], vec![0; n], 0.0); }
    let avg_d = adj.iter().filter_map(|r| r.first().map(|x| x.1)).sum::<f64>() / (n as f64).max(1.0);
    let mut step = 0.20 * avg_d.max(1e-3);
    let (mut parent, mut p_weight, mut second0) = (vec![1usize; n], vec![0.0f64; n], 0.0);
    for iter in 0..12 {
        let (p, pw, deg, s0) = one_tree_prim(coords, adj, &pi, round_int);
        (parent, p_weight, second0) = (p, pw, s0);
        if iter + 1 < 12 {
            for i in 0..n { pi[i] += step * ((deg[i] - 2) as f64); }
            step *= 0.80;
        }
    }
    let mut depth = vec![0usize; n];
    for (v, slot) in depth.iter_mut().enumerate().take(n).skip(2) {
        let (mut cur, mut d) = (v, 0usize);
        while cur != 1 && d < n { cur = parent[cur]; d += 1; }
        *slot = d;
    }
    (pi, parent, p_weight, depth, second0)
}

/// Exact Helsgaun beta(u, v) = max edge weight on MST path between u and v.
pub fn tree_path_max(
    mut u: usize, mut v: usize, parent: &[usize], p_weight: &[f64], depth: &[usize], second0: f64,
) -> f64 {
    if u == 0 || v == 0 { return second0; }
    let (mut mx, mut guard) = (f64::NEG_INFINITY, parent.len());
    while depth[u] > depth[v] && guard > 0 { mx = mx.max(p_weight[u]); u = parent[u]; guard -= 1; }
    while depth[v] > depth[u] && guard > 0 { mx = mx.max(p_weight[v]); v = parent[v]; guard -= 1; }
    while u != v && guard > 0 { mx = mx.max(p_weight[u]).max(p_weight[v]); u = parent[u]; v = parent[v]; guard -= 1; }
    if mx.is_finite() { mx } else { 0.0 }
}

/// Fast sampled Gromov delta-hyperbolicity normalized by sampled diameter.
pub fn estimate_gromov_delta(coords: &[f64], n: usize, round_int: bool) -> f64 {
    if n < 4 { return 0.0; }
    let mut rng = FastRng::new(0x517C_C1B7_2722_0A95);
    let (mut max_delta, mut diam) = (0.0f64, 1e-9f64);
    for _ in 0..64.min(n * 2) {
        let (a, b, c, d) = (rng.next_usize(n), rng.next_usize(n), rng.next_usize(n), rng.next_usize(n));
        let mut arr = [
            edge_dist(coords, a, b, round_int) + edge_dist(coords, c, d, round_int),
            edge_dist(coords, a, c, round_int) + edge_dist(coords, b, d, round_int),
            edge_dist(coords, a, d, round_int) + edge_dist(coords, b, c, round_int),
        ];
        arr.sort_by(|x, y| x.total_cmp(y));
        max_delta = max_delta.max(0.5 * (arr[2] - arr[1]));
        diam = diam.max(edge_dist(coords, a, b, round_int));
    }
    max_delta / diam
}
