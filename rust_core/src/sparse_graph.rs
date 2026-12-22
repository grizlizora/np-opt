//! True O(n log n) 2D KD-tree k-NN + Held-Karp 1-tree alpha-nearness + 2D wedge in CSR.

use crate::alpha_geom::{estimate_gromov_delta, held_karp_one_tree, tree_path_max};

pub struct SparseCsr {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub distances: Vec<f64>,
    pub alpha_weights: Vec<f64>,
    pub gromov_delta: f64,
}

#[inline]
pub fn edge_dist(coords: &[f64], i: usize, j: usize, round_int: bool) -> f64 {
    let d = (coords[2 * i] - coords[2 * j]).hypot(coords[2 * i + 1] - coords[2 * j + 1]);
    if round_int { (d + 0.5).floor() } else { d }
}

/// O(1) 2D signed-area wedge product u ^ v = ux*vy - uy*vx.
#[inline]
pub fn wedge2d(ux: f64, uy: f64, vx: f64, vy: f64) -> f64 {
    ux * vy - uy * vx
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn segments_cross_2d(
    ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64, dx: f64, dy: f64,
) -> bool {
    let o1 = wedge2d(bx - ax, by - ay, cx - ax, cy - ay);
    let o2 = wedge2d(bx - ax, by - ay, dx - ax, dy - ay);
    let o3 = wedge2d(dx - cx, dy - cy, ax - cx, ay - cy);
    let o4 = wedge2d(dx - cx, dy - cy, bx - cx, by - cy);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}

struct KdNode { point: usize, axis: usize, left: u32, right: u32 }
const NIL: u32 = u32::MAX;

fn build_kd_rec(nodes: &mut Vec<KdNode>, pts: &mut [usize], coords: &[f64], depth: usize) -> u32 {
    if pts.is_empty() { return NIL; }
    let (axis, mid) = (depth & 1, pts.len() / 2);
    pts.select_nth_unstable_by(mid, |&a, &b| coords[2 * a + axis].total_cmp(&coords[2 * b + axis]));
    let idx = nodes.len() as u32;
    nodes.push(KdNode { point: pts[mid], axis, left: NIL, right: NIL });
    let (left_sl, right_sl) = pts.split_at_mut(mid);
    let left = build_kd_rec(nodes, left_sl, coords, depth + 1);
    let right = build_kd_rec(nodes, &mut right_sl[1..], coords, depth + 1);
    nodes[idx as usize].left = left;
    nodes[idx as usize].right = right;
    idx
}

fn kd_knn_rec(
    nodes: &[KdNode], idx: u32, q: usize, coords: &[f64], k: usize, best: &mut Vec<(f64, usize)>,
) {
    if idx == NIL { return; }
    let nd = &nodes[idx as usize];
    let v = nd.point;
    if v != q {
        let dx = coords[2 * q] - coords[2 * v];
        let dy = coords[2 * q + 1] - coords[2 * v + 1];
        let d2 = dx * dx + dy * dy;
        if best.len() < k {
            let pos = best.partition_point(|x| x.0 < d2);
            best.insert(pos, (d2, v));
        } else if d2 < best[k - 1].0 {
            let pos = best.partition_point(|x| x.0 < d2);
            best.insert(pos, (d2, v));
            best.pop();
        }
    }
    let diff = coords[2 * q + nd.axis] - coords[2 * v + nd.axis];
    let (near, far) = if diff < 0.0 { (nd.left, nd.right) } else { (nd.right, nd.left) };
    kd_knn_rec(nodes, near, q, coords, k, best);
    if best.len() < k || diff * diff < best[k - 1].0 {
        kd_knn_rec(nodes, far, q, coords, k, best);
    }
}

fn build_kd_knn(coords: &[f64], n: usize, k: usize, round_int: bool) -> Vec<Vec<(usize, f64)>> {
    let mut nodes = Vec::with_capacity(n);
    let mut pts: Vec<usize> = (0..n).collect();
    let root = build_kd_rec(&mut nodes, &mut pts, coords, 0);
    let mut adj = vec![Vec::with_capacity(k); n];
    let mut best = Vec::with_capacity(k + 1);
    for (u, slot) in adj.iter_mut().enumerate().take(n) {
        best.clear();
        kd_knn_rec(&nodes, root, u, coords, k, &mut best);
        *slot = best.iter().map(|&(_, v)| (v, edge_dist(coords, u, v, round_int))).collect();
    }
    let orig_lens: Vec<usize> = adj.iter().map(|r| r.len()).collect();
    for (u, &len_u) in orig_lens.iter().enumerate() {
        for i in 0..len_u {
            let (v, d) = adj[u][i];
            if !adj[v].iter().any(|&(w, _)| w == u) { adj[v].push((u, d)); }
        }
    }
    adj
}

pub fn build_sparse_csr_graph(
    coords: &[f64], n: usize, k: usize, use_alpha_nearness: bool, round_int: bool,
) -> SparseCsr {
    let k_eff = k.clamp(2, n.saturating_sub(1).max(2));
    let adj = build_kd_knn(coords, n, k_eff, round_int);
    let (pi, parent, p_weight, depth, second0) = if use_alpha_nearness {
        held_karp_one_tree(coords, &adj, round_int)
    } else {
        (vec![0.0; n], vec![0; n], vec![0.0; n], vec![0; n], 0.0)
    };
    let (mut indptr, mut indices) = (Vec::with_capacity(n + 1), Vec::with_capacity(n * k_eff));
    let (mut distances, mut alpha_weights) = (Vec::with_capacity(n * k_eff), Vec::with_capacity(n * k_eff));
    indptr.push(0);
    for (u, row) in adj.iter().enumerate() {
        let mut scored: Vec<(f64, usize, f64)> = row
            .iter()
            .map(|&(v, d)| {
                let alpha = if use_alpha_nearness {
                    let beta = tree_path_max(u, v, &parent, &p_weight, &depth, second0);
                    ((d + pi[u] + pi[v]) - beta).max(0.0)
                } else {
                    d
                };
                (alpha, v, d)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.total_cmp(&b.2)));
        for (alpha, v, d) in scored { indices.push(v as u32); distances.push(d); alpha_weights.push(alpha); }
        indptr.push(indices.len() as u32);
    }
    SparseCsr { indptr, indices, distances, alpha_weights, gromov_delta: estimate_gromov_delta(coords, n, round_int) }
}
