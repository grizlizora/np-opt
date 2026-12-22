//! Symmetric-edge Sparse PCG Physarum on CSR with scale-free median-edge normalization.

use crate::nogood::FastRng;
use std::collections::HashMap;

fn build_symmetric_edges(
    n: usize, indptr: &[u32], indices: &[u32], distances: &[f64],
) -> (Vec<(usize, usize, f64)>, Vec<usize>) {
    let mut edge_id: HashMap<(usize, usize), usize> = HashMap::with_capacity(distances.len());
    let (mut edges, mut csr_to_sym) = (Vec::with_capacity(distances.len()), vec![0usize; distances.len()]);
    for u in 0..n {
        for idx in (indptr[u] as usize)..(indptr[u + 1] as usize) {
            let v = indices[idx] as usize;
            let key = if u <= v { (u, v) } else { (v, u) };
            csr_to_sym[idx] = *edge_id.entry(key).or_insert_with(|| {
                edges.push((key.0, key.1, distances[idx]));
                edges.len() - 1
            });
        }
    }
    (edges, csr_to_sym)
}

fn median_edge_len(edges: &[(usize, usize, f64)]) -> f64 {
    let step = (edges.len() / 256).max(1);
    let mut samp: Vec<f64> = edges.iter().step_by(step).map(|e| e.2).filter(|&d| d > 0.0).collect();
    if samp.is_empty() { return 1.0; }
    let mid = samp.len() / 2;
    samp.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    samp[mid].max(1e-9)
}

fn pcg_sym_laplacian(
    n: usize, edges: &[(usize, usize, f64)], weights: &[f64], rhs: &[f64], iters: usize,
) -> Vec<f64> {
    let mut diag = vec![1e-6f64; n];
    for (eid, &(u, v, _)) in edges.iter().enumerate() { let w = weights[eid]; diag[u] += w; diag[v] += w; }
    let matvec = |x: &[f64], out: &mut [f64]| {
        for i in 0..n { out[i] = 1e-6 * x[i]; }
        for (eid, &(u, v, _)) in edges.iter().enumerate() {
            let flow = weights[eid] * (x[u] - x[v]); out[u] += flow; out[v] -= flow;
        }
    };
    let (mut x, mut r, mut ap) = (vec![0.0f64; n], rhs.to_vec(), vec![0.0f64; n]);
    let mut z: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
    for _ in 0..iters {
        if rz.abs() < 1e-10 { break; }
        matvec(&p, &mut ap);
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if pap.abs() < 1e-14 { break; }
        let (alpha, mut rz_new) = (rz / pap, 0.0);
        for i in 0..n { x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; z[i] = r[i] / diag[i]; rz_new += r[i] * z[i]; }
        let beta = rz_new / rz;
        for i in 0..n { p[i] = z[i] + beta * p[i]; }
        rz = rz_new;
    }
    x
}

fn top_edge_mask(indptr: &[u32], csr_cond: &[f64], top_m: usize) -> Vec<usize> {
    let (n, mut sel, mut row) = (indptr.len().saturating_sub(1), Vec::with_capacity(indptr.len() * top_m), Vec::new());
    for u in 0..n {
        let (s, e) = (indptr[u] as usize, indptr[u + 1] as usize);
        if top_m <= 8 {
            let mut top = [(f64::NEG_INFINITY, usize::MAX); 8];
            for (idx, &c) in csr_cond[s..e].iter().enumerate() {
                if c > top[top_m - 1].0 { top[top_m - 1] = (c, s + idx); for j in (1..top_m).rev() { if top[j].0 > top[j - 1].0 { top.swap(j, j - 1); } else { break; } } }
            }
            for &(_, idx) in top.iter().take(top_m) { if idx != usize::MAX { sel.push(idx); } }
        } else {
            row.clear(); row.extend((s..e).map(|idx| (csr_cond[idx], idx)));
            if row.len() > top_m { row.select_nth_unstable_by(top_m - 1, |a, b| b.0.total_cmp(&a.0)); }
            sel.extend(row.iter().take(top_m).map(|&(_, idx)| idx));
        }
    }
    sel.sort_unstable(); sel
}

fn jaccard_sorted(a: &[usize], b: &[usize]) -> f64 {
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => { inter += 1; i += 1; j += 1; }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 { 1.0 } else { (inter as f64) / (union as f64) }
}

/// Run scale-free symmetric Sparse PCG Physarum on CSR with multi-pair demand-weighted flows.
#[allow(clippy::too_many_arguments)]
pub fn run_physarum_on_csr(
    indptr: &[u32], indices: &[u32], distances: &[f64], n_nodes: usize,
    demands: Option<&[i64]>, max_iters: usize, dt: f64, jaccard_tol: f64, seed: u64,
) -> (Vec<f64>, usize, f64) {
    let (edges, csr_to_sym) = build_symmetric_edges(n_nodes, indptr, indices, distances);
    let inv_med = 1.0 / median_edge_len(&edges);
    let mut cond: Vec<f64> = edges.iter().map(|&(_, _, d)| 1.0 / (d * inv_med + 1.0)).collect();
    let mut weights = vec![0.0f64; edges.len()];
    let mut csr_cond: Vec<f64> = csr_to_sym.iter().map(|&eid| cond[eid]).collect();
    let (mut rng, mut rhs) = (FastRng::new(seed), vec![0.0f64; n_nodes]);
    let (mut prev_top, mut last_jaccard, mut done) = (top_edge_mask(indptr, &csr_cond, 4), 0.0, 0usize);
    for iter in 0..max_iters.max(1) {
        for (eid, &(_, _, d)) in edges.iter().enumerate() { weights[eid] = cond[eid] / (d * inv_med + 1e-3); }
        rhs.fill(0.0);
        if iter % 2 == 0 {
            let mut total_w = 0.0;
            for i in 1..n_nodes { let w = demands.map(|dm| (dm[i].max(1)) as f64).unwrap_or(1.0); rhs[i] = -w; total_w += w; }
            rhs[0] = total_w;
            let inv = 1.0 / total_w.max(1.0); for x in &mut rhs { *x *= inv; }
        } else {
            for _ in 0..4 {
                let s = rng.next_usize(n_nodes);
                let t = (s + 1 + rng.next_usize(n_nodes.saturating_sub(1).max(1))) % n_nodes;
                rhs[s] += 0.25; rhs[t] -= 0.25;
            }
        }
        let pot = pcg_sym_laplacian(n_nodes, &edges, &weights, &rhs, 24);
        for (eid, &(u, v, _)) in edges.iter().enumerate() {
            cond[eid] = (cond[eid] + dt * ((weights[eid] * (pot[u] - pot[v])).abs() - cond[eid])).clamp(1e-4, 1e3);
        }
        for (idx, &eid) in csr_to_sym.iter().enumerate() { csr_cond[idx] = cond[eid]; }
        done = iter + 1;
        let cur_top = top_edge_mask(indptr, &csr_cond, 4);
        last_jaccard = jaccard_sorted(&prev_top, &cur_top); prev_top = cur_top;
        if done >= 3 && last_jaccard >= jaccard_tol { break; }
    }
    (csr_cond, done, last_jaccard)
}
