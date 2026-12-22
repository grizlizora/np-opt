//! True 2-pass alternating AB-cycle EAX (Edge-Assembly Crossover) + greedy subtour patch.

use crate::nogood::FastRng;
use crate::sparse_graph::edge_dist;

fn tour_adj(tour: &[usize]) -> Vec<[usize; 2]> {
    let n = tour.len();
    let mut adj = vec![[0usize; 2]; n];
    for i in 0..n {
        adj[tour[i]] = [tour[(i + n - 1) % n], tour[(i + 1) % n]];
    }
    adj
}

#[inline]
fn has_edge(adj: &[[usize; 2]], u: usize, v: usize) -> bool {
    adj[u][0] == v || adj[u][1] == v
}

fn extract_cycles(adj: &[[usize; 2]]) -> Vec<Vec<usize>> {
    let (n, mut visited, mut cycles) = (adj.len(), vec![false; adj.len()], Vec::new());
    for start in 0..n {
        if visited[start] { continue; }
        let (mut cyc, mut cur, mut prev) = (Vec::new(), start, usize::MAX);
        loop {
            visited[cur] = true;
            cyc.push(cur);
            let nxt = if adj[cur][0] != prev { adj[cur][0] } else { adj[cur][1] };
            if nxt == start || visited[nxt] { break; }
            prev = cur;
            cur = nxt;
        }
        cycles.push(cyc);
    }
    cycles
}

fn patch_subtours(mut active: Vec<Vec<usize>>, coords: &[f64], round_int: bool) -> Vec<usize> {
    while active.len() > 1 {
        active.sort_by_key(|c| c.len());
        let small = active.remove(0);
        let (mut best_g, mut bt, mut bsi, mut btj, mut brev) = (f64::INFINITY, 0, 0, 0, false);
        for (ti, target) in active.iter().enumerate() {
            let step_t = (target.len() / 28).max(1);
            for si in 0..small.len() {
                let (u1, v1) = (small[si], small[(si + 1) % small.len()]);
                let d1 = edge_dist(coords, u1, v1, round_int);
                let mut tj = 0;
                while tj < target.len() {
                    let (u2, v2) = (target[tj], target[(tj + 1) % target.len()]);
                    let base = d1 + edge_dist(coords, u2, v2, round_int);
                    let g_dir = edge_dist(coords, u1, v2, round_int)
                        + edge_dist(coords, u2, v1, round_int) - base;
                    if g_dir < best_g { (best_g, bt, bsi, btj, brev) = (g_dir, ti, si, tj, false); }
                    let g_rev = edge_dist(coords, u1, u2, round_int)
                        + edge_dist(coords, v1, v2, round_int) - base;
                    if g_rev < best_g { (best_g, bt, bsi, btj, brev) = (g_rev, ti, si, tj, true); }
                    tj += step_t;
                }
            }
        }
        let rotated: Vec<usize> = (0..small.len())
            .map(|k| small[if !brev { (bsi + 1 + k) % small.len() } else { (bsi + small.len() - k) % small.len() }])
            .collect();
        active[bt].splice((btj + 1)..(btj + 1), rotated);
    }
    active.pop().unwrap_or_default()
}

/// True 2-pass EAX: trace closed alternating AB-cycle in E_A \triangle E_B,
/// Pass 1 removes all A-edges, Pass 2 inserts all B-edges, then patches subtours.
pub fn eax_crossover(
    parent_a: &[usize], parent_b: &[usize], coords: &[f64], round_int: bool, rng: &mut FastRng,
) -> Vec<usize> {
    let n = parent_a.len();
    if n < 6 || parent_b.len() != n { return parent_a.to_vec(); }
    let (adj_a, adj_b) = (tour_adj(parent_a), tour_adj(parent_b));
    let mut rem_a: Vec<Vec<usize>> = (0..n)
        .map(|u| adj_a[u].iter().copied().filter(|&v| !has_edge(&adj_b, u, v)).collect()).collect();
    let mut rem_b: Vec<Vec<usize>> = (0..n)
        .map(|u| adj_b[u].iter().copied().filter(|&v| !has_edge(&adj_a, u, v)).collect()).collect();
    let diff: Vec<usize> = (0..n).filter(|&u| !rem_a[u].is_empty() && !rem_b[u].is_empty()).collect();
    if diff.len() < 4 { return parent_a.to_vec(); }

    let start = diff[rng.next_usize(diff.len())];
    let (mut path, mut take_a, mut cur) = (vec![start], true, start);
    for _ in 0..(2 * n) {
        let pool = if take_a { &mut rem_a } else { &mut rem_b };
        if pool[cur].is_empty() { break; }
        let pick = rng.next_usize(pool[cur].len());
        let nxt = pool[cur].swap_remove(pick);
        if let Some(p) = pool[nxt].iter().position(|&x| x == cur) { pool[nxt].swap_remove(p); }
        path.push(nxt);
        cur = nxt;
        take_a = !take_a;
        if cur == start && path.len() >= 5 && path.len() % 2 == 1 { break; }
    }
    if cur != start || path.len() < 5 || path.len() % 2 == 0 { return parent_a.to_vec(); }

    let mut child_adj = adj_a;
    // Pass 1: remove every A-edge (path[2k], path[2k + 1]) on both endpoints
    for idx in (0..path.len() - 1).step_by(2) {
        let (u, v) = (path[idx], path[idx + 1]);
        if child_adj[u][0] == v { child_adj[u][0] = usize::MAX; }
        else if child_adj[u][1] == v { child_adj[u][1] = usize::MAX; }
        if child_adj[v][0] == u { child_adj[v][0] = usize::MAX; }
        else if child_adj[v][1] == u { child_adj[v][1] = usize::MAX; }
    }
    // Pass 2: insert every B-edge (path[2k + 1], path[2k + 2]) into freed slots
    for idx in (1..path.len() - 1).step_by(2) {
        let (v, w) = (path[idx], path[idx + 1]);
        if child_adj[v][0] == usize::MAX { child_adj[v][0] = w; }
        else if child_adj[v][1] == usize::MAX { child_adj[v][1] = w; }
        if child_adj[w][0] == usize::MAX { child_adj[w][0] = v; }
        else if child_adj[w][1] == usize::MAX { child_adj[w][1] = v; }
    }
    if child_adj.iter().any(|&[a, b]| a == usize::MAX || b == usize::MAX || a == b) {
        return parent_a.to_vec();
    }
    let repaired = patch_subtours(extract_cycles(&child_adj), coords, round_int);
    if repaired.len() == n { repaired } else { parent_a.to_vec() }
}
