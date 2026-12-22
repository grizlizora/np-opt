//! Edge-Preserving Multi-Route CVRP Crossover (shared + alternating elite edge chains).

use crate::cvrp_scratch::CvrpScratch;
use crate::nogood::FastRng;
use crate::sparse_graph::edge_dist;

fn uf_find(par: &mut [usize], mut x: usize) -> usize {
    while par[x] != x { par[x] = par[par[x]]; x = par[x]; }
    x
}

fn add_edge(u: usize, v: usize, adj: &mut [[usize; 2]], deg: &mut [u8], par: &mut [usize]) -> bool {
    if u == v || deg[u] >= 2 || deg[v] >= 2 { return false; }
    let (ru, rv) = (uf_find(par, u), uf_find(par, v));
    if ru == rv { return false; }
    adj[u][deg[u] as usize] = v; adj[v][deg[v] as usize] = u;
    deg[u] += 1; deg[v] += 1; par[ru] = rv;
    true
}

fn parent_edges(routes: &[Vec<usize>]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for r in routes {
        for w in r.windows(2) { out.push(if w[0] < w[1] { (w[0], w[1]) } else { (w[1], w[0]) }); }
    }
    out.sort_unstable(); out.dedup(); out
}

/// Extract shared + alternating elite customer edges from two CVRP parents into `scratch.child_giant`.
pub fn cvrp_edge_crossover_scratch(
    pa: &[Vec<usize>], pb: &[Vec<usize>], coords: &[f64], n_nodes: usize,
    rng: &mut FastRng, scratch: &mut CvrpScratch,
) {
    let n_cust = n_nodes.saturating_sub(1);
    scratch.child_giant.clear();
    if n_cust < 4 { for c in 1..=n_cust { scratch.child_giant.push(c); } return; }
    let (ea, eb) = (parent_edges(pa), parent_edges(pb));
    let (mut adj, mut deg, mut par) = (vec![[0usize; 2]; n_nodes], vec![0u8; n_nodes], (0..n_nodes).collect::<Vec<_>>());

    let (mut ia, mut ib) = (0usize, 0usize);
    let (mut only_a, mut only_b) = (Vec::with_capacity(ea.len()), Vec::with_capacity(eb.len()));
    while ia < ea.len() && ib < eb.len() {
        match ea[ia].cmp(&eb[ib]) {
            std::cmp::Ordering::Equal => { add_edge(ea[ia].0, ea[ia].1, &mut adj, &mut deg, &mut par); ia += 1; ib += 1; }
            std::cmp::Ordering::Less => { only_a.push(ea[ia]); ia += 1; }
            std::cmp::Ordering::Greater => { only_b.push(eb[ib]); ib += 1; }
        }
    }
    only_a.extend_from_slice(&ea[ia..]); only_b.extend_from_slice(&eb[ib..]);
    for slice in [&mut only_a, &mut only_b] {
        for i in (1..slice.len()).rev() { let j = rng.next_usize(i + 1); slice.swap(i, j); }
    }
    for k in 0..only_a.len().max(only_b.len()) {
        if k < only_a.len() { add_edge(only_a[k].0, only_a[k].1, &mut adj, &mut deg, &mut par); }
        if k < only_b.len() { add_edge(only_b[k].0, only_b[k].1, &mut adj, &mut deg, &mut par); }
    }

    let stamp = scratch.next_ox_stamp();
    let mut chains: Vec<(f64, Vec<usize>)> = Vec::new();
    let (x0, y0) = (coords[0], coords[1]);
    for start in 1..=n_cust {
        if scratch.used_ox[start] == stamp || deg[start] > 1 { continue; }
        let mut chain = Vec::new();
        let (mut prev, mut cur) = (0usize, start);
        while cur != 0 && scratch.used_ox[cur] != stamp {
            scratch.used_ox[cur] = stamp; chain.push(cur);
            let mut nxt = 0usize;
            for &nb in adj[cur].iter().take(deg[cur] as usize) {
                if nb != prev && scratch.used_ox[nb] != stamp { nxt = nb; break; }
            }
            prev = cur; cur = nxt;
        }
        let inv = 1.0 / (chain.len() as f64);
        let cx: f64 = chain.iter().map(|&c| coords[2 * c]).sum::<f64>() * inv;
        let cy: f64 = chain.iter().map(|&c| coords[2 * c + 1]).sum::<f64>() * inv;
        chains.push(((cy - y0).atan2(cx - x0) + 0.08 * rng.next_f64(), chain));
    }
    chains.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut last = 0usize;
    for (_, ch) in chains {
        if ch.len() == 1 {
            scratch.child_giant.push(ch[0]); last = ch[0];
        } else if edge_dist(coords, last, ch[0], false) <= edge_dist(coords, last, *ch.last().unwrap(), false) {
            scratch.child_giant.extend_from_slice(&ch); last = *ch.last().unwrap();
        } else {
            for &c in ch.iter().rev() { scratch.child_giant.push(c); } last = ch[0];
        }
    }
}
