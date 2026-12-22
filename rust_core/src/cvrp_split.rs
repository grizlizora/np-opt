//! Zero-allocation CVRP route evaluation, Bellman Split, polar sweep, and intra-route LS.

use crate::cvrp_scratch::CvrpScratch;
use crate::nogood::PaddedAtomicU64;
use crate::sparse_graph::edge_dist;

pub fn route_cost(route: &[usize], coords: &[f64], round_int: bool) -> f64 {
    if route.is_empty() { return 0.0; }
    let mut total = edge_dist(coords, 0, route[0], round_int);
    for w in route.windows(2) { total += edge_dist(coords, w[0], w[1], round_int); }
    total + edge_dist(coords, *route.last().unwrap(), 0, round_int)
}

pub fn total_cost(routes: &[Vec<usize>], coords: &[f64], round_int: bool) -> f64 {
    routes.iter().map(|r| route_cost(r, coords, round_int)).sum()
}

pub fn total_overload(routes: &[Vec<usize>], demands: &[i64], capacity: i64) -> i64 {
    routes.iter().map(|r| (r.iter().map(|&c| demands[c]).sum::<i64>() - capacity).max(0)).sum()
}

pub fn flatten_into(routes: &[Vec<usize>], out: &mut Vec<usize>) {
    out.clear();
    for r in routes { out.extend_from_slice(r); }
}

/// Optimal Bellman Split using pre-allocated scratch dp/pred buffers (zero inner allocs).
pub fn split_giant_tour(
    giant: &[usize], coords: &[f64], demands: &[i64], capacity: i64, round_int: bool,
    scratch: &mut CvrpScratch,
) -> Vec<Vec<usize>> {
    let m = giant.len();
    if scratch.dp.len() <= m { scratch.dp.resize(m + 1, f64::INFINITY); scratch.pred.resize(m + 1, 0); }
    scratch.dp[..=m].fill(f64::INFINITY);
    scratch.pred[..=m].fill(0);
    scratch.dp[0] = 0.0;
    for i in 0..m {
        let base_dp = scratch.dp[i];
        if base_dp.is_infinite() { continue; }
        let (mut load, mut dist) = (0i64, 0.0f64);
        for j in i..m {
            let cj = giant[j];
            load += demands[cj];
            if load > capacity && j > i { break; }
            dist = if j == i { edge_dist(coords, 0, cj, round_int) } else { dist + edge_dist(coords, giant[j - 1], cj, round_int) };
            let pen = if load > capacity { 1e6 * ((load - capacity) as f64) } else { 0.0 };
            let cand = base_dp + dist + edge_dist(coords, cj, 0, round_int) + pen;
            if cand < scratch.dp[j + 1] {
                scratch.dp[j + 1] = cand;
                scratch.pred[j + 1] = i;
            }
            if load > capacity { break; }
        }
    }
    let (mut routes, mut cur) = (Vec::with_capacity((m / 8).max(4)), m);
    while cur > 0 {
        let prev = scratch.pred[cur];
        routes.push(giant[prev..cur].to_vec());
        cur = prev;
    }
    routes.reverse();
    routes
}

pub fn polar_giant_tour(coords: &[f64], n_cust: usize, angle_offset: f64, reverse: bool) -> Vec<usize> {
    let (dx0, dy0) = (coords[0], coords[1]);
    let mut items: Vec<(f64, usize)> = (1..=n_cust)
        .map(|c| (((coords[2 * c + 1] - dy0).atan2(coords[2 * c] - dx0) + angle_offset).rem_euclid(std::f64::consts::TAU), c))
        .collect();
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    if reverse { items.reverse(); }
    items.into_iter().map(|(_, c)| c).collect()
}

/// Intra-route 2-opt + zero-alloc Or-opt(1) polish on a single route slice.
pub fn intra_route_opt(route: &mut [usize], coords: &[f64], round_int: bool, moves: &PaddedAtomicU64) {
    let len = route.len();
    if len < 3 { return; }
    for _pass in 0..32 {
        let mut improved = false;
        'two: for i in 0..len - 1 {
            let (a, b) = (if i == 0 { 0 } else { route[i - 1] }, route[i]);
            let d_ab = edge_dist(coords, a, b, round_int);
            for j in i + 1..len {
                let (c, d) = (route[j], if j + 1 == len { 0 } else { route[j + 1] });
                if edge_dist(coords, a, c, round_int) + edge_dist(coords, b, d, round_int) + 1e-9
                    < d_ab + edge_dist(coords, c, d, round_int)
                {
                    route[i..=j].reverse();
                    moves.fetch_add(1);
                    improved = true;
                    break 'two;
                }
            }
        }
        if !improved {
            'or1: for i in 0..len {
                let (u, u_p, u_n) = (route[i], if i == 0 { 0 } else { route[i - 1] }, if i + 1 == len { 0 } else { route[i + 1] });
                let rem = edge_dist(coords, u_p, u_n, round_int) - edge_dist(coords, u_p, u, round_int) - edge_dist(coords, u, u_n, round_int);
                for k in 0..=len {
                    if k == i || k == i + 1 { continue; }
                    let (p, q) = (if k == 0 { 0 } else { route[k - 1] }, if k == len { 0 } else { route[k] });
                    if rem + edge_dist(coords, p, u, round_int) + edge_dist(coords, u, q, round_int) - edge_dist(coords, p, q, round_int) < -1e-9 {
                        if k < i { route[k..=i].rotate_right(1); } else { route[i..k].rotate_left(1); }
                        moves.fetch_add(1);
                        improved = true;
                        break 'or1;
                    }
                }
            }
        }
        if !improved { break; }
    }
}
