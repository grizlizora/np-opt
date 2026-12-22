//! Zero-allocation route-local granular CVRP LS with stamp DLB, SWAP* & strict deadline.

use crate::cvrp_scratch::CvrpScratch;
use crate::cvrp_split::intra_route_opt;
use crate::cvrp_swapstar::swap_star_pass;
use crate::nogood::PaddedAtomicU64;
use crate::sparse_graph::edge_dist;
use std::time::Instant;

#[inline]
fn pen(load: i64, capacity: i64, penalty: f64) -> f64 {
    if load > capacity { penalty * ((load - capacity) as f64) } else { 0.0 }
}

fn update_route_meta(ri: usize, routes: &[Vec<usize>], demands: &[i64], scratch: &mut CvrpScratch) {
    scratch.prefs[ri].clear(); scratch.prefs[ri].push(0);
    let mut acc = 0i64;
    for (pi, &c) in routes[ri].iter().enumerate() { acc += demands[c]; scratch.prefs[ri].push(acc); scratch.loc[c] = (ri, pi); }
}

#[allow(clippy::too_many_arguments)]
pub fn local_search_cvrp(
    routes: &mut Vec<Vec<usize>>, coords: &[f64], demands: &[i64], capacity: i64,
    indptr: &[u32], indices: &[u32], round_int: bool, use_dlb: bool,
    penalty: f64, use_swap_star: bool, moves: &PaddedAtomicU64,
    scratch: &mut CvrpScratch, deadline: Instant,
) {
    let n_nodes = demands.len();
    scratch.ensure_route_slots(routes.len());
    let mut dlb_tag = scratch.next_dlb_stamp();
    let mut mod_routes = vec![false; routes.len()];
    for ri in 0..routes.len() { update_route_meta(ri, routes, demands, scratch); }

    for _pass in 0..16 {
        if Instant::now() >= deadline { break; }
        let mut improved = false;
        for u in 1..n_nodes {
            if use_dlb && scratch.dlb[u] == dlb_tag { continue; }
            if (u & 63) == 0 && Instant::now() >= deadline { break; }
            let (ru, pu) = scratch.loc[u];
            if ru >= routes.len() || pu >= routes[ru].len() || routes[ru][pu] != u { continue; }
            let lu = *scratch.prefs[ru].last().unwrap_or(&0);
            let u_prev = if pu == 0 { 0 } else { routes[ru][pu - 1] };
            let u_next = if pu + 1 == routes[ru].len() { 0 } else { routes[ru][pu + 1] };
            let u2_next = if pu + 2 < routes[ru].len() { routes[ru][pu + 2] } else { 0 };
            let rem_u = edge_dist(coords, u_prev, u_next, round_int)
                - edge_dist(coords, u_prev, u, round_int) - edge_dist(coords, u, u_next, round_int);
            let mut moved_pair: Option<(usize, usize, [usize; 7])> = None;

            for &raw_v in &indices[(indptr[u] as usize)..(indptr[u + 1] as usize)] {
                let v = raw_v as usize;
                if v == 0 || v == u { continue; }
                let (rv, pv) = scratch.loc[v];
                if rv == ru || rv >= routes.len() || pv >= routes[rv].len() || routes[rv][pv] != v { continue; }
                let lv = *scratch.prefs[rv].last().unwrap_or(&0);
                let v_prev = if pv == 0 { 0 } else { routes[rv][pv - 1] };
                let v_next = if pv + 1 == routes[rv].len() { 0 } else { routes[rv][pv + 1] };
                let base_p = pen(lu, capacity, penalty) + pen(lv, capacity, penalty);
                let nbrs = [u_prev, u, u_next, u2_next, v_prev, v, v_next];

                // 1) Relocate(1) (both after v, and before v when pv == 0)
                let dp1 = pen(lu - demands[u], capacity, penalty) + pen(lv + demands[u], capacity, penalty) - base_p;
                let d1_aft = rem_u + edge_dist(coords, v, u, round_int) + edge_dist(coords, u, v_next, round_int) - edge_dist(coords, v, v_next, round_int) + dp1;
                let d1_bef = if pv == 0 { rem_u + edge_dist(coords, 0, u, round_int) + edge_dist(coords, u, v, round_int) - edge_dist(coords, 0, v, round_int) + dp1 } else { f64::INFINITY };
                if d1_bef < d1_aft && d1_bef < -1e-9 { routes[ru].remove(pu); routes[rv].insert(0, u); moved_pair = Some((ru, rv, nbrs)); break; }
                if d1_aft < -1e-9 { routes[ru].remove(pu); routes[rv].insert(pv + 1, u); moved_pair = Some((ru, rv, nbrs)); break; }
                // 2) Relocate(2) (both after v, and before v when pv == 0)
                if u_next != 0 {
                    let d_pair = demands[u] + demands[u_next];
                    let dp2 = pen(lu - d_pair, capacity, penalty) + pen(lv + d_pair, capacity, penalty) - base_p;
                    let rem2 = edge_dist(coords, u_prev, u2_next, round_int) - edge_dist(coords, u_prev, u, round_int) - edge_dist(coords, u_next, u2_next, round_int);
                    let ins2_aft = edge_dist(coords, v, u, round_int) + edge_dist(coords, u_next, v_next, round_int) - edge_dist(coords, v, v_next, round_int);
                    let ins2_bef = if pv == 0 { edge_dist(coords, 0, u, round_int) + edge_dist(coords, u_next, v, round_int) - edge_dist(coords, 0, v, round_int) } else { f64::INFINITY };
                    if ins2_bef < ins2_aft && rem2 + ins2_bef + dp2 < -1e-9 { routes[ru].drain(pu..=pu + 1); routes[rv].splice(0..0, [u, u_next]); moved_pair = Some((ru, rv, nbrs)); break; }
                    if rem2 + ins2_aft + dp2 < -1e-9 { routes[ru].drain(pu..=pu + 1); routes[rv].splice((pv + 1)..(pv + 1), [u, u_next]); moved_pair = Some((ru, rv, nbrs)); break; }
                }
                // 3) Swap(1, 1)
                let dp3 = pen(lu - demands[u] + demands[v], capacity, penalty)
                    + pen(lv - demands[v] + demands[u], capacity, penalty) - base_p;
                let old3 = edge_dist(coords, u_prev, u, round_int) + edge_dist(coords, u, u_next, round_int)
                    + edge_dist(coords, v_prev, v, round_int) + edge_dist(coords, v, v_next, round_int);
                let new3 = edge_dist(coords, u_prev, v, round_int) + edge_dist(coords, v, u_next, round_int)
                    + edge_dist(coords, v_prev, u, round_int) + edge_dist(coords, u, v_next, round_int);
                if new3 - old3 + dp3 < -1e-9 {
                    routes[ru][pu] = v; routes[rv][pv] = u; moved_pair = Some((ru, rv, nbrs)); break;
                }
                // 4) 2-opt* inter-route straight & reversed-tail swap via O(1) prefix-sum loads
                let (pu_ld, pv_ld) = (scratch.prefs[ru][pu + 1], scratch.prefs[rv][pv + 1]);
                let old4 = edge_dist(coords, u, u_next, round_int) + edge_dist(coords, v, v_next, round_int);
                let d4_s = edge_dist(coords, u, v_next, round_int) + edge_dist(coords, v, u_next, round_int) - old4
                    + pen(pu_ld + (lv - pv_ld), capacity, penalty) + pen(pv_ld + (lu - pu_ld), capacity, penalty) - base_p;
                let d4_r = edge_dist(coords, u, v, round_int) + edge_dist(coords, u_next, v_next, round_int) - old4
                    + pen(pu_ld + pv_ld, capacity, penalty) + pen((lu - pu_ld) + (lv - pv_ld), capacity, penalty) - base_p;
                if d4_s <= d4_r && d4_s < -1e-9 {
                    scratch.tail_u.clear(); scratch.tail_u.extend_from_slice(&routes[ru][pu + 1..]);
                    scratch.tail_v.clear(); scratch.tail_v.extend_from_slice(&routes[rv][pv + 1..]);
                    routes[ru].truncate(pu + 1); routes[ru].extend_from_slice(&scratch.tail_v);
                    routes[rv].truncate(pv + 1); routes[rv].extend_from_slice(&scratch.tail_u);
                    moved_pair = Some((ru, rv, nbrs)); break;
                }
                if d4_r < -1e-9 {
                    scratch.tail_u.clear(); scratch.tail_u.extend_from_slice(&routes[ru][pu + 1..]);
                    scratch.tail_v.clear(); scratch.tail_v.extend_from_slice(&routes[rv][..=pv]);
                    routes[ru].truncate(pu + 1); routes[ru].extend(scratch.tail_v.iter().rev().copied());
                    scratch.tail_v.clear(); scratch.tail_v.extend_from_slice(&routes[rv][pv + 1..]);
                    routes[rv].clear(); routes[rv].extend(scratch.tail_u.iter().rev().copied());
                    routes[rv].extend_from_slice(&scratch.tail_v);
                    moved_pair = Some((ru, rv, nbrs)); break;
                }
            }
            if let Some((r1, r2, nbrs)) = moved_pair {
                moves.fetch_add(1); improved = true;
                for &nd in &nbrs { if nd < n_nodes { scratch.dlb[nd] = 0; } }
                intra_route_opt(&mut routes[r1], coords, round_int, moves); intra_route_opt(&mut routes[r2], coords, round_int, moves);
                update_route_meta(r1, routes, demands, scratch); update_route_meta(r2, routes, demands, scratch);
            } else if use_dlb { scratch.dlb[u] = dlb_tag; }
        }
        if use_swap_star && Instant::now() < deadline {
            mod_routes.resize(routes.len(), false); mod_routes.fill(false);
            if swap_star_pass(routes, coords, demands, capacity, indptr, indices, penalty, round_int, moves, scratch, &mut mod_routes, deadline) {
                improved = true; dlb_tag = scratch.next_dlb_stamp();
                for (ri, &dirty) in mod_routes.iter().enumerate() {
                    if dirty { intra_route_opt(&mut routes[ri], coords, round_int, moves); update_route_meta(ri, routes, demands, scratch); }
                }
            }
        }
        if !improved { break; }
    }
    routes.retain(|r| !r.is_empty());
}
