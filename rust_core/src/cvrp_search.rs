//! CVRP multi-island coordinator: Canonical Elites, MERA V-cycle, Gauge Sectors & Quorum.

use crate::{
    cvrp_island::{fleet_guided_score, CvrpIsland}, cvrp_ls::local_search_cvrp,
    cvrp_split::{total_cost, total_overload}, gauge_sectors::run_gauge_sector_pass,
    mera_coarsen::run_mera_warmstart, mera_vcycle::run_string_vcycle,
    nogood::{resolve_threads, PaddedAtomicU64}, quorum_backbone::run_quorum_backbone_pass,
    thermostat::fiedler_order_csr,
};
use rayon::prelude::*;
use std::{f64::consts::PI, time::{Duration, Instant}};

pub struct CvrpStats { pub iterations: u64, pub moves_applied: u64, pub nogood_hits: u64, pub eax_applications: u64, pub elites: Vec<Vec<Vec<usize>>> }

pub fn canonical_route_hash(routes: &[Vec<usize>]) -> u64 {
    let mut acc = 0u64;
    for r in routes {
        let mut prev = 0usize;
        for &c in r {
            let (a, b) = if prev < c { (prev as u64, c as u64) } else { (c as u64, prev as u64) };
            let h = (0xcbf2_9ce4_8422_2325u64 ^ ((a << 32) | b)).wrapping_mul(0x0000_0100_0000_01b3);
            acc = acc.wrapping_add(h ^ (h >> 29)); prev = c;
        }
        if prev != 0 {
            let h = (0xcbf2_9ce4_8422_2325u64 ^ (prev as u64)).wrapping_mul(0x0000_0100_0000_01b3);
            acc = acc.wrapping_add(h ^ (h >> 29));
        }
    }
    acc ^ ((routes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn collect_top_elites(islands: &[CvrpIsland], k: usize) -> Vec<Vec<Vec<usize>>> {
    let mut pool: Vec<(f64, Vec<Vec<usize>>)> = islands.iter().flat_map(|i| {
        std::iter::once((i.best_cost, i.best_routes.clone())).chain(i.elite.iter().take(2).map(|e| (e.1, e.2.clone())))
    }).collect();
    pool.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut out, mut sigs) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for (_, r) in pool {
        let sig = (r.len(), canonical_route_hash(&r));
        if !sigs.contains(&sig) { sigs.push(sig); out.push(r); if out.len() >= k { break; } }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn integrate_feasible(
    isl: &mut CvrpIsland, mut cand: Vec<Vec<usize>>, coords: &[f64], demands: &[i64],
    capacity: i64, round_int: bool, k_min: usize, shared_best: &PaddedAtomicU64,
) {
    cand.retain(|r| !r.is_empty());
    if cand.is_empty() || total_overload(&cand, demands, capacity) != 0 { return; }
    let (vc, nr) = (total_cost(&cand, coords, round_int), cand.len());
    let vsc = fleet_guided_score(vc, nr, k_min);
    isl.elite.push((vsc, vc, cand.clone())); isl.elite.sort_by(|a, b| a.0.total_cmp(&b.0)); isl.elite.truncate(10);
    if vc + 1e-9 < isl.best_cost || (vc <= isl.best_cost + 1e-9 && nr < isl.best_routes.len()) {
        (isl.best_score, isl.best_cost, isl.best_routes) = (vsc, vc, cand.clone());
        shared_best.store_min_f64(vc);
    }
    if vsc + 1e-9 < isl.cur_score { (isl.cur_routes, isl.cur_score) = (cand, vsc); }
}

#[allow(clippy::too_many_arguments)]
fn polish_and_integrate(
    isl: &mut CvrpIsland, mut cand: Vec<Vec<usize>>, coords: &[f64], demands: &[i64],
    capacity: i64, indptr: &[u32], indices: &[u32], round_int: bool, use_dlb: bool,
    k_min: usize, shared_best: &PaddedAtomicU64, hard_dl: Instant, polish_ms: u64,
) {
    let mv = PaddedAtomicU64::new(0);
    let dl = (Instant::now() + Duration::from_millis(polish_ms)).min(hard_dl);
    local_search_cvrp(&mut cand, coords, demands, capacity, indptr, indices, round_int, use_dlb, 1e6, false, &mv, &mut isl.scratch, dl);
    cand.retain(|r| !r.is_empty()); isl.moves += mv.load();
    integrate_feasible(isl, cand, coords, demands, capacity, round_int, k_min, shared_best);
}

#[allow(clippy::too_many_arguments)]
pub fn solve_cvrp_core(
    coords: &[f64], demands: &[i64], capacity: i64, indptr: &[u32], indices: &[u32],
    round_int: bool, time_limit_s: f64, seed: u64, use_dlb: bool, use_nogood: bool,
    use_eax_lns: bool, use_thermostat: bool, n_threads: usize, max_iters: u64, use_mera: bool,
    seed_routes: Option<&[Vec<usize>]>,
) -> (Vec<Vec<usize>>, f64, CvrpStats) {
    let (t0, n_cust, threads) = (Instant::now(), demands.len() - 1, resolve_threads(n_threads));
    let hard_dl = t0 + Duration::from_secs_f64((time_limit_s - 0.015).max(0.015));
    let k_min = ((demands.iter().sum::<i64>() + capacity - 1) / capacity).max(1) as usize;
    let mera_r = if seed_routes.is_none() && use_mera && demands.len() >= 800 && max_iters == 0 {
        Some(run_mera_warmstart(coords, demands, capacity, indptr, indices, round_int, (time_limit_s * 0.16).min(0.35), seed))
    } else { None };
    let (init_seed, fiedler) = (seed_routes.or(mera_r.as_deref()), fiedler_order_csr(indptr, indices, coords, round_int));
    let shared_best = PaddedAtomicU64::new(f64::INFINITY.to_bits());
    let init_dl = (t0 + Duration::from_secs_f64((time_limit_s * 0.35).max(0.04))).min(hard_dl);
    let mut islands: Vec<CvrpIsland> = (0..threads).into_par_iter().map(|tid| CvrpIsland::init(coords, demands, capacity, indptr, indices, round_int, init_dl, seed.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9)), use_dlb, k_min, init_seed, false)).collect();
    if let Some(sr) = seed_routes { integrate_feasible(&mut islands[0], sr.to_vec(), coords, demands, capacity, round_int, k_min, &shared_best); }

    let (mut extra_it, mut extra_mv) = (0u64, 0u64);
    let epochs = if max_iters == 0 && (threads > 1 || (use_mera && n_cust >= 1200)) { 4usize } else { 1usize };
    let ep_dur = Duration::from_secs_f64((hard_dl.saturating_duration_since(Instant::now()).as_secs_f64() / (epochs as f64)).max(0.004));
    for ep in 0..epochs {
        if Instant::now() >= hard_dl { break; }
        let ep_dl = (Instant::now() + ep_dur).min(hard_dl);
        islands.par_iter_mut().for_each(|isl| isl.step_epoch(coords, demands, capacity, indptr, indices, &fiedler, round_int, ep_dl, use_dlb, use_nogood, use_eax_lns, use_thermostat, max_iters, &shared_best));
        let rem_now = hard_dl.saturating_duration_since(Instant::now()).as_secs_f64();
        let bi = (0..threads).min_by(|&a, &b| islands[a].best_score.total_cmp(&islands[b].best_score)).unwrap();
        if ep == 0 && use_mera && n_cust >= 1200 && max_iters == 0 && rem_now >= 0.14 {
            let vr = run_string_vcycle(&islands[bi].best_routes, coords, demands, capacity, round_int, 0.030, seed ^ 0x5B5B);
            polish_and_integrate(&mut islands[bi], vr, coords, demands, capacity, indptr, indices, round_int, use_dlb, k_min, &shared_best, hard_dl, 35);
        }
        if (ep == 1 || ep == 2) && threads >= 2 && n_cust >= 1500 && max_iters == 0 && rem_now >= 0.16 {
            let shift = if ep == 1 { 0.0 } else { PI / (threads as f64) };
            let g_bud = (rem_now * 0.28).clamp(0.08, 0.34).min((rem_now - 0.04).max(0.03));
            let (gr, _, git, gmv) = run_gauge_sector_pass(&islands[bi].best_routes, coords, demands, capacity, round_int, threads, shift, g_bud, seed ^ ((ep as u64) * 0x9999));
            extra_it += git; extra_mv += gmv;
            integrate_feasible(&mut islands[bi], gr, coords, demands, capacity, round_int, k_min, &shared_best);
        }
        if ep == 2 && threads >= 3 && n_cust >= 1000 && max_iters == 0 && hard_dl.saturating_duration_since(Instant::now()).as_secs_f64() >= 0.12 {
            let (snaps, best_snap): (Vec<&[Vec<usize>]>, Vec<Vec<usize>>) = (islands.iter().map(|i| i.best_routes.as_slice()).collect(), islands[bi].best_routes.clone());
            if let Some((qr, _)) = run_quorum_backbone_pass(&snaps, &best_snap, coords, demands, capacity, round_int, 0.045, seed ^ 0x7777) {
                polish_and_integrate(&mut islands[bi], qr, coords, demands, capacity, indptr, indices, round_int, use_dlb, k_min, &shared_best, hard_dl, 30);
            }
        }
        if threads > 1 && ep + 1 < epochs && Instant::now() < hard_dl {
            let wi = (0..threads).max_by(|&a, &b| islands[a].best_score.total_cmp(&islands[b].best_score)).unwrap();
            if bi != wi {
                let mig = (islands[bi].best_score, islands[bi].best_cost, islands[bi].best_routes.clone());
                islands[wi].elite.insert(0, mig.clone()); islands[wi].elite.truncate(10);
                (islands[wi].cur_score, islands[wi].cur_routes) = (mig.0, mig.2);
            }
        }
    }
    let st = CvrpStats { iterations: islands.iter().map(|i| i.iters).sum::<u64>() + extra_it, moves_applied: islands.iter().map(|i| i.moves).sum::<u64>() + extra_mv,
                         nogood_hits: islands.iter().map(|i| i.nogood.hits()).sum(), eax_applications: islands.iter().map(|i| i.lns_apps).sum(), elites: collect_top_elites(&islands, 3) };
    let best = islands.into_iter().min_by(|a, b| a.best_cost.total_cmp(&b.best_cost)).unwrap();
    (best.best_routes, best.best_cost, st)
}
