//! Granular TSP ILS + L2 distance cache + 2-pass EAX + diverse elite + island migration.

use crate::eax::eax_crossover;
use crate::fragment_dp::{recombine_tsp_chains_dp, CreditAccumulator};
use crate::nogood::{resolve_threads, FastRng, PaddedAtomicU64};
use crate::thermostat::{RustHysteresisGate, RustThermostat};
use crate::tsp_ops::{double_bridge, nearest_neighbor_tour, tour_cost, two_opt_dlb, TspDist};
use rayon::prelude::*;
use std::time::Instant;

pub struct TspStats {
    pub iterations: u64, pub moves_applied: u64, pub nogood_hits: u64, pub eax_applications: u64,
}

fn edge_diff_count(a: &[usize], b: &[usize]) -> usize {
    let n = a.len();
    let (mut nxt, mut prv) = (vec![0usize; n], vec![0usize; n]);
    for i in 0..n { nxt[b[i]] = b[(i + 1) % n]; prv[b[i]] = b[(i + n - 1) % n]; }
    (0..n).filter(|&i| { let (u, v) = (a[i], a[(i + 1) % n]); nxt[u] != v && prv[u] != v }).count()
}

fn push_diverse_elite(elite: &mut Vec<(f64, Vec<usize>)>, cost: f64, tour: Vec<usize>) {
    if elite.iter().any(|(ec, et)| (ec - cost).abs() < 1e-6 && edge_diff_count(&tour, et) < 2) { return; }
    elite.push((cost, tour)); elite.sort_by(|a, b| a.0.total_cmp(&b.0)); elite.truncate(8);
}

struct TspIsland {
    rng: FastRng, elite: Vec<(f64, Vec<usize>)>,
    best_cost: f64, best_tour: Vec<usize>, cur_cost: f64, cur_tour: Vec<usize>,
    thermo: RustThermostat, gate: RustHysteresisGate, dp_credit: CreditAccumulator, dp_rng: FastRng,
    iters: u64, moves: u64, eax_apps: u64, stagn: u64,
}

impl TspIsland {
    fn init(dist: &TspDist<'_>, indptr: &[u32], indices: &[u32], seed: u64, use_dlb: bool) -> Self {
        let (n, mut rng, moves) = (dist.n, FastRng::new(seed), PaddedAtomicU64::new(0));
        let (mut elite, ns) = (Vec::new(), 4usize.min(n).max(1));
        for s in 0..ns {
            let mut t = nearest_neighbor_tour(n, (s * n) / ns, dist, indptr, indices, &mut rng);
            two_opt_dlb(&mut t, dist, indptr, indices, use_dlb, &moves);
            push_diverse_elite(&mut elite, tour_cost(&t, dist), t);
        }
        let (bc, bt) = (elite[0].0, elite[0].1.clone());
        Self {
            rng, elite, best_cost: bc, best_tour: bt.clone(), cur_cost: bc, cur_tour: bt,
            thermo: RustThermostat::new(0.5, 0.25, (bc / (n as f64)).max(1e-6) * 0.25),
            gate: RustHysteresisGate::new(0.15).with_dwell(2, 2), dp_credit: CreditAccumulator::new(5), dp_rng: FastRng::new(seed ^ 0xD9F8_A611),
            iters: 0, moves: moves.load(), eax_apps: 0, stagn: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_epoch(
        &mut self, dist: &TspDist<'_>, indptr: &[u32], indices: &[u32],
        budget_s: f64, use_dlb: bool, use_eax: bool, use_thermo: bool,
        max_iters: u64, shared_best: &PaddedAtomicU64,
    ) {
        let (start, mv) = (Instant::now(), PaddedAtomicU64::new(0));
        while start.elapsed().as_secs_f64() < budget_s && (max_iters == 0 || self.iters < max_iters) {
            self.iters += 1;
            let hot = use_thermo && self.gate.step((self.stagn as f64) / 40.0);
            let mut cand = if use_eax && self.elite.len() >= 2 && self.iters.is_multiple_of(2) {
                self.eax_apps += 1;
                let p2 = &self.elite[1 + self.rng.next_usize(self.elite.len() - 1)].1;
                eax_crossover(&self.best_tour, p2, dist.coords, dist.round_int, &mut self.rng)
            } else {
                double_bridge(if hot { &self.best_tour } else { &self.cur_tour }, &mut self.rng)
            };
            two_opt_dlb(&mut cand, dist, indptr, indices, use_dlb, &mv);
            if self.dp_credit.tick_ready(if self.stagn >= 10 { 2 } else { 1 }) && recombine_tsp_chains_dp(&mut cand, dist, &mut self.dp_rng, 7) {
                two_opt_dlb(&mut cand, dist, indptr, indices, use_dlb, &mv);
            }
            let c = tour_cost(&cand, dist);
            let temp = if use_thermo { self.thermo.scaled_temp() } else { 0.0 };
            if c < self.cur_cost - 1e-9 || (temp > 1e-6 && self.rng.next_f64() < (-(c - self.cur_cost) / temp).exp()) {
                (self.cur_cost, self.cur_tour) = (c, cand.clone());
            }
            if c + 1e-9 < self.best_cost {
                let rel_g = (self.best_cost - c).max(0.0) / self.best_cost.max(1.0);
                (self.best_cost, self.best_tour, self.stagn) = (c, cand.clone(), 0);
                shared_best.store_min_f64(c);
                if use_thermo { self.thermo.update_velocity(rel_g, 0.0); }
                push_diverse_elite(&mut self.elite, c, cand);
            } else {
                self.stagn += 1;
                if use_thermo { self.thermo.update_velocity(0.0, 0.15); }
                if self.elite.len() < 8 || c + 1e-9 < self.elite.last().map_or(f64::INFINITY, |e| e.0) {
                    push_diverse_elite(&mut self.elite, c, cand);
                }
            }
        }
        self.moves += mv.load();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_tsp_core(
    coords: &[f64], indptr: &[u32], indices: &[u32], round_int: bool,
    time_limit_s: f64, seed: u64, use_dlb: bool, use_nogood: bool,
    use_eax: bool, use_thermostat: bool, n_threads: usize, max_iters: u64,
) -> (Vec<usize>, f64, TspStats) {
    let _ = use_nogood;
    let (threads, dist) = (resolve_threads(n_threads), TspDist::new(coords, round_int));
    let shared_best = PaddedAtomicU64::new(f64::INFINITY.to_bits());
    let mut islands: Vec<TspIsland> = (0..threads).into_par_iter().map(|tid| {
        let mut isl = TspIsland::init(&dist, indptr, indices, seed.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9)), use_dlb);
        if threads > 1 {
            let scale = 1.0 + 2.5 * ((tid as f64) / ((threads - 1) as f64)).powf(1.4);
            isl.thermo.base_scale = if tid == 0 { (isl.thermo.base_scale * 0.5).max(1e-6) } else { isl.thermo.base_scale * scale };
        }
        isl
    }).collect();
    let (epochs, mut hrex_rng) = (if threads > 1 && max_iters == 0 { 4usize } else { 1usize }, FastRng::new(seed ^ 0x517C_C1B7));
    let ep_s = time_limit_s / (epochs as f64);
    for ep in 0..epochs {
        islands.par_iter_mut().for_each(|isl| isl.step_epoch(&dist, indptr, indices, ep_s, use_dlb, use_eax, use_thermostat, max_iters, &shared_best));
        if threads > 1 && ep + 1 < epochs {
            let start = if threads == 2 { 0 } else { ep % 2 };
            for k in (start..(threads - 1)).step_by(2) {
                let (bk, bn) = (1.0 / islands[k].thermo.base_scale.max(1e-6), 1.0 / islands[k + 1].thermo.base_scale.max(1e-6));
                let delta = (bk - bn) * (islands[k + 1].cur_cost - islands[k].cur_cost);
                if delta <= 0.0 || hrex_rng.next_f64() < (-delta).exp() {
                    let (left, right) = islands.split_at_mut(k + 1);
                    std::mem::swap(&mut left[k].cur_tour, &mut right[0].cur_tour); std::mem::swap(&mut left[k].cur_cost, &mut right[0].cur_cost);
                }
            }
        }
    }
    let st = TspStats { iterations: islands.iter().map(|i| i.iters).sum(), moves_applied: islands.iter().map(|i| i.moves).sum(),
                        nogood_hits: 0, eax_applications: islands.iter().map(|i| i.eax_apps).sum() };
    let best = islands.into_iter().min_by(|a, b| a.best_cost.total_cmp(&b.best_cost)).unwrap();
    (best.best_tour, best.best_cost, st)
}
