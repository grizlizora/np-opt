//! Zero-alloc CVRP island state & epoch step (MERA + Apoptosis + CVRP EAX + 6D PIMC).

use crate::{
    boundary_tunnel::boundary_tunnel_step, cvrp_apoptosis::apoptosis_dissolve_route,
    cvrp_eax::cvrp_edge_crossover_scratch, cvrp_ls::local_search_cvrp,
    cvrp_ruin::ruin_and_recreate, cvrp_scratch::CvrpScratch,
    cvrp_split::{flatten_into, polar_giant_tour, split_giant_tour, total_cost, total_overload},
    fragment_dp::{harmonic_demand_potential, recombine_cvrp_routes_dp_with_phi, CreditAccumulator},
    nogood::{FastRng, NogoodFilter, PaddedAtomicU64},
    thermostat::{RustHysteresisGate, RustThermostat},
};
use std::time::Instant;

#[inline]
pub fn fleet_guided_score(cost: f64, n_routes: usize, k_min: usize) -> f64 {
    let extra = n_routes.saturating_sub(k_min) as f64;
    if extra <= 0.0 { cost } else { cost + extra * 0.06 * (cost / (n_routes.max(1) as f64)) }
}

pub struct CvrpIsland {
    pub rng: FastRng, pub nogood: NogoodFilter, pub scratch: CvrpScratch,
    pub elite: Vec<(f64, f64, Vec<Vec<usize>>)>,
    pub best_score: f64, pub best_cost: f64, pub best_routes: Vec<Vec<usize>>,
    pub cur_score: f64, pub cur_routes: Vec<Vec<usize>>,
    pub thermo: RustThermostat, pub gate: RustHysteresisGate, pub dp_credit: CreditAccumulator, pub dp_rng: FastRng,
    pub phi: Vec<f64>, pub penalty: f64, pub k_min: usize,
    pub iters: u64, pub moves: u64, pub lns_apps: u64, pub stagn: u64,
}

impl CvrpIsland {
    #[allow(clippy::too_many_arguments)]
    fn from_elite(capacity: i64, n_cust: usize, k_min: usize, rng: FastRng, scratch: CvrpScratch, mut elite: Vec<(f64, f64, Vec<Vec<usize>>)>, moves: u64, phi: Vec<f64>, seed: u64) -> Self {
        elite.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (bs, bc, br) = (elite[0].0, elite[0].1, elite[0].2.clone());
        let pen = ((bc / (n_cust.max(1) as f64)) / ((capacity as f64) / 10.0).max(1.0)).clamp(0.05, 50.0);
        Self { rng, nogood: NogoodFilter::new(256), scratch, elite, best_score: bs, best_cost: bc, best_routes: br.clone(),
               cur_score: bs, cur_routes: br, thermo: RustThermostat::new(0.5, 0.25, (bc / (n_cust.max(1) as f64)).max(1e-6) * 0.15),
               gate: RustHysteresisGate::new(0.15), dp_credit: CreditAccumulator::new(8), dp_rng: FastRng::new(seed ^ 0xD9F8_A611), phi, penalty: pen, k_min, iters: 0, moves, lns_apps: 0, stagn: 0 }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init(
        coords: &[f64], demands: &[i64], capacity: i64, indptr: &[u32], indices: &[u32],
        round_int: bool, deadline: Instant, seed: u64, use_dlb: bool, k_min: usize,
        mera_seed: Option<&[Vec<usize>]>, warm_only: bool,
    ) -> Self {
        let (n_cust, mut rng, mut scratch) = (demands.len() - 1, FastRng::new(seed), CvrpScratch::new(demands.len()));
        let (moves, mut elite) = (PaddedAtomicU64::new(0), Vec::new());
        if let Some(mr) = mera_seed {
            let mut r = mr.to_vec();
            local_search_cvrp(&mut r, coords, demands, capacity, indptr, indices, round_int, use_dlb, 1e6, n_cust < 1200, &moves, &mut scratch, deadline);
            r.retain(|rt| !rt.is_empty());
            if total_overload(&r, demands, capacity) == 0 && !r.is_empty() {
                let c = total_cost(&r, coords, round_int);
                elite.push((fleet_guided_score(c, r.len(), k_min), c, r));
            }
        }
        let n_init = if warm_only && !elite.is_empty() { 0 } else if mera_seed.is_some() || n_cust >= 1500 { 2 } else if n_cust >= 600 { 4 } else { 8 };
        for k in 0..n_init {
            if !elite.is_empty() && Instant::now() >= deadline { break; }
            let ang = ((k / 2) as f64) * std::f64::consts::TAU / ((n_init / 2).max(1) as f64) + rng.next_f64() * 0.25;
            let mut r = split_giant_tour(&polar_giant_tour(coords, n_cust, ang, k % 2 == 1), coords, demands, capacity, round_int, &mut scratch);
            local_search_cvrp(&mut r, coords, demands, capacity, indptr, indices, round_int, use_dlb, 1e6, n_cust < 1200, &moves, &mut scratch, deadline);
            if total_overload(&r, demands, capacity) == 0 {
                let c = total_cost(&r, coords, round_int);
                elite.push((fleet_guided_score(c, r.len(), k_min), c, r));
            }
        }
        if elite.is_empty() {
            let fb = split_giant_tour(&(1..=n_cust).collect::<Vec<_>>(), coords, demands, capacity, round_int, &mut scratch);
            let c = total_cost(&fb, coords, round_int);
            elite.push((fleet_guided_score(c, fb.len(), k_min), c, fb));
        }
        Self::from_elite(capacity, n_cust, k_min, rng, scratch, elite, moves.load(), harmonic_demand_potential(indptr, indices, demands), seed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_epoch(
        &mut self, coords: &[f64], demands: &[i64], capacity: i64, indptr: &[u32], indices: &[u32],
        fiedler: &[usize], round_int: bool, deadline: Instant, use_dlb: bool, use_nogood: bool,
        use_eax_lns: bool, use_thermo: bool, max_iters: u64, shared_best: &PaddedAtomicU64,
    ) {
        let (n_cust, mv, use_ss) = (demands.len() - 1, PaddedAtomicU64::new(0), demands.len() < 1200);
        while Instant::now() < deadline && (max_iters == 0 || self.iters < max_iters) {
            self.iters += 1;
            let hot = use_thermo && self.gate.step((self.stagn as f64) / 25.0);
            let base_r = if hot || self.rng.next_f64() < 0.5 { &self.best_routes } else { &self.cur_routes };
            let do_apop = base_r.len() > self.k_min && (self.stagn >= 5 || (n_cust >= 800 && self.iters.is_multiple_of(6)));
            let mut cand = if do_apop {
                self.lns_apps += 1;
                apoptosis_dissolve_route(base_r, coords, demands, capacity, round_int, self.penalty, self.k_min, &mut self.rng, &mut self.scratch).unwrap_or_else(|| base_r.clone())
            } else if use_eax_lns && !self.iters.is_multiple_of(3) {
                self.lns_apps += 1;
                let rq = if hot { (n_cust / 4).clamp(10, 48) } else { (n_cust / 7).clamp(6, 26) };
                ruin_and_recreate(base_r, coords, demands, capacity, indptr, indices, fiedler, round_int, rq, self.iters.is_multiple_of(2), None, &mut self.rng, &mut self.scratch)
            } else if self.elite.len() >= 2 {
                self.lns_apps += 1;
                let p2 = &self.elite[1 + self.rng.next_usize(self.elite.len() - 1)].2;
                cvrp_edge_crossover_scratch(&self.best_routes, p2, coords, demands.len(), &mut self.rng, &mut self.scratch);
                let cg = self.scratch.child_giant.clone();
                split_giant_tour(&cg, coords, demands, capacity, round_int, &mut self.scratch)
            } else {
                flatten_into(base_r, &mut self.scratch.giant);
                let (a, b) = (self.rng.next_usize(n_cust), self.rng.next_usize(n_cust));
                if a < b { self.scratch.giant[a..=b].reverse(); } else if b < a { self.scratch.giant.swap(a, b); }
                let g = self.scratch.giant.clone();
                split_giant_tour(&g, coords, demands, capacity, round_int, &mut self.scratch)
            };
            let _ = use_nogood;
            local_search_cvrp(&mut cand, coords, demands, capacity, indptr, indices, round_int, use_dlb, self.penalty, use_ss || do_apop, &mv, &mut self.scratch, deadline);
            if total_overload(&cand, demands, capacity) > 0 {
                self.penalty = (self.penalty * 1.25).min(500.0);
                local_search_cvrp(&mut cand, coords, demands, capacity, indptr, indices, round_int, use_dlb, self.penalty * 10.0, false, &mv, &mut self.scratch, deadline);
                if total_overload(&cand, demands, capacity) > 0 {
                    flatten_into(&cand, &mut self.scratch.giant); let g = self.scratch.giant.clone();
                    cand = split_giant_tour(&g, coords, demands, capacity, round_int, &mut self.scratch);
                    local_search_cvrp(&mut cand, coords, demands, capacity, indptr, indices, round_int, use_dlb, 1e6, false, &mv, &mut self.scratch, deadline);
                }
            } else { self.penalty = (self.penalty * 0.90).max(0.5); }
            if total_overload(&cand, demands, capacity) > 0 { continue; }
            if n_cust <= 600 && Instant::now() < deadline && self.dp_credit.tick_ready(1) { recombine_cvrp_routes_dp_with_phi(&mut cand, coords, demands, capacity, round_int, &self.phi, &mut self.dp_rng); }
            if n_cust >= 400 && self.iters.is_multiple_of(2) && Instant::now() < deadline && boundary_tunnel_step(&mut cand, coords, demands, capacity, fiedler, round_int, &mut self.rng, &mut self.scratch) { cand.retain(|r| !r.is_empty()); }
            let (c, temp) = (total_cost(&cand, coords, round_int), if use_thermo { self.thermo.scaled_temp() } else { 0.0 });
            let sc = fleet_guided_score(c, cand.len(), self.k_min);
            if sc < self.cur_score - 1e-9 || (temp > 1e-6 && self.rng.next_f64() < (-(sc - self.cur_score) / temp).exp()) { (self.cur_score, self.cur_routes) = (sc, cand.clone()); }
            let better_cost = c + 1e-9 < self.best_cost || (c <= self.best_cost + 1e-9 && cand.len() < self.best_routes.len());
            if better_cost {
                (self.best_score, self.best_cost, self.best_routes, self.stagn) = (sc, c, cand.clone(), 0);
                shared_best.store_min_f64(c); self.thermo.update_stagnation(true, 0.0);
                self.elite.push((sc, c, cand)); self.elite.sort_by(|a, b| a.0.total_cmp(&b.0)); self.elite.truncate(10);
            } else { self.stagn += 1; if use_thermo { self.thermo.update_stagnation(false, 0.15); } }
        }
        self.moves += mv.load();
    }
}
