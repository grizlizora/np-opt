//! Native Rust GENERIC thermostat (dE=0), dual-EMA dwell hysteresis, and prescaled Fiedler cut.

use crate::nogood::FastRng;

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let z = x.exp(); z / (1.0 + z) }
}

/// GENERIC entropy thermostat with dual-timescale improvement velocity EMA (exact dE = 0).
#[derive(Clone, Copy)]
pub struct RustThermostat {
    pub c0: f64, pub c1: f64, pub s: f64, pub base_scale: f64,
    pub fast_ema: f64, pub slow_ema: f64,
}

impl RustThermostat {
    pub fn new(c0: f64, c1: f64, base_scale: f64) -> Self {
        Self { c0: c0.max(1e-4), c1: c1.max(1e-4), s: 0.0, base_scale: base_scale.max(1e-6),
               fast_ema: 0.0, slow_ema: 0.0 }
    }

    #[inline] pub fn internal_energy(&self, s: f64) -> f64 { self.c0 * s + self.c1 * softplus(s) }
    #[inline] pub fn temperature(&self) -> f64 { self.c0 + self.c1 * sigmoid(self.s) }
    #[inline] pub fn scaled_temp(&self) -> f64 { self.base_scale * self.temperature() }

    /// 3-step Newton solve for ds preserving dE = dK + dU(s) = 0; dual-EMA guards against 1e-9 freeze.
    pub fn update_velocity(&mut self, rel_gain: f64, heat: f64) -> f64 {
        let g = rel_gain.max(0.0);
        self.fast_ema = 0.70 * self.fast_ema + 0.30 * g;
        self.slow_ema = 0.95 * self.slow_ema + 0.05 * g;
        if g > 1e-5 || (g > 1e-6 && (self.slow_ema <= 1e-9 || self.fast_ema >= 0.35 * self.slow_ema)) {
            self.s = (self.s - 0.35).max(-4.0);
            return 0.0;
        }
        let q = heat.max(0.0);
        if q <= 1e-12 { return 0.0; }
        let u0 = self.internal_energy(self.s);
        let mut ds = q / self.temperature();
        for _ in 0..3 {
            let res = self.internal_energy(self.s + ds) - u0 - q;
            let t = self.c0 + self.c1 * sigmoid(self.s + ds);
            ds = (ds - res / t).max(0.0);
        }
        self.s = (self.s + ds).min(6.0);
        ds
    }

    pub fn update_stagnation(&mut self, improved: bool, heat: f64) -> f64 {
        self.update_velocity(if improved { 1e-3 } else { 0.0 }, heat)
    }
}

/// Surprise hysteresis gate with dwell_enter / dwell_exit anti-chatter counters.
#[derive(Clone, Copy)]
pub struct RustHysteresisGate {
    pub tau_enter: f64, pub tau_exit: f64, pub active: bool,
    pub dwell_enter: u8, pub dwell_exit: u8, pub dwell_cnt: u8,
}

impl RustHysteresisGate {
    pub fn new(tau_enter: f64) -> Self {
        let te = tau_enter.max(1e-4);
        Self { tau_enter: te, tau_exit: 0.7 * te, active: false, dwell_enter: 1, dwell_exit: 1, dwell_cnt: 0 }
    }

    pub fn with_dwell(mut self, enter: u8, exit: u8) -> Self {
        self.dwell_enter = enter.max(1); self.dwell_exit = exit.max(1); self
    }

    #[inline]
    pub fn step(&mut self, surprise: f64) -> bool {
        if !self.active {
            if surprise > self.tau_enter {
                self.dwell_cnt = self.dwell_cnt.saturating_add(1);
                if self.dwell_cnt >= self.dwell_enter { self.active = true; self.dwell_cnt = 0; }
            } else { self.dwell_cnt = 0; }
        } else if surprise <= self.tau_exit {
            self.dwell_cnt = self.dwell_cnt.saturating_add(1);
            if self.dwell_cnt >= self.dwell_exit { self.active = false; self.dwell_cnt = 0; }
        } else { self.dwell_cnt = 0; }
        self.active
    }
}

/// Fast 10-step normalized CSR Laplacian Fiedler ordering with max-|x| overflow/underflow prescaling.
pub fn fiedler_order_csr(indptr: &[u32], indices: &[u32], coords: &[f64], round_int: bool) -> Vec<usize> {
    let n = indptr.len().saturating_sub(1);
    if n <= 3 { return (0..n).collect(); }
    let mut rng = FastRng::new(0xF1ED_1E80_1337);
    let mut v: Vec<f64> = (0..n).map(|_| rng.next_f64() - 0.5).collect();
    let mean = v.iter().sum::<f64>() / (n as f64);
    for x in &mut v { *x -= mean; }
    let (mut nxt, mut deg) = (vec![0.0f64; n], vec![0.0f64; n]);
    for _ in 0..10 {
        for u in 0..n {
            let (mut num, mut den) = (0.0, 0.0);
            for &raw_w in &indices[(indptr[u] as usize)..(indptr[u + 1] as usize)] {
                let nb = raw_w as usize;
                let d = (coords[2 * u] - coords[2 * nb]).hypot(coords[2 * u + 1] - coords[2 * nb + 1]);
                let w = 1.0 / ((if round_int { (d + 0.5).floor() } else { d }) + 1.0);
                num += w * v[nb]; den += w;
            }
            deg[u] = den;
            nxt[u] = if den > 0.0 { 0.5 * (v[u] + num / den) } else { v[u] };
        }
        let d_sum = deg.iter().sum::<f64>().max(1e-12);
        let m = deg.iter().zip(&nxt).map(|(&d, &x)| d * x).sum::<f64>() / d_sum;
        let mut max_abs = 0.0f64;
        for x in &mut nxt { *x -= m; max_abs = max_abs.max(x.abs()); }
        if max_abs <= 1e-150 { break; }
        let scale = max_abs;
        let nrm: f64 = nxt.iter().map(|&x| { let s = x / scale; s * s }).sum();
        let inv = 1.0 / (scale * nrm.sqrt().max(1e-12));
        for (vi, &xi) in v.iter_mut().zip(&nxt) { *vi = xi * inv; }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    order
}
