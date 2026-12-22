//! Zero-dependency native Rust property-based tests (256+ SplitMix64 cases per property).

use np_opt_core::{
    cvrp_eax::cvrp_edge_crossover_scratch, cvrp_scratch::CvrpScratch, cvrp_search::canonical_route_hash,
    cvrp_split::{split_giant_tour, total_cost, total_overload}, drat_verifier::{lit_code, verify_drat_core},
    eax::eax_crossover, fragment_dp::{recombine_cvrp_routes_dp, recombine_tsp_chains_dp}, nogood::FastRng,
    sat_oracle_core::run_sat_phase_oracle_core, sparse_graph::{build_sparse_csr_graph, edge_dist},
    tsp_ops::{tour_cost, TspDist},
};
use std::f64::consts::TAU;

fn check_bijection(items: &[usize], lo: usize, hi: usize) {
    let mut seen = vec![false; hi - lo + 1];
    assert_eq!(items.len(), seen.len());
    for &x in items { assert!(x >= lo && x <= hi && !seen[x - lo]); seen[x - lo] = true; }
}

#[test]
fn pbt_drat_verifier_invariants() {
    let mut rng = FastRng::new(0xD8A7_2026);
    for _ in 0..512 {
        let (m1, m2) = ((rng.next_u64() % 1_000_000 + 1) as i32, (rng.next_u64() % 1_000_000 + 1) as i32);
        let l1 = if (rng.next_u64() & 1) == 0 { m1 } else { -m1 };
        let l2 = if (rng.next_u64() & 1) == 0 { m2 } else { -m2 };
        assert_eq!(lit_code(l1), lit_code(-l1) ^ 1);
        assert_eq!(lit_code(l1) == lit_code(l2), l1 == l2);
    }
    let tmp = std::env::temp_dir();
    let (min_p, valid_p, forge_p) = (tmp.join("pbt_drat_min.drat"), tmp.join("pbt_drat_valid.drat"), tmp.join("pbt_drat_forge.drat"));
    std::fs::write(&min_p, "-2147483648 0\n0\n").unwrap();
    let (ok_m, msg_m) = verify_drat_core(2, &[0, 1, 2], &[1, -1], min_p.to_str().unwrap());
    assert!(!ok_m && msg_m == "DRAT_LITERAL_OVERFLOW");
    std::fs::write(&valid_p, "1 0\nd 1 2 0\n0\n").unwrap();
    let (ok_v, msg_v) = verify_drat_core(2, &[0, 2, 4, 5], &[1, 2, 1, -2, -1], valid_p.to_str().unwrap());
    assert!(ok_v && msg_v == "UNSAT_CERTIFIED_DRAT_NATIVE");
    std::fs::write(&forge_p, "0\n").unwrap();
    for _ in 0..256 {
        let nv = 4 + rng.next_usize(10);
        let assign: Vec<bool> = (0..=nv).map(|_| (rng.next_u64() & 1) == 1).collect();
        let (mut cp, mut cl) = (vec![0u32], Vec::new());
        for _ in 0..(nv * 3) {
            let (v1, v2) = (1 + rng.next_usize(nv), 1 + rng.next_usize(nv));
            cl.push(if assign[v1] { v1 as i32 } else { -(v1 as i32) });
            cl.push(if (rng.next_u64() & 1) == 0 { v2 as i32 } else { -(v2 as i32) });
            cp.push(cl.len() as u32);
        }
        assert!(!verify_drat_core(nv, &cp, &cl, forge_p.to_str().unwrap()).0);
    }
    for p in [min_p, valid_p, forge_p] { let _ = std::fs::remove_file(p); }
}

#[test]
fn pbt_cvrp_split_eax_and_canonical_hash() {
    let mut rng = FastRng::new(0xC789_2026);
    for _ in 0..256 {
        let (n_cust, cap) = (6 + rng.next_usize(18), 25i64);
        let n = n_cust + 1;
        let coords: Vec<f64> = (0..(2 * n)).map(|_| rng.next_f64() * 100.0).collect();
        let mut demands = vec![0i64; n];
        for d in demands.iter_mut().skip(1) { *d = 1 + (rng.next_usize(15) as i64); }
        let mut sc = CvrpScratch::new(n);
        let (mut g1, mut g2): (Vec<usize>, Vec<usize>) = ((1..=n_cust).collect(), (1..=n_cust).collect());
        for i in (1..n_cust).rev() { g1.swap(i, rng.next_usize(i + 1)); g2.swap(i, rng.next_usize(i + 1)); }
        let (r1, r2) = (split_giant_tour(&g1, &coords, &demands, cap, true, &mut sc), split_giant_tour(&g2, &coords, &demands, cap, true, &mut sc));
        assert_eq!(total_overload(&r1, &demands, cap), 0);
        check_bijection(&r1.iter().flatten().copied().collect::<Vec<_>>(), 1, n_cust);
        let mut r1_rev = r1.clone(); r1_rev.reverse(); for r in &mut r1_rev { r.reverse(); }
        assert_eq!(canonical_route_hash(&r1), canonical_route_hash(&r1_rev));
        cvrp_edge_crossover_scratch(&r1, &r2, &coords, n, &mut rng, &mut sc);
        check_bijection(&sc.child_giant, 1, n_cust);
        let (mut t1, mut t2): (Vec<usize>, Vec<usize>) = ((0..n).collect(), (0..n).collect());
        for i in (1..n).rev() { t1.swap(i, rng.next_usize(i + 1)); t2.swap(i, rng.next_usize(i + 1)); }
        check_bijection(&eax_crossover(&t1, &t2, &coords, false, &mut rng), 0, n - 1);
    }
}

#[test]
fn pbt_sparse_graph_e2_invariance() {
    let mut rng = FastRng::new(0xE2E2_2026);
    for _ in 0..256 {
        let n = 6 + rng.next_usize(16);
        let coords: Vec<f64> = (0..(2 * n)).map(|_| (rng.next_f64() - 0.5) * 200.0).collect();
        let (th, tx, ty, refl) = (rng.next_f64() * TAU, rng.next_f64() * 50.0, rng.next_f64() * 50.0, if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 });
        let (ct, st, mut xform) = (th.cos(), th.sin(), Vec::with_capacity(2 * n));
        for i in 0..n { let (x, y) = (coords[2 * i], refl * coords[2 * i + 1]); xform.push(ct * x - st * y + tx); xform.push(st * x + ct * y + ty); }
        for i in 0..n { for j in (i + 1)..n {
            assert!((edge_dist(&coords, i, j, false) - edge_dist(&xform, i, j, false)).abs() < 1e-9);
            assert_eq!(edge_dist(&coords, i, j, true), ((coords[2 * i] - coords[2 * j]).hypot(coords[2 * i + 1] - coords[2 * j + 1]) + 0.5).floor());
        } }
        let csr = build_sparse_csr_graph(&coords, n, 4, true, true);
        assert_eq!(csr.indptr.len(), n + 1);
        for u in 0..n {
            assert!(csr.indptr[u] <= csr.indptr[u + 1]);
            for &v in &csr.indices[(csr.indptr[u] as usize)..(csr.indptr[u + 1] as usize)] { assert!((v as usize) < n && (v as usize) != u); }
        }
    }
}

#[test]
fn pbt_sat_oracle_core_bounds() {
    let mut rng = FastRng::new(0x5A70_2026);
    for case in 0..256 {
        let nv = 5 + rng.next_usize(22);
        let (mut cp, mut cl) = (vec![0u32], Vec::new());
        for _ in 0..(nv * 4) {
            for _ in 0..3 { let v = (1 + rng.next_usize(nv)) as i32; cl.push(if (rng.next_u64() & 1) == 0 { v } else { -v }); }
            cp.push(cl.len() as u32);
        }
        let out = run_sat_phase_oracle_core(nv, &cp, &cl, 8, 8, 42 + case as u64);
        assert!(out.sp_residual.is_finite() && out.sp_residual >= 0.0 && out.kuramoto_order.is_finite());
        assert!((0.0..=1.0 + 1e-9).contains(&out.kuramoto_order) && (0.0..=1.0 + 1e-9).contains(&out.polarized_frac));
        assert_eq!(out.sp_bias.len(), nv); assert_eq!(out.polarities.len(), nv);
        for &b in &out.sp_bias { assert!(b.is_finite() && (-1.0 - 1e-9..=1.0 + 1e-9).contains(&b)); }
        for &p in &out.polarities { assert!((-1..=1).contains(&p)); }
    }
    let af = run_sat_phase_oracle_core(2, &[0, 2, 4], &[1, 2, -1, -2], 8, 32, 42);
    assert!(af.kuramoto_order > 0.5, "anti-ferromagnetic XY coherence must exceed 0.5, got {}", af.kuramoto_order);
}

#[test]
fn pbt_fragment_dp_tsp_and_cvrp_monotonic() {
    let mut rng = FastRng::new(0xF8A6_2026);
    let n_c = 18usize;
    let c_coords: Vec<f64> = (0..n_c).flat_map(|i| { let a = (i as f64) * TAU / (n_c as f64); [100.0 * a.cos(), 100.0 * a.sin()] }).collect();
    let dist = TspDist::new(&c_coords, false);
    let mut crossed: Vec<usize> = vec![0, 1, 2, 9, 10, 11, 3, 4, 5, 12, 13, 14, 6, 7, 8, 15, 16, 17];
    let before_c = tour_cost(&crossed, &dist);
    let imp = recombine_tsp_chains_dp(&mut crossed, &dist, &mut rng, 6);
    check_bijection(&crossed, 0, n_c - 1); assert!(imp && tour_cost(&crossed, &dist) + 1e-6 < before_c);
    for _ in 0..64 {
        let mut t: Vec<usize> = (0..n_c).collect();
        for i in (1..n_c).rev() { t.swap(i, rng.next_usize(i + 1)); }
        let c0 = tour_cost(&t, &dist); recombine_tsp_chains_dp(&mut t, &dist, &mut rng, 7);
        check_bijection(&t, 0, n_c - 1); assert!(tour_cost(&t, &dist) <= c0 + 1e-6);
    }
    for _ in 0..64 {
        let (nc, cap) = (12 + rng.next_usize(12), 40i64);
        let coords: Vec<f64> = (0..(2 * (nc + 1))).map(|_| rng.next_f64() * 100.0).collect();
        let mut demands = vec![0i64; nc + 1]; for d in demands.iter_mut().skip(1) { *d = 1 + (rng.next_usize(18) as i64); }
        let (mut sc, mut g): (CvrpScratch, Vec<usize>) = (CvrpScratch::new(nc + 1), (1..=nc).collect());
        for i in (1..nc).rev() { g.swap(i, rng.next_usize(i + 1)); }
        let mut routes = split_giant_tour(&g, &coords, &demands, cap, true, &mut sc);
        let c0 = total_cost(&routes, &coords, true);
        recombine_cvrp_routes_dp(&mut routes, &coords, &demands, cap, true, &mut rng);
        assert_eq!(total_overload(&routes, &demands, cap), 0);
        check_bijection(&routes.iter().flatten().copied().collect::<Vec<_>>(), 1, nc);
        assert!(total_cost(&routes, &coords, true) <= c0 + 1e-6);
    }
}
