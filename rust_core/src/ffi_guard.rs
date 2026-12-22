//! Input validation helpers for PyO3 FFI boundary (returns PyValueError, never SIGABRT).

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn validate_coords(coords: &PyReadonlyArray2<'_, f64>) -> PyResult<usize> {
    let shape = coords.shape();
    if shape.len() != 2 || shape[1] != 2 || shape[0] == 0 {
        return Err(PyValueError::new_err("coords must have non-empty shape (N, 2)"));
    }
    if coords.as_slice()?.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("coords contains NaN/Inf"));
    }
    Ok(shape[0])
}

pub fn validate_csr(n: usize, indptr: &[u32], indices: &[u32]) -> PyResult<()> {
    if n == 0 {
        return Err(PyValueError::new_err("CSR requires n_nodes > 0"));
    }
    if indptr.len() != n + 1 || indptr[0] != 0 || indptr[n] as usize != indices.len() {
        return Err(PyValueError::new_err("invalid CSR indptr/indices dimensions"));
    }
    if indptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(PyValueError::new_err("CSR indptr must be monotonic"));
    }
    if indices.iter().any(|&v| (v as usize) >= n) {
        return Err(PyValueError::new_err("CSR index out of bounds [0, N)"));
    }
    Ok(())
}

pub fn validate_cvrp_demands(n: usize, demands: &[i64], capacity: i64) -> PyResult<()> {
    if n < 2 || demands.len() != n || capacity <= 0 || demands[0] != 0 {
        return Err(PyValueError::new_err("invalid CVRP demands or capacity"));
    }
    if demands.iter().any(|&v| v < 0 || v > capacity) {
        return Err(PyValueError::new_err("CVRP demand out of [0, capacity]"));
    }
    Ok(())
}

pub fn validate_cnf(n_vars: usize, cp: &PyReadonlyArray1<'_, u32>, cl: &PyReadonlyArray1<'_, i32>) -> PyResult<()> {
    let (p, l) = (cp.as_slice()?, cl.as_slice()?);
    if p.is_empty() || p[0] != 0 || *p.last().unwrap() as usize != l.len() {
        return Err(PyValueError::new_err("invalid CNF clause_ptr/clause_lits"));
    }
    if p.windows(2).any(|w| w[0] > w[1]) {
        return Err(PyValueError::new_err("CNF clause_ptr must be monotonic"));
    }
    if l.iter().any(|&lit| lit == 0 || (lit.unsigned_abs() as usize) > n_vars) {
        return Err(PyValueError::new_err("CNF literal out of range 1..=n_vars"));
    }
    Ok(())
}

pub fn validate_pos_finite(v: f64, name: &str) -> PyResult<()> {
    if !v.is_finite() || v <= 0.0 {
        return Err(PyValueError::new_err(format!("{name} must be finite and > 0")));
    }
    Ok(())
}

pub fn validate_finite_slice(s: &[f64], name: &str) -> PyResult<()> {
    if s.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!("{name} contains NaN/Inf")));
    }
    Ok(())
}

pub fn validate_cvrp_routes(n: usize, routes: &[Vec<usize>]) -> PyResult<()> {
    let mut seen = vec![false; n];
    let mut count = 0usize;
    for &c in routes.iter().flatten() {
        if c == 0 || c >= n || seen[c] {
            return Err(PyValueError::new_err("seed_routes has invalid or duplicate customer"));
        }
        seen[c] = true;
        count += 1;
    }
    if count != n.saturating_sub(1) {
        return Err(PyValueError::new_err("seed_routes does not cover all 1..n customers"));
    }
    Ok(())
}
