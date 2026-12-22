//! Zero-dependency native Rust ASCII DRAT (RUP + RAT) UNSAT proof verifier.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

struct Clause { alive: bool, lits: Vec<i32> }
#[inline] pub fn lit_code(lit: i32) -> usize { ((lit.unsigned_abs() as usize) << 1) | usize::from(lit < 0) }
#[inline] fn lit_val(vals: &[i8], lit: i32) -> i8 { vals[lit.unsigned_abs() as usize] * (lit.signum() as i8) }

fn normalize_into(raw: &[i32], out: &mut Vec<i32>) -> bool {
    out.clear(); out.extend_from_slice(raw); out.sort_unstable(); out.dedup();
    !out.iter().any(|&l| l < 0 && out.binary_search(&(-l)).is_ok())
}

struct DratDb {
    vals: Vec<i8>, clauses: Vec<Clause>, watches: Vec<Vec<usize>>, units: Vec<usize>,
    empty_present: bool, index: HashMap<Vec<i32>, Vec<usize>>, trail: Vec<i32>,
}

impl DratDb {
    fn new(n_vars: usize) -> Self {
        let m = n_vars + 2;
        Self { vals: vec![0; m], clauses: Vec::new(), watches: vec![Vec::new(); m * 2],
               units: Vec::new(), empty_present: false, index: HashMap::new(), trail: Vec::with_capacity(256) }
    }
    fn ensure_var(&mut self, var: usize) {
        if var + 1 >= self.vals.len() {
            let n = (var + 2).max(self.vals.len() * 2);
            self.vals.resize(n, 0); self.watches.resize(n * 2, Vec::new());
        }
    }
    fn add_clause(&mut self, norm: Vec<i32>) {
        if let Some(m) = norm.iter().map(|l| l.unsigned_abs() as usize).max() { self.ensure_var(m); }
        let cid = self.clauses.len();
        match norm.len() {
            0 => self.empty_present = true, 1 => self.units.push(cid),
            _ => { self.watches[lit_code(norm[0])].push(cid); self.watches[lit_code(norm[1])].push(cid); }
        }
        self.index.entry(norm.clone()).or_default().push(cid);
        self.clauses.push(Clause { alive: true, lits: norm });
    }
    fn delete_clause(&mut self, norm: &[i32]) {
        if let Some(stack) = self.index.get_mut(norm) {
            while let Some(cid) = stack.pop() { if self.clauses[cid].alive { self.clauses[cid].alive = false; break; } }
        }
    }
    #[inline]
    fn enqueue(&mut self, lit: i32) -> bool {
        let lv = lit_val(&self.vals, lit);
        if lv == -1 { return false; }
        if lv == 0 { self.vals[lit.unsigned_abs() as usize] = lit.signum() as i8; self.trail.push(lit); }
        true
    }
    fn bcp_rup(&mut self, assumes: &[i32]) -> bool {
        if self.empty_present { return true; }
        self.trail.clear(); let mut conflict = false;
        'outer: {
            let mut ui = 0;
            while ui < self.units.len() {
                let cid = self.units[ui];
                if !self.clauses[cid].alive { self.units.swap_remove(ui); continue; }
                ui += 1;
                if !self.enqueue(self.clauses[cid].lits[0]) { conflict = true; break 'outer; }
            }
            for &lit in assumes {
                self.ensure_var(lit.unsigned_abs() as usize);
                if !self.enqueue(-lit) { conflict = true; break 'outer; }
            }
            let mut q = 0usize;
            while q < self.trail.len() {
                let fc = lit_code(-self.trail[q]); q += 1;
                let ws = std::mem::take(&mut self.watches[fc]);
                for (i, &cid) in ws.iter().enumerate() {
                    if !self.clauses[cid].alive { continue; }
                    if lit_code(self.clauses[cid].lits[0]) == fc { self.clauses[cid].lits.swap(0, 1); }
                    if lit_val(&self.vals, self.clauses[cid].lits[0]) == 1 { self.watches[fc].push(cid); continue; }
                    if let Some(k) = (2..self.clauses[cid].lits.len()).find(|&k| lit_val(&self.vals, self.clauses[cid].lits[k]) != -1) {
                        self.clauses[cid].lits.swap(1, k); self.watches[lit_code(self.clauses[cid].lits[1])].push(cid);
                    } else {
                        self.watches[fc].push(cid);
                        if !self.enqueue(self.clauses[cid].lits[0]) {
                            self.watches[fc].extend_from_slice(&ws[i + 1..]); conflict = true; break 'outer;
                        }
                    }
                }
            }
        }
        for &l in &self.trail { self.vals[l.unsigned_abs() as usize] = 0; }
        conflict
    }
    fn verify_rat(&mut self, raw_clause: &[i32]) -> bool {
        let (neg_p, mut merged, mut norm) = (-raw_clause[0], Vec::with_capacity(32), Vec::with_capacity(32));
        for cid in 0..self.clauses.len() {
            if !self.clauses[cid].alive || !self.clauses[cid].lits.contains(&neg_p) { continue; }
            merged.clear(); merged.extend_from_slice(raw_clause);
            merged.extend(self.clauses[cid].lits.iter().copied().filter(|&l| l != neg_p));
            if normalize_into(&merged, &mut norm) && !self.bcp_rup(&norm) { return false; }
        }
        true
    }
}

pub fn verify_drat_core(n_vars: usize, clause_ptr: &[u32], clause_lits: &[i32], proof_path: &str) -> (bool, String) {
    let Ok(f) = File::open(proof_path) else { return (false, format!("DRAT_IO_ERROR:cannot open {proof_path}")); };
    let (mut db, mut norm, mut lits) = (DratDb::new(n_vars), Vec::with_capacity(16), Vec::with_capacity(16));
    for w in clause_ptr.windows(2) { if normalize_into(&clause_lits[(w[0] as usize)..(w[1] as usize)], &mut norm) { db.add_clause(norm.clone()); } }
    let (mut step, mut reader, mut line) = (0usize, BufReader::with_capacity(65536, f), String::new());
    while match reader.read_line(&mut line) { Ok(n) => n, Err(e) => return (false, format!("DRAT_IO_ERROR:{e}")) } > 0 {
        let mut toks = line.split_whitespace().peekable();
        if toks.peek().is_none() { line.clear(); continue; }
        let is_del = toks.peek() == Some(&"d"); if is_del { toks.next(); }
        lits.clear(); let mut saw_zero = false;
        for tok in toks {
            let Ok(v) = tok.parse::<i32>() else { return (false, format!("DRAT_PARSE_ERROR:{step}")); };
            if v == i32::MIN { return (false, "DRAT_LITERAL_OVERFLOW".into()); }
            if v == 0 { saw_zero = true; break; } else { lits.push(v); }
        }
        line.clear(); if !saw_zero { return (false, format!("DRAT_UNTERMINATED_LINE:{step}")); }
        step += 1;
        if is_del { if normalize_into(&lits, &mut norm) { db.delete_clause(&norm); } continue; }
        if lits.is_empty() { return if db.bcp_rup(&[]) { (true, "UNSAT_CERTIFIED_DRAT_NATIVE".into()) } else { (false, "DRAT_EMPTY_CLAUSE_NOT_RUP".into()) }; }
        if !normalize_into(&lits, &mut norm) { continue; }
        if !db.bcp_rup(&norm) && !db.verify_rat(&lits) { return (false, format!("DRAT_STEP_REJECTED:{step}")); }
        db.add_clause(norm.clone());
    }
    (false, "DRAT_MISSING_EMPTY_CLAUSE".into())
}
