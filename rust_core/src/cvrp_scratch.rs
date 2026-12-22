//! Zero-allocation per-island CVRP scratchpad with O(1) stamp resets (K1 <= 120L).

/// Pre-allocated buffers mutated in-place by Split, Granular LS, SWAP*, and Ruin-Recreate.
pub struct CvrpScratch {
    pub prefs: Vec<Vec<i64>>,
    pub loc: Vec<(usize, usize)>,
    pub dlb: Vec<u32>,
    pub dlb_stamp: u32,
    pub dp: Vec<f64>,
    pub pred: Vec<usize>,
    pub removed: Vec<usize>,
    pub seen_stamp: Vec<u32>,
    pub cur_stamp: u32,
    pub loads: Vec<i64>,
    pub bboxes: Vec<[f64; 4]>,
    pub giant: Vec<usize>,
    pub child_giant: Vec<usize>,
    pub used_ox: Vec<u32>,
    pub ox_stamp: u32,
    pub t1_in_2: Vec<[(f64, usize); 3]>,
    pub t2_in_1: Vec<[(f64, usize); 3]>,
    pub tail_u: Vec<usize>,
    pub tail_v: Vec<usize>,
}

impl CvrpScratch {
    pub fn new(n_nodes: usize) -> Self {
        let cap = n_nodes.max(4);
        Self {
            prefs: (0..(cap / 2).max(16)).map(|_| Vec::with_capacity(32)).collect(),
            loc: vec![(0, 0); cap],
            dlb: vec![0u32; cap],
            dlb_stamp: 1,
            dp: vec![f64::INFINITY; cap + 1],
            pred: vec![0usize; cap + 1],
            removed: Vec::with_capacity(cap),
            seen_stamp: vec![0u32; cap],
            cur_stamp: 1,
            loads: Vec::with_capacity(cap),
            bboxes: Vec::with_capacity(cap),
            giant: Vec::with_capacity(cap),
            child_giant: Vec::with_capacity(cap),
            used_ox: vec![0u32; cap + 2],
            ox_stamp: 1,
            t1_in_2: Vec::with_capacity(64),
            t2_in_1: Vec::with_capacity(64),
            tail_u: Vec::with_capacity(64),
            tail_v: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub fn next_seen_stamp(&mut self) -> u32 {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.seen_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.cur_stamp
    }

    #[inline]
    pub fn next_dlb_stamp(&mut self) -> u32 {
        self.dlb_stamp = self.dlb_stamp.wrapping_add(1);
        if self.dlb_stamp == 0 {
            self.dlb.fill(0);
            self.dlb_stamp = 1;
        }
        self.dlb_stamp
    }

    #[inline]
    pub fn next_ox_stamp(&mut self) -> u32 {
        self.ox_stamp = self.ox_stamp.wrapping_add(1);
        if self.ox_stamp == 0 {
            self.used_ox.fill(0);
            self.ox_stamp = 1;
        }
        self.ox_stamp
    }

    #[inline]
    pub fn ensure_route_slots(&mut self, nr: usize) {
        while self.prefs.len() < nr {
            self.prefs.push(Vec::with_capacity(32));
        }
    }
}
