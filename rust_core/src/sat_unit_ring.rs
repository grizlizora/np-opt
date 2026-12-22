//! Wait-free 128-byte-aligned Unit Clause Ring Buffer for 5-core SAT portfolio sharing.

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};

const RING_CAP: usize = 1024;
const DEDUP_WORDS: usize = 32; // 2048-bit atomic bloom/dedup bitset

#[repr(align(128))]
struct PaddedCursor(AtomicUsize);
#[repr(align(128))]
struct PaddedSlots([AtomicI32; RING_CAP]);
#[repr(align(128))]
struct PaddedSeen([AtomicU64; DEDUP_WORDS]);

/// Lock-free unit clause ring shared across parallel Kissat portfolio workers (false-sharing free).
pub struct UnitClauseRing {
    write_pos: PaddedCursor,
    slots: PaddedSlots,
    seen: PaddedSeen,
}

impl UnitClauseRing {
    pub fn new() -> Self {
        Self {
            write_pos: PaddedCursor(AtomicUsize::new(0)),
            slots: PaddedSlots(std::array::from_fn(|_| AtomicI32::new(0))),
            seen: PaddedSeen(std::array::from_fn(|_| AtomicU64::new(0))),
        }
    }

    #[inline]
    fn bloom_bits(lit: i32) -> ((usize, u64), (usize, u64)) {
        let code = ((lit.unsigned_abs() as u64) << 1) | u64::from(lit < 0);
        let mask = (DEDUP_WORDS * 64) - 1;
        let h1 = (code as usize) & mask;
        let h2 = ((code.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize) & mask;
        ((h1 >> 6, 1u64 << (h1 & 63)), (h2 >> 6, 1u64 << (h2 & 63)))
    }

    #[inline]
    pub fn push(&self, lit: i32) -> bool {
        if lit == 0 { return false; }
        let ((w1, m1), (w2, m2)) = Self::bloom_bits(lit);
        let hit1 = (self.seen.0[w1].fetch_or(m1, Ordering::AcqRel) & m1) != 0;
        let hit2 = (self.seen.0[w2].fetch_or(m2, Ordering::AcqRel) & m2) != 0;
        if hit1 && hit2 { return false; }
        let idx = self.write_pos.0.fetch_add(1, Ordering::AcqRel);
        if idx < RING_CAP {
            self.slots.0[idx].store(lit, Ordering::Release);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.write_pos.0.load(Ordering::Acquire).min(RING_CAP)
    }
}

pub struct WorkerShareView<'a> {
    pub ring: &'a UnitClauseRing,
    pub read_cursor: usize,
}

impl<'a> WorkerShareView<'a> {
    pub fn new(ring: &'a UnitClauseRing) -> Self { Self { ring, read_cursor: 0 } }
}

pub extern "C" fn on_learn_unit_cb(state: *mut c_void, lit: c_int) {
    let view = unsafe { &mut *(state as *mut WorkerShareView<'_>) };
    view.ring.push(lit);
}

pub extern "C" fn pop_shared_unit_cb(state: *mut c_void) -> c_int {
    let view = unsafe { &mut *(state as *mut WorkerShareView<'_>) };
    if view.read_cursor >= RING_CAP { return 0; }
    let lit = view.ring.slots.0[view.read_cursor].load(Ordering::Acquire);
    if lit != 0 {
        view.read_cursor += 1;
        lit as c_int
    } else {
        0
    }
}
