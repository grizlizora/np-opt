//! Hardware-aligned counters, cross-platform P-core rayon pool, and O(1) 64-bit nogood filter.

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Cache-line-padded atomic counter (128-byte alignment covers both 64B x86_64 and 128B arm64).
#[repr(align(128))]
pub struct PaddedAtomicU64 { inner: AtomicU64 }

impl PaddedAtomicU64 {
    pub const fn new(v: u64) -> Self { Self { inner: AtomicU64::new(v) } }
    #[inline] pub fn fetch_add(&self, delta: u64) -> u64 { self.inner.fetch_add(delta, Ordering::Relaxed) }
    #[inline] pub fn load(&self) -> u64 { self.inner.load(Ordering::Relaxed) }

    #[inline]
    pub fn store_min_f64(&self, cand: f64) {
        let mut cur = self.inner.load(Ordering::Relaxed);
        while cand < f64::from_bits(cur) {
            match self.inner.compare_exchange_weak(cur, cand.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

static DETECTED_PCORES: OnceLock<usize> = OnceLock::new();
static PCORE_POOL: OnceLock<ThreadPool> = OnceLock::new();

/// Detect P-core count (macOS `hw.perflevel0.physicalcpu`) or hardware threads (Linux/Windows).
pub fn detect_pcores() -> usize {
    *DETECTED_PCORES.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            if let Ok(out) = std::process::Command::new("sysctl")
                .args(["-n", "hw.perflevel0.physicalcpu"])
                .output()
            {
                if out.status.success() {
                    if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                        if n > 0 { return n.clamp(1, 64); }
                    }
                }
            }
        }
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 64)
    })
}

/// Resolve thread count: `0` -> auto-detected P-cores/CPUs; `>= 1` -> exact explicit count (1..=32).
#[inline]
pub fn resolve_threads(requested: usize) -> usize {
    if requested == 0 { detect_pcores().clamp(1, 32) } else { requested.clamp(1, 32) }
}

/// Initialize or retrieve the P-core-sized rayon pool (cross-platform macOS/Linux/Windows).
pub fn pcore_pool(max_threads: usize) -> &'static ThreadPool {
    PCORE_POOL.get_or_init(|| {
        let n = if max_threads == 0 { detect_pcores() } else { max_threads.max(detect_pcores()) };
        ThreadPoolBuilder::new().num_threads(n.clamp(1, 32)).build().expect("rayon pool")
    })
}

/// Fast deterministic SplitMix64 RNG (zero heap allocations).
#[derive(Clone, Copy)]
pub struct FastRng { state: u64 }

impl FastRng {
    #[inline] pub fn new(seed: u64) -> Self { Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) } }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 { 0 } else { (self.next_u64() as usize) % bound }
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// O(1) 64-bit packed-tuple nogood Bloom filter checked on 2-4 newly formed edges.
#[allow(dead_code)]
pub struct NogoodFilter { bits: Vec<u64>, mask: usize, hits: u64 }

#[allow(dead_code)]
impl NogoodFilter {
    pub fn new(pow2_words: usize) -> Self {
        let words = pow2_words.max(64).next_power_of_two();
        Self { bits: vec![0u64; words], mask: (words * 64) - 1, hits: 0 }
    }

    #[inline]
    fn pack_edge(u: usize, v: usize) -> u64 {
        let (a, b) = if u <= v { (u as u64, v as u64) } else { (v as u64, u as u64) };
        let mut x = (a << 32) | b;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^ (x >> 27)
    }

    #[inline]
    pub fn insert_edge(&mut self, u: usize, v: usize) {
        let h = Self::pack_edge(u, v);
        let (i1, i2) = ((h as usize) & self.mask, ((h >> 17) as usize) & self.mask);
        self.bits[i1 >> 6] |= 1u64 << (i1 & 63);
        self.bits[i2 >> 6] |= 1u64 << (i2 & 63);
    }

    #[inline]
    pub fn contains_edge(&mut self, u: usize, v: usize) -> bool {
        let h = Self::pack_edge(u, v);
        let (i1, i2) = ((h as usize) & self.mask, ((h >> 17) as usize) & self.mask);
        let hit = ((self.bits[i1 >> 6] >> (i1 & 63)) & 1) != 0 && ((self.bits[i2 >> 6] >> (i2 & 63)) & 1) != 0;
        if hit { self.hits += 1; }
        hit
    }

    pub fn clear(&mut self) { self.bits.fill(0); }
    pub fn hits(&self) -> u64 { self.hits }
}
