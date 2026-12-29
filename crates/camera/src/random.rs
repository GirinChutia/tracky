//! A small generator with a fixed seed, so that the same images always give the
//! same motion.

/// `SplitMix64` (Steele, Lea and Flood, 2014): a counter that steps by the golden
/// ratio constant, scrambled by two multiply-xor rounds. Its output is good
/// enough for sampling and costs a few instructions.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator that starts from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `0..n`. Zero when `n` is zero.
    pub fn below(&mut self, n: usize) -> usize {
        // The high 64 bits of a 64 by 64 bit product: no division, and the bias
        // is below 2^-64 for any n that fits in memory.
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}
