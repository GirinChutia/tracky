//! A similarity (turn, scale and shift) fitted to the followed corners, robustly.
//!
//! A similarity has four numbers: `x' = a x - b y + tx` and `y' = b x + a y + ty`,
//! so that `a + i b` is a turn and a scale in one complex number. A flat background
//! seen by a camera that pans, tilts, rolls or zooms is covered exactly. Lens
//! distortion and perspective are left out: when few corners agree, four numbers are
//! steadier than the six of an affine fit.
//!
//! Corners on objects that move by themselves disagree with the camera. RANSAC
//! (Fischler and Bolles, 1981) finds the largest group that agrees with one model.

use crate::random::SplitMix64;

/// Most rounds of random pairs. The stop rule usually ends earlier.
pub const ROUNDS: usize = 200;

/// Stop once a round's pair is all inliers with this probability.
const CONFIDENCE: f64 = 0.99;

/// A pair agrees with a model if its end is within this many pixels of where the
/// model puts its start.
const AGREE_PX: f64 = 1.0;

/// The squared length below which two corners give a poor turn and scale. The
/// corners are then not a sample worth a round.
const MIN_BASELINE_SQUARED: f64 = 4.0;

/// `x' = a x - b y + tx`, `y' = b x + a y + ty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    /// The turn and scale, real part.
    pub a: f64,
    /// The turn and scale, imaginary part.
    pub b: f64,
    /// Shift in x.
    pub tx: f64,
    /// Shift in y.
    pub ty: f64,
}

impl Similarity {
    /// Where the model puts the point `(x, y)`.
    #[must_use]
    pub fn apply(&self, x: f64, y: f64) -> [f64; 2] {
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }
}

/// The similarity that sends the start of two pairs to their ends. Pairs are
/// `[start x, start y, end x, end y]`. `None` if the starts are too close.
fn two_point(p: [f64; 4], q: [f64; 4]) -> Option<Similarity> {
    let (sx, sy) = (q[0] - p[0], q[1] - p[1]);
    let (vx, vy) = (q[2] - p[2], q[3] - p[3]);
    let len2 = sx * sx + sy * sy;
    if len2 < MIN_BASELINE_SQUARED {
        return None;
    }
    // (a + i b) = v / s, as a complex division.
    let a = (vx * sx + vy * sy) / len2;
    let b = (vy * sx - vx * sy) / len2;
    Some(Similarity {
        a,
        b,
        tx: p[2] - (a * p[0] - b * p[1]),
        ty: p[3] - (b * p[0] + a * p[1]),
    })
}

fn agrees(model: &Similarity, pair: &[f64; 4]) -> bool {
    let [x, y] = model.apply(pair[0], pair[1]);
    let (dx, dy) = (x - pair[2], y - pair[3]);
    dx * dx + dy * dy <= AGREE_PX * AGREE_PX
}

/// The similarity with the least squared distances to the ends, in closed form.
///
/// Centred on the centroids, the normal equations reduce to two sums, so no
/// matrix is solved. The sums are in `f64`, because centred corner coordinates
/// over a few hundred pairs lose several digits in `f32`.
#[must_use]
pub fn least_squares(pairs: &[[f64; 4]]) -> Option<Similarity> {
    let n = pairs.len() as f64;
    if pairs.len() < 2 {
        return None;
    }
    let (mut sx, mut sy, mut ox, mut oy) = (0.0, 0.0, 0.0, 0.0);
    for p in pairs {
        sx += p[0];
        sy += p[1];
        ox += p[2];
        oy += p[3];
    }
    let (cx, cy, dx, dy) = (sx / n, sy / n, ox / n, oy / n);
    let (mut spread, mut dot, mut cross) = (0.0, 0.0, 0.0);
    for p in pairs {
        let (u, v) = (p[0] - cx, p[1] - cy);
        let (big_u, big_v) = (p[2] - dx, p[3] - dy);
        spread += u * u + v * v;
        dot += u * big_u + v * big_v;
        cross += u * big_v - v * big_u;
    }
    // All starts in one place: no turn or scale can be read from them.
    if spread.is_nan() || spread <= 0.0 {
        return None;
    }
    let a = dot / spread;
    let b = cross / spread;
    Some(Similarity {
        a,
        b,
        tx: dx - (a * cx - b * cy),
        ty: dy - (b * cx + a * cy),
    })
}

/// How many rounds are enough, given the share of pairs that agree with the best
/// model so far. At least `rounds` already run; at most `ROUNDS`.
fn rounds_needed(count: usize, n: usize, rounds: usize) -> usize {
    let w = count as f64 / n as f64;
    // A round draws two pairs, and both must agree.
    let p = w * w;
    if p >= 1.0 {
        return rounds;
    }
    let misses = (1.0 - CONFIDENCE).ln() / (1.0 - p).ln();
    (misses.ceil() as usize).clamp(rounds, ROUNDS)
}

/// Fits a similarity to `pairs` with RANSAC, then refines it by least squares on
/// the pairs that agree with it, and once more on the pairs that agree with that.
///
/// Returns the model and how many pairs agree with it, or `None` if no model
/// could be formed. `agreeing` is scratch space. `rng` gives the random pairs.
pub fn robust(
    pairs: &[[f64; 4]],
    rng: &mut SplitMix64,
    agreeing: &mut Vec<[f64; 4]>,
) -> Option<(Similarity, usize)> {
    let n = pairs.len();
    if n < 2 {
        return None;
    }
    let mut best: Option<Similarity> = None;
    let mut best_count = 0;
    let mut rounds = 0;
    let mut needed = ROUNDS;
    while rounds < needed {
        rounds += 1;
        let i = rng.below(n);
        // A second index different from the first, drawn from the others.
        let mut j = rng.below(n - 1);
        if j >= i {
            j += 1;
        }
        if let Some(model) = two_point(pairs[i], pairs[j]) {
            let count = pairs.iter().filter(|p| agrees(&model, p)).count();
            if count > best_count {
                best_count = count;
                best = Some(model);
                needed = rounds_needed(count, n, rounds);
            }
        }
    }
    let first = best?;
    agreeing.clear();
    agreeing.extend(pairs.iter().filter(|p| agrees(&first, p)));
    let second = least_squares(agreeing)?;
    agreeing.clear();
    agreeing.extend(pairs.iter().filter(|p| agrees(&second, p)));
    let third = least_squares(agreeing)?;
    agreeing.clear();
    agreeing.extend(pairs.iter().filter(|p| agrees(&third, p)));
    Some((third, agreeing.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_needs_two_agreeing_pairs() {
        // Half the pairs agree, so a round is all inliers with p = 0.5 * 0.5 = 0.25.
        // Then ln(0.01) / ln(0.75) = 16.008 misses, so 17 rounds. With p = 0.5 it
        // would be 7.
        assert_eq!(rounds_needed(50, 100, 0), 17);
        // Every pair agrees: one round is enough, and no more are asked for.
        assert_eq!(rounds_needed(100, 100, 3), 3);
    }

    #[test]
    fn a_pair_agrees_within_one_pixel() {
        let identity = Similarity {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
        };
        // A start at (10, 10) whose end is 0.9 px and 1.5 px away from the model.
        assert!(agrees(&identity, &[10.0, 10.0, 10.9, 10.0]));
        assert!(!agrees(&identity, &[10.0, 10.0, 11.5, 10.0]));
    }
}
