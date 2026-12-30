//! Constant-velocity Kalman filter for one box coordinate across many tracks.
//!
//! A box state is `cx, cy, w, h` and their velocities. With independent noise the
//! 8x8 filter splits into four 2-state filters, one per coordinate, so no matrix
//! is ever inverted. Each [`Coord`] holds one coordinate of every track.
//!
//! The model of one coordinate is `dp = v dt + dW_pos`, `dv = dW_vel`. Its process
//! noise over `dt` is the exact integral, so predicting over `dt1` and then `dt2`
//! (with the same sizes) equals predicting over `dt1 + dt2`.
//!
//! # Numerical safety
//!
//! The covariance is `[[p_pp, p_pv], [p_pv, p_vv]]`. Starting from a diagonal,
//! `p_pv` never turns negative, so [`Coord::predict`] only adds non-negative
//! terms and cannot cancel. [`Coord::correct`] uses `a = r / (p_pp + r)`:
//! `p_pp' = p_pp a` and `p_pv' = p_pv a` are exact products. Only
//! `p_vv' = p_vv - p_pv^2 / (p_pp + r)` subtracts. For a positive semidefinite
//! prior it is at least `p_vv a`, so it is held at that bound against rounding,
//! which gives `p_vv' > 0` and `p_pp' p_vv' >= p_pv'^2`. The Joseph form costs
//! more and also subtracts, so it gives no such bound.
//!
//! # Errors
//!
//! Slices of the wrong length and rows out of range panic.

/// Variances of the noise, each relative to the box size squared: the variance
/// used for a box of size `s` pixels is `value * s * s`.
///
/// `r` must be positive and the others non-negative (`var_pos` positive if the
/// covariance is to stay positive). All must be finite. The caller checks this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    /// Position process noise intensity, per second.
    pub q_pos: f32,
    /// Velocity process noise intensity, per second cubed.
    pub q_vel: f32,
    /// Measurement noise variance.
    pub r: f32,
    /// Position variance of a new track.
    pub var_pos: f32,
    /// Velocity variance of a new track, per second squared.
    pub var_vel: f32,
}

/// Measurement variance of one coordinate of a box `size` pixels across, with
/// noise variance `r` per squared box size and scale `r_scale` (1.0 for none).
#[inline]
#[must_use]
pub fn measurement_variance(r: f32, size: f32, r_scale: f32) -> f32 {
    r * r_scale * (size * size)
}

/// Filter state of one coordinate, one entry per track. All five vectors have
/// the same length.
#[derive(Clone, Debug, Default)]
pub struct Coord {
    /// Position, in pixels.
    pub pos: Vec<f32>,
    /// Velocity, in pixels per second.
    pub vel: Vec<f32>,
    /// Position variance.
    pub p_pp: Vec<f32>,
    /// Position and velocity covariance.
    pub p_pv: Vec<f32>,
    /// Velocity variance.
    pub p_vv: Vec<f32>,
}

impl Coord {
    /// No tracks, with room for `capacity`.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pos: Vec::with_capacity(capacity),
            vel: Vec::with_capacity(capacity),
            p_pp: Vec::with_capacity(capacity),
            p_pv: Vec::with_capacity(capacity),
            p_vv: Vec::with_capacity(capacity),
        }
    }

    /// Start row `row` at `pos` with zero velocity. `size` is the box size in
    /// pixels that scales the initial variances.
    pub fn set_initial(&mut self, row: usize, pos: f32, size: f32, noise: Noise) {
        let s2 = size * size;
        self.pos[row] = pos;
        self.vel[row] = 0.0;
        self.p_pp[row] = noise.var_pos * s2;
        self.p_pv[row] = 0.0;
        self.p_vv[row] = noise.var_vel * s2;
    }

    /// Move every row forward by `dt` seconds. `size[i]` is the box size in
    /// pixels that scales the process noise of row `i`.
    ///
    /// Precondition: `dt` is finite and not negative.
    ///
    /// # Panics
    ///
    /// If `size` does not have one entry per row.
    pub fn predict(&mut self, dt: f32, noise: Noise, size: &[f32]) {
        debug_assert!(dt >= 0.0 && dt.is_finite(), "dt must be >= 0, got {dt}");
        let n = self.pos.len();
        assert_eq!(size.len(), n, "one size per row");

        let pos = &mut self.pos[..n];
        let vel = &self.vel[..n];
        let p_pp = &mut self.p_pp[..n];
        let p_pv = &mut self.p_pv[..n];
        let p_vv = &mut self.p_vv[..n];
        let size = &size[..n];
        let q_pp = noise.q_pos * dt + noise.q_vel * (dt * dt * dt / 3.0);
        let q_pv = noise.q_vel * (dt * dt / 2.0);
        let q_vv = noise.q_vel * dt;
        for i in 0..n {
            let s2 = size[i] * size[i];
            pos[i] += vel[i] * dt;
            p_pp[i] += dt * (2.0 * p_pv[i] + dt * p_vv[i]) + q_pp * s2;
            p_pv[i] += dt * p_vv[i] + q_pv * s2;
            p_vv[i] += q_vv * s2;
        }
    }

    /// Move every row forward by `dt` seconds with unit box size.
    ///
    /// This is [`Coord::predict`] with `size[i] == 1.0` for every row: the
    /// process noise is not scaled by any box size. Used for continuous,
    /// unwrapped angles in radians.
    ///
    /// Precondition: `dt` is finite and not negative.
    pub fn predict_unit(&mut self, dt: f32, noise: Noise) {
        debug_assert!(dt >= 0.0 && dt.is_finite(), "dt must be >= 0, got {dt}");
        let n = self.pos.len();
        let pos = &mut self.pos[..n];
        let vel = &self.vel[..n];
        let p_pp = &mut self.p_pp[..n];
        let p_pv = &mut self.p_pv[..n];
        let p_vv = &mut self.p_vv[..n];
        let q_pp = noise.q_pos * dt + noise.q_vel * (dt * dt * dt / 3.0);
        let q_pv = noise.q_vel * (dt * dt / 2.0);
        let q_vv = noise.q_vel * dt;
        for i in 0..n {
            pos[i] += vel[i] * dt;
            p_pp[i] += dt * (2.0 * p_pv[i] + dt * p_vv[i]) + q_pp;
            p_pv[i] += dt * p_vv[i] + q_pv;
            p_vv[i] += q_vv;
        }
    }

    /// Correct the rows in `rows` with angle measurements of unit box size.
    ///
    /// This is [`Coord::correct`] with `size[k] == 1.0` for every measurement: the
    /// measurement variance is `noise.r * r_scale[k]`. Entry `k` of `z` and
    /// `r_scale` belongs to row `rows[k]`.
    ///
    /// Precondition: the rows are unique.
    ///
    /// # Panics
    ///
    /// If the slice lengths differ or a row is out of range.
    pub fn correct_unit(&mut self, rows: &[u32], z: &[f32], r_scale: &[f32], noise: Noise) {
        let m = rows.len();
        assert!(
            z.len() == m && r_scale.len() == m,
            "rows, z and r_scale must have the same length"
        );
        let n = self.pos.len();
        let pos = &mut self.pos[..n];
        let vel = &mut self.vel[..n];
        let p_pp = &mut self.p_pp[..n];
        let p_pv = &mut self.p_pv[..n];
        let p_vv = &mut self.p_vv[..n];
        let (z, r_scale) = (&z[..m], &r_scale[..m]);
        for k in 0..m {
            let i = rows[k] as usize;
            let r = measurement_variance(noise.r, 1.0, r_scale[k]);
            debug_assert!(r > 0.0, "measurement variance must be positive");
            let (pp, pv, vv) = (p_pp[i], p_pv[i], p_vv[i]);
            let inv = 1.0 / (pp + r);
            let a = r * inv;
            let gain_vel = pv * inv;
            let innovation = z[k] - pos[i];
            pos[i] += pp * inv * innovation;
            vel[i] += gain_vel * innovation;
            p_pp[i] = pp * a;
            p_pv[i] = pv * a;
            let reduced = vv - gain_vel * pv;
            let bound = vv * a;
            p_vv[i] = if reduced > bound { reduced } else { bound };
        }
    }

    /// Correct the rows in `rows` with position measurements. Entry `k` of each
    /// slice belongs to row `rows[k]`: the measurement `z` and box size `size` in
    /// pixels, and `r_scale`, a positive factor on the measurement variance
    /// (1.0 for none).
    ///
    /// Precondition: the rows are unique.
    ///
    /// # Panics
    ///
    /// If the slice lengths differ or a row is out of range.
    pub fn correct(
        &mut self,
        rows: &[u32],
        z: &[f32],
        size: &[f32],
        r_scale: &[f32],
        noise: Noise,
    ) {
        let m = rows.len();
        assert!(
            z.len() == m && size.len() == m && r_scale.len() == m,
            "rows, z, size and r_scale must have the same length"
        );
        let n = self.pos.len();
        let pos = &mut self.pos[..n];
        let vel = &mut self.vel[..n];
        let p_pp = &mut self.p_pp[..n];
        let p_pv = &mut self.p_pv[..n];
        let p_vv = &mut self.p_vv[..n];
        let (z, size, r_scale) = (&z[..m], &size[..m], &r_scale[..m]);

        for k in 0..m {
            let i = rows[k] as usize;
            let r = measurement_variance(noise.r, size[k], r_scale[k]);
            debug_assert!(r > 0.0, "measurement variance must be positive");
            let (pp, pv, vv) = (p_pp[i], p_pv[i], p_vv[i]);
            let inv = 1.0 / (pp + r);
            let a = r * inv;
            let gain_vel = pv * inv;
            let innovation = z[k] - pos[i];
            pos[i] += pp * inv * innovation;
            vel[i] += gain_vel * innovation;
            p_pp[i] = pp * a;
            p_pv[i] = pv * a;
            let reduced = vv - gain_vel * pv;
            let bound = vv * a;
            p_vv[i] = if reduced > bound { reduced } else { bound };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOISE: Noise = Noise {
        q_pos: 0.01,
        q_vel: 0.05,
        r: 0.0025,
        var_pos: 0.01,
        var_vel: 1.0,
    };

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in `[lo, hi)`.
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
    }

    /// The textbook filter for one coordinate, with full 2x2 matrices in f64.
    #[derive(Clone, Copy)]
    struct Reference {
        x: [f64; 2],
        p: [[f64; 2]; 2],
    }

    type M = [[f64; 2]; 2];

    fn mul(a: M, b: M) -> M {
        let mut c = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
            }
        }
        c
    }

    fn transpose(a: M) -> M {
        [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
    }

    impl Reference {
        fn new(z: f64, size: f64, n: Noise) -> Self {
            let s2 = size * size;
            Self {
                x: [z, 0.0],
                p: [
                    [f64::from(n.var_pos) * s2, 0.0],
                    [0.0, f64::from(n.var_vel) * s2],
                ],
            }
        }

        fn predict(&mut self, dt: f64, size: f64, n: Noise) {
            let s2 = size * size;
            let (qp, qv) = (f64::from(n.q_pos) * s2, f64::from(n.q_vel) * s2);
            let f = [[1.0, dt], [0.0, 1.0]];
            self.x[0] += dt * self.x[1];
            self.p = mul(mul(f, self.p), transpose(f));
            self.p[0][0] += qp * dt + qv * dt.powi(3) / 3.0;
            self.p[0][1] += qv * dt * dt / 2.0;
            self.p[1][0] += qv * dt * dt / 2.0;
            self.p[1][1] += qv * dt;
        }

        fn correct(&mut self, z: f64, size: f64, r_scale: f64, n: Noise) {
            let r = f64::from(n.r) * r_scale * size * size;
            let s = self.p[0][0] + r;
            let k = [self.p[0][0] / s, self.p[1][0] / s];
            let a = [[1.0 - k[0], 0.0], [-k[1], 1.0]];
            let y = z - self.x[0];
            self.x = [self.x[0] + k[0] * y, self.x[1] + k[1] * y];
            let mut p = mul(mul(a, self.p), transpose(a));
            for i in 0..2 {
                for j in 0..2 {
                    p[i][j] += k[i] * r * k[j];
                }
            }
            self.p = p;
        }
    }

    fn coord(n: usize) -> Coord {
        Coord {
            pos: vec![0.0; n],
            vel: vec![0.0; n],
            p_pp: vec![0.0; n],
            p_pv: vec![0.0; n],
            p_vv: vec![0.0; n],
        }
    }

    fn rel(a: f32, b: f64) -> f64 {
        (f64::from(a) - b).abs() / b.abs().max(1e-12)
    }

    /// Largest position error (pixels) and relative covariance error against f64
    /// over random runs with coordinates near `offset`.
    fn compare(offset: f32, seed: u64) -> (f64, f64) {
        let mut rng = Rng(seed);
        let (mut pos_err, mut cov_err) = (0.0f64, 0.0f64);
        for n in [1usize, 3, 4, 5, 8, 9, 17, 33] {
            let mut c = coord(n);
            let mut refs = Vec::new();
            for i in 0..n {
                let size = rng.range(10.0, 300.0);
                let z = offset + rng.range(-50.0, 50.0);
                c.set_initial(i, z, size, NOISE);
                refs.push(Reference::new(z.into(), size.into(), NOISE));
            }
            for _ in 0..300 {
                let dt = rng.range(0.0, 0.1);
                let size: Vec<f32> = (0..n).map(|_| rng.range(10.0, 300.0)).collect();
                c.predict(dt, NOISE, &size);
                for (i, r) in refs.iter_mut().enumerate() {
                    r.predict(dt.into(), size[i].into(), NOISE);
                }
                // A random subset, in reverse order.
                let rows: Vec<u32> = (0..n as u32)
                    .rev()
                    .filter(|_| rng.next() % 4 != 0)
                    .collect();
                let z: Vec<f32> = rows
                    .iter()
                    .map(|_| offset + rng.range(-50.0, 50.0))
                    .collect();
                let s: Vec<f32> = rows.iter().map(|_| rng.range(10.0, 300.0)).collect();
                let m: Vec<f32> = rows.iter().map(|_| rng.range(0.2, 5.0)).collect();
                c.correct(&rows, &z, &s, &m, NOISE);
                for (k, &row) in rows.iter().enumerate() {
                    refs[row as usize].correct(z[k].into(), s[k].into(), m[k].into(), NOISE);
                }
                for (i, r) in refs.iter().enumerate() {
                    pos_err = pos_err.max((f64::from(c.pos[i]) - r.x[0]).abs());
                    let vel_scale = r.p[1][1].sqrt().max(r.x[1].abs());
                    cov_err = cov_err
                        .max((f64::from(c.vel[i]) - r.x[1]).abs() / vel_scale)
                        .max(rel(c.p_pp[i], r.p[0][0]))
                        .max(rel(c.p_pv[i], r.p[0][1]))
                        .max(rel(c.p_vv[i], r.p[1][1]));
                }
            }
        }
        (pos_err, cov_err)
    }

    #[test]
    fn matches_f64_reference() {
        // Bounds are a few times the measured errors.
        for (offset, pos_bound) in [(100.0, 2e-3), (2_000.0, 1e-2), (100_000.0, 0.5)] {
            let (pos, other) = compare(offset, 7);
            println!("offset {offset}: position error {pos:.2e} px, other {other:.2e}");
            assert!(pos < pos_bound, "offset {offset}: {pos}");
            // At 1e5 px the rounding of positions reaches the velocities.
            let bound = if offset > 10_000.0 { 5e-2 } else { 1e-3 };
            assert!(other < bound, "offset {offset}: {other}");
        }
    }

    fn check_covariance(c: &Coord, step: usize) {
        for i in 0..c.pos.len() {
            let (pp, pv, vv) = (
                f64::from(c.p_pp[i]),
                f64::from(c.p_pv[i]),
                f64::from(c.p_vv[i]),
            );
            assert!(pp > 0.0 && pp.is_finite(), "step {step}: p_pp {pp}");
            assert!(vv > 0.0 && vv.is_finite(), "step {step}: p_vv {vv}");
            assert!(pv >= 0.0 && pv.is_finite(), "step {step}: p_pv {pv}");
            assert!(
                pp * vv - pv * pv >= -1e-5 * pp * vv,
                "step {step}: {pp} {pv} {vv}"
            );
        }
    }

    #[test]
    fn covariance_stays_valid_over_long_mixed_runs() {
        let tiny_q = Noise {
            q_pos: 0.0,
            q_vel: 1e-9,
            r: 1e-6,
            var_pos: 1e-6,
            var_vel: 100.0,
        };
        for noise in [NOISE, tiny_q] {
            let mut rng = Rng(11);
            let mut c = coord(1);
            c.set_initial(0, 500.0, 80.0, noise);
            for step in 0..100_000 {
                // Restart often so that the fresh, ill-conditioned states recur.
                if rng.next() % 200 == 0 {
                    c.set_initial(0, 500.0, rng.range(0.01, 2000.0), noise);
                }
                let dt = [0.0, 1e-3, 1.0 / 30.0, 1.0, 60.0][(rng.next() % 5) as usize];
                c.predict(dt, noise, &[rng.range(0.01, 2000.0)]);
                check_covariance(&c, step);
                // Corrections come in bursts with long gaps between them.
                if (step / 37) % 3 != 0 {
                    let scale = [1e-3, 1.0, 1e3][(rng.next() % 3) as usize];
                    c.correct(
                        &[0],
                        &[rng.range(0.0, 1000.0)],
                        &[rng.range(0.01, 2000.0)],
                        &[scale],
                        noise,
                    );
                    check_covariance(&c, step);
                }
            }
        }
    }

    #[test]
    fn velocity_variance_survives_full_cancellation() {
        // Perfectly correlated prior and negligible measurement noise: the
        // subtraction alone rounds to zero or below.
        let mut c = coord(1000);
        let mut rng = Rng(5);
        for i in 0..1000 {
            let vv = rng.range(1.0, 1000.0);
            let dt = rng.range(0.1, 100.0);
            c.p_vv[i] = vv;
            c.p_pv[i] = vv * dt;
            c.p_pp[i] = vv * dt * dt;
        }
        let rows: Vec<u32> = (0..1000).collect();
        let tight = Noise { r: 1e-12, ..NOISE };
        c.correct(&rows, &[0.0; 1000], &[1.0; 1000], &[1.0; 1000], tight);
        check_covariance(&c, 0);
    }

    #[test]
    fn predicting_in_two_steps_equals_one() {
        let mut rng = Rng(3);
        for _ in 0..1000 {
            let mut a = coord(1);
            let size = [rng.range(10.0, 300.0)];
            a.set_initial(0, rng.range(0.0, 1000.0), size[0], NOISE);
            a.vel[0] = rng.range(-100.0, 100.0);
            a.p_pv[0] = 0.5 * (a.p_pp[0] * a.p_vv[0]).sqrt();
            let mut b = a.clone();
            let (dt1, dt2) = (rng.range(0.0, 2.0), rng.range(0.0, 2.0));
            a.predict(dt1, NOISE, &size);
            a.predict(dt2, NOISE, &size);
            b.predict(dt1 + dt2, NOISE, &size);
            for (x, y) in [
                (a.pos[0], b.pos[0]),
                (a.p_pp[0], b.p_pp[0]),
                (a.p_pv[0], b.p_pv[0]),
                (a.p_vv[0], b.p_vv[0]),
            ] {
                assert!(rel(x, y.into()) < 1e-5, "{x} {y}");
            }
        }
    }

    #[test]
    fn empty_and_zero_dt_change_nothing() {
        let mut c = coord(0);
        c.predict(1.0, NOISE, &[]);
        c.correct(&[], &[], &[], &[], NOISE);
        assert_eq!(c.pos.len(), 0);

        let mut c = coord(1);
        c.set_initial(0, 5.0, 10.0, NOISE);
        c.vel[0] = 3.0;
        let before = c.clone();
        c.predict(0.0, NOISE, &[10.0]);
        assert_eq!((c.pos, c.p_pp), (before.pos, before.p_pp));
    }

    #[test]
    fn set_initial_overwrites_a_used_row() {
        let mut c = coord(1);
        c.vel[0] = 4.0;
        c.p_pv[0] = 2.0;
        c.set_initial(0, 5.0, 10.0, NOISE);
        assert_eq!((c.pos[0], c.vel[0], c.p_pv[0]), (5.0, 0.0, 0.0));
        assert_eq!(
            (c.p_pp[0], c.p_vv[0]),
            (NOISE.var_pos * 100.0, NOISE.var_vel * 100.0)
        );
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn mismatched_lengths_panic() {
        coord(2).correct(&[0, 1], &[0.0], &[1.0, 1.0], &[1.0, 1.0], NOISE);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn row_out_of_range_panics() {
        coord(2).correct(&[2], &[0.0], &[1.0], &[1.0], NOISE);
    }
}
