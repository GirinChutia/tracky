//! Moving every track with the camera, by the table of decision 0004.
//!
//! A matrix `[[a, b, tx], [c, d, ty]]` maps the frame of the previous call to this
//! one. Each array of tracks is passed over once, and a size moves with the
//! stretch of its column. Nothing here runs or allocates unless a matrix is given.

use super::{MIN_SIZE, Tracks, clamp_size};
use crate::filter::Coord;

/// A camera matrix `[[a, b, tx], [c, d, ty]]`, in `f64`. `x' = a x + b y + tx`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    /// Row 0, column 0.
    pub a: f64,
    /// Row 0, column 1.
    pub b: f64,
    /// Row 0, the shift.
    pub tx: f64,
    /// Row 1, column 0.
    pub c: f64,
    /// Row 1, column 1.
    pub d: f64,
    /// Row 1, the shift.
    pub ty: f64,
}

impl Affine {
    /// No motion.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        tx: 0.0,
        c: 0.0,
        d: 1.0,
        ty: 0.0,
    };

    /// The motion of `self` followed by `next`. Kept in `f64`, so that skipped frames
    /// add up without rounding.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        Self {
            a: next.a * self.a + next.b * self.c,
            b: next.a * self.b + next.b * self.d,
            tx: next.a * self.tx + next.b * self.ty + next.tx,
            c: next.c * self.a + next.d * self.c,
            d: next.c * self.b + next.d * self.d,
            ty: next.c * self.tx + next.d * self.ty + next.ty,
        }
    }

    /// How much the x axis is stretched: the length of the image of `(1, 0)`.
    #[must_use]
    pub fn stretch_x(self) -> f64 {
        self.a.hypot(self.c)
    }

    /// How much the y axis is stretched: the length of the image of `(0, 1)`.
    #[must_use]
    pub fn stretch_y(self) -> f64 {
        self.b.hypot(self.d)
    }
}

/// The matrix in the precision of the tracks, with the squares that variances need.
#[derive(Clone, Copy, Debug)]
pub(super) struct Factors {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    tx: f32,
    ty: f32,
    a2: f32,
    b2: f32,
    c2: f32,
    d2: f32,
    sx: f32,
    sy: f32,
    sx2: f32,
    sy2: f32,
}

impl Factors {
    pub(super) fn new(m: &Affine) -> Self {
        let (sx, sy) = (m.stretch_x(), m.stretch_y());
        Self {
            a: m.a as f32,
            b: m.b as f32,
            c: m.c as f32,
            d: m.d as f32,
            tx: m.tx as f32,
            ty: m.ty as f32,
            a2: (m.a * m.a) as f32,
            b2: (m.b * m.b) as f32,
            c2: (m.c * m.c) as f32,
            d2: (m.d * m.d) as f32,
            sx: sx as f32,
            sy: sy as f32,
            sx2: (sx * sx) as f32,
            sy2: (sy * sy) as f32,
        }
    }

    /// A centre `(x, y)`, moved by the whole matrix.
    fn point(&self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x + self.b * y + self.tx,
            self.c * x + self.d * y + self.ty,
        )
    }

    /// A velocity `(u, v)`, turned by the linear part.
    fn direction(&self, u: f32, v: f32) -> (f32, f32) {
        (self.a * u + self.b * v, self.c * u + self.d * v)
    }

    /// Variances of x and y, `a^2 X + b^2 Y` and `c^2 X + d^2 Y`. The covariance a
    /// turn creates between x and y is dropped.
    fn variance(&self, x: f32, y: f32) -> (f32, f32) {
        (self.a2 * x + self.b2 * y, self.c2 * x + self.d2 * y)
    }
}

/// Apply `rule` to every pair of entries of two arrays of equal length.
fn pairs(x: &mut [f32], y: &mut [f32], rule: impl Fn(f32, f32) -> (f32, f32)) {
    debug_assert_eq!(x.len(), y.len());
    for (p, q) in x.iter_mut().zip(y.iter_mut()) {
        (*p, *q) = rule(*p, *q);
    }
}

/// Scale a size and its velocity by `s`, its variances by `s2`, and hold it at the
/// smallest size.
fn scale_coord(c: &mut Coord, s: f32, s2: f32) {
    for v in c.pos.iter_mut().chain(c.vel.iter_mut()) {
        *v *= s;
    }
    for v in c.p_pp.iter_mut().chain(&mut c.p_pv).chain(&mut c.p_vv) {
        *v *= s2;
    }
    clamp_size(&mut c.pos, &mut c.vel);
}

/// [`scale_coord`] for one track's state `[pos, vel, p_pp, p_pv, p_vv]`.
fn scale_state(size: &mut [f32; 5], s: f32, s2: f32) {
    size[0] *= s;
    size[1] *= s;
    for v in &mut size[2..] {
        *v *= s2;
    }
    if size[0] < MIN_SIZE {
        size[0] = MIN_SIZE;
        size[1] = size[1].max(0.0);
    }
}

/// Move one track's state `[cx, cy, w, h]`, each `[pos, vel, p_pp, p_pv, p_vv]`.
pub(super) fn move_state(state: &mut [[f32; 5]; 4], f: &Factors) {
    let [cx, cy, w, h] = state;
    (cx[0], cy[0]) = f.point(cx[0], cy[0]);
    (cx[1], cy[1]) = f.direction(cx[1], cy[1]);
    for k in 2..5 {
        (cx[k], cy[k]) = f.variance(cx[k], cy[k]);
    }
    scale_state(w, f.sx, f.sx2);
    scale_state(h, f.sy, f.sy2);
}

/// An observed box `[x1, y1, x2, y2]` after the camera. Its centre moves by the
/// matrix, its sizes by the stretches, and neither size falls below the smallest.
pub(super) fn move_box([x1, y1, x2, y2]: [f32; 4], m: &Affine) -> [f32; 4] {
    let (x1, y1, x2, y2) = (f64::from(x1), f64::from(y1), f64::from(x2), f64::from(y2));
    let (cx, cy) = (f64::midpoint(x1, x2), f64::midpoint(y1, y2));
    let x = m.a * cx + m.b * cy + m.tx;
    let y = m.c * cx + m.d * cy + m.ty;
    let w = (m.stretch_x() * (x2 - x1)).max(f64::from(MIN_SIZE));
    let h = (m.stretch_y() * (y2 - y1)).max(f64::from(MIN_SIZE));
    [
        (x - 0.5 * w) as f32,
        (y - 0.5 * h) as f32,
        (x + 0.5 * w) as f32,
        (y + 0.5 * h) as f32,
    ]
}

impl Tracks {
    /// Move every track by `m`, the matrix from the frame of the previous call to
    /// this one: its filter state, its replay state and its observations.
    pub fn move_by(&mut self, m: &Affine) {
        let f = Factors::new(m);
        pairs(&mut self.cx.pos, &mut self.cy.pos, |x, y| f.point(x, y));
        pairs(&mut self.cx.vel, &mut self.cy.vel, |u, v| f.direction(u, v));
        pairs(&mut self.cx.p_pp, &mut self.cy.p_pp, |x, y| {
            f.variance(x, y)
        });
        pairs(&mut self.cx.p_pv, &mut self.cy.p_pv, |x, y| {
            f.variance(x, y)
        });
        pairs(&mut self.cx.p_vv, &mut self.cy.p_vv, |x, y| {
            f.variance(x, y)
        });
        scale_coord(&mut self.w, f.sx, f.sx2);
        scale_coord(&mut self.h, f.sy, f.sy2);
        let oriented = self.angle.is_some();
        let rot = if oriented {
            (m.b - m.c).atan2(m.a + m.d) as f32
        } else {
            0.0
        };
        if let Some(angle) = &mut self.angle {
            for pos in &mut angle.pos {
                *pos += rot;
            }
        }
        self.history.move_by(m);
        if let Some(replay) = &mut self.replay {
            for state in &mut replay.snapshot {
                move_state(state, &f);
            }
            if oriented {
                for state in &mut replay.angle_snapshot {
                    state[0] += rot;
                }
            }
        }
    }

    /// Move every oriented track by `m`, including its angles. The visual
    /// rotation `atan2(b - c, a + d)` is added to the continuous angle state,
    /// history observation angles and replay angle snapshots.
    ///
    /// # Panics
    ///
    /// If the storage is axis-aligned.
    pub fn move_by_oriented(&mut self, m: &Affine) {
        assert!(
            self.angle.is_some(),
            "move_by_oriented needs an oriented storage"
        );
        self.move_by(m);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAN: Affine = Affine {
        a: 1.0,
        b: 0.0,
        tx: -20.0,
        c: 0.0,
        d: 1.0,
        ty: 5.0,
    };

    #[test]
    fn composition_applies_the_first_matrix_first() {
        let zoom = Affine {
            a: 2.0,
            b: 0.0,
            tx: 0.0,
            c: 0.0,
            d: 2.0,
            ty: 0.0,
        };
        // Pan, then zoom: x = 50 goes to 30, then to 60.
        let both = PAN.then(zoom);
        assert_eq!((both.a, both.tx, both.ty), (2.0, -40.0, 10.0));
        assert_eq!(Affine::IDENTITY.then(PAN), PAN);
        assert_eq!(PAN.then(Affine::IDENTITY), PAN);
    }

    #[test]
    fn stretches_are_column_norms() {
        let shear = Affine {
            a: 1.0,
            b: 0.5,
            tx: 0.0,
            c: 0.0,
            d: 1.0,
            ty: 0.0,
        };
        assert_eq!(shear.stretch_x(), 1.0);
        assert_eq!(shear.stretch_y(), 1.25_f64.sqrt());
    }

    #[test]
    fn a_pan_moves_centre_and_keeps_sizes_and_variances() {
        let mut t = Tracks::new(1);
        t.add([100.0, 50.0, 140.0, 130.0], 0.9, 0, 0, 0.0, NOISE)
            .unwrap();
        let before = (t.cx().p_pp[0], t.w().p_pp[0]);
        t.move_by(&PAN);
        assert_eq!((t.cx().pos[0], t.cy().pos[0]), (100.0, 95.0));
        assert_eq!((t.w().pos[0], t.h().pos[0]), (40.0, 80.0));
        assert_eq!((t.cx().p_pp[0], t.w().p_pp[0]), before);
    }

    #[test]
    fn a_quarter_turn_swaps_the_axes_of_velocity_and_variance() {
        let turn = Affine {
            a: 0.0,
            b: -1.0,
            tx: 0.0,
            c: 1.0,
            d: 0.0,
            ty: 0.0,
        };
        let mut t = Tracks::new(1);
        t.add([100.0, 50.0, 140.0, 130.0], 0.9, 0, 0, 0.0, NOISE)
            .unwrap();
        t.cx.vel[0] = 10.0;
        t.cy.vel[0] = 3.0;
        t.cx.p_pp[0] = 100.0;
        t.cy.p_pp[0] = 250.0;
        t.move_by(&turn);
        assert_eq!((t.cx().pos[0], t.cy().pos[0]), (-90.0, 120.0));
        assert_eq!((t.cx().vel[0], t.cy().vel[0]), (-3.0, 10.0));
        assert_eq!((t.cx().p_pp[0], t.cy().p_pp[0]), (250.0, 100.0));
        assert_eq!((t.w().pos[0], t.h().pos[0]), (40.0, 80.0));
    }

    #[test]
    fn a_shear_scales_each_size_by_its_column() {
        let shear = Affine {
            a: 1.0,
            b: 0.5,
            tx: 0.0,
            c: 0.0,
            d: 1.0,
            ty: 0.0,
        };
        let mut t = Tracks::new(1);
        t.add([0.0, 0.0, 100.0, 100.0], 0.9, 0, 0, 0.0, NOISE)
            .unwrap();
        t.move_by(&shear);
        assert_eq!(t.w().pos[0], 100.0);
        assert!((t.h().pos[0] - 100.0 * 1.25_f32.sqrt()).abs() < 1e-3);
    }

    #[test]
    fn observations_move_with_the_tracks() {
        let mut t = Tracks::with_history(1, 2, false);
        t.add([0.0, 0.0, 100.0, 100.0], 0.9, 0, 0, 0.0, NOISE)
            .unwrap();
        t.move_by(&PAN);
        assert_eq!(t.observation(0, 0).bbox, [-20.0, 5.0, 80.0, 105.0]);
        assert_eq!(t.observation(0, 0).time, 0.0);
    }

    #[test]
    fn a_size_stops_at_the_smallest() {
        let squash = Affine {
            a: 1e-4,
            b: 0.0,
            tx: 0.0,
            c: 0.0,
            d: 1e-4,
            ty: 0.0,
        };
        let mut t = Tracks::new(1);
        t.add([0.0, 0.0, 10.0, 10.0], 0.9, 0, 0, 0.0, NOISE)
            .unwrap();
        t.move_by(&squash);
        assert_eq!((t.w().pos[0], t.h().pos[0]), (MIN_SIZE, MIN_SIZE));
        assert_eq!((t.w().vel[0], t.h().vel[0]), (0.0, 0.0));
    }

    #[test]
    fn a_box_moved_to_a_squash_stops_at_the_smallest_size() {
        let squash = Affine {
            a: 1e-4,
            b: 0.0,
            tx: 0.0,
            c: 0.0,
            d: 1e-4,
            ty: 0.0,
        };
        // Ten pixels squashed to a thousandth: each side is held at the smallest size.
        let [x1, y1, x2, y2] = move_box([0.0, 0.0, 10.0, 10.0], &squash);
        assert!((x2 - x1 - MIN_SIZE).abs() < 1e-6, "width {}", x2 - x1);
        assert!((y2 - y1 - MIN_SIZE).abs() < 1e-6, "height {}", y2 - y1);
    }

    const NOISE: crate::filter::Noise = crate::filter::Noise {
        q_pos: 0.01,
        q_vel: 0.05,
        r: 0.0025,
        var_pos: 0.01,
        var_vel: 1.0,
    };
}
