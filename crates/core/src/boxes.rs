//! Axis-aligned boxes stored as one array per edge.

/// Borrowed boxes. All four slices have the same length.
///
/// Every box must be finite and have positive width and height. Callers check
/// this once, when a frame arrives.
#[derive(Clone, Copy, Debug)]
pub struct BoxesRef<'a> {
    /// Left edges.
    pub x1: &'a [f32],
    /// Top edges.
    pub y1: &'a [f32],
    /// Right edges.
    pub x2: &'a [f32],
    /// Bottom edges.
    pub y2: &'a [f32],
}

impl BoxesRef<'_> {
    /// Number of boxes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.x1.len()
    }

    /// Whether there are no boxes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.x1.is_empty()
    }
}

/// Owned boxes, reused from frame to frame.
#[derive(Clone, Debug, Default)]
pub struct Boxes {
    /// Left edges.
    pub x1: Vec<f32>,
    /// Top edges.
    pub y1: Vec<f32>,
    /// Right edges.
    pub x2: Vec<f32>,
    /// Bottom edges.
    pub y2: Vec<f32>,
}

impl Boxes {
    /// Borrow all boxes.
    #[must_use]
    pub fn as_ref(&self) -> BoxesRef<'_> {
        BoxesRef {
            x1: &self.x1,
            y1: &self.y1,
            x2: &self.x2,
            y2: &self.y2,
        }
    }

    /// Remove all boxes and keep the memory.
    pub fn clear(&mut self) {
        self.x1.clear();
        self.y1.clear();
        self.x2.clear();
        self.y2.clear();
    }

    /// Add one box.
    pub fn push(&mut self, [x1, y1, x2, y2]: [f32; 4]) {
        self.x1.push(x1);
        self.y1.push(y1);
        self.x2.push(x2);
        self.y2.push(y2);
    }
}

/// Oriented boxes stored as one array per field, with cached axis-aligned bounds.
///
/// A box is `[cx, cy, w, h, angle]`, where `w > 0`, `h > 0`, and `angle` is in
/// radians. The angle is normalized to `[-pi/2, pi/2)`.
#[derive(Clone, Debug, Default)]
pub struct OrientedBoxes {
    /// Centre x.
    pub cx: Vec<f32>,
    /// Centre y.
    pub cy: Vec<f32>,
    /// Width along the rotated width axis.
    pub w: Vec<f32>,
    /// Height along the rotated height axis.
    pub h: Vec<f32>,
    /// Orientation in radians, normalized to `[-pi/2, pi/2)`.
    pub angle: Vec<f32>,
    /// Cached axis-aligned left edge.
    pub x1: Vec<f32>,
    /// Cached axis-aligned top edge.
    pub y1: Vec<f32>,
    /// Cached axis-aligned right edge.
    pub x2: Vec<f32>,
    /// Cached axis-aligned bottom edge.
    pub y2: Vec<f32>,
}

impl OrientedBoxes {
    /// Borrow all boxes and their cached bounds.
    #[must_use]
    pub fn as_ref(&self) -> OrientedBoxesRef<'_> {
        OrientedBoxesRef {
            cx: &self.cx,
            cy: &self.cy,
            w: &self.w,
            h: &self.h,
            angle: &self.angle,
            x1: &self.x1,
            y1: &self.y1,
            x2: &self.x2,
            y2: &self.y2,
        }
    }

    /// Borrow the cached axis-aligned bounds of every box.
    #[must_use]
    pub fn aabb(&self) -> BoxesRef<'_> {
        BoxesRef {
            x1: &self.x1,
            y1: &self.y1,
            x2: &self.x2,
            y2: &self.y2,
        }
    }

    /// Remove all boxes and keep the memory.
    pub fn clear(&mut self) {
        self.cx.clear();
        self.cy.clear();
        self.w.clear();
        self.h.clear();
        self.angle.clear();
        self.x1.clear();
        self.y1.clear();
        self.x2.clear();
        self.y2.clear();
    }

    /// Number of boxes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cx.len()
    }

    /// Whether there are no boxes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cx.is_empty()
    }

    /// Add one box `[cx, cy, w, h, angle]` and cache its axis-aligned bounds.
    pub fn push(&mut self, [cx, cy, w, h, angle]: [f32; 5]) {
        let angle = crate::oriented::normalize_angle(angle);
        let half = crate::oriented::aabb_half_extents(w, h, angle);
        self.cx.push(cx);
        self.cy.push(cy);
        self.w.push(w);
        self.h.push(h);
        self.angle.push(angle);
        self.x1.push(cx - half[0]);
        self.y1.push(cy - half[1]);
        self.x2.push(cx + half[0]);
        self.y2.push(cy + half[1]);
    }
}

/// Borrowed oriented boxes. All slices have the same length.
#[derive(Clone, Copy, Debug)]
pub struct OrientedBoxesRef<'a> {
    /// Centre x.
    pub cx: &'a [f32],
    /// Centre y.
    pub cy: &'a [f32],
    /// Width along the rotated width axis.
    pub w: &'a [f32],
    /// Height along the rotated height axis.
    pub h: &'a [f32],
    /// Orientation in radians.
    pub angle: &'a [f32],
    /// Cached axis-aligned left edge.
    pub x1: &'a [f32],
    /// Cached axis-aligned top edge.
    pub y1: &'a [f32],
    /// Cached axis-aligned right edge.
    pub x2: &'a [f32],
    /// Cached axis-aligned bottom edge.
    pub y2: &'a [f32],
}

impl OrientedBoxesRef<'_> {
    /// Number of boxes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cx.len()
    }

    /// Whether there are no boxes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cx.is_empty()
    }

    /// Borrow the cached axis-aligned bounds.
    #[must_use]
    pub fn aabb(&self) -> BoxesRef<'_> {
        BoxesRef {
            x1: self.x1,
            y1: self.y1,
            x2: self.x2,
            y2: self.y2,
        }
    }

    /// Box `i` as `[cx, cy, w, h, angle]`.
    #[must_use]
    pub fn box5(&self, i: usize) -> [f32; 5] {
        [self.cx[i], self.cy[i], self.w[i], self.h[i], self.angle[i]]
    }
}
