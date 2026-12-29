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
