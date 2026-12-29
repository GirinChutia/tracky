//! Exact one-to-one matching of tracks to detections on a sparse table.
//!
//! The matching has the largest possible total gain. Rows and columns may stay
//! unmatched, which is worth zero, so pairs with gain 0 or less are never used.
//!
//! The method is successive shortest augmenting paths with prices (the dual
//! variables of the linear program), run over the listed pairs only. Every
//! column has a price `p >= 0`. What a row earns from a column is `gain - p`,
//! and staying unmatched earns 0. A matching is optimal when every row has the
//! choice that earns it the most and every unmatched column has price 0.
//! Both hold throughout; rows are settled one at a time until all have a choice.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::candidates::Candidates;

/// Type of prices and path lengths. Gains are `f32`; summing them in `f64`
/// loses next to nothing and measured no slower than `f32`.
type Price = f64;

/// Marks a missing row or pair.
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct Column {
    price: Price,
    /// Shortest path found by the current search, infinite if not reached.
    dist: Price,
    /// Row matched to this column, or `NONE`.
    owner: u32,
    /// Last step of that path: the row and the pair leading here.
    from_row: u32,
    from_pair: u32,
    /// The current search knows the shortest path to this column.
    done: bool,
}

const EMPTY: Column = Column {
    price: 0.0,
    dist: Price::INFINITY,
    owner: NONE,
    from_row: NONE,
    from_pair: NONE,
    done: false,
};

/// Where a shortest augmenting path ends.
#[derive(Clone, Copy)]
enum End {
    /// A row on the path gives up its column and stays unmatched.
    Row(u32),
    /// An unmatched column.
    Column(u32),
}

/// Solver for [`Candidates`] tables. Keeps its buffers between calls.
#[derive(Default, Debug)]
pub struct Assigner {
    columns: Vec<Column>,
    /// Matched pair of each row (index into `col` and `gain`), or `NONE`.
    pair: Vec<u32>,
    /// Rows the greedy start could not settle.
    waiting: Vec<u32>,
    /// Columns still to visit, nearest first, then lowest column.
    queue: BinaryHeap<Reverse<(u64, u32)>>,
    /// Columns the current search has reached.
    reached: Vec<u32>,
}

impl Assigner {
    /// Fills `out` with (row, col) pairs, ascending by row.
    ///
    /// The total gain of the pairs is the largest possible, up to rounding of
    /// `f64` sums. Only listed pairs with gain above 0 are used.
    ///
    /// The same table always gives the same pairs. When several matchings share
    /// the best total, the choice follows from the order of work. First, each
    /// row in turn takes its highest-gain column if that is free (the lowest
    /// free one if several are equally high). The other rows are then added in
    /// ascending order, and earlier choices are rearranged only when that raises
    /// the total. This does not mean that the result is the lexicographically
    /// first of the best matchings.
    ///
    /// Preconditions: gains are finite, `row_start` ascends from 0 to
    /// `col.len()`, and columns are below `cols` and ascend within a row.
    pub fn solve(&mut self, candidates: &Candidates, out: &mut Vec<(u32, u32)>) {
        self.prepare(candidates);
        self.settle_easy_rows(candidates);
        for k in 0..self.waiting.len() {
            self.add_row(candidates, self.waiting[k]);
        }

        out.clear();
        out.reserve(candidates.rows());
        for (row, &pair) in self.pair.iter().enumerate() {
            if pair != NONE {
                out.push((row as u32, candidates.col[pair as usize]));
            }
        }
        #[cfg(debug_assertions)]
        self.check(candidates);
    }

    fn prepare(&mut self, c: &Candidates) {
        debug_assert_eq!(c.col.len(), c.gain.len());
        debug_assert!(c.gain.iter().all(|g| g.is_finite()));
        debug_assert!(c.col.iter().all(|&j| (j as usize) < c.cols));
        self.columns.clear();
        self.columns.resize(c.cols, EMPTY);
        self.pair.clear();
        self.pair.resize(c.rows(), NONE);
        self.waiting.clear();
        self.waiting.reserve(c.rows());
        self.reached.clear();
        self.reached.reserve(c.cols);
        self.queue.clear();
        // A search queues each pair at most once.
        self.queue.reserve(c.col.len());
    }

    /// With all prices 0, a row's best choice is its highest gain. Give each row
    /// that column if nobody has it yet. Most rows of a real frame end here.
    fn settle_easy_rows(&mut self, c: &Candidates) {
        for (row, bounds) in c.row_start.windows(2).enumerate() {
            let mut best = 0.0f32;
            let mut free = NONE;
            for k in bounds[0]..bounds[1] {
                let gain = c.gain[k as usize];
                if gain >= best && gain > 0.0 {
                    let is_free = self.columns[c.col[k as usize] as usize].owner == NONE;
                    if gain > best {
                        best = gain;
                        free = if is_free { k } else { NONE };
                    } else if free == NONE && is_free {
                        free = k;
                    }
                }
            }
            if free != NONE {
                self.columns[c.col[free as usize] as usize].owner = row as u32;
                self.pair[row] = free;
            } else if best > 0.0 {
                self.waiting.push(row as u32);
            }
        }
    }

    /// Dijkstra's shortest path search from the unmatched row `root`, then
    /// update the prices and flip the matching along the path.
    ///
    /// The length of a step from a row to a column is how much less the row
    /// earns there than it earns now, which is never negative. A path ends at an
    /// unmatched column, or at a row that gives up what it earns and stays
    /// unmatched (`root` itself may do that at once).
    fn add_row(&mut self, c: &Candidates, root: u32) {
        let mut earns: Price = 0.0;
        for k in row_pairs(c, root) {
            let value = Price::from(c.gain[k]) - self.columns[c.col[k] as usize].price;
            if value > earns {
                earns = value;
            }
        }
        // Length of the shortest complete path so far, and where it ends.
        let mut shortest = earns;
        let mut end = End::Row(root);

        let (mut row, mut travelled) = (root, 0.0);
        loop {
            for k in row_pairs(c, row) {
                let gain = c.gain[k];
                let j = c.col[k];
                let column = &mut self.columns[j as usize];
                // Pairs with gain <= 0 need no test: prices are never negative,
                // so they cannot beat leaving `row` unmatched.
                if column.done {
                    continue;
                }
                let mut step = earns - (Price::from(gain) - column.price);
                // Rounding can make it slightly negative.
                if step < 0.0 {
                    step = 0.0;
                }
                let dist = travelled + step;
                if dist < shortest && dist < column.dist {
                    if column.dist == Price::INFINITY {
                        self.reached.push(j);
                    }
                    column.dist = dist;
                    column.from_row = row;
                    column.from_pair = k as u32;
                    if column.owner == NONE {
                        shortest = dist;
                        end = End::Column(j);
                    } else {
                        self.queue.push(Reverse((dist.to_bits(), j)));
                    }
                }
            }

            // Nearest column not yet visited that could still give a shorter path.
            let next = loop {
                let Some(Reverse((bits, j))) = self.queue.pop() else {
                    break None;
                };
                let column = &self.columns[j as usize];
                // Skip entries that a shorter one has replaced.
                if !column.done && column.dist.to_bits() == bits {
                    break (column.dist < shortest).then_some(j);
                }
            };
            let Some(j) = next else { break };
            let column = &mut self.columns[j as usize];
            column.done = true;
            row = column.owner;
            travelled = column.dist;
            earns = Price::from(c.gain[self.pair[row as usize] as usize]) - column.price;
            if earns < 0.0 {
                earns = 0.0;
            }
            if travelled + earns < shortest {
                shortest = travelled + earns;
                end = End::Row(row);
            }
        }

        // Raise prices so that every step on a shortest path now costs nothing.
        for &j in &self.reached {
            let column = &mut self.columns[j as usize];
            if column.done {
                column.price += shortest - column.dist;
            }
        }
        self.flip(c, root, end);
        for &j in &self.reached {
            let column = &mut self.columns[j as usize];
            column.dist = Price::INFINITY;
            column.done = false;
        }
        self.reached.clear();
        self.queue.clear();
    }

    /// Move every row on the path to the next column along it.
    fn flip(&mut self, c: &Candidates, root: u32, end: End) {
        let mut j = match end {
            End::Column(j) => j,
            End::Row(row) if row == root => return,
            End::Row(row) => {
                let given_up = c.col[self.pair[row as usize] as usize];
                self.pair[row as usize] = NONE;
                given_up
            }
        };
        loop {
            let column = &mut self.columns[j as usize];
            let row = column.from_row;
            column.owner = row;
            let before = std::mem::replace(&mut self.pair[row as usize], column.from_pair);
            if row == root {
                break;
            }
            j = c.col[before as usize];
        }
    }

    /// Panics unless the matching is valid and the prices prove it optimal.
    #[cfg(debug_assertions)]
    fn check(&self, c: &Candidates) {
        let largest = c
            .gain
            .iter()
            .fold(1.0, |m: Price, &g| m.max(Price::from(g)));
        let slack = largest * Price::from(Price::EPSILON) * 16.0 * (c.rows() + 1) as Price;
        for (row, &pair) in self.pair.iter().enumerate() {
            let mut earns = 0.0;
            if pair != NONE {
                let k = pair as usize;
                assert!(row_pairs(c, row as u32).contains(&k), "pair of another row");
                assert!(c.gain[k] > 0.0, "gain not positive");
                let column = &self.columns[c.col[k] as usize];
                assert_eq!(column.owner, row as u32, "column used twice");
                earns = Price::from(c.gain[k]) - column.price;
                assert!(earns >= -slack, "row {row} pays to be matched: {earns}");
            }
            for k in row_pairs(c, row as u32) {
                let gain = c.gain[k];
                let other = Price::from(gain) - self.columns[c.col[k] as usize].price;
                assert!(
                    gain <= 0.0 || other <= earns + slack,
                    "row {row} would rather have column {}: {other} > {earns}",
                    c.col[k]
                );
            }
        }
        for (j, column) in self.columns.iter().enumerate() {
            assert!(column.price >= 0.0, "negative price");
            if column.owner == NONE {
                assert!(column.price == 0.0, "unused column {j} has a price");
            } else {
                let pair = self.pair[column.owner as usize];
                assert!(pair != NONE && c.col[pair as usize] as usize == j);
            }
        }
    }
}

/// Indices of the pairs of `row`.
fn row_pairs(c: &Candidates, row: u32) -> std::ops::Range<usize> {
    c.row_start[row as usize] as usize..c.row_start[row as usize + 1] as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SplitMix64`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    /// Table from one list of (column, gain) per row.
    fn table(cols: usize, rows: &[Vec<(u32, f32)>]) -> Candidates {
        let mut c = Candidates::default();
        c.reset(cols);
        for row in rows {
            for &(j, gain) in row {
                c.col.push(j);
                c.gain.push(gain);
            }
            c.finish_row();
        }
        c
    }

    /// Each pair is listed with probability `percent`/100.
    fn random_table(
        rng: &mut Rng,
        rows: usize,
        cols: usize,
        percent: usize,
        gain: impl Fn(&mut Rng) -> f32,
    ) -> Candidates {
        let lists: Vec<Vec<(u32, f32)>> = (0..rows)
            .map(|_| {
                let mut row = Vec::new();
                for j in 0..cols {
                    if rng.below(100) < percent {
                        row.push((j as u32, gain(rng)));
                    }
                }
                row
            })
            .collect();
        table(cols, &lists)
    }

    /// Best total of the rows from `row` on, by trying every matching.
    fn brute_force(c: &Candidates, row: usize, used: u64) -> f64 {
        if row == c.rows() {
            return 0.0;
        }
        let mut best = brute_force(c, row + 1, used);
        for k in row_pairs(c, row as u32) {
            let bit = 1u64 << c.col[k];
            if used & bit == 0 && c.gain[k] > 0.0 {
                best = best.max(f64::from(c.gain[k]) + brute_force(c, row + 1, used | bit));
            }
        }
        best
    }

    /// Solves, checks that the result is a valid matching and that the prices
    /// prove it optimal (also in release builds), and returns it with its total.
    fn solve_with(solver: &mut Assigner, c: &Candidates) -> (Vec<(u32, u32)>, f64) {
        let mut out = vec![(7, 7)];
        solver.solve(c, &mut out);
        assert!(
            out.windows(2).all(|w| w[0].0 < w[1].0),
            "rows not ascending"
        );
        let mut used = vec![false; c.cols];
        let mut earns = vec![0.0f64; c.rows()];
        let mut total = 0.0;
        for &(i, j) in &out {
            assert!(!std::mem::replace(&mut used[j as usize], true));
            let k = row_pairs(c, i)
                .find(|&k| c.col[k] == j)
                .expect("pair not listed");
            assert!(c.gain[k] > 0.0);
            total += f64::from(c.gain[k]);
            earns[i as usize] = f64::from(c.gain[k]) - solver.columns[j as usize].price;
        }
        // Weak duality: row earnings plus column prices bound every matching.
        for (i, e) in earns.iter_mut().enumerate() {
            for k in row_pairs(c, i as u32) {
                if c.gain[k] > 0.0 {
                    let price = solver.columns[c.col[k] as usize].price;
                    *e = e.max(f64::from(c.gain[k]) - price);
                }
            }
        }
        let bound: f64 =
            earns.iter().sum::<f64>() + solver.columns.iter().map(|x| x.price).sum::<f64>();
        assert!(solver.columns.iter().all(|x| x.price >= 0.0));
        assert!(
            bound - total <= 1e-6 * total,
            "total {total} is not proven optimal, bound {bound}"
        );
        (out, total)
    }

    fn solve(c: &Candidates) -> (Vec<(u32, u32)>, f64) {
        solve_with(&mut Assigner::default(), c)
    }

    fn assert_best(solver: &mut Assigner, c: &Candidates) {
        let total = solve_with(solver, c).1;
        let best = brute_force(c, 0, 0);
        assert!(
            (total - best).abs() <= 1e-6 * best,
            "{total} != {best}: {c:?}"
        );
    }

    #[test]
    fn empty_and_single() {
        assert_eq!(solve(&Candidates::default()).0, []);
        assert_eq!(solve(&table(3, &[])).0, []);
        assert_eq!(solve(&table(0, &[vec![], vec![]])).0, []);
        assert_eq!(solve(&table(1, &[vec![(0, 0.5)]])).0, [(0, 0)]);
        assert_eq!(solve(&table(1, &[vec![(0, 0.0)]])).0, []);
        assert_eq!(solve(&table(1, &[vec![(0, -0.5)]])).0, []);
    }

    #[test]
    fn a_row_moves_over_for_a_better_total() {
        // Greedy would give column 0 to row 0 and leave 0.8 in total.
        let c = table(2, &[vec![(0, 0.8), (1, 0.7)], vec![(0, 0.6)]]);
        assert_eq!(solve(&c).0, [(0, 1), (1, 0)]);
    }

    #[test]
    fn a_row_gives_up_its_column() {
        let c = table(1, &[vec![(0, 0.3)], vec![(0, 0.9)]]);
        assert_eq!(solve(&c).0, [(1, 0)]);
    }

    #[test]
    fn ties_follow_the_documented_order() {
        // Lowest free column among equals.
        let c = table(3, &[vec![(1, 0.5), (2, 0.5)], vec![(1, 0.5), (2, 0.5)]]);
        assert_eq!(solve(&c).0, [(0, 1), (1, 2)]);
        // An equal total does not move an earlier row.
        let c = table(1, &[vec![(0, 0.5)], vec![(0, 0.5)]]);
        assert_eq!(solve(&c).0, [(0, 0)]);
    }

    #[test]
    fn matches_exhaustive_search() {
        let kinds: [fn(&mut Rng) -> f32; 5] = [
            |r| r.unit(),
            |r| r.unit() - 0.3,
            |r| (r.below(4) as f32 - 1.0) * 0.25,
            |_| 0.5,
            // Very different sizes.
            |r| [1e-6, 1.0, 1e6][r.below(3)] * (1.0 + r.below(3) as f32),
        ];
        let mut rng = Rng(1);
        let mut solver = Assigner::default();
        for round in 0..20_000 {
            let (rows, cols) = (rng.below(7), rng.below(7));
            let percent = [30, 60, 100][rng.below(3)];
            let c = random_table(&mut rng, rows, cols, percent, kinds[round % 5]);
            assert_best(&mut solver, &c);
        }
    }

    #[test]
    fn larger_tables_are_proven_optimal() {
        let mut rng = Rng(2);
        let mut solver = Assigner::default();
        // Sizes go up and down to exercise buffer reuse.
        for round in 0..600 {
            let rows = rng.below(80);
            let cols = rng.below(80);
            let percent = [3, 10, 30, 100][rng.below(4)];
            let c = if round % 2 == 0 {
                random_table(&mut rng, rows, cols, percent, |r| r.unit() - 0.1)
            } else {
                random_table(&mut rng, rows, cols, percent, |r| r.below(4) as f32 * 0.1)
            };
            solve_with(&mut solver, &c);
        }
    }

    #[test]
    fn long_alternating_chain() {
        // Row i likes column i most and column i + 1 nearly as much. The last
        // row only likes column 0, so every other row has to shift by one.
        let n = 5000u32;
        let mut rows: Vec<Vec<(u32, f32)>> = vec![vec![(0, 0.5), (1, 0.4999)]];
        rows.extend((1..n).map(|i| vec![(i, 0.5), (i + 1, 0.4999)]));
        rows.push(vec![(0, 0.9)]);
        let c = table(n as usize + 1, &rows);
        let (out, _) = solve(&c);
        assert_eq!(out.len(), n as usize + 1);
        assert_eq!(out[0], (0, 1));
        assert_eq!(out[n as usize - 1], (n - 1, n));

        // Ties: every row wants the same column as each neighbour.
        let rows: Vec<Vec<(u32, f32)>> = (0..2000u32)
            .map(|i| vec![(i.saturating_sub(1), 0.7), (i.max(1), 0.7)])
            .collect();
        assert_eq!(solve(&table(2000, &rows)).0.len(), 2000);
    }

    #[test]
    fn dense_and_all_equal() {
        let mut rng = Rng(3);
        let c = random_table(&mut rng, 200, 200, 100, Rng::unit);
        assert_eq!(solve(&c).0.len(), 200);
        let c = random_table(&mut rng, 200, 200, 100, |r| 0.8 + 1e-7 * r.below(3) as f32);
        assert_eq!(solve(&c).0.len(), 200);
        for (rows, cols) in [(200, 200), (200, 150), (150, 200)] {
            let c = random_table(&mut rng, rows, cols, 100, |_| 0.3);
            assert_eq!(solve(&c).0.len(), rows.min(cols));
        }
    }

    #[test]
    fn one_row_with_many_candidates() {
        let row: Vec<(u32, f32)> = (0..1000).map(|j| (j, 0.1 + (j % 7) as f32 * 0.1)).collect();
        let c = table(1000, std::slice::from_ref(&row));
        assert_eq!(solve(&c).0, [(0, 6)]);
        // Several such rows.
        let c = table(1000, &vec![row; 20]);
        assert_eq!(solve(&c).0.len(), 20);
    }

    #[test]
    fn same_answer_after_reuse() {
        let mut rng = Rng(4);
        let mut solver = Assigner::default();
        let tables: Vec<Candidates> = (0..20)
            .map(|_| random_table(&mut rng, 30, 30, 20, |r| r.below(3) as f32 * 0.5))
            .collect();
        let first: Vec<_> = tables.iter().map(|c| solve(c).0).collect();
        for (c, expected) in tables.iter().zip(&first).rev() {
            assert_eq!(&solve_with(&mut solver, c).0, expected);
        }
    }
}
