//! Exact `f64` linear assignment.
//!
//! The evaluator needs the same assignment as `SciPy`'s `linear_sum_assignment`
//! in `f64`, so metric weights are never rounded to `f32`. The solver is the
//! shortest-augmenting-path Hungarian algorithm with dual potentials.

/// Solves a minimum-cost assignment.
///
/// Returns `min(rows, cols)` `(row, col)` pairs, sorted by row, with the least
/// total cost. The matrix is row-major with `rows * cols` entries.
///
/// # Panics
///
/// Panics if `cost.len() != rows * cols`.
#[must_use]
pub fn linear_sum_assignment(cost: &[f64], rows: usize, cols: usize) -> Vec<(usize, usize)> {
    assert_eq!(
        cost.len(),
        rows.saturating_mul(cols),
        "cost must hold rows * cols values"
    );
    solve(cost, rows, cols, false)
}

/// Solves a maximum-weight assignment.
///
/// Returns `min(rows, cols)` `(row, col)` pairs, sorted by row, with the
/// largest total weight. The matrix is row-major with `rows * cols` entries.
///
/// # Panics
///
/// Panics if `weight.len() != rows * cols`.
#[must_use]
pub fn linear_sum_assignment_max(weight: &[f64], rows: usize, cols: usize) -> Vec<(usize, usize)> {
    assert_eq!(
        weight.len(),
        rows.saturating_mul(cols),
        "weight must hold rows * cols values"
    );
    solve(weight, rows, cols, true)
}

fn solve(matrix: &[f64], rows: usize, cols: usize, maximize: bool) -> Vec<(usize, usize)> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    // The shortest-augmenting-path loop needs finite costs. Replace a non-finite
    // weight with zero so a malformed matrix cannot stall it.
    let sanitized: Vec<f64>;
    let matrix = if matrix.iter().any(|value| !value.is_finite()) {
        sanitized = matrix
            .iter()
            .map(|&value| if value.is_finite() { value } else { 0.0 })
            .collect();
        sanitized.as_slice()
    } else {
        matrix
    };
    // The shortest-augmenting-path form matches every row to a distinct column, so
    // the smaller side is the row side. Transposing keeps the caller's indexing.
    let transposed = rows > cols;
    let (n, m) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let value = |row: usize, col: usize| {
        let (r, c) = if transposed { (col, row) } else { (row, col) };
        let cost = matrix[r * cols + c];
        if maximize { -cost } else { cost }
    };

    // Potentials u (rows) and v (columns), matching column -> row in p, and the
    // predecessor column of each shortest path in way. All 1-indexed.
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        let mut found = false;
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if used[j] {
                    continue;
                }
                let cur = value(i0 - 1, j - 1) - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            if j1 == 0 {
                break;
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                found = true;
                break;
            }
        }
        if !found {
            continue;
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs = Vec::with_capacity(n);
    for (j, &row) in p.iter().enumerate().skip(1) {
        if row == 0 {
            continue;
        }
        let pair = if transposed {
            (j - 1, row - 1)
        } else {
            (row - 1, j - 1)
        };
        pairs.push(pair);
    }
    pairs.sort_unstable();
    pairs
}

#[cfg(test)]
mod tests {
    use super::{linear_sum_assignment, linear_sum_assignment_max};

    fn brute_force_min(cost: &[f64], rows: usize, cols: usize) -> f64 {
        fn search(
            cost: &[f64],
            side: usize,
            other: usize,
            index: usize,
            used: &mut [bool],
            total: f64,
            best: &mut f64,
        ) {
            if index == side {
                if total < *best {
                    *best = total;
                }
                return;
            }
            for choice in 0..other {
                if !used[choice] {
                    used[choice] = true;
                    search(
                        cost,
                        side,
                        other,
                        index + 1,
                        used,
                        total + cost[index * other + choice],
                        best,
                    );
                    used[choice] = false;
                }
            }
        }
        // The solver matches the smaller side to distinct items of the larger side.
        // Transpose when rows > cols so the recursion walks the smaller side.
        let (side, other) = (rows.min(cols), rows.max(cols));
        let transposed: Vec<f64> = if rows <= cols {
            cost.to_vec()
        } else {
            (0..side)
                .flat_map(|i| (0..other).map(move |j| cost[j * cols + i]))
                .collect()
        };
        let mut best = f64::INFINITY;
        let mut used = vec![false; other];
        search(&transposed, side, other, 0, &mut used, 0.0, &mut best);
        best
    }

    fn total(cost: &[f64], cols: usize, pairs: &[(usize, usize)]) -> f64 {
        pairs.iter().map(|&(row, col)| cost[row * cols + col]).sum()
    }

    #[test]
    fn optimal_cost_matches_brute_force_for_rectangular_matrices() {
        let shapes = [(1, 1), (1, 4), (4, 1), (2, 3), (3, 2), (3, 4), (4, 3)];
        for (rows, cols) in shapes {
            for shift in 0..8 {
                let cost: Vec<f64> = (0..rows * cols)
                    .map(|k| ((k * 37 + shift * 19) % 23) as f64 / 7.0 - 1.0)
                    .collect();
                let pairs = linear_sum_assignment(&cost, rows, cols);
                assert_eq!(pairs.len(), rows.min(cols));
                assert_eq!(
                    pairs.len(),
                    pairs
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                );
                let got = total(&cost, cols, &pairs);
                let expected = brute_force_min(&cost, rows, cols);
                assert!(
                    (got - expected).abs() < 1e-12,
                    "{rows}x{cols}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn maximizing_is_negating_the_cost() {
        let weight = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7];
        let pairs = linear_sum_assignment_max(&weight, 2, 3);
        let got: f64 = pairs.iter().map(|&(r, c)| weight[r * 3 + c]).sum();
        assert!((got - 1.7).abs() < 1e-12);
    }

    #[test]
    fn keeps_f64_weights_apart() {
        // A small f64 difference must sway the choice; f32 would round these equal.
        let cost = [1.0, 1.0, 1.0, 1.0 + 1e-9];
        let pairs = linear_sum_assignment(&cost, 2, 2);
        assert_eq!(pairs, vec![(0, 1), (1, 0)]);
        assert!((total(&cost, 2, &pairs) - 2.0).abs() < 1e-15);
    }

    #[test]
    fn non_finite_weights_terminate() {
        let nan = [f64::NAN; 4];
        assert_eq!(linear_sum_assignment(&nan, 2, 2).len(), 2);
        let mixed = [f64::NAN, 1.0, f64::INFINITY, f64::NEG_INFINITY];
        assert_eq!(linear_sum_assignment_max(&mixed, 2, 2).len(), 2);
        let single = [f64::NAN];
        assert_eq!(linear_sum_assignment(&single, 1, 1), vec![(0, 0)]);
    }

    #[test]
    fn empty_sides_have_no_pairs() {
        assert_eq!(
            linear_sum_assignment(&[], 0, 3),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            linear_sum_assignment(&[], 3, 0),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            linear_sum_assignment_max(&[], 0, 0),
            Vec::<(usize, usize)>::new()
        );
    }
}
