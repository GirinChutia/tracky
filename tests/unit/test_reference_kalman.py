"""Tests for the reference filter."""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import quad_vec
from scipy.linalg import expm

from reference.kalman import initial_state, predict, process_noise, update

Array = NDArray[np.float64]


def random_noise(rng: np.random.Generator) -> tuple[Array, Array, Array]:
    """q_pos, q_vel and r, each [4]."""
    return rng.uniform(0.01, 5, 4), rng.uniform(0.01, 20, 4), rng.uniform(0.1, 10, 4)


def random_state(rng: np.random.Generator) -> tuple[Array, Array]:
    root = rng.normal(size=(8, 8))
    return rng.normal(0, 100, 8), root @ root.T


def test_initial_state() -> None:
    x, p = initial_state(
        np.array([1.0, 2, 3, 4]), np.array([5.0, 6, 7, 8]), np.array([9.0, 10, 11, 12])
    )
    np.testing.assert_array_equal(x, [1, 2, 3, 4, 0, 0, 0, 0])
    np.testing.assert_array_equal(p, np.diag(np.arange(5.0, 13)))


def test_predict_moves_each_position_by_its_velocity() -> None:
    x = np.array([10.0, 20, 30, 40, 1, -2, 3, -4])
    moved, _ = predict(x, np.eye(8), 0.5, np.zeros(4), np.zeros(4))
    np.testing.assert_allclose(moved, [10.5, 19, 31.5, 38, 1, -2, 3, -4])


def test_two_predictions_equal_one() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        q_pos, q_vel, _r = random_noise(rng)
        x, p = random_state(rng)
        dt1, dt2 = rng.uniform(0, 2, 2)
        x2, p2 = predict(*predict(x, p, dt1, q_pos, q_vel), dt2, q_pos, q_vel)
        x1, p1 = predict(x, p, dt1 + dt2, q_pos, q_vel)
        np.testing.assert_allclose(x2, x1, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(p2, p1, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("dt", [0.001, 0.04, 1.0, 7.5])
def test_process_noise_matches_numerical_integration(dt: float) -> None:
    q_pos, q_vel, _r = random_noise(np.random.default_rng(1))
    drift = np.zeros((8, 8))
    drift[:4, 4:] = np.eye(4)
    diffusion = np.diag(np.concatenate([q_pos, q_vel]))

    def integrand(s: float) -> Array:
        phi = expm(drift * s)
        return np.asarray(phi @ diffusion @ phi.T)

    expected, _error = quad_vec(integrand, 0, dt, epsabs=1e-13, epsrel=1e-13)
    np.testing.assert_allclose(process_noise(dt, q_pos, q_vel), expected, rtol=1e-10, atol=1e-14)
    _, p = predict(np.zeros(8), np.zeros((8, 8)), dt, q_pos, q_vel)
    np.testing.assert_allclose(p, expected, rtol=1e-10, atol=1e-14)


def test_update_by_hand() -> None:
    # Prior variance 3 and noise 1 give gain 3/4, then posterior variance 3/4.
    # With position-velocity covariance 2, the velocity gain is 1/2.
    p = np.block([[3 * np.eye(4), 2 * np.eye(4)], [2 * np.eye(4), 5 * np.eye(4)]])
    x, p_new = update(np.zeros(8), p, np.full(4, 8.0), np.ones(4))
    np.testing.assert_allclose(x, [6, 6, 6, 6, 4, 4, 4, 4])
    expected = np.block([[0.75 * np.eye(4), 0.5 * np.eye(4)], [0.5 * np.eye(4), 4 * np.eye(4)]])
    np.testing.assert_allclose(p_new, expected, atol=1e-14)


def test_covariance_stays_symmetric_and_positive() -> None:
    rng = np.random.default_rng(2)
    for _ in range(5):
        q_pos, q_vel, r = random_noise(rng)
        x, p = initial_state(rng.normal(0, 100, 4), r, np.full(4, 1e4))
        for _step in range(1000):
            x, p = predict(x, p, float(rng.uniform(0, 0.5)), q_pos, q_vel)
            if rng.random() < 0.7:
                noise = r * 10.0 ** rng.uniform(-4, 2)
                x, p = update(x, p, rng.normal(0, 100, 4), noise)
            scale = np.abs(p).max()
            np.testing.assert_allclose(p, p.T, rtol=0, atol=1e-12 * scale)
            assert np.linalg.eigvalsh(p).min() >= -1e-12 * scale


def test_converges_to_true_velocity() -> None:
    start = np.array([100.0, 200, 40, 80])
    velocity = np.array([30.0, -12, 1.5, -0.5])
    q_pos, q_vel, r = np.full(4, 0.1), np.full(4, 0.1), np.ones(4)
    x, p = initial_state(start, r, np.full(4, 1e4))
    t = 0.0
    for dt in np.random.default_rng(3).uniform(0.02, 0.1, 500):
        t += dt
        x, p = predict(x, p, float(dt), q_pos, q_vel)
        x, p = update(x, p, start + velocity * t, r)
    np.testing.assert_allclose(x[4:], velocity, atol=1e-6)
    np.testing.assert_allclose(x[:4], start + velocity * t, atol=1e-6)


def test_zero_dt_changes_nothing() -> None:
    rng = np.random.default_rng(4)
    x, p = random_state(rng)
    q_pos, q_vel, _r = random_noise(rng)
    x_new, p_new = predict(x, p, 0.0, q_pos, q_vel)
    np.testing.assert_array_equal(x_new, x)
    np.testing.assert_array_equal(p_new, p)


def test_negative_dt_raises() -> None:
    with pytest.raises(ValueError, match="dt"):
        predict(np.zeros(8), np.eye(8), -1e-9, np.ones(4), np.ones(4))


class ScalarFilter:
    """One coordinate with position p, velocity v and covariance [[pp, pv], [pv, vv]].

    Uses the plain (I - KH) P update, not the Joseph form of the reference.
    """

    def __init__(self, z: float, var_pos: float, var_vel: float) -> None:
        """Start at measurement z with zero velocity."""
        self.p, self.v = z, 0.0
        self.pp, self.pv, self.vv = var_pos, 0.0, var_vel

    def predict(self, dt: float, q_pos: float, q_vel: float) -> None:
        """Move forward by dt seconds."""
        self.p += self.v * dt
        self.pp += 2 * dt * self.pv + dt * dt * self.vv + q_pos * dt + q_vel * dt**3 / 3
        self.pv += dt * self.vv + q_vel * dt**2 / 2
        self.vv += q_vel * dt

    def update(self, z: float, r: float) -> None:
        """Correct with measurement z of variance r."""
        k_pos = self.pp / (self.pp + r)
        k_vel = self.pv / (self.pp + r)
        residual = z - self.p
        self.p += k_pos * residual
        self.v += k_vel * residual
        self.vv -= k_vel * self.pv
        self.pv *= 1 - k_pos
        self.pp *= 1 - k_pos


def as_full(filters: list[ScalarFilter]) -> tuple[Array, Array]:
    x = np.array([f.p for f in filters] + [f.v for f in filters])
    pp = np.diag([f.pp for f in filters])
    pv = np.diag([f.pv for f in filters])
    vv = np.diag([f.vv for f in filters])
    return x, np.block([[pp, pv], [pv, vv]])


def test_independent_coordinates_match_full_filter() -> None:
    rng = np.random.default_rng(5)
    for _ in range(200):
        q_pos, q_vel, r = random_noise(rng)
        z = rng.uniform(10, 500, 4)
        var_vel = rng.uniform(1, 1000, 4)
        x, p = initial_state(z, r, var_vel)
        filters = [ScalarFilter(z[i], r[i], var_vel[i]) for i in range(4)]
        for _step in range(40):
            dt = float(rng.uniform(0, 0.5))
            x, p = predict(x, p, dt, q_pos, q_vel)
            for i, f in enumerate(filters):
                f.predict(dt, q_pos[i], q_vel[i])
            if rng.random() < 0.7:  # otherwise the detection is missed
                z = z + rng.normal(0, 5, 4)
                x, p = update(x, p, z, r)
                for i, f in enumerate(filters):
                    f.update(z[i], r[i])
            x_scalar, p_scalar = as_full(filters)
            np.testing.assert_allclose(x_scalar, x, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(p_scalar, p, rtol=1e-9, atol=1e-9)
