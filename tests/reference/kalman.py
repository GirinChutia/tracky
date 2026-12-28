"""Constant-velocity Kalman filter written with full 8x8 matrices.

The state is ``[cx, cy, w, h, vcx, vcy, vw, vh]`` and the measurement is
``[cx, cy, w, h]``. Time is in seconds and velocities are per second.

Box sizes are not clamped, and noise does not depend on box size. The engine does both.
"""

# Matrices keep their textbook capital letters.
# ruff: noqa: N803, N806

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Measurement matrix [4, 8]: we observe the four positions.
H: FloatArray = np.eye(4, 8, dtype=np.float64)


def process_noise(dt: float, q_pos: FloatArray, q_vel: FloatArray) -> FloatArray:
    """Process noise ``[8, 8]`` gathered over ``dt`` seconds.

    Each coordinate follows ``dp = v dt + dW_pos`` and ``dv = dW_vel``, where the two
    noises have intensities ``q_pos`` and ``q_vel`` (both ``[4]``). A kick made with
    ``s`` seconds left reaches the end as ``Phi(s) = [[1, s], [0, 1]]`` times itself, so

        Q = integral from 0 to dt of Phi(s) diag(q_pos, q_vel) Phi(s)^T ds

    The integrand is ``[[q_pos + q_vel s^2, q_vel s], [q_vel s, q_vel]]``.

    Because this is the exact integral, predicting over ``dt1`` and then ``dt2`` equals
    predicting once over ``dt1 + dt2``.
    """
    q_pos = np.asarray(q_pos, dtype=np.float64)
    q_vel = np.asarray(q_vel, dtype=np.float64)
    pos = np.diag(q_pos * dt + q_vel * dt**3 / 3.0)
    cross = np.diag(q_vel * dt**2 / 2.0)
    vel = np.diag(q_vel * dt)
    return np.block([[pos, cross], [cross, vel]])


def initial_state(
    z: FloatArray, var_pos: FloatArray, var_vel: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """State ``[8]`` and covariance ``[8, 8]`` of a new track with zero velocity.

    ``z``, ``var_pos`` and ``var_vel`` are all ``[4]``.
    """
    x = np.concatenate([np.asarray(z, dtype=np.float64), np.zeros(4)])
    p = np.diag(np.concatenate([var_pos, var_vel]).astype(np.float64))
    return x, p


def predict(
    x: FloatArray, P: FloatArray, dt: float, q_pos: FloatArray, q_vel: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Move state ``x [8]`` and covariance ``P [8, 8]`` forward by ``dt >= 0`` seconds."""
    if dt < 0:
        raise ValueError(f"dt must not be negative, got {dt}")
    F = np.eye(8)
    F[:4, 4:] = dt * np.eye(4)
    return F @ x, F @ P @ F.T + process_noise(dt, q_pos, q_vel)


def update(
    x: FloatArray, P: FloatArray, z: FloatArray, r: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Correct ``x [8]`` and ``P [8, 8]`` with measurement ``z [4]`` of variance ``r [4]``.

    Precondition: ``r`` is positive. The covariance uses the Joseph form, which stays
    symmetric and positive semidefinite under rounding better than ``(I - KH) P``.
    """
    R = np.diag(np.asarray(r, dtype=np.float64))
    S = H @ P @ H.T + R
    # K = P H^T S^-1. S and P are symmetric, so this is the solution of S K^T = H P.
    K = np.linalg.solve(S, H @ P).T
    A = np.eye(8) - K @ H
    return x + K @ (z - H @ x), A @ P @ A.T + K @ R @ K.T
