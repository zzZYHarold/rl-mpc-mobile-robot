"""Small, NumPy-only geometry helpers used across the project."""

from __future__ import annotations

import numpy as np


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angles to the half-open interval [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def point_to_circle_clearance(
    points: np.ndarray,
    center: np.ndarray,
    circle_radius: float,
    point_radius: float = 0.0,
) -> np.ndarray:
    """Return signed edge-to-edge clearance from points to a circle."""
    return np.linalg.norm(points - center, axis=-1) - circle_radius - point_radius


def ray_circle_distance(
    origin: np.ndarray,
    directions: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Distance from a ray origin to its first circle hit, or inf if no hit."""
    offset = center - origin
    projection = directions @ offset
    perpendicular_sq = float(offset @ offset) - projection**2
    radius_sq = radius**2
    discriminant = radius_sq - perpendicular_sq

    distances = np.full(directions.shape[0], np.inf, dtype=float)
    valid = discriminant >= 0.0
    if not np.any(valid):
        return distances

    root = np.sqrt(np.maximum(discriminant[valid], 0.0))
    near = projection[valid] - root
    far = projection[valid] + root
    hit = np.where(near >= 0.0, near, far)
    hit[hit < 0.0] = np.inf
    distances[valid] = hit
    return distances


def ray_box_distance(
    origin: np.ndarray,
    directions: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    """Distance from an interior point to an axis-aligned map boundary."""
    x_min, x_max, y_min, y_max = bounds
    dx = directions[:, 0]
    dy = directions[:, 1]

    tx = np.full_like(dx, np.inf, dtype=float)
    ty = np.full_like(dy, np.inf, dtype=float)
    np.divide(x_max - origin[0], dx, out=tx, where=dx > 1e-12)
    np.divide(x_min - origin[0], dx, out=tx, where=dx < -1e-12)
    np.divide(y_max - origin[1], dy, out=ty, where=dy > 1e-12)
    np.divide(y_min - origin[1], dy, out=ty, where=dy < -1e-12)
    return np.minimum(tx, ty)
