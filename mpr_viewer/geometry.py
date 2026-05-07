"""
Pure geometry helpers for the MPR viewer.

This module intentionally has no Qt dependency. These functions are therefore
easy to unit test and reuse.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def normalize(v: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    """Return v / ||v||, with an optional fallback for tiny vectors."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)

    if n < 1e-12:
        if fallback is None:
            return np.zeros(3, dtype=float)
        return normalize(fallback)

    return v / n


def rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Return a 3D Rodrigues rotation matrix."""
    axis = normalize(axis, np.array([0.0, 0.0, 1.0]))
    x, y, z = axis

    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    C = 1.0 - c

    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=float,
    )


def signed_angle_screen(v0: np.ndarray, v1: np.ndarray) -> float:
    """
    Signed angle from screen vector v0 to screen vector v1.

    Qt screen coordinates have y increasing downward. Convert to a conventional
    y-up coordinate system before computing the signed angle.
    """
    a = np.array([v0[0], -v0[1]], dtype=float)
    b = np.array([v1[0], -v1[1]], dtype=float)

    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return 0.0

    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)

    cross = a[0] * b[1] - a[1] * b[0]
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))

    return math.atan2(cross, dot)


def distance_to_line_pixels(p: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """Distance from screen point p to the infinite screen line c + t*d."""
    d = normalize(np.asarray(d, dtype=float))

    if np.linalg.norm(d) < 1e-9:
        return float("inf")

    v = p - c
    return abs(v[0] * d[1] - v[1] * d[0])


def orthonormalize_triplet(
    normals: np.ndarray,
    view_u: np.ndarray,
    view_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Clean a set of three plane normals and per-plane display axes.

    For each view:
    - n is made unit length.
    - u is projected into the plane perpendicular to n and normalized.
    - v is projected into the same plane and made perpendicular to u.
    """
    normals = normals.copy()
    view_u = view_u.copy()
    view_v = view_v.copy()

    for i in range(3):
        n = normalize(normals[i])

        u = view_u[i] - np.dot(view_u[i], n) * n
        u = normalize(u)

        if np.linalg.norm(u) < 1e-9:
            fallback = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(fallback, n)) > 0.9:
                fallback = np.array([0.0, 1.0, 0.0])
            u = normalize(fallback - np.dot(fallback, n) * n)

        v = view_v[i] - np.dot(view_v[i], n) * n
        v = v - np.dot(v, u) * u
        v = normalize(v)

        if np.linalg.norm(v) < 1e-9:
            v = normalize(np.cross(n, u))

        normals[i] = n
        view_u[i] = u
        view_v[i] = v

    return normals, view_u, view_v


def line_direction_on_screen_from_arrays(
    view_index: int,
    plane_index: int,
    normals: np.ndarray,
    view_u: np.ndarray,
    view_v: np.ndarray,
) -> np.ndarray:
    """
    Screen direction of the intersection line between two MPR planes.

    The colored line shown in a viewport is the intersection between:
    - the plane currently displayed by that viewport
    - one of the other two MPR planes
    """
    d_world = np.cross(normals[view_index], normals[plane_index])

    if np.linalg.norm(d_world) < 1e-9:
        return np.array([1.0, 0.0])

    d_world = normalize(d_world)

    dx = float(np.dot(d_world, view_u[view_index]))
    dy = -float(np.dot(d_world, view_v[view_index]))  # screen y is downward

    d = np.array([dx, dy], dtype=float)

    if np.linalg.norm(d) < 1e-9:
        return np.array([1.0, 0.0])

    return d / np.linalg.norm(d)


def rotated_orientation_from_snapshot(
    view_index: int,
    start_normals: np.ndarray,
    start_view_u: np.ndarray,
    start_view_v: np.ndarray,
    angle_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a rotation from a mouse-down orientation snapshot.

    This avoids cumulative numerical drift and prevents feedback-loop spinning.
    """
    normals = start_normals.copy()
    view_u = start_view_u.copy()
    view_v = start_view_v.copy()

    R = rotation_matrix(normals[view_index], angle_rad)

    for j in range(3):
        if j == view_index:
            continue

        normals[j] = normalize(R @ normals[j])
        view_u[j] = normalize(R @ view_u[j])
        view_v[j] = normalize(R @ view_v[j])

    return orthonormalize_triplet(normals, view_u, view_v)


def anatomical_label_lps(direction_world: np.ndarray) -> str:
    """
    Return a dominant-axis anatomical label for a physical-coordinate direction.

    SimpleITK/DICOM physical coordinates are conventionally LPS:
    +X = Left, +Y = Posterior, +Z = Superior.
    """
    v = np.asarray(direction_world, dtype=float)

    if np.linalg.norm(v) < 1e-9:
        return ""

    axis = int(np.argmax(np.abs(v)))
    sign = float(v[axis])

    if axis == 0:
        return "L" if sign >= 0 else "R"
    if axis == 1:
        return "P" if sign >= 0 else "A"
    return "S" if sign >= 0 else "I"
