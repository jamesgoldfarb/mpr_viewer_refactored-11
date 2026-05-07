"""
Shared MPR state and reslicing logic.

The central design principle is that the crosshair center and the displayed image
center are separate:

- center_world: shared 3D point where the three MPR planes intersect.
- display_center_world[view]: per-viewport image sampling center, used for pan.

This makes crosshair translation and viewport pan independent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import map_coordinates

from .config import CONFIG
from .geometry import (
    line_direction_on_screen_from_arrays,
    normalize,
    orthonormalize_triplet,
    rotated_orientation_from_snapshot,
)
from .volume_io import Volume


@dataclass
class MPRState:
    """Application model shared by all three MPR views."""

    volume: Optional[Volume] = None

    # Shared crosshair point in physical/LPS coordinates.
    center_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    # Displayed image center for each viewport. This is separate from center_world
    # so users can pan a view without moving the crosshair.
    display_center_world: np.ndarray = field(default_factory=lambda: np.zeros((3, 3), dtype=float))

    # Plane normals in physical/LPS coordinates: 0 red, 1 green, 2 blue.
    normals: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))

    # Per-view screen axes in physical coordinates. u = screen right, v = screen up.
    view_u: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))
    view_v: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))

    window: float = 700.0
    level: float = 250.0
    mm_per_pixel: list[float] = field(default_factory=lambda: [0.8, 0.8, 0.8])
    show_crosshair: bool = True

    # Describes the most recent user action that changed this state. ViewerWindow
    # uses this to decide whether the sync coordinator should propagate the change.
    last_action: Optional[str] = None
    last_action_view: Optional[int] = None

    # Version counters allow widgets to avoid unnecessary reslicing.
    geometry_version: int = 0
    display_version: int = 0

    def has_volume(self) -> bool:
        return self.volume is not None and self.volume.array_zyx.size > 0

    def bump_geometry(self) -> None:
        self.geometry_version += 1

    def bump_display(self) -> None:
        self.display_version += 1

    def set_volume(self, volume: Volume) -> None:
        self.volume = volume

        z, y, x = volume.array_zyx.shape
        center_index_xyz = np.array([(x - 1) / 2.0, (y - 1) / 2.0, (z - 1) / 2.0])
        self.center_world = self.index_to_world(center_index_xyz)
        self.display_center_world = np.tile(self.center_world, (3, 1))

        base = float(np.min(volume.spacing_xyz))
        self.mm_per_pixel = [base, base, base]

        self.reset_orientation(recenter=True)
        self.last_action = None
        self.last_action_view = None
        self.bump_geometry()
        self.bump_display()

    def index_to_world(self, index_xyz: np.ndarray) -> np.ndarray:
        """Continuous voxel index xyz -> physical/LPS coordinate."""
        assert self.volume is not None
        return self.volume.origin_xyz + self.volume.direction @ (
            np.asarray(index_xyz, dtype=float) * self.volume.spacing_xyz
        )

    def world_to_index(self, points_world: np.ndarray) -> np.ndarray:
        """Physical/LPS coordinate -> continuous voxel index xyz."""
        assert self.volume is not None

        pts = np.asarray(points_world, dtype=float)
        flat = pts.reshape(-1, 3)
        rel = flat - self.volume.origin_xyz[None, :]

        idx = (self.volume.direction.T @ rel.T).T / self.volume.spacing_xyz[None, :]
        return idx.reshape(pts.shape)

    def reset_orientation(self, recenter: bool = True) -> None:
        """Reset to image-coordinate axial/coronal/sagittal-like orientation."""
        D = np.eye(3) if self.volume is None else self.volume.direction

        x_axis = normalize(D[:, 0], np.array([1.0, 0.0, 0.0]))
        y_axis = normalize(D[:, 1], np.array([0.0, 1.0, 0.0]))
        z_axis = normalize(D[:, 2], np.array([0.0, 0.0, 1.0]))

        # Red = axial-like, Green = coronal-like, Blue = sagittal-like.
        self.normals = np.vstack([z_axis, y_axis, x_axis])

        blue_u = -y_axis if CONFIG.blue_view_mirrored_by_default else y_axis

        self.view_u = np.vstack(
            [
                x_axis,   # red
                x_axis,   # green
                blue_u,   # blue, mirrored horizontally by default
            ]
        )

        self.view_v = np.vstack(
            [
                y_axis,   # red
                z_axis,   # green
                z_axis,   # blue
            ]
        )

        self.normals, self.view_u, self.view_v = orthonormalize_triplet(
            self.normals,
            self.view_u,
            self.view_v,
        )

        if recenter:
            self.display_center_world[:] = self.center_world[None, :]

        self.last_action = "reset"
        self.last_action_view = None
        self.bump_geometry()

    def set_window_level(self, window: float, level: float) -> None:
        """Change display mapping without forcing a new oblique reslice."""
        self.window = float(np.clip(window, 1.0, 5000.0))
        self.level = float(np.clip(level, -1500.0, 3000.0))
        self.last_action = "display"
        self.last_action_view = None
        self.bump_display()

    def set_crosshair_visible(self, visible: bool) -> None:
        self.show_crosshair = bool(visible)
        self.last_action = "display"
        self.last_action_view = None
        self.bump_display()

    def translate_crosshair_in_view(
        self,
        view_index: int,
        dx_pixels: float,
        dy_pixels: float,
    ) -> None:
        """
        Move the crosshair point over the active image.

        In-plane pan is preserved. The displayed planes are shifted only along
        their own normals so every view remains a true MPR slice through the
        shared crosshair point.
        """
        mm = self.mm_per_pixel[view_index]
        delta_world = (
            dx_pixels * mm * self.view_u[view_index]
            - dy_pixels * mm * self.view_v[view_index]
        )

        self.center_world += delta_world

        # Preserve in-plane pan, but update each displayed plane's through-plane
        # position so all views remain true MPR slices through the shared crosshair.
        # This updates the other images based on mouse movement without causing
        # in-plane image translation.
        self.align_display_planes_to_crosshair()

        self.last_action = "crosshair"
        self.last_action_view = view_index
        self.bump_geometry()

    def pan_display_in_view(
        self,
        view_index: int,
        dx_pixels: float,
        dy_pixels: float,
    ) -> None:
        """Pan the displayed image in one viewport without moving the crosshair."""
        mm = self.mm_per_pixel[view_index]

        # Move sampling center opposite the mouse drag so anatomy appears to move
        # with the mouse.
        delta_world = (
            -dx_pixels * mm * self.view_u[view_index]
            + dy_pixels * mm * self.view_v[view_index]
        )

        self.display_center_world[view_index] += delta_world
        self.last_action = "pan"
        self.last_action_view = view_index
        self.bump_geometry()

    def align_display_planes_to_crosshair(self) -> None:
        """
        Shift each displayed MPR plane only along its own normal so it passes
        through the current shared crosshair point, while preserving in-plane pan.

        Correct crosshair-translation behavior:
            - update slice position / through-plane location
            - do not recenter or translate the image in-plane
        """
        for j in range(3):
            through_plane_offset = float(
                np.dot(self.center_world - self.display_center_world[j], self.normals[j])
            )
            self.display_center_world[j] += through_plane_offset * self.normals[j]

    def recenter_all_views_on_crosshair(self) -> None:
        self.display_center_world[:] = self.center_world[None, :]
        self.last_action = "recenter"
        self.last_action_view = None
        self.bump_geometry()

    def scroll(self, view_index: int, wheel_steps: float) -> None:
        """
        Scroll the shared crosshair along the active view normal.

        Important UI behavior:
            Mouse-wheel scrolling changes the through-plane slice position but
            does not recenter the crosshair on the screen. The current in-plane
            pan/crosshair location is preserved.
        """
        if self.volume is None:
            return

        step_mm = float(np.mean(self.volume.spacing_xyz))
        self.center_world += wheel_steps * step_mm * self.normals[view_index]

        # Update slice positions through-plane only. Do not call
        # recenter_all_views_on_crosshair(), because that recenters the crosshair.
        self.align_display_planes_to_crosshair()

        self.last_action = "scroll"
        self.last_action_view = view_index

        # Scrolling changes the active window's displayed slice geometry.
        # Without this, the active window can keep showing the cached reslice,
        # while synchronized secondary windows update correctly because sync
        # bumps their geometry version separately.
        self.bump_geometry()

    def apply_rotation_from_snapshot(
        self,
        view_index: int,
        start_normals: np.ndarray,
        start_view_u: np.ndarray,
        start_view_v: np.ndarray,
        start_display_center_world: np.ndarray,
        angle_rad: float,
    ) -> None:
        """
        Apply a total rotation from a mouse-down snapshot.

        All views keep their mouse-down pan state. Rotation changes MPR plane
        orientation but does not recenter any viewport.
        """
        normals, view_u, view_v = rotated_orientation_from_snapshot(
            view_index,
            start_normals,
            start_view_u,
            start_view_v,
            angle_rad,
        )

        self.normals = normals
        self.view_u = view_u
        self.view_v = view_v
        self.display_center_world = start_display_center_world.copy()

        self.last_action = "rotation"
        self.last_action_view = view_index
        self.bump_geometry()

    def line_direction_on_screen(self, view_index: int, plane_index: int) -> np.ndarray:
        return line_direction_on_screen_from_arrays(
            view_index,
            plane_index,
            self.normals,
            self.view_u,
            self.view_v,
        )

    def set_zoom_for_view(self, view_index: int, mm_per_pixel: float) -> None:
        self.mm_per_pixel[view_index] = float(
            np.clip(mm_per_pixel, CONFIG.min_mm_per_pixel, CONFIG.max_mm_per_pixel)
        )
        self.last_action = "zoom"
        self.last_action_view = view_index
        self.bump_geometry()

    def reslice(self, view_index: int, width: int, height: int) -> np.ndarray:
        """Compute one oblique MPR image using scipy.ndimage.map_coordinates."""
        if self.volume is None:
            return np.zeros((max(height, 2), max(width, 2)), dtype=np.float32)

        width = max(int(width), 2)
        height = max(int(height), 2)
        mm = self.mm_per_pixel[view_index]

        xs = (np.arange(width, dtype=np.float32) - (width - 1) / 2.0) * mm
        ys = -((np.arange(height, dtype=np.float32) - (height - 1) / 2.0) * mm)
        xx, yy = np.meshgrid(xs, ys)

        display_center = self.display_center_world[view_index]
        u = self.view_u[view_index]
        v = self.view_v[view_index]

        points_world = (
            display_center[None, None, :]
            + xx[:, :, None] * u[None, None, :]
            + yy[:, :, None] * v[None, None, :]
        )

        idx_xyz = self.world_to_index(points_world)
        coords_zyx = np.stack(
            [idx_xyz[:, :, 2], idx_xyz[:, :, 1], idx_xyz[:, :, 0]],
            axis=0,
        )

        return map_coordinates(
            self.volume.array_zyx,
            coords_zyx,
            order=1,
            mode="constant",
            cval=-1024.0,
            prefilter=False,
        ).astype(np.float32)

    def center_value(self) -> Optional[float]:
        if self.volume is None:
            return None

        idx_xyz = self.world_to_index(self.center_world.reshape(1, 3))[0]
        coords = np.array([[idx_xyz[2]], [idx_xyz[1]], [idx_xyz[0]]])

        val = map_coordinates(
            self.volume.array_zyx,
            coords,
            order=1,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )

        return float(val[0])
