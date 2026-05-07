"""
Configuration constants for the MPR viewer.

The constants are kept here to avoid scattering "magic numbers" throughout the
widget and state classes. This also makes UI tuning much easier.
"""

from __future__ import annotations

from dataclasses import dataclass


# View indices.
RED_VIEW = 0
GREEN_VIEW = 1
BLUE_VIEW = 2

VIEW_NAMES = ["RED / axial-like", "GREEN / coronal-like", "BLUE / sagittal-like"]
VIEW_SHORT = ["RED", "GREEN", "BLUE"]
VIEW_COLOR_WORDS = ["red", "green", "blue"]

# RGB tuples are used instead of QColor here so this module stays Qt-light.
VIEW_COLOR_RGB = [
    (235, 70, 70),    # red
    (60, 210, 90),    # green
    (80, 150, 255),   # blue
]

WINDOW_LEVEL_PRESETS = [
    ("CTA vascular: W 700 / L 250", 700.0, 250.0),
    ("Soft tissue: W 400 / L 40", 400.0, 40.0),
    ("Bone: W 2000 / L 500", 2000.0, 500.0),
    ("Lung: W 1500 / L -600", 1500.0, -600.0),
]


@dataclass(frozen=True)
class ViewerConfig:
    """Tunable viewer/UI constants."""

    # Hit testing.
    center_hit_radius_px: float = 12.0
    line_hit_distance_px: float = 7.0
    unstable_rotation_center_radius_px: float = 8.0

    # Overlay sizes.
    rotation_handle_radius_px: float = 13.0
    center_target_radius_px: float = 8.0
    center_target_hover_radius_px: float = 12.0
    center_inner_radius_px: float = 4.0

    # Mouse sensitivities.
    zoom_sensitivity: float = 0.01
    window_level_sensitivity: float = 3.0

    # Zoom limits.
    min_mm_per_pixel: float = 0.03
    max_mm_per_pixel: float = 20.0

    # Layout.
    initial_window_width: int = 1450
    initial_window_height: int = 950
    minimum_view_size_px: int = 260
    controls_dialog_width: int = 370
    controls_dialog_height: int = 780

    # Display defaults.
    blue_view_mirrored_by_default: bool = True

    # Neutral crosshair opacity. 64/255 is approximately 25% opaque,
    # i.e. 75% transparent. Hovered/dragged elements are drawn more opaque.
    crosshair_alpha: int = 64


CONFIG = ViewerConfig()
