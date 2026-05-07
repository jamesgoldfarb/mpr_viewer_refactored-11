"""
MPR viewport widget.

This class is responsible for:
- drawing a single oblique MPR view
- drawing overlays/crosshairs/orientation labels
- translating mouse events into MPRState updates

The shared geometry and reslicing live in MPRState.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..config import CONFIG, VIEW_COLOR_RGB, VIEW_COLOR_WORDS, VIEW_NAMES, VIEW_SHORT
from ..geometry import (
    line_direction_on_screen_from_arrays,
    rotated_orientation_from_snapshot,
    signed_angle_screen,
    distance_to_line_pixels,
)
from ..mpr_state import MPRState


def qcolor_for_view(view_index: int, alpha: int = 255) -> QColor:
    color = QColor(*VIEW_COLOR_RGB[view_index])
    color.setAlpha(alpha)
    return color


def with_alpha(color: QColor, alpha: int) -> QColor:
    new_color = QColor(color)
    new_color.setAlpha(alpha)
    return new_color


class MPRView(QWidget):
    """A single red/green/blue MPR viewport."""

    def __init__(self, state: MPRState, view_index: int, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self.state = state
        self.view_index = view_index

        self.setMinimumSize(CONFIG.minimum_view_size_px, CONFIG.minimum_view_size_px)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self.hover_target = "none"  # "none", "center", "line"
        self.hover_line: Optional[int] = None

        self.drag_mode: Optional[str] = None  # translate, rotate, zoom, pan, windowlevel
        self.drag_line: Optional[int] = None
        self.last_pos = QPointF(0, 0)
        self.current_mouse_pos = QPointF(0, 0)

        # Rotation snapshot captured at mouse-down. Rotation is then applied from
        # this snapshot using a continuous unwrapped mouse angle.
        self.rotate_start_normals: Optional[np.ndarray] = None
        self.rotate_start_view_u: Optional[np.ndarray] = None
        self.rotate_start_view_v: Optional[np.ndarray] = None
        self.rotate_start_display_centers: Optional[np.ndarray] = None
        self.rotate_start_line_dir: Optional[np.ndarray] = None
        self.rotate_last_mouse_dir: Optional[np.ndarray] = None
        self.rotate_total_mouse_angle: float = 0.0
        self.rotate_screen_to_world_sign: float = 1.0

        # Two-level cache:
        # - raw oblique slice depends on geometry_version and widget size
        # - QImage depends on raw slice plus display_version/window-level
        self.cached_geometry_version = -1
        self.cached_display_version = -1
        self.cached_size = (-1, -1)
        self.cached_raw_image: Optional[np.ndarray] = None
        self.cached_qimage: Optional[QImage] = None

        self.status_callback = None
        self.changed_callback = None

    def set_callbacks(self, status_callback, changed_callback) -> None:
        self.status_callback = status_callback
        self.changed_callback = changed_callback

    def image_center_screen(self) -> np.ndarray:
        return np.array([self.width() / 2.0, self.height() / 2.0], dtype=float)

    def crosshair_screen(self) -> np.ndarray:
        """Project the shared 3D crosshair center into this viewport."""
        c = self.image_center_screen()

        if not self.state.has_volume():
            return c

        delta = self.state.center_world - self.state.display_center_world[self.view_index]
        mm = self.state.mm_per_pixel[self.view_index]

        x = c[0] + float(np.dot(delta, self.state.view_u[self.view_index])) / mm
        y = c[1] - float(np.dot(delta, self.state.view_v[self.view_index])) / mm

        return np.array([x, y], dtype=float)

    def invalidate(self) -> None:
        self.update()

    def image_to_qimage(self, img: np.ndarray) -> QImage:
        """Convert a raw resliced image to an 8-bit grayscale QImage."""
        low = self.state.level - self.state.window / 2.0
        high = self.state.level + self.state.window / 2.0

        if high <= low:
            high = low + 1.0

        out = np.clip((img - low) / (high - low), 0.0, 1.0)
        out = np.ascontiguousarray((out * 255).astype(np.uint8))

        h, w = out.shape
        qimage = QImage(out.data, w, h, w, QImage.Format_Grayscale8)
        return qimage.copy()

    def get_raw_image(self) -> np.ndarray:
        """Return cached raw oblique reslice, recomputing only when geometry changes."""
        size = (self.width(), self.height())

        if (
            self.cached_raw_image is not None
            and self.cached_geometry_version == self.state.geometry_version
            and self.cached_size == size
        ):
            return self.cached_raw_image

        self.cached_raw_image = self.state.reslice(self.view_index, self.width(), self.height())
        self.cached_geometry_version = self.state.geometry_version
        self.cached_size = size

        # The old QImage no longer corresponds to the raw image.
        self.cached_qimage = None
        self.cached_display_version = -1

        return self.cached_raw_image

    def get_qimage(self) -> QImage:
        """Return cached window/leveled QImage."""
        if (
            self.cached_qimage is not None
            and self.cached_geometry_version == self.state.geometry_version
            and self.cached_display_version == self.state.display_version
            and self.cached_size == (self.width(), self.height())
        ):
            return self.cached_qimage

        raw = self.get_raw_image()
        self.cached_qimage = self.image_to_qimage(raw)
        self.cached_display_version = self.state.display_version

        return self.cached_qimage

    def hit_test(self, pos: QPointF) -> tuple[str, Optional[int]]:
        """Determine which interactive overlay element the mouse is near."""
        if not self.state.has_volume() or not self.state.show_crosshair:
            return "none", None

        p = np.array([pos.x(), pos.y()], dtype=float)
        c = self.crosshair_screen()

        if np.linalg.norm(p - c) <= CONFIG.center_hit_radius_px:
            return "center", None

        best_dist = float("inf")
        best_line = None

        for j in range(3):
            if j == self.view_index:
                continue

            d = self.state.line_direction_on_screen(self.view_index, j)
            dist = distance_to_line_pixels(p, c, d)

            if dist < best_dist:
                best_dist = dist
                best_line = j

        if best_line is not None and best_dist <= CONFIG.line_hit_distance_px:
            return "line", best_line

        return "none", None

    def update_hover(self, pos: QPointF) -> None:
        target, line = self.hit_test(pos)
        changed = target != self.hover_target or line != self.hover_line

        self.hover_target = target
        self.hover_line = line

        if target == "center":
            self.setCursor(Qt.SizeAllCursor)
            msg = f"{VIEW_SHORT[self.view_index]}: drag center to move crosshair over image"
        elif target == "line" and line is not None:
            self.setCursor(Qt.CrossCursor)
            msg = f"{VIEW_SHORT[self.view_index]}: drag {VIEW_COLOR_WORDS[line]} line to rotate planes"
        else:
            self.setCursor(Qt.ArrowCursor)
            msg = (
                f"{VIEW_SHORT[self.view_index]}: center=move, line=rotate, "
                "Shift-drag/middle-drag=pan, wheel=scroll"
            )

        if self.status_callback:
            self.status_callback(msg)

        if changed:
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(8, 8, 8))

        if self.state.has_volume():
            painter.drawImage(self.rect(), self.get_qimage())
        else:
            painter.setPen(QColor(220, 220, 220))
            painter.drawText(self.rect(), Qt.AlignCenter, "Open a DICOM folder or NIfTI volume")

        self.draw_overlay(painter)
        painter.end()

    def draw_overlay(self, painter: QPainter) -> None:
        view_color = qcolor_for_view(self.view_index)

        painter.setPen(QPen(view_color, 3))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

        self.draw_view_label(painter, view_color)

        if not self.state.has_volume() or not self.state.show_crosshair:
            return

        c = self.crosshair_screen()
        cx, cy = float(c[0]), float(c[1])
        line_len = math.hypot(self.width(), self.height())

        for j in range(3):
            if j == self.view_index:
                continue

            d = self.state.line_direction_on_screen(self.view_index, j)
            x1, y1 = cx - d[0] * line_len, cy - d[1] * line_len
            x2, y2 = cx + d[0] * line_len, cy + d[1] * line_len

            highlighted = (
                (self.hover_target == "line" and self.hover_line == j)
                or (self.drag_mode == "rotate" and self.drag_line == j)
            )

            if highlighted:
                painter.setPen(
                    QPen(QColor(255, 255, 255, 190), 8, Qt.SolidLine, Qt.RoundCap)
                )
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            line_alpha = 220 if highlighted else CONFIG.crosshair_alpha
            painter.setPen(
                QPen(qcolor_for_view(j, line_alpha), 4 if highlighted else 2, Qt.SolidLine, Qt.RoundCap)
            )
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            if highlighted:
                cursor_pt = np.array(
                    [self.current_mouse_pos.x(), self.current_mouse_pos.y()],
                    dtype=float,
                )
                line_anchor = c + np.dot(cursor_pt - c, d) * d
                self.draw_rotation_arrow_handle(painter, line_anchor, d, qcolor_for_view(j, 230))

        center_highlight = self.hover_target == "center" or self.drag_mode == "translate"
        self.draw_center_target(painter, cx, cy, center_highlight)

        if self.hover_target == "center":
            hint = "MOVE"
        elif self.hover_target == "line" and self.hover_line is not None:
            hint = f"ROTATE {VIEW_COLOR_WORDS[self.hover_line].upper()}"
        elif self.drag_mode == "pan":
            hint = "PAN"
        elif self.drag_mode == "windowlevel":
            hint = "W/L"
        elif self.drag_mode == "zoom":
            hint = "ZOOM"
        else:
            hint = ""

        if hint:
            self.draw_hint(painter, cx, cy, hint)

    def draw_view_label(self, painter: QPainter, view_color: QColor) -> None:
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 165))
        painter.drawRoundedRect(QRectF(8, 8, 250, 48), 6, 6)

        font = QFont()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QPen(view_color, 2))
        painter.drawText(16, 28, VIEW_NAMES[self.view_index])

        font.setPointSize(8)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor(235, 235, 235))
        painter.drawText(16, 46, f"W/L {self.state.window:.0f}/{self.state.level:.0f}")

    def draw_rotation_arrow_handle(
        self,
        painter: QPainter,
        anchor: np.ndarray,
        line_dir: np.ndarray,
        color: QColor,
    ) -> None:
        """Draw a small curved-arrow rotation symbol on the selected line."""
        _ = line_dir  # reserved for future orientation-specific glyph rotation
        anchor = np.asarray(anchor, dtype=float)

        radius = CONFIG.rotation_handle_radius_px
        rect = QRectF(anchor[0] - radius, anchor[1] - radius, 2 * radius, 2 * radius)

        start_deg = 35
        span_deg = 250

        painter.setPen(QPen(QColor(255, 255, 255, 210), 5, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, int(start_deg * 16), int(span_deg * 16))

        painter.setPen(QPen(color, 3, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, int(start_deg * 16), int(span_deg * 16))

        end_deg = start_deg + span_deg
        theta = math.radians(end_deg)
        end = anchor + radius * np.array([math.cos(theta), -math.sin(theta)], dtype=float)

        tangent = np.array([-math.sin(theta), -math.cos(theta)], dtype=float)
        tangent = tangent / max(np.linalg.norm(tangent), 1e-9)

        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        tip = end + 3.0 * tangent
        base = end - 7.0 * tangent

        p1 = QPointF(float(tip[0]), float(tip[1]))
        p2 = QPointF(float(base[0] + 4.5 * normal[0]), float(base[1] + 4.5 * normal[1]))
        p3 = QPointF(float(base[0] - 4.5 * normal[0]), float(base[1] - 4.5 * normal[1]))

        painter.setBrush(color)
        painter.setPen(QPen(QColor(255, 255, 255, 180), 1))
        painter.drawPolygon(QPolygonF([p1, p2, p3]))
        painter.setBrush(Qt.NoBrush)

    def draw_center_target(self, painter: QPainter, cx: float, cy: float, highlighted: bool) -> None:
        """Draw a cross-in-circle target marker for crosshair translation."""
        outer_r = CONFIG.center_target_hover_radius_px if highlighted else CONFIG.center_target_radius_px
        inner_r = CONFIG.center_inner_radius_px

        alpha = 230 if highlighted else CONFIG.crosshair_alpha
        fill_alpha = 60 if highlighted else max(20, CONFIG.crosshair_alpha // 2)

        if highlighted:
            painter.setPen(QPen(QColor(255, 255, 255, 220), 5))
            painter.setBrush(QColor(255, 255, 255, 45))
            painter.drawEllipse(QPointF(cx, cy), outer_r + 6, outer_r + 6)

        painter.setBrush(QColor(0, 0, 0, fill_alpha))
        painter.setPen(QPen(QColor(255, 255, 255, alpha), 2))
        painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        painter.setBrush(QColor(255, 255, 255, alpha))
        painter.setPen(QPen(QColor(0, 0, 0, alpha), 1))
        painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)

        tick = outer_r + 4
        gap = inner_r + 2
        painter.setPen(QPen(QColor(255, 255, 255, alpha), 2, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(cx - tick, cy), QPointF(cx - gap, cy))
        painter.drawLine(QPointF(cx + gap, cy), QPointF(cx + tick, cy))
        painter.drawLine(QPointF(cx, cy - tick), QPointF(cx, cy - gap))
        painter.drawLine(QPointF(cx, cy + gap), QPointF(cx, cy + tick))
        painter.setBrush(Qt.NoBrush)

    def draw_hint(self, painter: QPainter, cx: float, cy: float, hint: str) -> None:
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 175))
        rect = QRectF(cx + 15, cy + 13, 135, 24)
        painter.drawRoundedRect(rect, 5, 5)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(rect, Qt.AlignCenter, hint)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        self.current_mouse_pos = pos

        if self.drag_mode == "translate":
            dx = pos.x() - self.last_pos.x()
            dy = pos.y() - self.last_pos.y()
            self.state.translate_crosshair_in_view(self.view_index, dx, dy)
            self.last_pos = pos
            self.notify_changed()
            return

        if self.drag_mode == "rotate" and self.drag_line is not None:
            self.handle_rotation_drag(pos)
            return

        if self.drag_mode == "zoom":
            dy = pos.y() - self.last_pos.y()
            factor = math.exp(dy * CONFIG.zoom_sensitivity)
            self.state.set_zoom_for_view(
                self.view_index,
                self.state.mm_per_pixel[self.view_index] * factor,
            )
            self.last_pos = pos
            self.notify_changed()
            return

        if self.drag_mode == "pan":
            dx = pos.x() - self.last_pos.x()
            dy = pos.y() - self.last_pos.y()
            self.state.pan_display_in_view(self.view_index, dx, dy)
            self.last_pos = pos
            self.notify_changed()
            return

        if self.drag_mode == "windowlevel":
            dx = pos.x() - self.last_pos.x()
            dy = pos.y() - self.last_pos.y()
            self.state.set_window_level(
                self.state.window + dx * CONFIG.window_level_sensitivity,
                self.state.level - dy * CONFIG.window_level_sensitivity,
            )
            self.last_pos = pos
            self.notify_changed()
            return

        self.update_hover(pos)

    def handle_rotation_drag(self, pos: QPointF) -> None:
        if (
            self.drag_line is None
            or self.rotate_start_normals is None
            or self.rotate_start_view_u is None
            or self.rotate_start_view_v is None
            or self.rotate_start_display_centers is None
            or self.rotate_start_line_dir is None
            or self.rotate_last_mouse_dir is None
        ):
            return

        c = self.crosshair_screen()
        mouse_vec = np.array([pos.x() - c[0], pos.y() - c[1]], dtype=float)

        if np.linalg.norm(mouse_vec) <= CONFIG.unstable_rotation_center_radius_px:
            return

        mouse_dir = mouse_vec / np.linalg.norm(mouse_vec)

        delta_mouse = signed_angle_screen(self.rotate_last_mouse_dir, mouse_dir)
        self.rotate_total_mouse_angle += delta_mouse
        self.rotate_last_mouse_dir = mouse_dir

        total_rotation = self.rotate_screen_to_world_sign * self.rotate_total_mouse_angle

        self.state.apply_rotation_from_snapshot(
            self.view_index,
            self.rotate_start_normals,
            self.rotate_start_view_u,
            self.rotate_start_view_v,
            self.rotate_start_display_centers,
            total_rotation,
        )

        self.notify_changed()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if not self.state.has_volume():
            return

        self.setFocus()
        pos = event.position()
        self.last_pos = pos
        self.current_mouse_pos = pos

        if event.button() == Qt.RightButton:
            self.drag_mode = "zoom"
            self.setCursor(Qt.SizeVerCursor)
            return

        if event.button() == Qt.MiddleButton:
            self.drag_mode = "pan"
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton:
            target, line = self.hit_test(pos)

            if target == "center":
                self.drag_mode = "translate"
                self.setCursor(Qt.SizeAllCursor)

            elif target == "line" and line is not None:
                self.start_rotation_drag(pos, line)

            else:
                if event.modifiers() & Qt.ShiftModifier:
                    self.drag_mode = "pan"
                    self.setCursor(Qt.ClosedHandCursor)
                else:
                    self.drag_mode = "windowlevel"
                    self.setCursor(Qt.SplitHCursor)

            self.update()

    def start_rotation_drag(self, pos: QPointF, line: int) -> None:
        """Initialize a smooth, directed rotation drag."""
        self.drag_mode = "rotate"
        self.drag_line = line

        self.rotate_start_normals = self.state.normals.copy()
        self.rotate_start_view_u = self.state.view_u.copy()
        self.rotate_start_view_v = self.state.view_v.copy()
        self.rotate_start_display_centers = self.state.display_center_world.copy()

        c = self.crosshair_screen()
        mouse_vec = np.array([pos.x() - c[0], pos.y() - c[1]], dtype=float)

        if np.linalg.norm(mouse_vec) > CONFIG.unstable_rotation_center_radius_px:
            mouse_dir = mouse_vec / np.linalg.norm(mouse_vec)
        else:
            mouse_dir = np.array([1.0, 0.0], dtype=float)

        start_line_dir = self.state.line_direction_on_screen(self.view_index, line).copy()

        # Treat the side of the line grabbed by the mouse as the positive direction
        # during this drag. This makes rotation smooth through 180/360 degrees.
        if np.dot(start_line_dir, mouse_dir) < 0.0:
            start_line_dir = -start_line_dir

        self.rotate_start_line_dir = start_line_dir
        self.rotate_last_mouse_dir = mouse_dir
        self.rotate_total_mouse_angle = 0.0

        # Calibrate handedness once for this view/orientation.
        eps = 1e-3
        test_normals, test_u, test_v = rotated_orientation_from_snapshot(
            self.view_index,
            self.rotate_start_normals,
            self.rotate_start_view_u,
            self.rotate_start_view_v,
            eps,
        )

        test_line_dir = line_direction_on_screen_from_arrays(
            self.view_index,
            line,
            test_normals,
            test_u,
            test_v,
        )

        if np.dot(test_line_dir, start_line_dir) < 0.0:
            test_line_dir = -test_line_dir

        screen_delta_for_positive_world = signed_angle_screen(start_line_dir, test_line_dir)
        self.rotate_screen_to_world_sign = (
            1.0 if screen_delta_for_positive_world >= 0.0 else -1.0
        )

        self.setCursor(Qt.CrossCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self.drag_mode = None
        self.drag_line = None
        self.current_mouse_pos = event.position()

        self.rotate_start_normals = None
        self.rotate_start_view_u = None
        self.rotate_start_view_v = None
        self.rotate_start_display_centers = None
        self.rotate_start_line_dir = None
        self.rotate_last_mouse_dir = None
        self.rotate_total_mouse_angle = 0.0
        self.rotate_screen_to_world_sign = 1.0

        self.update_hover(event.position())
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self.drag_mode is None:
            self.hover_target = "none"
            self.hover_line = None
            self.setCursor(Qt.ArrowCursor)
            self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self.state.has_volume():
            return

        steps = event.angleDelta().y() / 120.0
        self.state.scroll(self.view_index, steps)
        self.notify_changed()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if not self.state.has_volume():
            return

        c = self.crosshair_screen()
        pos = event.position()

        self.state.translate_crosshair_in_view(
            self.view_index,
            pos.x() - c[0],
            pos.y() - c[1],
        )

        self.notify_changed()

    def notify_changed(self) -> None:
        if self.changed_callback:
            self.changed_callback()
