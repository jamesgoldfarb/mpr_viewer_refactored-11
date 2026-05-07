"""
Popup controls dialog for the MPR viewer.

The controls are kept out of MainWindow so the main window can focus on layout
and application-level commands.
"""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..config import CONFIG, WINDOW_LEVEL_PRESETS
from ..mpr_state import MPRState


class ControlsDialog(QDialog):
    """Non-modal popup containing volume, display, and crosshair controls."""

    def __init__(self, state: MPRState, parent: QWidget):
        super().__init__(parent)

        self.state = state
        self.owner = parent

        self.setWindowTitle("MPR Controls")
        self.setModal(False)
        self.resize(CONFIG.controls_dialog_width, CONFIG.controls_dialog_height)

        self._build_ui()
        self.update_from_state()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        title = QLabel("MPR controls")
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(14)
        title.setFont(title_font)
        layout.addWidget(title)

        layout.addWidget(self._build_volume_box())
        layout.addWidget(self._build_window_level_box())
        layout.addWidget(self._build_crosshair_box())
        layout.addWidget(self._build_center_box())
        layout.addWidget(self._build_mouse_box())
        layout.addStretch(1)

    def _build_volume_box(self) -> QGroupBox:
        box = QGroupBox("Volume")
        box_layout = QVBoxLayout(box)

        self.volume_label = QLabel("No volume loaded")
        self.volume_label.setWordWrap(True)
        self.volume_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box_layout.addWidget(self.volume_label)

        return box

    def _build_window_level_box(self) -> QGroupBox:
        box = QGroupBox("Window / level")
        box_layout = QVBoxLayout(box)

        self.preset_combo = QComboBox()
        for name, _window, _level in WINDOW_LEVEL_PRESETS:
            self.preset_combo.addItem(name)
        self.preset_combo.addItem("Custom")
        self.preset_combo.currentIndexChanged.connect(self.apply_preset)
        box_layout.addWidget(self.preset_combo)

        self.window_slider = QSlider(Qt.Horizontal)
        self.window_slider.setRange(1, 5000)
        self.window_slider.valueChanged.connect(self.set_window)

        self.level_slider = QSlider(Qt.Horizontal)
        self.level_slider.setRange(-1500, 3000)
        self.level_slider.valueChanged.connect(self.set_level)

        self.wl_label = QLabel("")

        box_layout.addWidget(QLabel("Window"))
        box_layout.addWidget(self.window_slider)
        box_layout.addWidget(QLabel("Level"))
        box_layout.addWidget(self.level_slider)
        box_layout.addWidget(self.wl_label)

        return box

    def _build_crosshair_box(self) -> QGroupBox:
        box = QGroupBox("Crosshair")
        box_layout = QVBoxLayout(box)

        self.crosshair_check = QCheckBox("Show crosshair")
        self.crosshair_check.setChecked(True)
        self.crosshair_check.stateChanged.connect(self.toggle_crosshair_from_checkbox)
        box_layout.addWidget(self.crosshair_check)

        help_label = QLabel(
            "Center hover = move handle\n"
            "Line hover = curved-arrow rotate handle\n"
            "Dragging center moves crosshair over image\n"
            "Blue view starts mirrored by default"
        )
        help_label.setWordWrap(True)
        box_layout.addWidget(help_label)

        recenter_btn = QPushButton("Recenter views on crosshair")
        recenter_btn.clicked.connect(self.owner.recenter_views)
        box_layout.addWidget(recenter_btn)

        return box

    def _build_center_box(self) -> QGroupBox:
        box = QGroupBox("Current center")
        box_layout = QVBoxLayout(box)

        self.center_label = QLabel("World/LPS: —\nIndex: —\nValue: —")
        self.center_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box_layout.addWidget(self.center_label)

        return box

    def _build_mouse_box(self) -> QGroupBox:
        box = QGroupBox("Mouse")
        box_layout = QVBoxLayout(box)

        mouse_text = QLabel(
            "Left-drag center: move crosshair\n"
            "Left-drag line: rotate\n"
            "Left-drag background: window/level\n"
            "Shift-left-drag background: pan\n"
            "Middle-drag: pan\n"
            "Right-drag: zoom\n"
            "Wheel: scroll\n"
            "Double-click: move crosshair to clicked point"
        )
        mouse_text.setWordWrap(True)
        box_layout.addWidget(mouse_text)

        return box

    def update_from_state(self) -> None:
        """Refresh all labels/sliders from MPRState."""
        self.window_slider.blockSignals(True)
        self.level_slider.blockSignals(True)
        self.crosshair_check.blockSignals(True)

        self.window_slider.setValue(int(np.clip(self.state.window, 1, 5000)))
        self.level_slider.setValue(int(np.clip(self.state.level, -1500, 3000)))
        self.crosshair_check.setChecked(self.state.show_crosshair)

        self.window_slider.blockSignals(False)
        self.level_slider.blockSignals(False)
        self.crosshair_check.blockSignals(False)

        self.wl_label.setText(f"W {self.state.window:.0f} / L {self.state.level:.0f}")

        if not self.state.has_volume():
            self.volume_label.setText("No volume loaded")
            self.center_label.setText("World/LPS: —\nIndex: —\nValue: —")
            return

        assert self.state.volume is not None
        vol = self.state.volume
        z, y, x = vol.array_zyx.shape

        self.volume_label.setText(
            f"{vol.name}\n"
            f"Size: {x} × {y} × {z}\n"
            f"Spacing: {vol.spacing_xyz[0]:.3f}, "
            f"{vol.spacing_xyz[1]:.3f}, "
            f"{vol.spacing_xyz[2]:.3f} mm"
        )

        idx = self.state.world_to_index(self.state.center_world.reshape(1, 3))[0]
        val = self.state.center_value()
        val_text = "—" if val is None or not np.isfinite(val) else f"{val:.1f}"

        self.center_label.setText(
            f"World/LPS: {self.state.center_world[0]:.1f}, "
            f"{self.state.center_world[1]:.1f}, "
            f"{self.state.center_world[2]:.1f}\n"
            f"Index: {idx[0]:.1f}, {idx[1]:.1f}, {idx[2]:.1f}\n"
            f"Value: {val_text}"
        )

    def apply_preset(self, index: int) -> None:
        if index >= len(WINDOW_LEVEL_PRESETS):
            return

        _name, window, level = WINDOW_LEVEL_PRESETS[index]
        self.state.set_window_level(window, level)
        self.owner.refresh_all()

    def set_window(self, value: int) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(len(WINDOW_LEVEL_PRESETS))
        self.preset_combo.blockSignals(False)

        self.state.set_window_level(float(value), self.state.level)
        self.owner.refresh_all()

    def set_level(self, value: int) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(len(WINDOW_LEVEL_PRESETS))
        self.preset_combo.blockSignals(False)

        self.state.set_window_level(self.state.window, float(value))
        self.owner.refresh_all()

    def toggle_crosshair_from_checkbox(self, state: int) -> None:
        self.state.set_crosshair_visible(state == Qt.Checked.value)
        self.owner.refresh_all()
