"""
Application entry point and viewer windows.

This version supports multiple synchronized volume windows. Each volume has its
own ViewerWindow and MPRState, while an MPRSyncCoordinator shares the crosshair
center and MPR orientation across all loaded volumes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .config import CONFIG
from .mpr_state import MPRState
from .sync import MPRSyncCoordinator
from .volume_io import Volume, read_dicom_folder, read_image_file
from .widgets.controls_dialog import ControlsDialog
from .widgets.mpr_view import MPRView


class ViewerManager:
    """
    Owns all viewer windows and the shared synchronization coordinator.
    """

    def __init__(self) -> None:
        self.coordinator = MPRSyncCoordinator()
        self.windows: list[ViewerWindow] = []

    def create_window(self, volume: Volume | None = None) -> "ViewerWindow":
        window = ViewerWindow(manager=self)
        self.windows.append(window)

        if volume is not None:
            window.set_volume(volume)

        window.show()
        return window

    def remove_window(self, window: "ViewerWindow") -> None:
        if window in self.windows:
            self.windows.remove(window)

        self.coordinator.unregister_state(window.state)

        # If all windows are closed, quit the application.
        if not self.windows:
            QApplication.instance().quit()

    def load_image_files(self, paths: list[str], target_window: "ViewerWindow") -> None:
        """
        Load one or more image files.

        The first file loads into the target window if it is empty. Otherwise all
        selected files open as new windows.
        """
        if not paths:
            return

        for index, path in enumerate(paths):
            try:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                volume = read_image_file(path)
            except Exception as exc:
                QMessageBox.critical(target_window, "Load error", f"{path}\n\n{exc}")
                continue
            finally:
                QApplication.restoreOverrideCursor()

            if index == 0 and not target_window.state.has_volume():
                target_window.set_volume(volume)
            else:
                self.create_window(volume)

    def load_dicom_folder(self, folder: str, target_window: "ViewerWindow") -> None:
        if not folder:
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            volume = read_dicom_folder(folder)
        except Exception as exc:
            QMessageBox.critical(target_window, "DICOM load error", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        if target_window.state.has_volume():
            self.create_window(volume)
        else:
            target_window.set_volume(volume)


class ViewerWindow(QMainWindow):
    """One synchronized MPR viewer window for one volume."""

    def __init__(self, manager: ViewerManager):
        super().__init__()

        self.manager = manager
        self.state = MPRState()
        self.views = [MPRView(self.state, i) for i in range(3)]
        self._refreshing_from_sync = False
        self._registered_with_sync = False

        for view in self.views:
            view.set_callbacks(self.set_status, self.refresh_all)

        self.status = QLabel("Open one or more NIfTI/image files, or a DICOM folder.")
        self.status.setMinimumHeight(24)

        self.controls_dialog: ControlsDialog | None = None

        self.setWindowTitle("Linked Oblique MPR CTA Viewer")
        self.resize(CONFIG.initial_window_width, CONFIG.initial_window_height)

        self.build_ui()
        self.build_menu()

        self.controls_dialog = ControlsDialog(self.state, self)

        self.refresh_local()

    def build_ui(self) -> None:
        root_widget = QWidget()
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        toolbar = QHBoxLayout()

        btn_open_file = QPushButton("Open image(s)")
        btn_open_file.clicked.connect(self.open_images)

        btn_open_dicom = QPushButton("Open DICOM folder")
        btn_open_dicom.clicked.connect(self.open_dicom)

        btn_reset = QPushButton("Reset orientation")
        btn_reset.clicked.connect(self.reset_orientation)

        btn_recenter = QPushButton("Recenter views")
        btn_recenter.clicked.connect(self.recenter_views)

        btn_fit = QPushButton("Fit zoom")
        btn_fit.clicked.connect(self.fit_zoom)

        btn_controls = QPushButton("MPR Controls")
        btn_controls.clicked.connect(self.show_controls_popup)

        btn_help = QPushButton("Help")
        btn_help.clicked.connect(self.show_help)

        toolbar.addWidget(btn_open_file)
        toolbar.addWidget(btn_open_dicom)
        toolbar.addWidget(btn_reset)
        toolbar.addWidget(btn_recenter)
        toolbar.addWidget(btn_fit)
        toolbar.addWidget(btn_controls)
        toolbar.addStretch(1)
        toolbar.addWidget(btn_help)

        root.addLayout(toolbar)

        views_row = QHBoxLayout()
        views_row.setSpacing(6)

        for view in self.views:
            view.setMinimumSize(CONFIG.minimum_view_size_px, CONFIG.minimum_view_size_px)
            views_row.addWidget(view, stretch=1)

        root.addLayout(views_row, stretch=1)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)

        root.addWidget(line)
        root.addWidget(self.status)

        self.setCentralWidget(root_widget)

    def build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")

        open_file = QAction("Open image file(s)...", self)
        open_file.setShortcut(QKeySequence.Open)
        open_file.triggered.connect(self.open_images)
        file_menu.addAction(open_file)

        open_dicom = QAction("Open DICOM folder...", self)
        open_dicom.triggered.connect(self.open_dicom)
        file_menu.addAction(open_dicom)

        new_empty = QAction("New empty viewer window", self)
        new_empty.triggered.connect(lambda: self.manager.create_window())
        file_menu.addAction(new_empty)

        file_menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(QApplication.instance().quit)
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu("View")

        reset = QAction("Reset orientation", self)
        reset.setShortcut("A")
        reset.triggered.connect(self.reset_orientation)
        view_menu.addAction(reset)

        recenter = QAction("Recenter views on crosshair", self)
        recenter.setShortcut("R")
        recenter.triggered.connect(self.recenter_views)
        view_menu.addAction(recenter)

        toggle = QAction("Toggle crosshair", self)
        toggle.setShortcut("C")
        toggle.triggered.connect(self.toggle_crosshair)
        view_menu.addAction(toggle)

        controls_action = QAction("MPR Controls", self)
        controls_action.setShortcut("M")
        controls_action.triggered.connect(self.show_controls_popup)
        view_menu.addAction(controls_action)

        help_menu = self.menuBar().addMenu("Help")

        help_action = QAction("Help", self)
        help_action.setShortcut("?")
        help_action.triggered.connect(self.show_help)
        help_menu.addAction(help_action)

    def set_volume(self, volume: Volume) -> None:
        self.state.set_volume(volume)
        self._registered_with_sync = True
        self.manager.coordinator.register_state(self.state, self.refresh_from_sync)

        self.setWindowTitle(f"{volume.name} — Linked Oblique MPR")
        self.fit_zoom()
        self.set_status(f"Loaded {volume.name}")
        self.refresh_all()

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def refresh_all(self) -> None:
        """
        Refresh this window and propagate syncable changes to other windows.
        """
        if not self._refreshing_from_sync and self._registered_with_sync:
            action = self.state.last_action
            self.manager.coordinator.sync_from_state(self.state, action)
            self.state.last_action = None
            self.state.last_action_view = None

        self.refresh_local()

    def refresh_local(self) -> None:
        for view in self.views:
            view.invalidate()

        if self.controls_dialog is not None:
            self.controls_dialog.update_from_state()

    def refresh_from_sync(self) -> None:
        """Called by the coordinator when another window changed shared MPR state."""
        self._refreshing_from_sync = True
        try:
            self.refresh_local()
        finally:
            self._refreshing_from_sync = False

    def show_controls_popup(self) -> None:
        if self.controls_dialog is None:
            return

        self.controls_dialog.show()
        self.controls_dialog.raise_()
        self.controls_dialog.activateWindow()

    def open_images(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open one or more 3D image files",
            "",
            "Image volumes (*.nii *.nii.gz *.nrrd *.mha *.mhd);;All files (*.*)",
        )

        self.manager.load_image_files(paths, self)

    def open_dicom(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open DICOM folder")
        self.manager.load_dicom_folder(folder, self)

    def reset_orientation(self) -> None:
        if not self.state.has_volume():
            return

        self.state.reset_orientation(recenter=True)
        self.refresh_all()
        self.set_status("Orientation reset; blue view is mirrored by default")

    def recenter_views(self) -> None:
        if not self.state.has_volume():
            return

        self.state.recenter_all_views_on_crosshair()
        self.refresh_all()
        self.set_status("All views recentered on crosshair")

    def fit_zoom(self) -> None:
        if not self.state.has_volume():
            return

        assert self.state.volume is not None
        vol = self.state.volume

        physical_size = np.array(vol.array_zyx.shape[::-1], dtype=float) * vol.spacing_xyz
        extent = float(np.max(physical_size))

        for i, view in enumerate(self.views):
            size = max(1, min(view.width(), view.height()))
            self.state.set_zoom_for_view(i, extent / size)

        self.refresh_local()

    def toggle_crosshair(self) -> None:
        self.state.set_crosshair_visible(not self.state.show_crosshair)
        self.refresh_all()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.controls_dialog is not None:
            self.controls_dialog.close()

        self.manager.remove_window(self)
        super().closeEvent(event)

    def show_help(self) -> None:
        QMessageBox.information(
            self,
            "Oblique MPR viewer help",
            "Multi-volume synchronization\n\n"
            "Use File > Open image file(s) to select multiple NIfTI/NRRD/MHA/MHD files. "
            "Each file opens in its own viewer window. The crosshair center and MPR "
            "orientation are synchronized across all loaded windows using physical/LPS "
            "coordinates. This assumes the volumes are registered/aligned in the same "
            "physical coordinate frame.\n\n"
            "Mouse interaction\n\n"
            "Hover over the center of the crosshair:\n"
            "  - center target enlarges\n"
            "  - left-drag moves the shared crosshair over the image\n\n"
            "Hover over a colored crosshair line:\n"
            "  - line thickens and glows\n"
            "  - curved-arrow rotation symbol appears on the line nearest the cursor\n"
            "  - left-drag rotates the linked MPR planes smoothly through 180/360 degrees\n\n"
            "Other controls:\n"
            "  - mouse wheel scrolls through the active plane\n"
            "  - right-drag zooms the active viewport\n"
            "  - middle-drag pans the active viewport\n"
            "  - Shift-left-drag background pans the active viewport\n"
            "  - left-drag background changes window/level\n"
            "  - double-click moves the shared crosshair to the clicked point\n"
            "  - R recenters all views on the crosshair\n"
            "  - A resets orientation with blue view mirrored by default\n"
            "  - C toggles crosshair\n"
            "  - M opens the MPR controls popup\n\n"
            "Each volume keeps its own pan/zoom/window-level. The crosshair and plane "
            "orientation are shared.",
        )


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Linked Oblique MPR CTA Viewer")

    manager = ViewerManager()
    manager.create_window()

    return app.exec()
