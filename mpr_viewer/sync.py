"""
Multi-volume synchronization coordinator.

Each volume has its own MPRState and its own window. The coordinator shares:
- crosshair center in physical/LPS coordinates
- MPR plane orientation

Each volume/window keeps its own:
- pan
- zoom
- window/level
- crosshair visibility

Important assumption:
    Volumes are already registered into a common physical coordinate system.
    If the files are not registered, synchronized crosshairs are physically
    consistent but not necessarily anatomically aligned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .mpr_state import MPRState


RefreshCallback = Callable[[], None]


@dataclass
class _Entry:
    state: MPRState
    refresh_callback: RefreshCallback


class MPRSyncCoordinator:
    """Synchronize crosshair center and MPR orientation across viewer windows."""

    def __init__(self) -> None:
        self._entries: list[_Entry] = []
        self._master_center: Optional[np.ndarray] = None
        self._master_normals: Optional[np.ndarray] = None
        self._master_view_u: Optional[np.ndarray] = None
        self._master_view_v: Optional[np.ndarray] = None

    @property
    def states(self) -> list[MPRState]:
        return [entry.state for entry in self._entries]

    def register_state(self, state: MPRState, refresh_callback: RefreshCallback) -> None:
        """Register a loaded volume state and align it to the shared MPR frame."""
        self.unregister_state(state)

        if self._master_center is None:
            self._capture_master_from_state(state)
        else:
            self._apply_master_to_state(state, recenter=True, align_planes=False)

        self._entries.append(_Entry(state=state, refresh_callback=refresh_callback))

    def unregister_state(self, state: MPRState) -> None:
        self._entries = [entry for entry in self._entries if entry.state is not state]

        if not self._entries:
            self._master_center = None
            self._master_normals = None
            self._master_view_u = None
            self._master_view_v = None

    def _capture_master_from_state(self, state: MPRState) -> None:
        self._master_center = state.center_world.copy()
        self._master_normals = state.normals.copy()
        self._master_view_u = state.view_u.copy()
        self._master_view_v = state.view_v.copy()

    def _apply_master_to_state(
        self,
        state: MPRState,
        recenter: bool,
        align_planes: bool,
    ) -> None:
        if (
            self._master_center is None
            or self._master_normals is None
            or self._master_view_u is None
            or self._master_view_v is None
        ):
            return

        state.center_world = self._master_center.copy()
        state.normals = self._master_normals.copy()
        state.view_u = self._master_view_u.copy()
        state.view_v = self._master_view_v.copy()

        if recenter:
            state.display_center_world[:] = state.center_world[None, :]

        if align_planes:
            # Update only the through-plane component of each displayed slice.
            # This preserves in-plane pan but keeps every image as a true MPR
            # plane through the shared crosshair.
            state.align_display_planes_to_crosshair()

        state.bump_geometry()
        state.last_action = None
        state.last_action_view = None

    def sync_from_state(self, source: MPRState, action: Optional[str]) -> None:
        """
        Synchronize all other states from the source state.

        Policy:
            crosshair:
                copy shared center/orientation and update target views only
                through-plane, preserving each target window's in-plane pan.
            rotation:
                copy shared center/orientation and update target views only
                through-plane, preserving pan.
            scroll:
                copy shared center/orientation and update target views only
                through-plane, preserving pan/crosshair screen position.
            recenter/reset:
                copy shared center/orientation and fully recenter target windows.
            pan/zoom/display:
                do not synchronize.
        """
        if action not in {"crosshair", "scroll", "recenter", "reset", "rotation"}:
            return

        if not source.has_volume():
            return

        self._capture_master_from_state(source)

        if action in {"crosshair", "rotation", "scroll"}:
            # Preserve in-plane pan/crosshair screen position. Update only the
            # through-plane slice position in target windows.
            recenter_targets = False
            align_planes = True
        else:
            recenter_targets = True
            align_planes = False

        for entry in self._entries:
            target = entry.state
            if target is source:
                continue

            self._apply_master_to_state(
                target,
                recenter=recenter_targets,
                align_planes=align_planes,
            )
            entry.refresh_callback()
