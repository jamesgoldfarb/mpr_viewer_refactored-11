# Linked Multi-Volume Oblique MPR CTA Viewer

A modular Python/PySide6 prototype for synchronized multi-volume oblique MPR viewing.

## Install

```bash
pip install PySide6 SimpleITK scipy numpy
```

## Run

From this folder:

```bash
python run_mpr_viewer.py
```

or:

```bash
python -m mpr_viewer
```

## Multi-volume workflow

Use **File > Open image file(s)**, or the **Open image(s)** toolbar button, and select more than one `.nii.gz` / `.nii` / `.nrrd` / `.mha` / `.mhd` file.

Each loaded image opens in its own viewer window.

The following are synchronized across all loaded windows:

- Crosshair center in physical/LPS coordinates
- MPR plane orientation
- Oblique rotation
- Scrolling/crosshair movement; crosshair translation and mouse-wheel scrolling update each view's through-plane slice while preserving in-plane pan

The following remain independent per window:

- Pan
- Zoom
- Window/level
- Crosshair visibility
- Controls popup

## Important registration assumption

Synchronization uses the physical image coordinate system from the image headers. This works well when the CTA and delayed images are already registered or reconstructed into the same physical/LPS frame.

If two NIfTI files are not spatially registered, the crosshair will still be synchronized in physical coordinates, but it will not necessarily correspond to the same anatomy.

## Current behavior

- Three equal-sized MPR views: red, green, and blue.
- Blue view starts mirrored horizontally by default.
- MPR controls live in a non-modal popup window.
- Drag crosshair center to move the shared 3D crosshair point; views update through-plane while preserving in-plane pan.
- Drag a colored line to rotate the linked MPR planes smoothly through 180/360 degrees.
- Middle-drag or Shift-left-drag to pan the active view.
- Right-drag to zoom.
- Left-drag background to adjust window/level.
- Rotation preserves each window's existing pan state.
- Neutral crosshair overlay is 75% transparent.

## Project structure

```text
mpr_viewer/
    app.py                  Multi-window application and viewer windows
    config.py               UI constants, colors, presets
    geometry.py             Pure geometry/math helpers
    mpr_state.py            Per-volume MPR model and reslicing
    sync.py                 Multi-volume synchronization coordinator
    volume_io.py            DICOM/NIfTI image loading
    widgets/
        controls_dialog.py  Popup MPR controls
        mpr_view.py         Image viewport and interaction handling
```

- Mouse-wheel scrolling updates active and synchronized windows without recentering the crosshair.
