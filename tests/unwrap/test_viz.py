"""Showcase renderer: module structure + the pure-numpy helpers (no GL / no GPU needed).

The GL/off-screen rendering itself (pyvista/vtk) can't run headless in CI, so these pin the parts that are
testable without a display: the viz package imports and exposes its renderer + showcase entry points, the
grid-face builder, the easing curve, and the matplotlib colour mapping. The full video render is validated by
running `python -m hercunet.unwrap.viz.showcase` on real meshes.
"""
import os

import numpy as np
import pytest


def test_viz_package_exports():
    from hercunet.unwrap.viz import render as R
    from hercunet.unwrap.viz import showcase as S
    for n in ("OrthoTurntable", "PointCloud", "SoftwareSplatRenderer", "GPUSplatRenderer",
              "GPUMeshRenderer", "colorize"):
        assert hasattr(R, n), f"viz.render missing {n}"
    assert hasattr(S, "render_showcase") and hasattr(S, "main")


def test_smoothstep_is_monotone_eased():
    from hercunet.unwrap.viz.showcase import _smoothstep
    assert _smoothstep(0.0) == 0.0 and _smoothstep(1.0) == 1.0
    assert abs(_smoothstep(0.5) - 0.5) < 1e-9                       # symmetric ease
    xs = np.linspace(0, 1, 50)
    y = _smoothstep(xs)
    assert np.all(np.diff(y) >= 0)                                  # monotone non-decreasing
    assert _smoothstep(-1.0) == 0.0 and _smoothstep(2.0) == 1.0     # clamped


def test_grid_faces_only_fully_valid_cells():
    from hercunet.unwrap.viz.showcase import _grid_faces
    valid = np.ones((3, 3), bool)
    f = _grid_faces(valid)
    assert f.shape == (2 * 4, 3)                                    # 2x2 cells x 2 tris
    assert f.min() >= 0 and f.max() < 9                             # indexes the flat 3x3 grid
    valid[1, 1] = False                                             # knock out the centre vertex
    f2 = _grid_faces(valid)
    assert len(f2) < len(f)                                         # cells touching it are dropped


def test_colorize_rgb_range():
    pytest.importorskip("matplotlib")
    from hercunet.unwrap.viz.render import colorize
    rgb = colorize(np.linspace(0, 1, 16), cmap="Spectral")
    assert rgb.shape == (16, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_encode_frames_mp4_pyav(tmp_path):
    # the trajectory video is encoded in-process via PyAV (native libav) — no ffmpeg binary, no subprocess
    pytest.importorskip("av")
    imageio = pytest.importorskip("imageio.v2")
    from hercunet.unwrap.progress import encode_frames_mp4
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(8):
        imageio.imwrite(str(d / f"f{i:04d}.png"), (np.zeros((49, 65, 3), "uint8") + i * 20))  # odd dims on purpose
    out = str(tmp_path / "clip.mp4")
    assert encode_frames_mp4(str(d), out, fps=12, crf=18, log=lambda *_: None) is True
    assert os.path.exists(out) and os.path.getsize(out) > 0
    # non-fatal: no frames -> returns False, never raises (a video failure must not abort the pipeline)
    assert encode_frames_mp4(str(tmp_path / "nope"), str(tmp_path / "x.mp4"), log=lambda *_: None) is False
