"""Importing a third-party winding-field zarr into the thermoform .npz input.

Pins the LimeGS-style conversion: raw `phi` -> winding units (`/sheet_step`), pyramid `level` inferred from the
grid spacing, the field's own `valid` mask honoured (NaN outside), written as `theta_cart`/`level`/`z0_l0`.
"""
import json

import numpy as np
import pytest


def test_winding_zarr_to_npz(tmp_path):
    zarr = pytest.importorskip("zarr")
    from hercunet.unwrap.meshing.field_import import winding_zarr_to_npz

    zp = tmp_path / "field.zarr"
    g = zarr.open_group(str(zp), mode="w", zarr_format=2)
    phi = (np.arange(8, dtype=np.float32)[None, None, :] * np.ones((4, 4, 8), np.float32))  # ramp in x
    g.create_array("phi", data=phi, chunks=(4, 4, 8))
    valid = np.ones((4, 4, 8), "u1"); valid[..., 6:] = 0                                    # mask out x>=6
    g.create_array("valid", data=valid, chunks=(4, 4, 8))
    json.dump({"calibration": {"sheet_step": 2.0}, "geometry": {"spacing_xyz": [8.0, 8.0, 8.0]}},
              open(tmp_path / "field.json", "w"))

    out = str(tmp_path / "f.npz")
    winding_zarr_to_npz(str(zp), out, log=lambda *_: None)
    d = np.load(out)

    assert int(d["level"]) == 3 and int(d["z0_l0"]) == 0            # log2(spacing 8) = 3
    th = d["theta_cart"]
    assert th.shape == (4, 4, 8) and th.dtype == np.float32
    assert np.isclose(np.nanmax(th), 5 / 2.0)                      # winding units: max valid phi (5) / sheet_step
    assert np.isnan(th[..., 6:]).all() and np.isfinite(th[..., :6]).all()   # valid mask -> NaN outside


def test_voxel_um_stamped_as_pitch_and_read_back_as_L0(tmp_path):
    """A field that declares geometry.voxel_um stamps the field node PITCH (base x 2**level) -- the solve/showcase
    convention -- and the thermoform reader divides it back to um-per-world-voxel. LimeGS Paris4: 9.6 um L2 base,
    spacing 32 -> level 5 -> stored pitch 307.2 -> pipeline L0 9.6."""
    zarr = pytest.importorskip("zarr")
    from hercunet.unwrap.meshing.field_import import winding_zarr_to_npz
    from hercunet.unwrap.meshing.thermoform import voxel_um_from_npz
    zp = tmp_path / "field.zarr"
    g = zarr.open_group(str(zp), mode="w", zarr_format=2)
    g.create_array("phi", data=np.ones((2, 2, 4), np.float32), chunks=(2, 2, 4))
    json.dump({"calibration": {"sheet_step": 1.19}, "geometry": {"spacing_xyz": [32.0, 32.0, 32.0], "voxel_um": 9.6}},
              open(tmp_path / "field.json", "w"))
    out = str(tmp_path / "f.npz")
    winding_zarr_to_npz(str(zp), out, log=lambda *_: None)
    d = np.load(out)
    assert int(d["level"]) == 5                                              # log2(spacing 32)
    assert np.isclose(float(d["voxel_um"]), 307.2)                           # STORED = pitch = 9.6 x 2**5
    assert np.isclose(voxel_um_from_npz(out), 9.6)                           # READ BACK = pitch / 2**level = L0/world-voxel


def test_l0_voxel_um_reexpresses_on_true_l0_grid(tmp_path):
    """--l0-voxel-um re-expresses a frame-relative field on the scan's TRUE L0 grid: same physical pitch, level
    recomputed. LimeGS Paris4 case: 9.6um L2 frame (spacing 32 -> level 5, pitch 307.2) + l0=2.4 -> level 7, base
    2.4, pitch still 307.2 -> pipeline L0 = 2.4 (true Paris4 L0, mesh lands on the L0 grid)."""
    zarr = pytest.importorskip("zarr")
    from hercunet.unwrap.meshing.field_import import winding_zarr_to_npz
    from hercunet.unwrap.meshing.thermoform import voxel_um_from_npz
    zp = tmp_path / "field.zarr"
    g = zarr.open_group(str(zp), mode="w", zarr_format=2)
    g.create_array("phi", data=np.ones((4, 8, 8), np.float32), chunks=(4, 8, 8))
    json.dump({"geometry": {"spacing_xyz": [32.0, 32.0, 32.0], "voxel_um": 9.6}}, open(tmp_path / "field.json", "w"))
    out = str(tmp_path / "f.npz")
    winding_zarr_to_npz(str(zp), out, l0_voxel_um=2.4, log=lambda *_: None)
    d = np.load(out)
    assert int(d["level"]) == 7                                              # log2(307.2 / 2.4) = log2(128)
    assert np.isclose(float(d["voxel_um"]), 307.2)                           # pitch unchanged
    assert np.isclose(voxel_um_from_npz(out), 2.4)                           # pipeline sees true Paris4 L0


def test_voxel_um_reader_matches_solve_convention_and_1447_default(tmp_path):
    """The reader must turn a solve-style npz (voxel_um = field PITCH) into um-per-world-voxel, and must return
    exactly 8.64 for a 1447-style field -- so an 8.64 um scan is byte-identical to the old hardcode."""
    from hercunet.unwrap.meshing.thermoform import voxel_um_from_npz
    # solve convention: level-4 1447 field stores pitch 138.24 (= 8.64 x 2**4)
    p = str(tmp_path / "solve.npz")
    np.savez(p, theta_cart=np.zeros((2, 2, 2), np.float32), level=np.int64(4), z0_l0=np.int64(0),
             voxel_um=np.float64(138.24))
    assert np.isclose(voxel_um_from_npz(p), 8.64)                            # pitch 138.24 / 16 -> L0 8.64 (IDENTICAL)
    # a field with no stored pitch falls back to the default
    p2 = str(tmp_path / "nopitch.npz")
    np.savez(p2, theta_cart=np.zeros((2, 2, 2), np.float32), level=np.int64(3), z0_l0=np.int64(0))
    assert voxel_um_from_npz(p2) == 8.64
    assert voxel_um_from_npz(p2, default=7.91) == 7.91


def test_voxel_um_omitted_when_absent(tmp_path):
    """No geometry.voxel_um (and no override) -> the key is NOT written (our own solve stamps it; an un-annotated
    import leaves the pipeline on 8.64)."""
    zarr = pytest.importorskip("zarr")
    from hercunet.unwrap.meshing.field_import import winding_zarr_to_npz
    zp = tmp_path / "field.zarr"
    g = zarr.open_group(str(zp), mode="w", zarr_format=2)
    g.create_array("phi", data=np.ones((2, 2, 4), np.float32) * 3.0, chunks=(2, 2, 4))
    json.dump({"calibration": {"sheet_step": 1.0}, "geometry": {"spacing_xyz": [8.0, 8.0, 8.0]}},
              open(tmp_path / "field.json", "w"))
    out = str(tmp_path / "f.npz")
    winding_zarr_to_npz(str(zp), out, log=lambda *_: None)
    assert "voxel_um" not in np.load(out).files                             # absent -> no stamp


def test_voxel_um_override_is_base_and_stored_as_pitch(tmp_path):
    zarr = pytest.importorskip("zarr")
    from hercunet.unwrap.meshing.field_import import winding_zarr_to_npz
    from hercunet.unwrap.meshing.thermoform import voxel_um_from_npz
    zp = tmp_path / "field.zarr"
    g = zarr.open_group(str(zp), mode="w", zarr_format=2)
    g.create_array("phi", data=np.ones((2, 2, 4), np.float32), chunks=(2, 2, 4))
    json.dump({"geometry": {"spacing_xyz": [32.0, 32.0, 32.0], "voxel_um": 9.6}}, open(tmp_path / "field.json", "w"))
    out = str(tmp_path / "f.npz")
    winding_zarr_to_npz(str(zp), out, voxel_um=10.0, log=lambda *_: None)    # override BASE beats field.json's 9.6
    assert np.isclose(float(np.load(out)["voxel_um"]), 10.0 * 32)            # stored pitch = base 10 x 2**5
    assert np.isclose(voxel_um_from_npz(out), 10.0)                          # read back = base


def test_sheet_step_and_level_overrides(tmp_path):
    zarr = pytest.importorskip("zarr")
    from hercunet.unwrap.meshing.field_import import winding_zarr_to_npz
    zp = tmp_path / "field.zarr"
    g = zarr.open_group(str(zp), mode="w", zarr_format=2)
    g.create_array("phi", data=np.ones((2, 2, 4), np.float32) * 4.0, chunks=(2, 2, 4))
    out = str(tmp_path / "f.npz")
    winding_zarr_to_npz(str(zp), out, sheet_step=4.0, level=2, z0_l0=16, log=lambda *_: None)   # no field.json
    d = np.load(out)
    assert int(d["level"]) == 2 and int(d["z0_l0"]) == 16
    assert np.isclose(np.nanmax(d["theta_cart"]), 1.0)             # 4 / sheet_step 4
