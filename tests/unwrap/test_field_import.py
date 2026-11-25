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
