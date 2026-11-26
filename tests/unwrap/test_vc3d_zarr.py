"""Encoding a winding npz into a VC3D overlay OME-Zarr (``hercunet.unwrap.viz.vc3d_zarr``).

Pins: the pyramid mirrors a reference scan (so VC3D sameGrid can pass), theta is written at the field's level and
the other levels resampled, the encoding is uint8 (0 outside / NaN-masked, 1..255 in range), and a meta.json with
the scan's L0 dims + voxelsize is written. CPU resample so it runs anywhere."""
import json

import numpy as np
import pytest


def _field_npz(tmp_path, shape=(4, 8, 8), level=2, voxel_um=307.2):
    th = np.linspace(-10, 10, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    th[..., :2] = np.nan                                         # a masked slab -> must encode as 0
    p = str(tmp_path / "f.npz")
    np.savez(p, theta_cart=th, level=np.int64(level), z0_l0=np.int64(0), voxel_um=np.float64(voxel_um))
    return p, th


def _ref_scan(tmp_path, shapes, voxel_um):
    """A reference-scan ZarrSegment with an explicit L0 um (voxel_um_from_metadata is HTTP-only, so a LOCAL scan's
    scale isn't read from its OME attrs; real scans carry the um in the URL name, e.g. `...-2.400um-...`)."""
    zarr = pytest.importorskip("zarr")
    from hercunet.data.zarr_reader import ZarrSegment
    g = zarr.open_group(str(tmp_path / "scan.zarr"), mode="w", zarr_format=2)
    for lv, sh in enumerate(shapes):
        g.create_array(str(lv), shape=sh, chunks=(4, 8, 8), dtype="u1", fill_value=0)
    return ZarrSegment(str(tmp_path / "scan.zarr"), voxel_um)         # explicit L0 um (fallback used for a local store)


def test_vc3d_zarr_mirrors_ref_scan_and_encodes(tmp_path):
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("torch")
    from hercunet.unwrap.viz.vc3d_zarr import winding_npz_to_vc3d_zarr
    npz, th = _field_npz(tmp_path, shape=(4, 8, 8), level=2, voxel_um=307.2)   # L0 um = 307.2/4 = 76.8
    scan = _ref_scan(tmp_path, [(16, 32, 32), (8, 16, 16), (4, 8, 8)], voxel_um=76.8)   # L2 == field shape
    out = str(tmp_path / "ov.zarr")
    winding_npz_to_vc3d_zarr(npz, out, ref_scan=scan, fill_to=0, name="t", device="cpu", log=lambda *_: None)

    g = zarr.open_group(out, mode="r", zarr_format=2)
    assert [tuple(g[str(l)].shape) for l in range(3)] == [(16, 32, 32), (8, 16, 16), (4, 8, 8)]   # mirrored pyramid
    l2 = np.asarray(g["2"][:])
    assert l2.dtype == np.uint8
    assert (l2[..., :2] == 0).all()                             # NaN slab -> 0 (outside)
    assert (l2[..., 2:] >= 1).all()                             # in-range body -> 1..255
    meta = json.load(open(out + "/meta.json"))
    assert (meta["slices"], meta["height"], meta["width"]) == (16, 32, 32)   # scan L0 dims
    assert meta["type"] == "vol" and np.isclose(meta["voxelsize"], 76.8)     # scan L0 um (sameGrid scale)
    enc = g.attrs["winding_encoding"]
    assert enc["level"] == 2 and enc["hi"] > enc["lo"]


def test_vc3d_zarr_shape_mismatch_errors(tmp_path):
    pytest.importorskip("zarr"); pytest.importorskip("torch")
    from hercunet.unwrap.viz.vc3d_zarr import winding_npz_to_vc3d_zarr
    npz, _ = _field_npz(tmp_path, shape=(4, 8, 8), level=2)
    bad = _ref_scan(tmp_path, [(16, 32, 32), (8, 16, 16), (4, 9, 9)], voxel_um=76.8)   # L2 != field (9!=8)
    with pytest.raises(SystemExit):
        winding_npz_to_vc3d_zarr(npz, str(tmp_path / "x.zarr"), ref_scan=bad, fill_to=2, device="cpu",
                                 log=lambda *_: None)


def test_vc3d_zarr_without_ref_scan_extrapolates(tmp_path):
    """No --ref-scan: L0 dims are extrapolated (field shape x 2**level); usable for a quick look, flagged as not
    necessarily sameGrid. Still produces a valid, encoded, meta'd store."""
    zarr = pytest.importorskip("zarr"); pytest.importorskip("torch")
    from hercunet.unwrap.viz.vc3d_zarr import winding_npz_to_vc3d_zarr
    npz, _ = _field_npz(tmp_path, shape=(4, 8, 8), level=2, voxel_um=307.2)
    out = str(tmp_path / "ov.zarr")
    winding_npz_to_vc3d_zarr(npz, out, ref_scan=None, fill_to=0, device="cpu", log=lambda *_: None)
    g = zarr.open_group(out, mode="r", zarr_format=2)
    assert tuple(g["0"].shape) == (16, 32, 32)                  # 4*2**2, 8*2**2, 8*2**2
    meta = json.load(open(out + "/meta.json"))
    assert np.isclose(meta["voxelsize"], 76.8)                  # falls back to npz L0 um (pitch/2**level)
