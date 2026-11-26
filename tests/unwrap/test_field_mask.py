"""Portable, volume-agnostic field masking (``hercunet.unwrap.meshing.field_mask``).

Pins: the 99% in-plane enclosure follows the material (``scroll_mask``); the axial dip-crop finds the body
between the end-blob gaps (``body_band``); opening drops thin appendages (``morph_open_clean``); and the
end-to-end ``mask_field_npz`` NaNs a field's theta_cart outside a material volume given as ANY zarr (here a
synthetic CT-like blob), reading the scan scale from the npz. Our solver's own (sheet-preds) masking is separate
and NOT exercised here."""
import numpy as np
import pytest


def test_scroll_mask_encloses_material():
    from hercunet.unwrap.meshing.field_mask import scroll_mask
    P = np.zeros((40, 40), np.float32)
    yy, xx = np.mgrid[0:40, 0:40]
    disk = (yy - 20) ** 2 + (xx - 20) ** 2 <= 9 ** 2
    P[disk] = 1.0
    m = scroll_mask(P, bridge_vox=1.0, frac=0.99)
    assert m[20, 20] and not m[2, 2]                       # inside the disk kept, far corner excluded
    assert m[disk].mean() > 0.98                           # encloses essentially all the material


def test_body_band_crops_end_blobs():
    from hercunet.unwrap.meshing.field_mask import body_band
    # body plateau in the middle, a near-empty gap, then a dense support blob at each end
    mass = np.concatenate([np.full(8, 9.0), np.full(4, 0.2),        # left end-blob, gap
                           np.full(40, 5.0),                        # BODY
                           np.full(4, 0.2), np.full(8, 9.0)])       # gap, right end-blob
    lo, hi = body_band(mass, pitch_um=100.0, dip_mm=0.3, log=lambda *_: None)
    assert 10 <= lo <= 14 and 50 <= hi <= 54                # crop lands in the two gaps, keeping the body


def test_morph_open_drops_appendage():
    from hercunet.unwrap.meshing.field_mask import morph_open_clean
    v = np.zeros((40, 40), bool)
    v[10:30, 10:30] = True                                 # solid body
    v[19:21, 30:39] = True                                 # a thin 2-px appendage
    kept = morph_open_clean(v, r=3, log=lambda *_: None)
    assert kept[20, 20] and not kept[20, 37]               # body kept, appendage removed
    assert kept.sum() <= v.sum() and kept[12, 12]          # subset of valid; body corner regrown


def _write_material_zarr(path, blob):
    zarr = pytest.importorskip("zarr")
    g = zarr.open_group(str(path), mode="w", zarr_format=2)
    g.create_array("0", data=blob.astype("u1"), chunks=(8, 16, 16))   # single-level OME-ish store
    g.attrs["multiscales"] = [{"version": "0.4", "datasets": [{"path": "0",
                               "coordinateTransformations": [{"type": "scale", "scale": [8.64, 8.64, 8.64]}]}]}]
    return str(path)


def test_mask_field_npz_confines_to_material(tmp_path):
    pytest.importorskip("zarr")
    pytest.importorskip("skimage")
    from hercunet.unwrap.meshing.field_mask import mask_field_npz
    Z, Y, X = 16, 48, 48
    # material volume: a solid cylinder (disk in XY, full in Z) of CT-bright papyrus, 0 air outside
    yy, xx = np.mgrid[0:Y, 0:X]
    disk = (yy - 24) ** 2 + (xx - 24) ** 2 <= 14 ** 2
    mat = np.zeros((Z, Y, X), np.uint8); mat[:, disk] = 200
    matp = _write_material_zarr(tmp_path / "ct-8.640um.zarr", mat)
    # field: finite theta everywhere; level 0 so pitch = L0 = 8.64 (voxel_um stamped as pitch)
    npz = str(tmp_path / "field.npz")
    np.savez(npz, theta_cart=np.ones((Z, Y, X), np.float32), level=np.int64(0), z0_l0=np.int64(0),
             voxel_um=np.float64(8.64))

    out = mask_field_npz(npz, matp, material_voxel_um=8.64, bridge_um=12.0, mask_every=4,
                         axial_crop=False, erode_mm=0.0)                      # isolate the in-plane enclosure
    th = np.load(out)["theta_cart"]
    assert np.isfinite(th[8, 24, 24]) and np.isnan(th[8, 2, 2])              # inside disk kept, corner masked
    frac_in = np.isfinite(th[:, disk]).mean()
    frac_out = np.isfinite(th[:, ~disk]).mean()
    assert frac_in > 0.95 and frac_out < 0.2                                 # material kept, air dropped
    # carried-through keys survive
    d = np.load(out)
    assert int(d["level"]) == 0 and np.isclose(float(d["voxel_um"]), 8.64)
