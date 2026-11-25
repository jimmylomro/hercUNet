"""Import a third-party **winding-field zarr** into the thermoform `.npz` input.

`hercunwrap mesh`/`thermoform` consume a tiny npz: ``theta_cart`` (float ``(Z,Y,X)``, NaN outside the scroll),
``level`` (so a grid voxel is ``2**level`` L0 voxels) and ``z0_l0`` (the z origin in L0 voxels). A number of
groups publish a winding field as an OME-Zarr instead — e.g. the LimeGS ``field.zarr`` (schema
``winding-field-zarr-v1``): a group with a float ``phi`` array (NaN-filled outside its stored samples), a
``valid`` uint8 mask, and a sibling ``field.json`` carrying the calibration and geometry. This module converts
such a field to our npz so the thermoforming pipeline can run on it unchanged.

Two things it must get right:

* **Winding units.** The stored field is often *raw* ``phi`` where one wrap spans ``sheet_step`` units
  (LimeGS: ``nominal_winding = phi / sheet_step``, ``sheet_step ≈ 1.19``), whereas our marching-cubes extracts
  level-sets at *integer* isovalues = wraps. So we rescale ``theta = phi / sheet_step`` — then ``--level k`` is
  wrap ``k``.
* **Pyramid level.** ``grid_to_world`` maps a grid voxel to ``2**level`` L0 voxels. We infer ``level`` from the
  field's own grid spacing (``spacing_xyz`` in L0 voxels → ``log2``), overridable.

NOTE on the mask: a published ``valid`` usually means "a finite field sample is stored here", **not** "inside
the papyrus body". We honour it (NaN where ``valid==0``) so bad/un-stored regions are excluded, but the scroll-
body masking (bore / end-cap / appendage removal) that our own solver bakes in is a *separate* step — layer it
on the produced field if the raw wraps come out noisy.
"""

from __future__ import annotations

import json
import os

import numpy as np


def _read_field_json(zarr_path):
    """Load a sibling ``field.json`` (calibration + geometry) if present; else ``{}``."""
    d = os.path.dirname(os.path.abspath(zarr_path.rstrip("/")))
    fj = os.path.join(d, "field.json")
    if os.path.exists(fj):
        try:
            return json.load(open(fj))
        except Exception:
            return {}
    return {}


def winding_zarr_to_npz(zarr_path, out_npz, *, phi_key="phi", valid_key="valid",
                        sheet_step=None, level=None, z0_l0=0, log=print):
    """Convert a winding-field zarr to the thermoform ``.npz`` (``theta_cart`` / ``level`` / ``z0_l0``).

    ``sheet_step`` and ``level`` are read from a sibling ``field.json`` when not given (sheet_step from
    ``calibration.sheet_step`` or ``geometry.sheet_step``; level from ``log2(geometry.spacing_xyz[0])``).
    Returns ``out_npz``."""
    import zarr
    try:                                                          # 403/404-tolerant http(s)/s3 stores
        from ..data._zarr3_compat import ensure_registered
        ensure_registered()
    except Exception:
        pass
    g = zarr.open(zarr_path, mode="r", zarr_format=2)
    phi = np.asarray(g[phi_key][:], np.float32)                  # (Z,Y,X); NaN outside stored samples
    meta = _read_field_json(zarr_path)
    calib, geom = meta.get("calibration", {}), meta.get("geometry", {})

    if sheet_step is None:
        sheet_step = calib.get("sheet_step", geom.get("sheet_step"))
    sheet_step = float(sheet_step) if sheet_step else 1.0

    if level is None:
        sp = geom.get("spacing_xyz")
        level = int(round(float(np.log2(float(sp[0]))))) if sp and float(sp[0]) > 0 else 0

    theta = phi / sheet_step if sheet_step != 1.0 else phi
    try:                                                          # honour the field's own validity mask if present
        if valid_key in g:
            theta = np.where(np.asarray(g[valid_key][:]).astype(bool), theta, np.nan)
    except Exception:
        pass
    theta = theta.astype(np.float32)

    fin = np.isfinite(theta)
    if not fin.any():
        raise SystemExit(f"{zarr_path}: '{phi_key}' has no finite voxels after masking")
    np.savez(out_npz, theta_cart=theta, level=np.int64(level), z0_l0=np.int64(z0_l0))
    log(f"[import] {zarr_path} '{phi_key}'{phi.shape} sheet_step={sheet_step:.4f} -> theta "
        f"[{float(np.nanmin(theta)):.2f},{float(np.nanmax(theta)):.2f}] ({int(fin.sum()):,} finite, "
        f"{int(np.floor(np.nanmax(theta)) - np.ceil(np.nanmin(theta))) + 1} integer wraps) "
        f"| level={level} (s={1 << level}) z0_l0={z0_l0} -> {out_npz}")
    return out_npz


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        prog="hercunwrap-import-field",
        description="Convert a winding-field zarr (e.g. LimeGS field.zarr) to the thermoform .npz "
                    "(theta_cart/level/z0_l0) that `hercunwrap mesh`/`thermoform` consume.")
    ap.add_argument("zarr", help="winding-field zarr (group with a phi array; local or s3://|http(s)://)")
    ap.add_argument("out", help="output .npz path")
    ap.add_argument("--phi-key", default="phi", help="array holding the winding field (default 'phi')")
    ap.add_argument("--valid-key", default="valid", help="optional uint8 validity mask array (default 'valid')")
    ap.add_argument("--sheet-step", type=float, default=None,
                    help="phi units per wrap (default: from field.json calibration; 1.0 if absent)")
    ap.add_argument("--level", type=int, default=None,
                    help="pyramid level so a grid voxel = 2**level L0 voxels (default: inferred from spacing)")
    ap.add_argument("--z0-l0", type=int, default=0, help="z origin in L0 voxels (default 0)")
    a = ap.parse_args(argv)
    winding_zarr_to_npz(a.zarr, a.out, phi_key=a.phi_key, valid_key=a.valid_key,
                        sheet_step=a.sheet_step, level=a.level, z0_l0=a.z0_l0)


if __name__ == "__main__":
    main()
