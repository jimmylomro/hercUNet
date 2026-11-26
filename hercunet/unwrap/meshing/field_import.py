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
body masking (bore / end-cap / appendage removal) that our own solver bakes in is a *separate* step — run the
produced npz through :mod:`hercunet.unwrap.meshing.field_mask` (``hercunwrap mask``) with a material-density
volume (sheet preds OR the raw CT scan) to confine it to the papyrus body before meshing.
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
                        sheet_step=None, level=None, z0_l0=0, voxel_um=None, l0_voxel_um=None, log=print):
    """Convert a winding-field zarr to the thermoform ``.npz`` (``theta_cart`` / ``level`` / ``z0_l0``
    [/ ``voxel_um``]).

    ``sheet_step`` and ``level`` are read from a sibling ``field.json`` when not given (sheet_step from
    ``calibration.sheet_step`` or ``geometry.sheet_step``; level from ``log2(geometry.spacing_xyz[0])``).
    ``voxel_um`` is the BASE voxel um -- the um of the frame voxel that ``level``/``spacing_xyz`` are measured in
    (NOT the field node pitch): read from ``geometry.voxel_um`` when not given. When known, the field node PITCH
    (``base x 2**level``) is stamped into the npz under ``voxel_um`` -- the SAME convention the solve + ``showcase``
    use -- so thermoforming (which divides it back by ``2**level``) scales mm/um + the mould min-gap correctly on a
    non-8.64 um scan. When unknown it is omitted and the pipeline falls back to 8.64.

    ``l0_voxel_um`` RE-EXPRESSES the field on the target scan's TRUE L0 grid (same physical node pitch, different
    base): ``level`` is recomputed as ``log2(pitch / l0_voxel_um)`` and the base becomes ``l0_voxel_um``. This is
    the fix for a field published relative to a coarse frame rather than L0 -- e.g. a LimeGS Paris4 field declares
    a 9.6 um L2 frame (spacing 32 -> level 5, pitch 307.2 um), but the open-data Paris4 scan is 2.4 um at L0; pass
    ``l0_voxel_um=2.4`` and it becomes level 7, base 2.4 (pitch still 307.2) so the mesh lands on the real Paris4
    L0 grid, the CT mask registers 1:1, and physical readouts use the true 2.4 um. Returns ``out_npz``."""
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

    base_um = voxel_um if voxel_um is not None else geom.get("voxel_um")   # um of the frame base voxel (unit `level` is in)
    pitch_um = float(base_um) * float(1 << level) if base_um else None     # the physical field node PITCH
    if l0_voxel_um and pitch_um:                                  # re-express on the scan's TRUE L0 grid (same pitch)
        level = int(round(float(np.log2(pitch_um / float(l0_voxel_um)))))
        base_um = float(l0_voxel_um)
        pitch_um = base_um * float(1 << level)                    # == original pitch (exact when pitch/l0 is a power of 2)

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
    arrays = dict(theta_cart=theta, level=np.int64(level), z0_l0=np.int64(z0_l0))
    if pitch_um:
        arrays["voxel_um"] = np.float64(pitch_um)               # field node PITCH um (= base x 2**level); solve convention
    np.savez(out_npz, **arrays)
    log(f"[import] {zarr_path} '{phi_key}'{phi.shape} sheet_step={sheet_step:.4f} -> theta "
        f"[{float(np.nanmin(theta)):.2f},{float(np.nanmax(theta)):.2f}] ({int(fin.sum()):,} finite, "
        f"{int(np.floor(np.nanmax(theta)) - np.ceil(np.nanmin(theta))) + 1} integer wraps) "
        f"| level={level} (s={1 << level}) z0_l0={z0_l0} "
        f"voxel_um(pitch)={f'{pitch_um:.3f} (base {float(base_um):.3f}/vox)' if pitch_um else 'unset->8.64'} "
        f"-> {out_npz}")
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
    ap.add_argument("--voxel-um", type=float, default=None, dest="voxel_um",
                    help="BASE (per-world-voxel) um of the frame `level` is in (default: field.json "
                         "geometry.voxel_um; omitted if absent, and thermoforming then assumes 8.64). The field node "
                         "PITCH (base x 2**level) is stamped into the npz so mm/um + mould min-gap scale to this scan.")
    ap.add_argument("--l0-voxel-um", type=float, default=None, dest="l0_voxel_um",
                    help="the TARGET scan's true L0 um: re-express the field on that L0 grid (recompute level = "
                         "log2(pitch/l0_um), base = l0_um; pitch unchanged). Use for a field published on a coarse "
                         "frame, e.g. LimeGS Paris4 at a 9.6um L2 frame -> pass 2.4 to land it on the Paris4 L0 grid.")
    a = ap.parse_args(argv)
    winding_zarr_to_npz(a.zarr, a.out, phi_key=a.phi_key, valid_key=a.valid_key,
                        sheet_step=a.sheet_step, level=a.level, z0_l0=a.z0_l0, voxel_um=a.voxel_um,
                        l0_voxel_um=a.l0_voxel_um)


if __name__ == "__main__":
    main()
