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


def _block_mean_nan(vol, ds):
    """Block-average ``vol`` by integer factor ``ds`` per axis, NaN-aware; partial edge blocks use the mean of
    whatever nodes they cover. Returns ``(ceil(z/ds), ceil(y/ds), ceil(x/ds))``."""
    if ds == 1:
        return vol
    nz, ny, nx = vol.shape
    pz, py, px = (-nz) % ds, (-ny) % ds, (-nx) % ds
    if pz or py or px:
        vol = np.pad(vol, ((0, pz), (0, py), (0, px)), constant_values=np.nan)
    Z, Y, X = vol.shape
    v = vol.reshape(Z // ds, ds, Y // ds, ds, X // ds, ds)
    import warnings
    with warnings.catch_warnings():                              # all-NaN blocks -> NaN (expected outside the field)
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(v, axis=(1, 3, 5))


def winding_chunks_to_npz(field_dir, out_npz, *, downsample=1, src_level=2, origin_l0=(0, 0, 0),
                          grid_shape=None, ref_scan=None, l0_voxel_um=8.64, sheet_step=1.0, z0_l0=None,
                          log=print):
    """Reassemble a **chunked** winding field (one ``.npz`` per 128³ block, each ``delta`` float32 + ``offset``
    float64 scalar + optional bit-packed ``observed`` -- e.g. LimeGS ``winding-field-PHerc.175A-34.56um``) into our
    thermoform ``.npz`` (``theta_cart``/``level``/``z0_l0``[/``voxel_um``]). Same output schema as
    :func:`winding_zarr_to_npz`, so ``mask``/``vc3d-zarr``/``thermoform`` run on it unchanged.

    * **Downsample** by integer ``downsample`` (block-mean; winding is a smooth continuous turn count, so mean is
      the right pool). Use a power of 2 so the result keeps an integer ``level`` = ``src_level + log2(downsample)``
      (``src_level`` = the field's own pyramid level, e.g. 2 for a 34.56 µm = 4×8.64 µm field).
    * **Placement.** The field is usually a CROP of the scan. With ``grid_shape`` (or ``ref_scan`` to read the
      scan's ``L{level}`` shape) the crop is EMBEDDED into the full scan grid at ``origin_l0 >> level`` (NaN
      elsewhere) so ``vc3d-zarr --ref-scan`` registers 1:1; without it the output is just the crop and ``z0_l0``
      carries the z origin. ``origin_l0`` is the field node-0 position in L0 voxels (XYZ or ZYX -- we take ZYX).
    """
    import glob
    import re
    ds = int(downsample)
    lvl = int(src_level) + int(round(float(np.log2(ds)))) if ds > 1 else int(src_level)
    cell = 128 // ds                                             # downsampled cells per full chunk along each axis
    oz, oy, ox = (int(origin_l0[0]) >> lvl, int(origin_l0[1]) >> lvl, int(origin_l0[2]) >> lvl)  # field origin in Lvl cells

    if ref_scan is not None and grid_shape is None:
        from ...data.zarr_reader import ZarrSegment, parse_voxel_um
        seg = ref_scan if hasattr(ref_scan, "meta") else ZarrSegment(str(ref_scan), parse_voxel_um(str(ref_scan)))
        shp = [tuple(int(s) for s in sh) for sh in seg.meta.level_shapes]
        while len(shp) <= lvl:
            shp.append(tuple((x + 1) // 2 for x in shp[-1]))
        grid_shape = shp[lvl]
        if l0_voxel_um is None:
            l0_voxel_um = float(getattr(seg.meta, "voxel_size_um", 8.64) or 8.64)
        log(f"[import-chunks] ref scan L{lvl} grid {grid_shape} @ {l0_voxel_um:g}um L0")

    files = sorted(glob.glob(os.path.join(field_dir, "*.npz")))
    pat = re.compile(r"^(\d+)-(\d+)-(\d+)\b")
    chunks = [(m.group(0), int(m.group(1)), int(m.group(2)), int(m.group(3)), f)
              for f in files for m in [pat.match(os.path.basename(f))] if m]
    if not chunks:
        raise SystemExit(f"{field_dir}: no 'ZC-YC-XC.*.npz' winding chunks found")
    zc = max(c[1] for c in chunks); yc = max(c[2] for c in chunks); xc = max(c[3] for c in chunks)
    crop_cells = ((zc + 1) * cell, (yc + 1) * cell, (xc + 1) * cell)   # upper bound; trimmed to real extent below

    embed = grid_shape is not None
    if embed:
        theta = np.full(tuple(int(s) for s in grid_shape), np.nan, np.float32)
        base = (oz, oy, ox)
        if z0_l0 is None:
            z0_l0 = 0
    else:
        theta = np.full(crop_cells, np.nan, np.float32)
        base = (0, 0, 0)
        if z0_l0 is None:
            z0_l0 = int(origin_l0[0])                            # crop-only: carry the z origin in L0 voxels
    log(f"[import-chunks] {len(chunks)} chunks ds={ds} -> level {lvl} (cell={cell}) | "
        f"{'embed into '+str(theta.shape)+' at '+str(base) if embed else 'crop '+str(theta.shape)}")

    nplaced = 0
    for _, cz, cy, cx, f in chunks:
        dd = np.load(f, allow_pickle=False)
        win = dd["delta"].astype(np.float32) + np.float32(dd["offset"])   # winding in turns = wraps
        g = _block_mean_nan(win, ds).astype(np.float32)
        z = base[0] + cz * cell; y = base[1] + cy * cell; x = base[2] + cx * cell
        gz, gy, gx = g.shape
        ez = min(z + gz, theta.shape[0]); ey = min(y + gy, theta.shape[1]); ex = min(x + gx, theta.shape[2])
        if z >= theta.shape[0] or y >= theta.shape[1] or x >= theta.shape[2] or z < 0 or y < 0 or x < 0:
            continue
        theta[z:ez, y:ey, x:ex] = g[:ez - z, :ey - y, :ex - x]
        nplaced += 1
    if sheet_step and sheet_step != 1.0:
        theta = (theta / float(sheet_step)).astype(np.float32)

    fin = np.isfinite(theta)
    if not fin.any():
        raise SystemExit(f"{field_dir}: no finite voxels after reassembly")
    pitch_um = float(l0_voxel_um) * float(1 << lvl) if l0_voxel_um else None
    arrays = dict(theta_cart=theta, level=np.int64(lvl), z0_l0=np.int64(z0_l0))
    if pitch_um:
        arrays["voxel_um"] = np.float64(pitch_um)
    np.savez(out_npz, **arrays)
    log(f"[import-chunks] {nplaced}/{len(chunks)} chunks placed -> theta{theta.shape} "
        f"[{float(np.nanmin(theta)):.2f},{float(np.nanmax(theta)):.2f}] ({int(fin.sum()):,} finite, "
        f"{int(np.floor(np.nanmax(theta)) - np.ceil(np.nanmin(theta))) + 1} wraps) | level={lvl} "
        f"z0_l0={z0_l0} voxel_um(pitch)={f'{pitch_um:.3f}' if pitch_um else 'unset->8.64'} -> {out_npz}")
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
