"""Encode a winding-field ``.npz`` into a VC3D-viewable **OME-Zarr** (a volumetric overlay).

VC3D places an overlay volume by a ``meta.json`` (``type``/``voxelsize``/dims) whose dimensions MUST match the
target scan's real L0 pyramid (``VolumePkg::sameGrid``); a hand-rolled grid lands in a corner or is refused. So we
**mirror the scan's pyramid**: levels ``0..N`` take the scan's exact per-level shapes (read from a reference
volume), the field's winding is written at its own pyramid level (from the npz ``level``), and the other levels
are resampled from it so the overlay renders across the zoom range. uint8 encoding (``0`` = outside / masked,
``1..255`` over ``[lo,hi]``), NaN-mask carried to every level.

Two regimes, both handled: a field whose data sits at a FINE level (e.g. our L3 solves) has the COARSER levels
pooled from it; a coarse field whose data sits at the pyramid's top (e.g. a LimeGS 307.2 µm field at L7) has the
FINER levels up-sampled. Levels finer than ``fill_to`` are left empty (VC3D renders the coarsest available), which
keeps the store small. The resample is separable (2-D in y,x + linear in z) and runs on the GPU when available.

No solver code is imported — this consumes a plain npz + a public reference volume via the package
``ZarrSegment`` reader, so it is safe in the public thermoform release.
"""

from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _ceil_half(s):
    return tuple(int((x + 1) // 2) for x in s)


def _pyramid_shapes(data_shape, data_level, ref_scan, log):
    """Per-level ``(Z,Y,X)`` shapes for levels ``0..max`` + the L0 um. With ``ref_scan`` (a volume URL/path or a
    ZarrSegment) the scan's real pyramid is mirrored (extended by ceil-halving if the field level is coarser than
    the scan's deepest level); without it, shapes are extrapolated from the field (doubling up to L0), which will
    NOT satisfy VC3D ``sameGrid`` -- pass a reference scan for a placeable overlay."""
    if ref_scan is not None:
        from ...data.zarr_reader import ZarrSegment, parse_voxel_um
        seg = ref_scan if hasattr(ref_scan, "meta") else ZarrSegment(str(ref_scan), parse_voxel_um(str(ref_scan)))
        shapes = [tuple(int(s) for s in sh) for sh in seg.meta.level_shapes]
        l0_um = float(getattr(seg.meta, "voxel_size_um", 0.0) or 0.0)
        while len(shapes) <= data_level:                         # extend beyond the published pyramid (ceil-halving)
            shapes.append(_ceil_half(shapes[-1]))
        if shapes[data_level] != tuple(int(s) for s in data_shape):
            raise SystemExit(f"[vc3d-zarr] field shape {tuple(data_shape)} != scan L{data_level} {shapes[data_level]}; "
                             f"check --level / --l0-voxel-um on import so the field lands on this scan's grid")
        log(f"[vc3d-zarr] mirror {getattr(seg,'source_id',ref_scan)} pyramid: L0 {shapes[0]} @ {l0_um:g}um, "
            f"data at L{data_level}")
        return shapes, l0_um
    shapes = {data_level: tuple(int(s) for s in data_shape)}     # no reference: extrapolate (won't sameGrid)
    for lv in range(data_level - 1, -1, -1):
        shapes[lv] = tuple(x * 2 for x in shapes[lv + 1])
    log("[vc3d-zarr] WARNING: no --ref-scan; L0 dims extrapolated from the field and will likely NOT register in "
        "VC3D (sameGrid). Pass the target scan for a placeable overlay.")
    return [shapes[lv] for lv in range(data_level + 1)], 0.0


def winding_npz_to_vc3d_zarr(npz_path, out_zarr, *, ref_scan=None, fill_to=3, lo=None, hi=None,
                             name="winding", device="cuda", log=_log):
    """Encode the winding in ``npz_path`` (``theta_cart`` + ``level`` [+ ``voxel_um``]) into a VC3D OME-Zarr at
    ``out_zarr``. ``ref_scan`` (the target scan volume) is mirrored for the pyramid + L0 um. Levels from
    ``fill_to`` to the coarsest are resampled from the field's level; finer levels are empty. ``lo``/``hi`` set the
    encoding window (default: the field's finite min/max). Returns the encoding dict."""
    import zarr
    import numcodecs
    from ..meshing.thermoform import voxel_um_from_npz

    d = np.load(npz_path)
    theta = np.asarray(d["theta_cart"], np.float32)
    data_level = int(d["level"])
    l0_um_npz = voxel_um_from_npz(npz_path)                      # um per L0 world voxel (scale the field was imported at)
    shapes, l0_um_scan = _pyramid_shapes(theta.shape, data_level, ref_scan, log)
    voxelsize = l0_um_scan or l0_um_npz                          # prefer the scan's own L0 um; else the npz's
    maxlevel = len(shapes) - 1
    valid0 = np.isfinite(theta)
    lo = float(np.nanmin(theta)) if lo is None else float(lo)
    hi = float(np.nanmax(theta)) if hi is None else float(hi)
    if not (hi > lo):
        raise SystemExit(f"[vc3d-zarr] degenerate encoding window [{lo},{hi}]")
    log(f"[vc3d-zarr] theta [{lo:.2f},{hi:.2f}] body {100*valid0.mean():.1f}% | levels 0..{maxlevel}, "
        f"data L{data_level}, fill L{fill_to}..L{maxlevel}, voxelsize {voxelsize:g}um -> {out_zarr}")

    if os.path.exists(out_zarr):
        shutil.rmtree(out_zarr)
    zg = zarr.open_group(out_zarr, mode="w", zarr_format=2)
    comp = numcodecs.Blosc("zstd", clevel=5, shuffle=1)
    datasets = []
    for lv in range(maxlevel + 1):
        zg.create_array(str(lv), shape=shapes[lv], chunks=(128, 128, 128), dtype="u1", compressors=comp, fill_value=0)
        zg[str(lv)].attrs["_ARRAY_DIMENSIONS"] = ["z", "y", "x"]
        datasets.append({"path": str(lv), "coordinateTransformations": [{"type": "scale", "scale": [float(1 << lv)] * 3}]})

    # resample the field's level into every level in [fill_to, maxlevel] (up-sample finer, down-sample coarser),
    # separably (2-D bilinear in y,x + linear z-blend), carrying the validity mask. GPU when available.
    import torch
    import torch.nn.functional as F
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    th0 = torch.from_numpy(np.nan_to_num(theta, nan=0.0)).to(dev)
    vz = torch.from_numpy(valid0.astype(np.float32)).to(dev)
    SZ, SY, SX = th0.shape

    def enc_t(plane, vmask):
        v = torch.clamp(torch.round(1 + (plane - lo) / (hi - lo) * 254.0), 1, 255).to(torch.uint8)
        v[vmask < 0.5] = 0
        return v

    for lv in range(fill_to, maxlevel + 1):
        TZ, TY, TX = shapes[lv]
        t0 = time.time()
        if lv == data_level:
            zg[str(lv)][:] = enc_t(th0, vz).cpu().numpy()
            log(f"[vc3d-zarr] wrote data L{lv} {shapes[lv]} in {time.time()-t0:.0f}s")
            continue
        mode = "bilinear" if (TY * TX) >= (SY * SX) else "area"  # up-sample smooths; down-sample area-pools
        kw = dict(mode=mode) if mode == "area" else dict(mode=mode, align_corners=False)
        zc = ((torch.arange(TZ, device=dev) + 0.5) * SZ / TZ - 0.5).clamp(0, SZ - 1)
        zlo = zc.floor().long().clamp(0, SZ - 1); zhi = (zlo + 1).clamp(0, SZ - 1); tw = (zc - zlo.float())
        cache = {}

        def up(z):
            if z not in cache:
                if len(cache) > 3:
                    cache.pop(next(iter(cache)))
                a = F.interpolate(th0[z][None, None], size=(TY, TX), **kw)[0, 0]
                m = F.interpolate(vz[z][None, None], size=(TY, TX), **kw)[0, 0]
                cache[z] = (a, m)
            return cache[z]

        buf = []; z0 = 0
        for i in range(TZ):
            a0, m0 = up(zlo[i].item()); a1, m1 = up(zhi[i].item())
            w = tw[i]
            buf.append(enc_t((1 - w) * a0 + w * a1, (1 - w) * m0 + w * m1).cpu().numpy())
            if len(buf) == 128 or i == TZ - 1:
                zg[str(lv)][z0:z0 + len(buf)] = np.stack(buf); z0 += len(buf); buf = []
        log(f"[vc3d-zarr] resampled L{lv} {shapes[lv]} ({mode}) in {time.time()-t0:.0f}s")

    enc = {"decode": "theta=lo+(v-1)*(hi-lo)/254 for v>=1; 0=outside/masked", "lo": lo, "hi": hi, "level": data_level}
    zg.attrs["multiscales"] = [{"version": "0.4", "axes": [{"name": a, "type": "space"} for a in "zyx"],
                                "datasets": datasets, "name": name}]
    zg.attrs["winding_encoding"] = enc
    meta = {"slices": shapes[0][0], "height": shapes[0][1], "width": shapes[0][2], "min": 0.0, "max": 255.0,
            "type": "vol", "format": "zarr", "voxelsize": float(voxelsize), "name": name,
            "uuid": name.lower().replace(" ", "-")}
    json.dump(meta, open(os.path.join(out_zarr, "meta.json"), "w"))
    log(f"[vc3d-zarr] DONE -> {out_zarr} (L0 {shapes[0]} @ {voxelsize:g}um; attach in VC3D, max display res = {fill_to})")
    return enc


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        prog="hercunwrap-vc3d-zarr",
        description="Encode a winding-field npz (theta_cart/level[/voxel_um]) into a VC3D-viewable OME-Zarr that "
                    "mirrors a target scan's pyramid. For eyeballing a field (e.g. a masked third-party one) as a "
                    "volume overlay in VC3D.")
    ap.add_argument("npz", help="winding-field npz (theta_cart + level [+ voxel_um])")
    ap.add_argument("out", help="output .zarr dir")
    ap.add_argument("--ref-scan", default=None, dest="ref_scan",
                    help="target scan volume (OME-Zarr URL/path) whose pyramid+L0 um to mirror (needed for VC3D "
                         "sameGrid; e.g. the open-data Paris4 CT)")
    ap.add_argument("--fill-to", type=int, default=3, dest="fill_to",
                    help="finest level to populate (default 3); finer levels stay empty. Attach in VC3D at this "
                         "max display resolution")
    ap.add_argument("--lo", type=float, default=None, help="encoding window low (default: field min)")
    ap.add_argument("--hi", type=float, default=None, help="encoding window high (default: field max)")
    ap.add_argument("--name", default="winding", help="volume name / uuid stem")
    ap.add_argument("--device", default="cuda", help="cuda | cpu")
    a = ap.parse_args(argv)
    winding_npz_to_vc3d_zarr(a.npz, a.out, ref_scan=a.ref_scan, fill_to=a.fill_to, lo=a.lo, hi=a.hi,
                             name=a.name, device=a.device)


if __name__ == "__main__":
    main()
