"""VC3D segment IO shared by the meshing pipeline.

Slim module: the single writer the thermoforming read-off needs. The winding-field *extractors* that once
lived here belong to the private solver side and are not part of this release — this package meshes a field
that is handed to it, it does not solve one.
"""

from __future__ import annotations

import json as _json
import os
import uuid as _uuid

import numpy as np

# Deterministic object-store UUID namespace: vc_object_ingest --surface needs a canonical uuid, not the human
# name, and it must stay stable across re-ingests.
_SHEET_NS = _uuid.UUID("6f1b2e00-7a3c-4d5e-9f10-0a1b2c3d4e5f")


def write_tifxyz_segment(seg_dir, name, X, Y, Zc, *, scale, coord_space):
    """Write one VC3D **tifxyz** surface segment: x/y/z.tif (float32) + meta.json. Invalid pixels (NaN in the
    rasters) become the VC3D no-data sentinel **-1** (0 is a real world coord = scroll origin, so 0-fill makes VC3D
    weave huge origin->surface triangles and pull a teravoxel CT bbox); the bbox is over the finite pixels only; the
    meta carries a canonical **uuid5** (so ``vc_object_ingest --surface`` accepts the dir) plus the human ``name``.
    ``scale`` = [sx, sy] grid-pixels-per-L0-voxel. One writer so every segment we emit is byte-for-byte VC3D- and
    object-store-compatible."""
    import tifffile
    os.makedirs(seg_dir, exist_ok=True)
    X, Y, Zc = np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(Zc, np.float32)
    bbox = [[float(np.nanmin(X)), float(np.nanmin(Y)), float(np.nanmin(Zc))],
            [float(np.nanmax(X)), float(np.nanmax(Y)), float(np.nanmax(Zc))]]
    for fn, A in (("x.tif", X), ("y.tif", Y), ("z.tif", Zc)):
        tifffile.imwrite(os.path.join(seg_dir, fn), np.nan_to_num(A, nan=-1.0))
    meta = {"format": "tifxyz", "type": "seg", "name": name,
            "uuid": str(_uuid.uuid5(_SHEET_NS, "sheet:" + name)),
            "coordinate_files": ["x.tif", "y.tif", "z.tif"],
            "tiff_dimensions": list(X.shape), "scale": [float(scale[0]), float(scale[1])], "bbox": bbox,
            "vc_open_data_coordinate_space": coord_space}
    _json.dump(meta, open(os.path.join(seg_dir, "meta.json"), "w"), indent=2)
    return seg_dir


def _write_obj(path, verts_world, faces):
    """Write an ASCII OBJ. ``verts_world`` (V,3) in L0 XYZ; ``faces`` 0-based (V,3)."""
    with open(path, "w") as f:
        f.write(f"# hercunwrap mesh — {len(verts_world)} verts, {len(faces)} tris\n")
        np.savetxt(f, verts_world, fmt="v %.3f %.3f %.3f")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")             # OBJ is 1-based
