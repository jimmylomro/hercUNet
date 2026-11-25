"""Marching cubes on the winding (phi) field — the clean extractor.

Standard marching cubes on the support-masked scalar field: no gradients, no QEF. skimage returns a
watertight, deduplicated manifold mesh by construction (the topology the CG community already solved).

Inputs to extract a sheet at level k:
  - theta_cart : scalar winding field on a regular Cartesian grid (Z,Y,X)
  - valid      : boolean support mask (isfinite / inside the scroll)
  - level      : the isovalue k
No distance transform needed — the field's own values drive the sub-voxel interpolation.

ORIENTATION CONVENTION (critical — read before touching this file).
    THE ONE AND ONLY CONVENTION: the winding field ``theta`` increases from the umbilicus OUTWARD, so every face
    normal must point toward INCREASING theta = outward. We enforce it explicitly in
    ``orient_toward_increasing_field`` (sample grad(theta) at each face centroid; one global flip if the
    majority point inward). This is NOT cosmetic: the downstream balloon inflation (inflate.py) drives each face
    by pressure p*A*n along its normal n. Outward normals inflate; INWARD normals make pressure SUCK the balloon
    through a degenerate collapsed state and re-inflate it inside-out, which mangles the high-curvature regions
    (it silently wrecked the scroll bottom for a whole debugging arc). So orientation is a load-bearing physical
    fact, not a rendering nicety.
    CRITICAL FRAME SUBTLETY (the bug we hit): the orientation is fixed in WORLD coords, AFTER ``grid_to_world``,
    not in the (z,y,x) grid frame skimage returns. ``grid_to_world`` maps (z,y,x)->(x,y,z) -- an odd axis swap,
    i.e. a REFLECTION (det -1) -- and a reflection inverts face orientation while leaving the winding order
    untouched. Orienting in the grid frame therefore comes out INWARD once the verts are in world coords (we
    measured grid-frame 98.8% up-field -> world-frame 1.2%), and ``inflate.fix_normals`` then had to silently
    flip it back. Orienting in world coords against the field (which always increases outward from the umbilicus)
    kills the inversion at its source, so fix_normals is a true no-op.
    We do NOT trust marching cubes' own winding to encode direction (skimage's ``gradient_direction`` flag is
    confusing and field-geometry dependent), so we orient from the FIELD alone. We do NOT use the enclosed-volume
    (signed-volume) test HERE: the extracted wrap is an OPEN surface (carved holes + two end mouths) on which
    signed volume is meaningless; that closed-mesh check belongs downstream in ``inflate.fix_normals`` (after
    capping), where it is valid and MUST agree with this.
"""
import os
import time
import numpy as np


def orient_toward_increasing_field(world_verts, faces, theta, grid_verts, log=print):
    """Flip winding (globally) so every face normal points toward INCREASING ``theta`` = radially OUTWARD from
    the umbilicus. This is done in WORLD coords -- the frame the mesh is actually used in -- on purpose.

    WHY WORLD AND NOT GRID (the bug this replaces): ``theta`` is indexed (z,y,x) and ``grid_to_world`` maps
    (z,y,x)->(x,y,z), i.e. it swaps axes 0 and 2. That is an ODD permutation (determinant -1) = a REFLECTION,
    and a reflection flips handedness. A face normal ``(B-A)x(C-A)`` depends on handedness, but grid_to_world
    moves only the vertex POSITIONS and leaves the winding order untouched -- so a mesh oriented outward in the
    (z,y,x) grid frame comes out INWARD once the vertices are in the (x,y,z) world frame. Orienting here, after
    grid_to_world, against the field measured in the SAME world frame, removes the inversion at its source
    (verified: grid-frame 98.8% up-field -> world-frame 1.2% without this fix).

    ``world_verts`` are the (x,y,z) world positions; ``grid_verts`` are the SAME verts' (z,y,x) grid coords
    (used only to sample the field at face centroids). ``theta`` is the (z,y,x) field band. One global flip
    suffices -- the mesh is a single consistently-wound manifold, so one sign decides all of it."""
    if len(faces) == 0:
        return faces
    A, B, C = world_verts[faces[:, 0]], world_verts[faces[:, 1]], world_verts[faces[:, 2]]
    n = np.cross(B - A, C - A)                                     # face normal in WORLD (x,y,z)
    gc = (grid_verts[faces[:, 0]] + grid_verts[faces[:, 1]] + grid_verts[faces[:, 2]]) / 3.0   # centroid grid (z,y,x)
    Z, Y, X = theta.shape
    zz = np.clip(np.round(gc[:, 0]).astype(int), 1, Z - 2)
    yy = np.clip(np.round(gc[:, 1]).astype(int), 1, Y - 2)
    xx = np.clip(np.round(gc[:, 2]).astype(int), 1, X - 2)
    # grad(theta) assembled in WORLD axis order: world X <- grid x (axis2), world Y <- grid y (axis1), world Z <- grid z (axis0)
    gX = theta[zz, yy, xx + 1] - theta[zz, yy, xx - 1]
    gY = theta[zz, yy + 1, xx] - theta[zz, yy - 1, xx]
    gZ = theta[zz + 1, yy, xx] - theta[zz - 1, yy, xx]
    g = np.stack([gX, gY, gZ], axis=1)                            # WORLD-frame grad(theta): points outward (up-field)
    good = np.isfinite(g).all(1) & (np.linalg.norm(g, axis=1) > 1e-9)   # usable where the field is defined & not flat
    dotf = (n[good] * g[good]).sum(1)                             # >0 => world normal already points up-field (outward)
    frac_out = float((dotf > 0).mean()) if good.any() else 1.0
    # THE FIELD IS THE ONLY ORIENTATION AUTHORITY. theta increases from the umbilicus outward by construction, so
    # "up-field" IS "outward" -- full stop. (No signed-volume cross-check here: the extracted wrap is an OPEN
    # surface -- carved holes + two end mouths -- on which signed volume is meaningless; that closed-mesh check
    # lives downstream in inflate.fix_normals, where it is valid and MUST agree with this.)
    log(f"[mc] orient (WORLD frame): {100*frac_out:.1f}% of faces point up-field (grad(theta), outward from "
        f"umbilicus) over {int(good.sum())}/{len(faces)} field-defined faces")
    if frac_out < 0.5:                                            # majority point INWARD -> flip the whole mesh
        faces = faces[:, [0, 2, 1]]                               # swap two verts => reverse winding => flip normal
        log(f"[mc] orient: majority pointed INWARD -> flipped winding so world normals point OUTWARD (up-field)")
    return faces


def field_inward_mask(world_verts, faces, theta, s, z0_l0):
    """Per-face bool mask: True where the WORLD face normal points INWARD, i.e. n . grad(theta) < 0 (down-field,
    toward the umbilicus). Under pressure p*A*n such a face is driven the WRONG way (inward), which is what makes
    caps/folded patches pull in and wrap around. Computed on the FINAL (capped) mesh since carve/decimate change
    face indices. Field-UNDEFINED faces are False (we cannot judge them -- left to the non-manifold guard).
    ``world_verts`` (x,y,z) L0; ``theta`` the full (z,y,x) field; ``s`` stored-units/voxel; ``z0_l0`` the band
    origin used by grid_to_world. Same world-frame sampling as orient_toward_increasing_field (see its docstring
    for the reflection rationale)."""
    if len(faces) == 0:
        return np.zeros(0, bool)
    A, B, C = world_verts[faces[:, 0]], world_verts[faces[:, 1]], world_verts[faces[:, 2]]
    n = np.cross(B - A, C - A)                                     # WORLD normal (x,y,z)
    ctr = (A + B + C) / 3.0
    Z, Y, X = theta.shape
    zz = np.clip(np.round((ctr[:, 2] - z0_l0) / s).astype(int), 1, Z - 2)   # world Z -> grid axis0
    yy = np.clip(np.round(ctr[:, 1] / s).astype(int), 1, Y - 2)             # world Y -> grid axis1
    xx = np.clip(np.round(ctr[:, 0] / s).astype(int), 1, X - 2)             # world X -> grid axis2
    gX = theta[zz, yy, xx + 1] - theta[zz, yy, xx - 1]
    gY = theta[zz, yy + 1, xx] - theta[zz, yy - 1, xx]
    gZ = theta[zz + 1, yy, xx] - theta[zz - 1, yy, xx]
    g = np.stack([gX, gY, gZ], axis=1)                            # WORLD-frame grad(theta): points outward
    good = np.isfinite(g).all(1) & (np.linalg.norm(g, axis=1) > 1e-9)
    inward = np.zeros(len(faces), bool)
    inward[good] = (n[good] * g[good]).sum(1) < 0                 # normal disagrees with the field => inward
    return inward


def extract_level(theta_cart, valid, level):
    """Marching cubes of the theta=level iso-surface, masked to the supported region.
    Returns (verts (V,3) in (z,y,x) grid coords, faces (F,3) int). Orientation is fixed LATER, in world coords
    (``orient_toward_increasing_field``), after ``grid_to_world`` -- see that function for why not here."""
    from skimage.measure import marching_cubes
    if not valid.any():
        return np.empty((0, 3)), np.empty((0, 3), np.int64)
    lo, hi = float(theta_cart[valid].min()), float(theta_cart[valid].max())
    if not (lo <= level <= hi):
        return np.empty((0, 3)), np.empty((0, 3), np.int64)
    # Fill the invalid region ABOVE the iso, not at it. The scroll's mask boundary sits at high
    # winding (theta ~ hi), so a 0-fill (== the iso) forces the field to ramp from that high edge
    # down through `level`, and marching cubes turns that ramp into spurious shells tracing the mask
    # edge. A fill just above the largest valid work keeps the whole invalid side on one sign, so the
    # only crossings left are the real theta=level contour interior to the mask.
    fill = float(hi - level) + 1.0
    work = np.where(valid, theta_cart - float(level), fill).astype(np.float32)
    verts, faces, _, _ = marching_cubes(work, 0.0, mask=valid, allow_degenerate=False)  # winding NOT trusted; fixed in world
    return verts, faces.astype(np.int64)


def grid_to_world(verts, s, z0_l0, z0=0):
    """(z,y,x) solve-grid coords -> L0 world (x,y,z). ``z0`` = band start offset (0 for the full volume)."""
    w = np.empty_like(verts, np.float64)
    w[:, 0] = verts[:, 2] * s
    w[:, 1] = verts[:, 1] * s
    w[:, 2] = z0_l0 + (z0 + verts[:, 0]) * s
    return w


def health(verts, faces):
    """Mesh health: connected components, non-manifold and boundary edge counts (proof of a clean extract)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    g = coo_matrix((np.ones(len(ue)), (ue[:, 0], ue[:, 1])), shape=(len(verts), len(verts)))
    ncomp, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab) if len(verts) else np.array([0])
    return dict(verts=int(len(verts)), faces=int(len(faces)),
                components=int(ncomp), largest_frac=float(sizes.max() / max(len(verts), 1)),
                nonmanifold_edges=int((cnt > 2).sum()), boundary_edges=int((cnt == 1).sum()))


def write_ply(path, verts, faces):
    """Binary little-endian PLY — compact, standard (MeshLab/VC3D/Blender/trimesh), reloadable."""
    verts = np.ascontiguousarray(verts, "<f4")
    faces = np.ascontiguousarray(faces, "<i4")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    rec = np.empty(len(faces), dtype=[("n", "u1"), ("v", "<i4", 3)])
    rec["n"] = 3; rec["v"] = faces
    with open(path, "wb") as f:
        f.write(header.encode("ascii")); f.write(verts.tobytes()); f.write(rec.tobytes())


def write_obj(path, verts, faces):
    with open(path, "w") as f:
        np.savetxt(f, verts, fmt="v %.5f %.5f %.5f")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")


def run(npz_path, level, out=None, *, z0=None, z1=None, fmt="ply", log=print):
    """Load an npz winding field, marching-cubes one level, report health, write one mesh file. Returns (path, health)."""
    d = np.load(npz_path)
    theta = np.asarray(d["theta_cart"], np.float32)
    s = 1 << int(d["level"]); z0_l0 = int(d["z0_l0"]); Z = theta.shape[0]
    zb0 = 0 if z0 is None else int(z0); zb1 = Z if z1 is None else int(z1)
    band = theta[zb0:zb1]; valid = np.isfinite(band)
    log(f"[mc] level {level} on theta_cart{band.shape} z[{zb0},{zb1}) | valid {int(valid.sum()):,} voxels")
    t = time.time()
    vg, faces = extract_level(band, valid, level)
    if len(vg) == 0:
        raise SystemExit(f"[mc] level {level} not crossed in z[{zb0},{zb1})")
    verts = grid_to_world(vg, s, z0_l0, zb0)                      # (z,y,x) grid -> (x,y,z) world (a reflection!)
    faces = orient_toward_increasing_field(verts, faces, band, vg, log=log)   # orient in WORLD, after the reflection
    h = health(verts, faces)
    log(f"[mc] {h['verts']:,}v {h['faces']:,}f in {time.time()-t:.1f}s | components={h['components']} "
        f"(largest {100*h['largest_frac']:.1f}%) non-manifold_edges={h['nonmanifold_edges']} "
        f"boundary_edges={h['boundary_edges']:,}")
    if out is None:
        stem = os.path.splitext(os.path.basename(npz_path))[0]
        out = os.path.join("mesh_out", f"{stem}-L{level:+03d}")
    path = out if out.endswith((".ply", ".obj")) else f"{out}.{fmt}"
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    (write_ply if path.endswith(".ply") else write_obj)(path, verts, faces)
    log(f"[mc] wrote {path}")
    return path, h
