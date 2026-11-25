"""Marching-cubes triangle mesh -> QuadriFlow field-aligned quads -> VC3D tifxyz segment.

The winding-field iso-surface (``marching_cubes``) is a triangle sheet; QuadriFlow lays a regular quad lattice
on it, and that lattice IS a (u,v) grid, so we walk it into a tifxyz surface (no flatten, no cutting). This only
behaves when the input is a single clean manifold: feed it the largest component of a mesh extracted with the
fixed (above-level) fill, or the spurious boundary shells become QuadriFlow singularities and explode the grid.

Run detached (QuadriFlow is a multi-GB C core). pyQuadriFlow is an external package; if the agent is blocked from
importing it, run this module yourself with ``!pipenv run python -m hercunet.unwrap.meshing.quad_remesh ...``.
"""
import os
import sys
import time
import resource
import ctypes
import argparse
from collections import defaultdict, deque

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..mesh import write_tifxyz_segment


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} rss={_rss():.2f}GB] {m}", flush=True)


def read_ply(path):
    """Minimal binary-little-endian PLY reader (float xyz verts + uchar-count int triangle faces)."""
    import re
    f = open(path, "rb")
    hdr = b""
    while b"end_header" not in hdr:
        hdr += f.readline()
    nv = int(re.search(rb"element vertex (\d+)", hdr).group(1))
    nf = int(re.search(rb"element face (\d+)", hdr).group(1))
    V = np.frombuffer(f.read(nv * 12), dtype="<f4").reshape(-1, 3).astype(np.float64)
    rec = np.frombuffer(f.read(nf * 13), dtype=np.uint8).reshape(nf, 13)
    F = rec[:, 1:].copy().view("<i4").reshape(nf, 3).astype(np.int64)
    return V, F


def largest_component(V, F):
    """Keep only the largest vertex-connected component (QuadriFlow wants one manifold)."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    ncomp, lab = connected_components(G, directed=False)
    big = np.argmax(np.bincount(lab))
    F = F[(lab[F] == big).all(1)]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], ncomp


def cluster_decimate(V, F, cell):
    """Vertex-clustering decimation: snap verts onto a `cell`-L0-voxel grid, merge each cell to its centroid,
    drop faces that collapse. QuadriFlow only needs the sheet's shape (it re-meshes to a regular grid anyway),
    so this is a cheap pure-numpy way to cut the input face count and keep its core out of a multi-minute crawl."""
    key = np.floor(V / float(cell)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    nc = int(inv.max()) + 1
    sums = np.zeros((nc, 3))
    cnt = np.zeros(nc)
    np.add.at(sums, inv, V)
    np.add.at(cnt, inv, 1)
    Vc = sums / cnt[:, None]
    Fc = inv[F]
    deg = (Fc[:, 0] == Fc[:, 1]) | (Fc[:, 1] == Fc[:, 2]) | (Fc[:, 0] == Fc[:, 2])
    Fc = np.unique(np.sort(Fc[~deg], axis=1), axis=0)   # drop collapsed + duplicate faces
    return Vc, Fc


def quadriflow(V, F, target, mcf=True):
    """Field-aligned quad remesh via pyQuadriFlow. Returns (quad_verts (N,3), quads (M,4))."""
    from pyQuadriFlow.pyQuadriFlow import MESH_DATA, QuadriFlow_clib
    c_f3 = ctypes.c_float * 3
    c_i3 = ctypes.c_int * 3
    fn = QuadriFlow_clib.remesh_quadriflow
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.POINTER(c_f3), ctypes.POINTER(c_i3)] + [ctypes.c_bool] * 5
    fn.restype = ctypes.POINTER(MESH_DATA)
    QuadriFlow_clib.free_mem.argtypes = [ctypes.POINTER(MESH_DATA)]
    V32 = np.ascontiguousarray(V, np.float32)
    F32 = np.ascontiguousarray(F, np.int32)
    t = time.time()
    md = fn(target, 0, len(V32), len(F32),
            V32.ctypes.data_as(ctypes.POINTER(c_f3)), F32.ctypes.data_as(ctypes.POINTER(c_i3)),
            False, True, False, False, mcf)
    mdc = md.contents
    if mdc.has_error:
        raise SystemExit("QuadriFlow error: " + (mdc.str_error or b"").decode("ascii", "replace"))
    nv, nf = int(mdc.nn_verts), int(mdc.nn_faces)
    qv = np.ctypeslib.as_array((c_f3 * nv).from_address(ctypes.addressof(mdc.vertices.contents))).astype(np.float64).copy()
    quads = np.ctypeslib.as_array((ctypes.c_int * 4 * nf).from_address(ctypes.addressof(mdc.faces.contents))).astype(np.int64).copy()
    QuadriFlow_clib.free_mem(mdc)
    log(f"QuadriFlow core {time.time() - t:.1f}s -> {nv:,}v {nf:,} quads")
    return qv, quads


def instant_meshes(V, F, target_v, workdir, smooth_iterations=0):
    """Field-aligned quad remesh via Instant Meshes (pyinstantmeshes). Local parallel smoothing, no global
    integer solve -- lighter on memory than QuadriFlow and the better fit for a big full-scroll sheet.
    ``remesh_file`` (not ``remesh``) because ``remesh`` reloads its own OBJ and triangulates the quads away; the
    file keeps them. ``smooth_iterations=0`` skips the final reprojection pass, which throws "Internal error in
    extraction" on holey sheets -- the field already places quad vertices on the surface. Returns (qv, quads)."""
    import pyinstantmeshes
    inp = os.path.join(workdir, "_im_in.obj")
    outp = os.path.join(workdir, "_im_out.obj")
    t = time.time()
    with open(inp, "w") as f:
        np.savetxt(f, V, fmt="v %.4f %.4f %.4f")
        np.savetxt(f, F + 1, fmt="f %d %d %d")
    log(f"wrote IM input OBJ ({len(F):,} tris) in {time.time() - t:.1f}s")
    t = time.time()
    pyinstantmeshes.remesh_file(inp, outp, target_vertex_count=int(target_v), rosy=4, posy=4,
                                pure_quad=True, align_to_boundaries=True, deterministic=True,
                                smooth_iterations=int(smooth_iterations))
    log(f"Instant Meshes core {time.time() - t:.1f}s (smooth_iters={smooth_iterations})")
    Vl, Fl = [], []
    for ln in open(outp):
        if ln[:2] == "v ":
            Vl.append(ln.split()[1:4])
        elif ln[:2] == "f ":
            Fl.append(ln.split()[1:])
    qv = np.array(Vl, float)
    quads = np.array([[s.split("/")[0] for s in fc] for fc in Fl if len(fc) == 4], int) - 1
    log(f"IM output {len(qv):,}v, {len(quads):,} quads ({sum(len(fc) != 4 for fc in Fl):,} non-quad dropped)")
    if len(quads) == 0:
        raise SystemExit("Instant Meshes produced no quads")
    return qv, quads


# integer-lattice walk of the quad mesh: assign each vertex a (row,col), rotation-consistent across quads.
_LOCAL = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
_ROTS = [np.array([[1, 0], [0, 1]]), np.array([[0, -1], [1, 0]]),
         np.array([[-1, 0], [0, -1]]), np.array([[0, 1], [-1, 0]])]


def _rot_to(u, v):
    for R in _ROTS:
        if R[0, 0] * u[0] + R[0, 1] * u[1] == v[0] and R[1, 0] * u[0] + R[1, 1] * u[1] == v[1]:
            return R
    return None


def quads_to_grid(qv, quads):
    """Walk the quad lattice into an (H,W) integer grid of vertex ids; returns X,Y,Z rasters (NaN = no node)."""
    nv, nq = len(qv), len(quads)
    edgemap = defaultdict(list)
    for qi in range(nq):
        q = quads[qi]
        for a in range(4):
            b = (a + 1) & 3
            e = (q[a], q[b]) if q[a] < q[b] else (q[b], q[a])
            edgemap[e].append(qi)
    coord = np.full((nv, 2), -10**9, np.int64)
    conflict = np.zeros(nv, bool)
    placed = np.zeros(nq, bool)
    for k in range(4):
        coord[quads[0][k]] = _LOCAL[k]
    placed[0] = True
    dq = deque([0])
    while dq:
        qi = dq.popleft()
        q = quads[qi]
        for a in range(4):
            b = (a + 1) & 3
            va, vb = q[a], q[b]
            e = (va, vb) if va < vb else (vb, va)
            for qj in edgemap[e]:
                if qj == qi or placed[qj]:
                    continue
                q2 = quads[qj]
                Ga, Gb = coord[va], coord[vb]
                pa = int(np.where(q2 == va)[0][0])
                pb = int(np.where(q2 == vb)[0][0])
                R = _rot_to(_LOCAL[pb] - _LOCAL[pa], Gb - Ga)
                if R is None:
                    continue
                for k in range(4):
                    off = _LOCAL[k] - _LOCAL[pa]
                    g = Ga + np.array([R[0, 0] * off[0] + R[0, 1] * off[1], R[1, 0] * off[0] + R[1, 1] * off[1]])
                    vk = q2[k]
                    if coord[vk, 0] > -10**8:
                        if coord[vk, 0] != g[0] or coord[vk, 1] != g[1]:
                            conflict[vk] = True
                    else:
                        coord[vk] = g
                placed[qj] = True
                dq.append(qj)
    log(f"placed {int(placed.sum()):,}/{nq:,} quads; conflict verts {int(conflict.sum()):,}")
    good = (coord[:, 0] > -10**8) & ~conflict
    idx = np.where(good)[0]
    rc = coord[idx] - coord[idx].min(0)
    H, W = int(rc[:, 0].max() + 1), int(rc[:, 1].max() + 1)
    log(f"grid {H}x{W} = {H * W:,} cells from {len(idx):,} valid verts (density {len(idx) / (H * W):.3f})")
    if H * W > 150_000_000:
        raise SystemExit(f"grid {H}x{W} too large -> the walk drifted (holonomy); input not a clean disk")
    X = np.full((H, W), np.nan)
    Y = np.full((H, W), np.nan)
    Z = np.full((H, W), np.nan)
    cell = defaultdict(list)
    for n, v in enumerate(idx):
        cell[(int(rc[n, 0]), int(rc[n, 1]))].append(v)
    nset = 0
    for (r, c), vids in cell.items():
        if len(vids) == 1:
            X[r, c], Y[r, c], Z[r, c] = qv[vids[0]]
            nset += 1
    log(f"filled {nset:,} cells; {H * W - nset:,} left as no-data (-1)")
    el = np.linalg.norm(qv[quads[:, [1, 2, 3, 0]]] - qv[quads], axis=2).mean()   # mean quad edge, L0 voxels
    return X, Y, Z, (1.0 / el, 1.0 / el)


def run(ply, target, name, out_dir=None, store=None, vol_uuid="20250521151220",
        coord_space="PHerc1447/20250521151220@L0", ingest_bin=None, decimate=0.0, backend="quadriflow",
        smooth_iterations=0, parametrize="walk", grid_cells=0):
    """mesh PLY -> largest component -> field-aligned quad remesh -> tifxyz segment (optionally ingested)."""
    workdir = out_dir or os.path.dirname(os.path.abspath(ply))
    V, F = read_ply(ply)
    log(f"loaded {len(V):,}v {len(F):,}f from {ply}")
    V, F, ncomp = largest_component(V, F)
    log(f"largest of {ncomp:,} components: {len(V):,}v {len(F):,}f")
    if decimate and decimate > 0:
        V, F = cluster_decimate(V, F, decimate)
        V, F, _ = largest_component(V, F)   # merging can shed stragglers; keep the main sheet
        log(f"decimated (cell {decimate} L0vox) -> {len(V):,}v {len(F):,}f")
    if backend == "instant-meshes":
        qv, quads = instant_meshes(V, F, target, workdir, smooth_iterations=smooth_iterations)
    else:
        qv, quads = quadriflow(V, F, target)
    if parametrize == "lscm":
        # Continuous conformal (u,v) over the quad mesh, then rasterise -- no holonomy jumps (the walk's flaw).
        from . import flatten
        tris = flatten.triangulate(quads)
        uv = flatten.lscm(qv, tris, log=log)
        X, Y, Z, scale = flatten.rasterize(qv, tris, uv, grid_cells or len(qv), log=log)
    else:
        X, Y, Z, scale = quads_to_grid(qv, quads)
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(ply)), name)
    write_tifxyz_segment(out_dir, name, X, Y, Z, scale=scale, coord_space=coord_space)
    log(f"wrote tifxyz segment -> {out_dir}")
    if store and ingest_bin:
        import subprocess
        # --coordinates binds the surface xyz to the volume; without it VC3D greys the segment out ("no
        # unambiguous transform to volume"). Scale 1 = the xyz are already L0 volume-voxel coords.
        r = subprocess.run([ingest_bin, "--db", store, "--author", "jaime", "--surface", out_dir,
                            "--coordinates", vol_uuid, "1", "--no-progress"], capture_output=True, text=True)
        log("[ingest] " + (r.stdout + r.stderr).strip())
    log("DONE")
    return out_dir


def main(argv=None):
    p = argparse.ArgumentParser(description="QuadriFlow a clean MC mesh into a VC3D tifxyz segment.")
    p.add_argument("ply", help="triangle-mesh PLY (binary LE)")
    p.add_argument("--backend", choices=["quadriflow", "instant-meshes"], default="quadriflow",
                   help="field-aligned quad remesher (instant-meshes is parallel + lighter on memory)")
    p.add_argument("--target", type=int, default=150000,
                   help="target element count: QuadriFlow quads, or Instant Meshes vertices (default 150000)")
    p.add_argument("--name", required=True, help="segment name")
    p.add_argument("--out", default=None, help="segment output dir (default: <ply dir>/<name>)")
    p.add_argument("--store", default=None, help=".vcobj to ingest the segment into (with --ingest-bin)")
    p.add_argument("--ingest-bin", default=None, help="path to vc_object_ingest")
    p.add_argument("--vol-uuid", default="20250521151220")
    p.add_argument("--coord-space", default="PHerc1447/20250521151220@L0")
    p.add_argument("--decimate", type=float, default=0.0,
                   help="vertex-cluster the input onto a grid of this many L0 voxels before remeshing "
                        "(0 = off; ~40 roughly quarters the faces)")
    p.add_argument("--smooth-iters", type=int, default=0,
                   help="Instant Meshes smoothing/reprojection iterations (default 0; >0 can crash on holey sheets)")
    p.add_argument("--parametrize", choices=["walk", "lscm"], default="walk",
                   help="quads -> tifxyz: 'walk' (integer lattice, jumps on curved sheets) or 'lscm' "
                        "(continuous conformal map + rasterise -- no jumps)")
    p.add_argument("--grid-cells", type=int, default=0, help="lscm raster target cell count (0 = ~#verts)")
    a = p.parse_args(argv)
    run(a.ply, a.target, a.name, out_dir=a.out, store=a.store, vol_uuid=a.vol_uuid,
        coord_space=a.coord_space, ingest_bin=a.ingest_bin, decimate=a.decimate, backend=a.backend,
        smooth_iterations=a.smooth_iters, parametrize=a.parametrize, grid_cells=a.grid_cells)


if __name__ == "__main__":
    main()
