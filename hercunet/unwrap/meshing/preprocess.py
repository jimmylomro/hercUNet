"""Tri-mesh preprocessing: marching-cubes output -> inflation-ready genus-0 watertight mesh.

This is the single first-class entry point for everything AFTER marching cubes, so the chain lives in the repo
rather than in ad-hoc scripts. Given the raw MC mesh of one winding level (one bent, self-folded tube), it
produces the ``(V, F, n_orig)`` the balloon solver (:mod:`hercunet.unwrap.meshing.inflate`) consumes:
``V[:n_orig]`` are the real sheet vertices (caps are appended after and are strippable at readout), ``F`` is
watertight, genus ~0.

Chain:
  1. **largest connected component**           -> :func:`handle_removal.largest_component`
  2. **handle removal to genus 0 by CARVE**    -> :func:`handle_removal.carve_handles` (splits bow-ties
       internally; do NOT use ``cut_handles``/cut_to_disk -- it makes one giant uncappable seam)
  3. **topology-preserving decimation**        -> :func:`decimate_quadric` (pymeshlab; implemented here)
  4. **close holes with caps (watertight)**    -> :func:`inflate.close_holes`

Decimation MUST be pymeshlab preserve-topology QECD: ``igl.decimate`` returns empty on genus>0, and VTK /
``fast_simplification`` weld by proximity -> re-bridge the self-folds -> genus explodes. Requires ``pymeshlab``
(add to the project deps; currently pip-installed into the pipenv venv only).

CLI:  ``python -m hercunet.unwrap.meshing.preprocess in_mc.ply out_ready.ply [--target-faces N] [--carve-eps E]``
"""
import argparse

import numpy as np

from .handle_removal import read_ply, write_ply, genus_stats, largest_component, carve_handles, _log


def decimate_quadric(V, F, target_faces, *, log=_log):
    """Topology-preserving quadric edge-collapse decimation (pymeshlab). Preserves genus and boundaries and does
    NOT weld by proximity, so it is the only decimator that survives the self-folded carved wrap (igl.decimate
    fails on genus>0; VTK/fast_simplification re-bridge the folds). Returns (V2, F2)."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(V, float), face_matrix=np.asarray(F, np.int64)))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target_faces), preservetopology=True, preserveboundary=True,
        preservenormal=True, planarquadric=True, autoclean=True)
    m = ms.current_mesh()
    V2 = np.asarray(m.vertex_matrix(), float)
    F2 = np.asarray(m.face_matrix(), np.int64)
    log(f"[decimate] {len(F):,} -> {len(F2):,} faces (pymeshlab preserve-topology QECD)")
    return V2, F2


def drop_self_intersecting_faces(V, F, *, log=_log):
    """Delete self-intersecting faces (pymeshlab) and return (V, F); the removed faces become holes. Usually a
    no-op after carve-to-genus-0 (one winding level rarely self-intersects), but it GUARANTEES the mesh starts
    free of self-intersection -- needed as the 'lift' pre-step for the multi-balloon co-inflation, where every
    balloon must begin from a valid (non-self-crossing) state. Vertices are untouched; only faces are removed, so
    the downstream close_holes turns each removed patch into a hole + cap (as asked: 'leave them as holes with
    their corresponding caps'). Run BEFORE close_holes so n_orig/capping stays clean."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(V, float), face_matrix=np.asarray(F, np.int64)))
    ms.compute_selection_by_self_intersections_per_face()
    nsel = int(ms.current_mesh().selected_face_number())
    if not nsel:
        log(f"[self-intersect] none found ({len(F):,} faces already clean)")
        return V, F
    ms.meshing_remove_selected_faces()                        # faces only (vertices kept); opens holes
    m = ms.current_mesh()
    V2 = np.asarray(m.vertex_matrix(), float)
    F2 = np.asarray(m.face_matrix(), np.int64)
    log(f"[self-intersect] removed {nsel} self-intersecting faces ({len(F):,} -> {len(F2):,}); holes re-capped next")
    return V2, F2


def preprocess(V, F, *, target_faces=400000, carve_eps=30.0, decimate=True, remove_self_intersections=False,
               log=_log):
    """MC mesh -> inflation-ready ``(V, F, n_orig)``. See module docstring for the chain and rationale.
    ``remove_self_intersections`` adds the lift pre-step (drop self-intersecting faces -> holes) before capping;
    off by default so the validated single-wrap path is byte-identical."""
    V, F, ncomp = largest_component(V, F)
    log(f"[preprocess] largest component: V={len(V):,} F={len(F):,} (of {ncomp} components)")

    Vg, Fg = carve_handles(V, F, eps=carve_eps)              # genus -> ~0 by carving self-contact necks
    gs = genus_stats(Vg, Fg)
    log(f"[preprocess] carved: V={len(Vg):,} F={len(Fg):,} genus={gs['genus']:.0f} "
        f"boundary_loops={gs['boundary_loops']}")

    if decimate and len(Fg) > target_faces:
        Vg, Fg = decimate_quadric(Vg, Fg, target_faces, log=log)
        gs = genus_stats(Vg, Fg)
        log(f"[preprocess] decimated: genus={gs['genus']:.0f} boundary_loops={gs['boundary_loops']} "
            f"nonmanifold={gs['nonmanifold_edges']}")

    if remove_self_intersections:                           # 'lift' pre-step: self-crossing faces -> holes
        Vg, Fg = drop_self_intersecting_faces(Vg, Fg, log=log)

    # close_holes lives in inflate.py (it is also used directly by the solver). Imported lazily so this module
    # does not pull torch unless the cap step is actually run.  TODO: consider relocating close_holes here so the
    # whole MC->ready chain is torch-free.
    from .inflate import close_holes
    V2, F2, n_orig = close_holes(Vg, Fg)
    return V2, F2, n_orig


def main():
    ap = argparse.ArgumentParser(
        description="Marching-cubes mesh -> inflation-ready genus-0 watertight mesh (carve -> decimate -> cap).")
    ap.add_argument("input", help="input marching-cubes PLY (one winding level)")
    ap.add_argument("output", help="output inflation-ready PLY (watertight, genus ~0)")
    ap.add_argument("--target-faces", type=int, default=400000, help="decimation target face count")
    ap.add_argument("--carve-eps", type=float, default=30.0, help="carve self-contact radius in L0 voxels")
    ap.add_argument("--no-decimate", action="store_true", help="skip decimation (keep full resolution)")
    a = ap.parse_args()

    V, F = read_ply(a.input)
    _log(f"[preprocess] input {a.input}: V={len(V):,} F={len(F):,}")
    V2, F2, n_orig = preprocess(V, F, target_faces=a.target_faces, carve_eps=a.carve_eps,
                                decimate=not a.no_decimate)
    write_ply(a.output, V2, F2)
    np.save(a.output.replace(".ply", "_capverts.npy"), np.arange(len(V2)) >= n_orig)
    _log(f"[preprocess] wrote {a.output}  (n_orig={n_orig:,}, {len(V2) - n_orig} cap verts appended)")


if __name__ == "__main__":
    main()
