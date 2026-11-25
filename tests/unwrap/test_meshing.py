"""Public meshing core: field -> support-mask -> watertight level-set mesh, orientation, health, and IO.

These pin the part of ``hercunwrap`` that turns a winding field (ours OR a third-party one) into an
inflation-ready mesh: ``marching_cubes.extract_level`` (the masked iso-surface extractor), the world-frame
orientation convention the balloon inflation depends on, the genus/health accounting, and the VC3D tifxyz
writer. They use only numpy/scipy/scikit-image/tifffile (no igl/pyvista), so they run in the lean env; the
carve/inflate/mould stages that need libigl/pyvista are covered by running the CLI on a real field.
"""
import numpy as np
import pytest

pytest.importorskip("skimage")

from hercunet.unwrap import mesh
from hercunet.unwrap.meshing import marching_cubes as mc
from hercunet.unwrap.meshing import handle_removal as hr


def _radial_field(N=40):
    c = (N - 1) / 2.0
    zz, yy, xx = np.mgrid[0:N, 0:N, 0:N].astype(np.float32)
    theta = np.sqrt((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2).astype(np.float32)
    return theta, c


# ------------------------------------------------------------------ extraction + support mask --
def test_extract_level_is_a_shell():
    theta, c = _radial_field(40)
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=12)
    assert len(vg) > 100 and len(faces) > 100
    assert (faces >= 0).all() and faces.max() < len(vg)             # faces reference real verts
    r = np.sqrt(((vg - c) ** 2).sum(1))
    assert abs(np.median(r) - 12) < 1.0                             # verts sit on the radius-12 shell


def test_support_mask_gates_extraction():
    # planar field theta = x, with the x>=30 slab marked invalid (NaN) -> valid support = isfinite
    N = 40
    theta = np.broadcast_to(np.arange(N, dtype=np.float32), (N, N, N)).copy()
    theta[:, :, 30:] = np.nan
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=8)             # 8 is inside the supported region
    assert len(vg) > 0 and len(faces) > 0
    vg2, faces2 = mc.extract_level(theta, valid, level=35)          # 35 lies in the unsupported (NaN) slab
    assert len(vg2) == 0 and len(faces2) == 0                       # masked out: nothing extracted


def test_uncrossed_level_is_empty():
    theta, _ = _radial_field(24)
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=1000)          # far beyond the field max
    assert len(vg) == 0 and len(faces) == 0


# ------------------------------------------------------------------ orientation convention --
def _frac_up_field(world_verts, faces, theta, grid_verts):
    A, B, C = world_verts[faces[:, 0]], world_verts[faces[:, 1]], world_verts[faces[:, 2]]
    n = np.cross(B - A, C - A)
    gc = (grid_verts[faces[:, 0]] + grid_verts[faces[:, 1]] + grid_verts[faces[:, 2]]) / 3.0
    Z, Y, X = theta.shape
    zz = np.clip(np.round(gc[:, 0]).astype(int), 1, Z - 2)
    yy = np.clip(np.round(gc[:, 1]).astype(int), 1, Y - 2)
    xx = np.clip(np.round(gc[:, 2]).astype(int), 1, X - 2)
    gX = theta[zz, yy, xx + 1] - theta[zz, yy, xx - 1]
    gY = theta[zz, yy + 1, xx] - theta[zz, yy - 1, xx]
    gZ = theta[zz + 1, yy, xx] - theta[zz - 1, yy, xx]
    g = np.stack([gX, gY, gZ], 1)
    good = np.isfinite(g).all(1) & (np.linalg.norm(g, axis=1) > 1e-9)
    d = (n[good] * g[good]).sum(1)
    return float((d > 0).mean())


def test_orientation_points_outward_and_is_idempotent():
    theta, _ = _radial_field(40)
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=12)
    world = mc.grid_to_world(vg, s=1, z0_l0=0)                      # (z,y,x) grid -> (x,y,z) world (a reflection)
    f1 = mc.orient_toward_increasing_field(world, faces, theta, vg, log=lambda *_: None)
    assert f1.shape == faces.shape
    # after orientation, the majority of world normals point up-field (= outward); inflation depends on this
    assert _frac_up_field(world, f1, theta, vg) >= 0.5
    # idempotent: orienting an already-outward mesh does not flip it again
    f2 = mc.orient_toward_increasing_field(world, f1, theta, vg, log=lambda *_: None)
    assert np.array_equal(f1, f2)


# ------------------------------------------------------------------ health / genus --
def test_shell_is_closed_genus0():
    theta, _ = _radial_field(40)
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=12)
    h = mc.health(vg, faces)
    assert h["components"] == 1 and h["largest_frac"] > 0.99
    assert h["nonmanifold_edges"] == 0
    g = hr.genus_stats(vg, faces)
    assert g["components"] == 1 and g["boundary_loops"] == 0        # a closed sphere shell
    assert abs(g["genus"]) < 0.5                                    # genus 0


def test_largest_component_drops_debris():
    theta, _ = _radial_field(32)
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=10)
    # bolt on a detached stray triangle as a second component
    V2 = np.vstack([vg, [[0, 0, 0], [0, 0, 1], [0, 1, 0]]])
    F2 = np.vstack([faces, [[len(vg), len(vg) + 1, len(vg) + 2]]])
    Vk, Fk, ncomp = hr.largest_component(V2, F2)
    assert ncomp >= 2 and len(Fk) == len(faces)                    # the stray triangle is removed


# ------------------------------------------------------------------ IO round trips --
def test_ply_roundtrip(tmp_path):
    theta, _ = _radial_field(28)
    valid = np.isfinite(theta)
    vg, faces = mc.extract_level(theta, valid, level=9)
    p = str(tmp_path / "shell.ply")
    mc.write_ply(p, vg, faces)
    V2, F2 = hr.read_ply(p)                                         # written by mc, read by handle_removal
    assert np.allclose(V2, vg, atol=1e-3) and np.array_equal(F2, faces)


def test_tifxyz_writer_vc3d_segment(tmp_path):
    import json, os, tifffile
    Z, W = 6, 8
    X = np.arange(Z * W, dtype=np.float32).reshape(Z, W) * 2.0
    Y = np.arange(Z * W, dtype=np.float32).reshape(Z, W)
    Zc = np.full((Z, W), 100.0, np.float32)
    X[0, 0] = np.nan                                               # one invalid pixel -> must become -1
    seg = mesh.write_tifxyz_segment(str(tmp_path / "seg"), "t-sheet-00", X, Y, Zc,
                                    scale=(1.0, 1.0), coord_space="TEST/0@L0")
    meta = json.load(open(os.path.join(seg, "meta.json")))
    assert meta["format"] == "tifxyz" and meta["coordinate_files"] == ["x.tif", "y.tif", "z.tif"]
    assert meta["vc_open_data_coordinate_space"] == "TEST/0@L0" and len(meta["uuid"]) == 36
    x = tifffile.imread(os.path.join(seg, "x.tif"))
    assert x.shape == (Z, W)
    assert (x == -1.0).any() and not np.isnan(x).any()            # NaN -> -1 sentinel, never left as NaN
