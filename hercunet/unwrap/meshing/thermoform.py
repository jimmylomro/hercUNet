"""Thermoforming pipeline: winding field -> single-wrap mesh -> balloon inflation -> cylinder mould -> tifxyz.

The four stages, each a function here and a ``hercunwrap`` subcommand:

    mesh        field .npz (masked: 99% + dip-crop + opening) --marching cubes + preprocess--> ready genus-~0 PLY
    inflate     ready PLY --XPBD balloon (settled recipe)--------------------------------------> inflated PLY
    mould       inflated PLY --cylinder mould (mould9 recipe)--------------------------------> moulded PLY
    (read-off)  moulded + ready PLY --isometric unroll + rasterise------------------------------> VC3D tifxyz

``thermoform`` runs all four from the field in one go, with the intermediate PLYs in a temp dir (``--keep`` to
retain them). The SETTLED recipes (``INFLATE_DEFAULTS`` / ``MOULD_DEFAULTS``) are the ones validated in
``results/inflate_balloon/THERMOFORM_LOG.md`` and are the CLI defaults; pass a dict of ``overrides`` to tweak.

The one invariant the whole thing protects is the **vertex correspondence**: inflation and mould never
re-triangulate, so the moulded mesh's vertex ``i`` is the same molecule as the ready mesh's vertex ``i`` -- that
identity is what the read-off inverts to carry the moulded (theta,z) lattice back to the original scroll xyz.
"""
import os
import time

import numpy as np

from .handle_removal import read_ply


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---- SETTLED recipes (THERMOFORM_LOG.md). run-level keys {steps,ramp}; the rest are Inflator kwargs. -------
INFLATE_DEFAULTS = dict(
    steps=5000, ramp=500,
    pressure=0.5, substeps=4, edge_compliance=1e-3, cap_compliance=5e-3, damping=0.985,
    axial_stretch=0.3, support_cylinder=2.0, support_frac=0.02, support_slack=1.0,
    contact=1.0, contact_dist=1.0, contact_refresh=40, contact_start=1800, contact_ramp=600,
    iters=24, dt=0.02,
)
MOULD_DEFAULTS = dict(
    steps=1500, ramp=30,
    pressure=0.5, substeps=4, edge_compliance=1e-3, edge_compliance_power=-1.0, cap_compliance=1e-3,
    contact=1.0, contact_dist=1.0, contact_refresh=40, contact_start=0, contact_ramp=100,
    mould=1.0, mould_scale=1.0, mould_wall=0.12, mould_start=100, mould_ramp=100,
    mould_friction=1.0, plastic=0.1, axial_stretch=0.0, support_cylinder=0.0,
    iters=24, dt=0.02, damping=0.985,
)
_RUN_KEYS = {"steps", "ramp"}
COORD_SPACE = "PHerc1447/20250521151220@L0"


def _n_orig(capverts):
    """n_orig from a cap-vertex npy mask (caps are appended after the reals, contiguous)."""
    m = np.load(capverts)
    return int(np.argmax(m)) if m.any() else len(m)


def voxel_um_from_npz(npz_path, default=8.64):
    """um per **world voxel** for the thermoform pipeline -- the one physical scale it needs (every mm/um readout
    and the mould min-gap floor derive from it).

    SUBTLE: the solve (and ``field_import``) store ``voxel_um`` = the field node **pitch** in um (e.g. 138.24 =
    8.64 um x 2**4 for a level-4 1447 field; ``showcase`` reads it as the grid-node spacing). But ``grid_to_world``
    already rescales grid nodes by ``s = 2**level`` into L0 voxels, so what the sim/read-off need is um per L0
    voxel = ``pitch / 2**level`` (138.24/16 = 8.64). So we divide the stored pitch back down by the npz ``level``.
    A field with no stored pitch -> ``default`` (8.64 um = the PHerc1447 / 0175A L0, leaving those runs unchanged)."""
    try:
        with np.load(npz_path) as d:
            if "voxel_um" in d.files:
                lvl = int(np.asarray(d["level"])) if "level" in d.files else 0
                return float(np.asarray(d["voxel_um"])) / float(1 << lvl)   # pitch -> um per L0 world voxel
    except Exception:
        pass
    return float(default)


def _solve(V, F, out, n_orig, defaults, overrides, *, anim=None, capture_every=0, keep_traj=None,
           device="cuda", log=_log):
    """Run the XPBD solver (inflate OR mould) with a settled default recipe + optional overrides."""
    from .inflate import run
    p = dict(defaults)
    p.update(overrides or {})
    p.setdefault("device", device)
    steps = p.pop("steps"); ramp = p.pop("ramp")               # run-level; the rest are Inflator kwargs
    return run(V, F, steps=steps, ramp=ramp, out=out, n_orig=n_orig,
               anim=anim, capture_every=capture_every, keep_traj=keep_traj, **p)


# ----------------------------------------------------------------------------- the four stages --------
def mesh_step(npz, level, out, *, target_faces=400000, carve_eps=30.0, decimate=True, raw=False,
              remove_self_intersections=False, log=_log):
    """``field .npz`` -> inflation-ready PLY. Marching-cubes the theta=LEVEL wrap of the (already masked) field,
    then preprocess it to a genus-~0 watertight mesh (largest component -> carve handles -> decimate -> cap).
    ``remove_self_intersections`` adds the self-intersection lift pre-step (multi-balloon start). With ``raw`` the
    preprocess is skipped and the raw MC mesh is written. Writes ``out`` + ``out``-capverts.npy; returns
    ``(out, n_orig)``."""
    from . import marching_cubes as mc
    d = np.load(npz)
    theta = np.asarray(d["theta_cart"], np.float32)
    s = 1 << int(d["level"]); z0 = int(d["z0_l0"])
    vg, faces = mc.extract_level(theta, np.isfinite(theta), int(level))
    if len(vg) == 0:
        raise SystemExit(f"[mesh] theta={level} not crossed in the field")
    V = mc.grid_to_world(vg, s, z0, 0)
    F = mc.orient_toward_increasing_field(V, faces, theta, vg, log=log)
    if raw:
        from .handle_removal import largest_component
        V, F, _ = largest_component(V, F); n_orig = len(V)
    else:
        from .preprocess import preprocess
        V, F, n_orig = preprocess(V, F, target_faces=target_faces, carve_eps=carve_eps, decimate=decimate,
                                  remove_self_intersections=remove_self_intersections, log=log)
    mc.write_ply(out, V, F)
    np.save(out.replace(".ply", "_capverts.npy"), np.arange(len(V)) >= n_orig)
    log(f"[mesh] wrote {out} ({len(V):,}v, n_orig={n_orig:,}, {len(V) - n_orig} caps)")
    return out, n_orig


def inflate_step(mesh_ply, out, *, capverts=None, anim=None, capture_every=0, keep_traj=None,
                 device="cuda", overrides=None, log=_log):
    """Balloon-inflate a ready PLY (settled INFLATE recipe). ``capverts`` sets n_orig (skip re-capping). Writes
    ``out`` (+ _nocaps / _capverts / _metrics)."""
    V, F = read_ply(mesh_ply)
    n_orig = _n_orig(capverts) if capverts else None
    log(f"[inflate] {mesh_ply} -> {out}")
    _solve(V, F, out, n_orig, INFLATE_DEFAULTS, overrides, anim=anim, capture_every=capture_every,
           keep_traj=keep_traj, device=device, log=log)
    return out


def mould_step(inflated_ply, out, *, capverts=None, anim=None, capture_every=0, device="cuda",
               overrides=None, log=_log):
    """Mould an inflated PLY onto an area-matched cylinder (settled MOULD9 recipe). ``capverts`` sets n_orig."""
    V, F = read_ply(inflated_ply)
    n_orig = _n_orig(capverts) if capverts else None
    log(f"[mould] {inflated_ply} -> {out}")
    _solve(V, F, out, n_orig, MOULD_DEFAULTS, overrides, anim=anim, capture_every=capture_every,
           device=device, log=log)
    return out


def readoff_step(moulded_ply, ready_ply, capverts, out_dir, name, *, coord_space=COORD_SPACE,
                 jump_factor=8.0, voxel_um=8.64, log=_log):
    """Invert the diffeomorphism to a VC3D tifxyz segment: isometric-unroll the moulded cylinder, rasterise the
    ORIGINAL (ready) scroll xyz onto the (u,v) grid, tear-mask handle artifacts. Returns the segment dir."""
    from .flatten import read_off_segment
    Vc, F = read_ply(moulded_ply)
    V0, _ = read_ply(ready_ply)
    n_orig = _n_orig(capverts)
    if len(Vc) != len(V0):
        raise SystemExit(f"[readoff] vertex-count mismatch moulded {len(Vc)} vs ready {len(V0)} (not the same mesh)")
    return read_off_segment(Vc, V0, F, n_orig, out_dir, name, coord_space=coord_space,
                            jump_factor=jump_factor, voxel_um=voxel_um, log=log)


def thermoform(npz, level, out_dir, name, *, coord_space=COORD_SPACE, keep=None, target_faces=400000,
               carve_eps=30.0, device="cuda", jump_factor=8.0, anim=False,
               inflate_overrides=None, mould_overrides=None, log=_log):
    """The whole pipeline from the field to a VC3D tifxyz segment. Intermediate PLYs go in a temp dir unless
    ``keep`` (a dir) is given. ``anim`` writes an inflate + a mould mp4 into ``out_dir``. Returns the segment dir."""
    import tempfile
    import shutil
    work = keep or tempfile.mkdtemp(prefix="thermoform_")
    os.makedirs(work, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    voxel_um = voxel_um_from_npz(npz)                             # L0 um/voxel from the field (8.64 for our scans)
    t0 = time.time()
    try:
        ready = os.path.join(work, "ready.ply")
        mesh_step(npz, level, ready, target_faces=target_faces, carve_eps=carve_eps, log=log)
        ready_cap = ready.replace(".ply", "_capverts.npy")
        inflated = os.path.join(work, "inflated.ply")
        inflate_step(ready, inflated, capverts=ready_cap, device=device, log=log,
                     anim=(os.path.join(out_dir, name + "_inflate.mp4") if anim else None),
                     capture_every=(25 if anim else 0), overrides=inflate_overrides)
        moulded = os.path.join(work, "moulded.ply")
        mould_step(inflated, moulded, capverts=inflated.replace(".ply", "_capverts.npy"), device=device, log=log,
                   anim=(os.path.join(out_dir, name + "_mould.mp4") if anim else None),
                   capture_every=(25 if anim else 0), overrides=mould_overrides)
        seg = readoff_step(moulded, ready, ready_cap, out_dir, name, coord_space=coord_space,
                           jump_factor=jump_factor, voxel_um=voxel_um, log=log)
        log(f"[thermoform] DONE -> {seg} in {time.time() - t0:.0f}s"
            f"{'' if keep else ' (intermediates discarded; --keep to retain)'}")
        return seg
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
