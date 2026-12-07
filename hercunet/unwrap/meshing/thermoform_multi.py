"""Multi-wrap (nested) thermoforming driver: extract several ADJACENT winding levels from one field, preprocess
each INDEPENDENTLY (with the self-intersection 'lift' pre-step), then CO-INFLATE them coupled by inter-mesh
springs (:mod:`hercunet.unwrap.meshing.inflate_multi`).

Phase 1 only (field -> co-inflated balloons + translucent viz). The per-mesh mould + tifxyz read-off come later.

Usage (two stages, so the extracted meshes can be inspected / reused):
    # extract + preprocess levels 7,8,9 into a work dir:
    python -m hercunet.unwrap.meshing.thermoform_multi FIELD.npz --levels 7 8 9 --work WORKDIR --mesh-only
    # co-inflate them (reuse the ready plys) + render:
    python -m hercunet.unwrap.meshing.thermoform_multi FIELD.npz --levels 7 8 9 --work WORKDIR --skip-mesh \
        --out OUT/inflated.ply --anim OUT/coinflate.mp4 --capture-every 25
Or in one go (omit --mesh-only / --skip-mesh)."""
import os
import time

import numpy as np

from .handle_removal import read_ply
from .thermoform import mesh_step, INFLATE_DEFAULTS, MOULD_DEFAULTS, voxel_um_from_npz
from .inflate_multi import run_multi, run_multi_mould, run_multi_inflate_mould


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _parse_levels(items):
    """--levels (FLOATS allowed): an explicit list ('7 8 9' / '3.2 4.1') OR a 'min:step:max' (or 'min:max', step=1)
    range. The range starts at min and INCLUDES the first item that crosses max -- e.g. '3.2:7.5' ->
    [3.2,4.2,5.2,6.2,7.2,8.2] (8.2 is the crossing level). Warns if that crossing level exceeds the given max."""
    if len(items) == 1 and ":" in str(items[0]):
        p = [float(x) for x in str(items[0]).split(":")]
        lo, step, hi = (p[0], 1.0, p[1]) if len(p) == 2 else (p[0], p[1], p[2])
        if step <= 0:
            raise SystemExit(f"--levels step must be > 0 (got {step})")
        levels, v = [], lo
        while v < hi - 1e-9:
            levels.append(round(v, 6)); v += step
        levels.append(round(v, 6))                              # the first item that crosses (>=) max
        if levels[-1] > hi + 1e-9:
            _log(f"[levels] WARNING: range '{items[0]}' captures {levels[-1]:g} > given max {hi:g} (crossing level)")
        return levels
    return [float(x) for x in items]


def _preprocess_worker(args):
    """Worker: preprocess ONE raw world mesh (largest -> carve genus-0 -> decimate -> self-int lift -> cap) and
    write its ready PLY. Runs in its own process so the per-level carve (the slow, single-threaded bottleneck)
    goes in parallel. Identical result to the sequential path -- the levels are fully independent."""
    lv, V, F, target_faces, carve_eps, ready = args
    import numpy as _np
    from .preprocess import preprocess
    from . import marching_cubes as _mc

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}][L{lv:g}] {m}", flush=True)
    t = time.time()
    V2, F2, n_orig = preprocess(V, F, target_faces=target_faces, carve_eps=carve_eps,
                                remove_self_intersections=True, log=log)
    _mc.write_ply(ready, V2, F2)
    _np.save(ready.replace(".ply", "_capverts.npy"), _np.arange(len(V2)) >= n_orig)
    log(f"wrote {ready} ({len(V2):,}v, n_orig={n_orig:,}, {len(V2)-n_orig} caps) in {time.time()-t:.0f}s")
    return (lv, ready, len(V2), n_orig)


def multi_mesh(npz, levels, work_dir, *, target_faces=300000, carve_eps=30.0, workers=None, log=_log):
    """Extract + preprocess each level INDEPENDENTLY, PARALLELISED losslessly: the field is loaded ONCE and each
    level's (fast) marching cubes is run in the parent reusing it; then the slow ``carve->decimate->self-int->cap``
    preprocess of every level runs CONCURRENTLY in worker processes (the carve is the single-threaded bottleneck,
    and the levels are independent, so this is a clean ~Nx speedup with identical output). Writes
    ``work_dir/ready_L{level}.ply`` (+ capverts). Returns [(ready_ply, capverts_npy), ...] in radial order."""
    import gc
    import multiprocessing as mp
    from . import marching_cubes as mc
    os.makedirs(work_dir, exist_ok=True)
    # 1) load the field ONCE, marching-cubes every level (fast; reuses the one in-memory field)
    d = np.load(npz)
    theta = np.asarray(d["theta_cart"], np.float32)
    s = 1 << int(d["level"]); z0 = int(d["z0_l0"])
    finite = np.isfinite(theta)
    raws = []
    for lv in levels:
        t = time.time()
        lv = float(lv)
        vg, faces = mc.extract_level(theta, finite, lv)            # float iso-level supported (skimage marching_cubes)
        if len(vg) == 0:
            raise SystemExit(f"[multi] theta={lv:g} not crossed in the field")
        V = mc.grid_to_world(vg, s, z0, 0)
        F = mc.orient_toward_increasing_field(V, faces, theta, vg, log=log)
        raws.append((lv, V, F))
        log(f"[multi] MC level {lv:g}: {len(V):,}v {len(F):,}f in {time.time()-t:.0f}s")
    del theta, finite, d                                     # free ~2 GB before the parallel carves
    gc.collect()
    # 2) preprocess every level in parallel (carve is the slow part; levels independent -> lossless concurrency)
    W = min(workers or len(levels), len(levels))
    args = [(lv, V, F, target_faces, carve_eps, os.path.join(work_dir, f"ready_L{lv:g}.ply")) for (lv, V, F) in raws]
    log(f"[multi] preprocessing {len(args)} levels in {W} parallel workers (carve+decimate+self-int+cap)")
    if W == 1:
        [_preprocess_worker(a) for a in args]
    else:
        with mp.get_context("spawn").Pool(W) as pool:
            pool.map(_preprocess_worker, args)                # returns in args order; results used only for logging
    return [(os.path.join(work_dir, f"ready_L{lv:g}.ply"),
             os.path.join(work_dir, f"ready_L{lv:g}_capverts.npy")) for lv in levels]


def _load(ready, capv):
    V, F = read_ply(ready)
    m = np.load(capv)
    n = int(np.argmax(m)) if m.any() else len(m)
    return (V, F, n)


def multi_inflate(ready_list, out, *, anim=None, capture_every=0, keep_traj=None, device="cuda",
                  steps=5000, ramp=500, voxel_um=8.64, overrides=None, log=_log):
    """Co-inflate the preprocessed ready meshes (radial order). ``overrides`` -> MultiInflator kwargs (pressure,
    inter_frac, inter_compliance, inter_tension_compliance, ...)."""
    meshes = [_load(r, c) for (r, c) in ready_list]
    log(f"co-inflating {len(meshes)} nested wraps: verts {[len(V) for (V, F, n) in meshes]}")
    return run_multi(meshes, steps=steps, ramp=ramp, out=out, anim=anim, capture_every=capture_every,
                     keep_traj=keep_traj, device=device, voxel_um=voxel_um, log=log, **(overrides or {}))


# MultiInflator kwargs taken from the settled single-wrap mould recipe (MOULD_DEFAULTS), minus the loop controls
# (steps/ramp, passed separately). No support strings (support_cylinder=0) and no axial-stretch -- mould only.
_MOULD_KW = ("pressure", "substeps", "edge_compliance", "edge_compliance_power", "cap_compliance", "damping",
             "contact", "contact_dist", "contact_refresh", "contact_start", "contact_ramp", "iters", "dt",
             "mould", "mould_scale", "mould_wall", "mould_start", "mould_ramp", "mould_friction", "plastic",
             "axial_stretch", "support_cylinder")


def multi_mould(mould_in, out, *, anim=None, capture_every=0, keep_traj=None, device="cuda",
                voxel_um=8.64, overrides=None, log=_log):
    """Co-mould the per-mesh INFLATED (de-folded) wraps (e.g. coinflate789_m{0,1,2}.ply) onto CONCENTRIC cylinders.
    ``mould_in`` = list of inflated PLYs in radial order; each PLY's ``_capverts.npy`` sibling sets n_orig."""
    ready_list = [(p, p.replace(".ply", "_capverts.npy")) for p in mould_in]
    meshes = [_load(r, c) for (r, c) in ready_list]
    log(f"co-moulding {len(meshes)} de-folded wraps onto concentric cylinders: "
        f"verts {[len(V) for (V, F, n) in meshes]}")
    rec = {k: MOULD_DEFAULTS[k] for k in _MOULD_KW if k in MOULD_DEFAULTS}
    rec.update(overrides or {})                                   # inter-spring kwargs fall through to defaults
    return run_multi_mould(meshes, steps=MOULD_DEFAULTS["steps"], ramp=MOULD_DEFAULTS["ramp"], out=out, anim=anim,
                           capture_every=capture_every, keep_traj=keep_traj, device=device, voxel_um=voxel_um,
                           log=log, **rec)


def multi_inflate_mould(ready_list, out, *, anim=None, capture_every=0, keep_traj=None, device="cuda",
                        voxel_um=8.64, inter_max_um=1000.0, local_radius_pow=0.0, local_radius_cap=8.0,
                        cylinder_from_local_median=False, cylinder_blend=True, cylinder_blend_s0=0.45,
                        cylinder_blend_s1=0.70, cylinder_blend_g=1.0, inflate_overrides=None, log=_log):
    """ONE continuous co-inflation -> co-mould of the preprocessed nested wraps (new concentric P90 cylinders, axis
    LOCKED across both phases), captured in a shared world frame and rendered as a SINGLE continuous video. Each
    phase keeps its exact settled standalone recipe (INFLATE_DEFAULTS / MOULD_DEFAULTS); only the cylinder radii +
    shared axis are the new computation."""
    meshes = [_load(r, c) for (r, c) in ready_list]
    log(f"continuous inflate+mould of {len(meshes)} nested wraps: verts {[len(V) for (V, F, n) in meshes]}")
    ov = dict(inflate_overrides or {})                                           # steps/ramp are run-length, not physics:
    inflate_steps = int(ov.pop("steps", INFLATE_DEFAULTS["steps"]))              # pop them out of the physics kwargs so
    inflate_ramp = int(ov.pop("ramp", INFLATE_DEFAULTS["ramp"]))                 # the settled recipe is otherwise untouched
    inflate_kw = dict(pressure=0.5, inter_frac=0.10, inter_tension_compliance=3e-2)
    inflate_kw.update(ov)
    mould_kw = {k: MOULD_DEFAULTS[k] for k in _MOULD_KW if k in MOULD_DEFAULTS}   # inter-spring kwargs fall to defaults
    if inflate_steps != INFLATE_DEFAULTS["steps"] or inflate_ramp != INFLATE_DEFAULTS["ramp"]:
        log(f"[inflate] step override: {inflate_steps} steps (ramp {inflate_ramp}) vs recipe "
            f"{INFLATE_DEFAULTS['steps']}/{INFLATE_DEFAULTS['ramp']}")
    return run_multi_inflate_mould(meshes, out=out, anim=anim, capture_every=capture_every, keep_traj=keep_traj,
                                   device=device, voxel_um=voxel_um, inter_max_um=inter_max_um,
                                   local_radius_pow=local_radius_pow, local_radius_cap=local_radius_cap,
                                   cylinder_from_local_median=cylinder_from_local_median,
                                   cylinder_blend=cylinder_blend, cylinder_blend_s0=cylinder_blend_s0,
                                   cylinder_blend_s1=cylinder_blend_s1, cylinder_blend_g=cylinder_blend_g, log=log,
                                   inflate_kw=inflate_kw, mould_kw=mould_kw,
                                   inflate_steps=inflate_steps, inflate_ramp=inflate_ramp,
                                   mould_steps=MOULD_DEFAULTS["steps"], mould_ramp=MOULD_DEFAULTS["ramp"])


def multi_pipeline(npz, levels, work, out, *, spiral=None, cw=True, workers=None, target_faces=300000,
                   carve_eps=30.0, skip_mesh=False, anim=False, capture_every=25,
                   coord_space="PHerc1447/20250521151220@L0", jump_factor=8.0, device="cuda",
                   name=None, inflate_overrides=None, inpaint=True, voxel_um=None, inter_max_um=1000.0,
                   local_radius_pow=0.0, local_radius_cap=8.0, cylinder_from_local_median=False,
                   cylinder_blend=True, cylinder_blend_s0=0.45, cylinder_blend_s1=0.70, cylinder_blend_g=1.0,
                   log=_log):
    """FULL multi-balloon thermoforming pipeline: field .npz -> extract+preprocess N winding levels -> co-inflate
    then co-mould all wraps together (ONE continuous run + video) -> read-off to VC3D tifxyz. With ``spiral`` (float
    windings per level-set) it interpolates ONE whole-scroll spiral across the wraps; without it, one cylinder
    segment per wrap. ``work`` holds the ready + moulded PLYs and the video; ``out`` holds the tifxyz segment(s).
    Returns the segment dir (spiral) or list of dirs (per-wrap)."""
    from .flatten import read_off_from_plys
    os.makedirs(work, exist_ok=True); os.makedirs(out, exist_ok=True)
    voxel_um = voxel_um if voxel_um is not None else voxel_um_from_npz(npz)   # override, else field npz, else 8.64
    if skip_mesh:
        ready = [(os.path.join(work, f"ready_L{lv:g}.ply"), os.path.join(work, f"ready_L{lv:g}_capverts.npy"))
                 for lv in levels]
    else:
        ready = multi_mesh(npz, levels, work, target_faces=target_faces, carve_eps=carve_eps, workers=workers, log=log)
    mould_base = os.path.join(work, "thermoform")                       # moulded PLYs + video live in --work
    multi_inflate_mould(ready, mould_base + ".ply", anim=(mould_base + ".mp4") if anim else None,
                        capture_every=capture_every, device=device, voxel_um=voxel_um, inter_max_um=inter_max_um,
                        local_radius_pow=local_radius_pow, local_radius_cap=local_radius_cap,
                        cylinder_from_local_median=cylinder_from_local_median,
                        cylinder_blend=cylinder_blend, cylinder_blend_s0=cylinder_blend_s0,
                        cylinder_blend_s1=cylinder_blend_s1, cylinder_blend_g=cylinder_blend_g,
                        inflate_overrides=inflate_overrides, log=log)
    moulded = [f"{mould_base}_m{i}.ply" for i in range(len(levels))]    # written by run_multi_inflate_mould
    orig = [r for r, _ in ready]; capv = [c for _, c in ready]
    nm = name or (f"spiral_L{levels[0]}-{levels[-1]}" if spiral is not None else None)
    seg = read_off_from_plys(moulded, orig, capv, out, nm, spiral=spiral, cw=cw,
                             coord_space=coord_space, jump_factor=jump_factor, voxel_um=voxel_um,
                             inpaint=inpaint, log=log)
    log(f"[thermoform] DONE -> {seg}")
    if spiral is not None:
        vol = coord_space.split("/")[1].split("@")[0]
        log(f"[thermoform] to view in VC3D, ingest BOUND:  vc_object_ingest --db <store>.vcobj --author $USER "
            f"--surface {seg} --coordinates {vol} 1 --tag thermoform-spiral")
    return seg


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Co-inflate nested winding-level wraps from a field (phase 1).")
    ap.add_argument("npz", help="winding field .npz (masked)")
    ap.add_argument("--levels", nargs="+", default=["7", "8", "9"],
                    help="winding levels inner->outer: explicit list (7 8 9) OR a 'min:step:max' range (7:1:13)")
    ap.add_argument("--work", required=True, help="dir for the per-level ready PLYs")
    ap.add_argument("--target-faces", type=int, default=300000, help="decimation target per mesh (3 on an 8 GB card)")
    ap.add_argument("--carve-eps", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel extraction carves (default = #levels; CAP for many levels -- each carve is RAM-heavy)")
    ap.add_argument("--mesh-only", action="store_true", help="only extract + preprocess (then stop)")
    ap.add_argument("--skip-mesh", action="store_true", help="reuse existing ready PLYs in --work (skip extraction)")
    ap.add_argument("--out", help="output inflated PLY base (writes <base>_m{idx}.ply per mesh)")
    ap.add_argument("--anim", help="output mp4 (translucent multi-colour)")
    ap.add_argument("--capture-every", type=int, default=25)
    ap.add_argument("--keep-traj", default=None)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--ramp", type=int, default=500)
    ap.add_argument("--pressure", type=float, default=0.5)
    ap.add_argument("--inter-frac", type=float, default=0.10)
    ap.add_argument("--inter-compliance", type=float, default=None)
    ap.add_argument("--inter-tension-compliance", type=float, default=3e-2)
    ap.add_argument("--inter-max-um", type=float, default=1000.0, dest="inter_max_um",
                    help="drop inter-mesh springs whose nearest neighbour is further than this (um); default 1mm")
    # CONTINUOUS mode: co-inflate THEN co-mould the preprocessed wraps in one go -> a single continuous video
    ap.add_argument("--inflate-mould", action="store_true",
                    help="co-inflate THEN co-mould the preprocessed wraps in ONE continuous run -> one video")
    ap.add_argument("--spiral", type=float, default=None,
                    help="with --inflate-mould: after the mould, read off ONE whole-scroll spiral tifxyz "
                         "(windings per level-set, float, e.g. 2.0) -> full field->spiral pipeline")
    ap.add_argument("--ccw", action="store_true", help="spiral counter-clockwise (default clockwise, the real scroll sense)")
    ap.add_argument("--cylinder-local-median", action="store_true", dest="cylinder_from_local_median",
                    help="force PURE median-local cylinder sizing (overrides the default blend)")
    ap.add_argument("--no-cylinder-blend", action="store_false", dest="cylinder_blend",
                    help="disable the default solidity blend -> plain P90 envelope cylinders")
    ap.add_argument("--cylinder-blend-s0", type=float, default=0.45, dest="cylinder_blend_s0")
    ap.add_argument("--cylinder-blend-s1", type=float, default=0.70, dest="cylinder_blend_s1")
    ap.add_argument("--cylinder-blend-g", type=float, default=1.0, dest="cylinder_blend_g")
    ap.add_argument("--no-inpaint", dest="inpaint", action="store_false",
                    help="skip the read-off hole in-paint (the cleaned <name> segment is still written)")
    # CO-MOULD mode: mould pre-inflated per-mesh wraps onto concentric cylinders (skips extraction + inflation)
    ap.add_argument("--mould", action="store_true",
                    help="CO-MOULD the inflated wraps (--mould-in) onto concentric cylinders (one coherent stack)")
    ap.add_argument("--mould-in", nargs="+", default=None,
                    help="inflated per-mesh PLYs to mould, radial order (e.g. coinflate789_m0.ply m1 m2)")
    ap.add_argument("--mould-scale", type=float, default=None, help="override mould radius scale (default 1.0)")
    ap.add_argument("--axial-pressure-floor", type=float, default=None,
                    help="mould: cosine ramp-down the AXIAL pressure component 1.0->floor over the run (e.g. 0.0 = "
                         "axial push fully off by the end; default off/1.0). Radial push onto the wall is kept.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--voxel-um", type=float, default=None, dest="voxel_um",
                    help="L0 um per voxel of the source scan (default: read from the field npz's voxel_um key, "
                         "else 8.64 = PHerc1447/0175A). Sets every mm/um readout + the mould min-gap floor.")
    # re-render from a kept trajectory (no sim): --anim is the output mp4
    ap.add_argument("--rerender-traj", default=None, help="skip sim; re-render an mp4 from this --keep-traj dir")
    ap.add_argument("--rerender-mode", choices=["combined", "grid"], default="combined",
                    help="combined = all wraps alpha-blended (default render); grid = one row per wrap (experiment)")
    ap.add_argument("--side-views", type=int, default=3, help="number of side-on views (equal rotations)")
    ap.add_argument("--opacity", type=float, default=0.45)
    ap.add_argument("--fps", type=int, default=14)
    a = ap.parse_args()
    levels = _parse_levels(a.levels)

    if a.rerender_traj:
        from .inflate_multi import rerender
        ready = [os.path.join(a.work, f"ready_L{lv:g}.ply") for lv in levels]
        rerender(a.rerender_traj, ready, a.anim, mode=a.rerender_mode, nviews=a.side_views,
                 opacity=a.opacity, fps=a.fps, capture_every=a.capture_every, labels=[f"L{lv:g}" for lv in levels])
        return

    if a.inflate_mould:                                            # full pipeline (also exposed as `hercunwrap thermoform`)
        multi_pipeline(a.npz, levels, a.work, a.out or a.work, spiral=a.spiral, cw=not a.ccw, workers=a.workers,
                       target_faces=a.target_faces, carve_eps=a.carve_eps, skip_mesh=a.skip_mesh,
                       anim=bool(a.anim), capture_every=a.capture_every, device=a.device,
                       inpaint=a.inpaint, voxel_um=a.voxel_um, inter_max_um=a.inter_max_um,
                       cylinder_from_local_median=a.cylinder_from_local_median, cylinder_blend=a.cylinder_blend,
                       cylinder_blend_s0=a.cylinder_blend_s0, cylinder_blend_s1=a.cylinder_blend_s1,
                       cylinder_blend_g=a.cylinder_blend_g,
                       inflate_overrides=dict(pressure=a.pressure, inter_frac=a.inter_frac,
                                              inter_compliance=a.inter_compliance,
                                              inter_tension_compliance=a.inter_tension_compliance))
        return

    if a.mould:
        if not a.mould_in:
            ap.error("--mould needs --mould-in PLY... (the inflated per-mesh wraps, radial order)")
        ov = {} if a.mould_scale is None else dict(mould_scale=a.mould_scale)
        if a.axial_pressure_floor is not None:
            ov["axial_pressure_floor"] = a.axial_pressure_floor
        multi_mould(a.mould_in, a.out, anim=a.anim, capture_every=a.capture_every, keep_traj=a.keep_traj,
                    device=a.device, voxel_um=(a.voxel_um if a.voxel_um is not None else 8.64), overrides=ov)
        return

    if a.skip_mesh:
        ready = [(os.path.join(a.work, f"ready_L{lv:g}.ply"),
                  os.path.join(a.work, f"ready_L{lv:g}_capverts.npy")) for lv in levels]
    else:
        ready = multi_mesh(a.npz, levels, a.work, target_faces=a.target_faces, carve_eps=a.carve_eps, workers=a.workers)
    if a.mesh_only:
        _log(f"[mesh-only] done: {[r for r, _ in ready]}")
        return
    ov = dict(pressure=a.pressure, inter_frac=a.inter_frac,
              inter_compliance=a.inter_compliance, inter_tension_compliance=a.inter_tension_compliance)
    vum = a.voxel_um if a.voxel_um is not None else voxel_um_from_npz(a.npz)
    multi_inflate(ready, a.out, anim=a.anim, capture_every=a.capture_every, keep_traj=a.keep_traj,
                  device=a.device, steps=a.steps, ramp=a.ramp, voxel_um=vum, overrides=ov)


if __name__ == "__main__":
    main()
