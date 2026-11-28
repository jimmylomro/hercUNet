"""Co-inflation of several NESTED winding-level wraps (multi-balloon thermoforming, phase 1).

The single-wrap balloon (:mod:`hercunet.unwrap.meshing.inflate`) de-folds ONE sheet in isolation, so it has no
knowledge of its neighbours: caps/hole-edges drive most of the strain and a free outer winding can billow into
space a neighbour really occupies. The scroll is nested concentric layers. Here we take several ADJACENT wraps
(e.g. theta = 7, 8, 9), each already preprocessed to a genus-~0 watertight balloon, and inflate them TOGETHER in
one shared frame, coupled by INTER-MESH springs so each balloon is kept in check by the ones on either side.

What is shared with the single solver (reused, same physics):
  - per-face pressure p*A*n (outward), area-weighted mass, bilateral XPBD distance-constraint edges,
  - IPC self-contact (facing-wall repulsion) -- here restricted to WITHIN a mesh,
  - a per-mesh support/harness cylinder (leash ~support_frac of its molecules), a distributed axial-stretch spring,
  - the per-step diffeomorphism watchdog (fraction of real sheet faces that flipped).

What is NEW here:
  - ONE shared normalisation frame for all meshes (so they stay correctly nested; the single solver normalises
    each mesh by its own centre/scale, which would destroy the nesting).
  - INTER-MESH springs: a 10% uniform-random sample of each SANDWICHED mesh's sheet nodes, each tied to the
    nearest sheet molecule on EACH adjacent neighbour (same point -> both sides). They are just extra rows in the
    edge-constraint solve, so they "behave exactly like the within-mesh springs" (bilateral: both a tension and a
    compression penalty -- the compression side is what stops the balloons interpenetrating). With three meshes
    (7,8,9) only the middle (8) is sandwiched, so only 8 emits springs, to 7 and to 9; there is NO direct 7<->9.
  - a translucent multi-colour render so the inner layers are visible through the outer ones.

The single-wrap path in inflate.py is left byte-untouched (the validated recipe / THERMOFORM_LOG.md defaults).
"""
import os
import time

import numpy as np
import torch

from .handle_removal import read_ply, write_ply, genus_stats, _vertex_normals
from .inflate import build_edges, vertex_areas, _vtk_faces, _VIEWS


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ANSI colour palette (repo convention, cf. hercuvit/train/trainer.py): colour log groups by MEANING so a
# glance at the stream reads -- white=progress/timing, magenta=stretch, yellow=inter-springs, green/red=diffeo.
_C = dict(tot="\033[1;97m", prog="\033[36m", stretch="\033[35m", inter="\033[33m",
          ok="\033[32m", warn="\033[33m", bad="\033[31m", dim="\033[2m", r="\033[0m")


def _fmt_hms(sec):
    sec = int(max(sec, 0)); h, rem = divmod(sec, 3600); m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _progress_line(label, s, total, rate, d, ncontact):
    """Unified per-report progress line -- SAME format + ordering for inflation AND mould (the only per-phase
    difference is ``label`` and the mould-only fill block, which appears when diagnostics carry it): step/total, %,
    rate + ETA, mean speed, ipc count, elastic[p50/p99], inter[min/p50/max], (fill meanR/R pl), axial, diffeo."""
    eta = _fmt_hms((total - s) / max(rate, 1e-9))
    dp = d['pct_diffeo']
    dc = _C['ok'] if dp >= 99.99 else (_C['warn'] if dp >= 99.9 else _C['bad'])
    imax = d.get('inter_max', float('nan'))
    ic = _C['bad'] if imax > 50 else (_C['warn'] if imax > 5 else _C['inter'])
    fill = (f"{_C['prog']}fill={d.get('fill_frac', 0):.2f} meanR/R={d.get('meanr_over_R', 0):.2f} "
            f"pl={d.get('plastic_p50', 1):.2f} κax={d.get('axial_p', 1):.2f}{_C['r']} "
            if d.get('fill_frac') is not None else "")
    return (f"{_C['tot']}{label} {s:4d}/{total}{_C['r']} {_C['dim']}{100 * s / total:4.1f}%{_C['r']} "
            f"{_C['prog']}{rate:5.1f}st/s ETA {eta}{_C['r']}  speed={d['mean_speed']:.2e} "
            f"ipc={ncontact}  "
            f"{_C['stretch']}elastic[p50/p99]={d['stretch_p50']:.3f}/{d['stretch_p99']:.3f}{_C['r']} "
            f"{ic}inter[min/p50/max]={d.get('inter_min', float('nan')):.2f}/"
            f"{d.get('inter_p50', float('nan')):.2f}/{imax:.2f}{_C['r']} {fill}"
            f"axial={d['axial_ext']:.2f} "
            f"{dc}diffeo={dp:.3f}%{_C['r']} (worst {100 * (1 - d['max_flip']):.3f}%, {d['n_sliver']} sl)")


# ---------------------------------------------------------------- inter-mesh springs ----
def build_inter_edges(Xn, mesh_v, sheet_v, inter_frac=0.10, seed=0, inter_max_n=None, inter_max_um=None, log=_log):
    """Inter-mesh coupling springs. Meshes are passed in RADIAL ORDER (inner->outer). Each mesh that has BOTH a
    left and a right neighbour (a *sandwiched* mesh) samples ``inter_frac`` of its OWN sheet molecules UNIFORMLY
    AT RANDOM and, from each sampled point, adds one spring to the nearest sheet molecule on the left neighbour
    AND one to the nearest on the right neighbour. End meshes (only one neighbour) emit nothing. With three meshes
    only the middle is sandwiched -> only it emits (to both ends), so there is no direct inner<->outer spring.

    Each mesh samples INDEPENDENTLY from its own nodes, so where two adjacent sandwiched meshes share an interface
    (e.g. 7<->8 in a 6,7,8,9 stack) both sides contribute their own random springs across it: the two sets land on
    different points and are kept as-is (no de-dup) -- the interface simply ends up ~twice as densely connected as
    a boundary one, which is why ``inter_frac`` is chosen smaller as the stack grows (~5% rather than ~10%). For
    three meshes no interface is shared, so this does not yet arise.

    ``inter_max_n`` (normalised distance; the physical ``inter_max_um`` converted by the caller) DROPS any spring
    whose nearest-neighbour distance exceeds it. This is the fix for **incomplete / patchy fields**: where a wrap's
    neighbour is locally ABSENT (e.g. the field only reaches that winding over part of the scroll), the nearest
    neighbour molecule is off in a DISTANT slab, so an unconditional nearest-pair would tether the sampled point to
    that far molecule and drag the wrap across the gap. A real neighbour is ~one inter-winding spacing away, so a
    physical cap (1 mm default) keeps the genuine links and cuts the cross-region ones; complete windings (uniformly
    small neighbour distances) lose nothing. ``None`` restores the old unconditional pairing.

    Returns a (K,2) int64 array of GLOBAL vertex-index pairs."""
    M = int(mesh_v.max()) + 1
    rng = np.random.default_rng(seed)
    gidx = np.arange(len(Xn))
    sheet_g = [gidx[(mesh_v == m) & sheet_v] for m in range(M)]        # global sheet-vertex ids per mesh
    from scipy.spatial import cKDTree
    trees = [cKDTree(Xn[sheet_g[m]]) for m in range(M)]
    pairs = []
    for m in range(M):
        nbrs = [n for n in (m - 1, m + 1) if 0 <= n < M]
        if len(nbrs) < 2:                                             # not sandwiched -> emits nothing (for now)
            continue
        pool = sheet_g[m]
        k = min(len(pool), max(1, int(round(inter_frac * len(pool)))))
        sample = pool[rng.choice(len(pool), size=k, replace=False)]
        for n in nbrs:
            d, j = trees[n].query(Xn[sample])                        # nearest molecule on neighbour n (+ its distance)
            if inter_max_n is not None:                             # cut cross-region springs: neighbour absent HERE
                keep = d <= float(inter_max_n)
                src, dst, drop = sample[keep], sheet_g[n][j[keep]], int((~keep).sum())
            else:
                src, dst, drop = sample, sheet_g[n][j], 0
            if len(src):
                pairs.append(np.stack([src, dst], axis=1))
            log(f"[inter] mesh {m}->{n}: {len(src)} springs (from {len(pool):,} sheet nodes of mesh {m}"
                + (f"; dropped {drop} with no neighbour within {inter_max_um:g}um" if drop else "") + ")")
    if not pairs:
        return np.empty((0, 2), np.int64)
    return np.concatenate(pairs, 0).astype(np.int64)                 # no de-dup: each sandwiched mesh samples its own


# ---------------------------------------------------------------- the multi-balloon sim -
class MultiInflator:
    """Co-inflate a list of preprocessed (watertight, genus-~0) meshes given in radial order (inner->outer).

    ``meshes`` = list of (V, F, n_orig): V[:n_orig] are the real sheet vertices, the rest are fan-cap fill (as
    produced by preprocess/close_holes). All recipe kwargs mirror the single inflator's INFLATE_DEFAULTS."""

    def __init__(self, meshes, device="cuda",
                 pressure=0.5, edge_compliance=1e-3, cap_compliance=5e-3, inter_compliance=None,
                 inter_tension_compliance=3e-2, inter_frac=0.10, inter_max_um=1000.0,
                 damping=0.985, dt=0.02, substeps=4, iters=24, sor=1.0,
                 axial_stretch=0.3, support_cylinder=1.0, support_frac=0.02, support_slack=1.0,
                 contact=1.0, contact_dist=1.0, contact_refresh=40, contact_dot=-0.5,
                 contact_start=1800, contact_ramp=600, cap_pressure=1.0, seed=0,
                 edge_compliance_power=0.0, mould=0.0, mould_scale=1.0, mould_wall=0.12,
                 mould_start=100, mould_ramp=100, mould_friction=0.0, plastic=0.0, axial_pressure_floor=1.0,
                 radius_pct=0.90, min_gap_um=10.0, voxel_um=8.64, local_radius_pow=0.0, local_radius_cap=8.0,
                 cylinder_from_local_median=False, cylinder_blend=True, cylinder_blend_s0=0.45,
                 cylinder_blend_s1=0.70, cylinder_blend_g=1.0, locked_axis_centre_world=None, log=_log):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.log = log
        self.voxel_um = float(voxel_um)                           # L0 um per world voxel (8.64 = PHerc1447/0175A scans)
        self.mm_per_vox = self.voxel_um * 1e-3                    # world voxels -> mm; drives every physical scaling below
        M = len(meshes)
        self.M = M
        # ---- stack all meshes into one system in ONE shared normalisation frame --------------------------
        Vs = [np.asarray(V, float) for (V, F, n) in meshes]
        Fs = [np.asarray(F, np.int64) for (V, F, n) in meshes]
        n_orig = [int(n) for (V, F, n) in meshes]
        offs = np.cumsum([0] + [len(V) for V in Vs])                  # vertex offset per mesh
        Vall = np.vstack(Vs)
        self.center = Vall.mean(0)
        self.sim_scale = max(float((Vall.max(0) - Vall.min(0)).max()) / 6.0, 1e-9)
        Vn = (Vall - self.center) / self.sim_scale                    # shared frame -> nesting preserved
        mesh_v = np.concatenate([np.full(len(Vs[m]), m, np.int64) for m in range(M)])
        sheet_v = np.concatenate([np.arange(len(Vs[m])) < n_orig[m] for m in range(M)])
        Fcat = np.vstack([Fs[m] + offs[m] for m in range(M)])
        face_mesh = np.concatenate([np.full(len(Fs[m]), m, np.int64) for m in range(M)])
        cap_face = ~sheet_v[Fcat].all(1)                              # a face touching any cap vertex
        self.Ntot, self.Ftot = len(Vn), len(Fcat)
        self.Fnp = Fcat
        self.F = torch.as_tensor(Fcat, dtype=torch.long, device=self.dev)
        self.mesh_v = torch.as_tensor(mesh_v, dtype=torch.long, device=self.dev)
        self.mesh_v_np = mesh_v
        self.sheet_v_np = sheet_v
        self.sheet_v = torch.as_tensor(sheet_v, device=self.dev)
        self.cap_face = torch.as_tensor(cap_face, device=self.dev)
        self.face_mesh = torch.as_tensor(face_mesh, dtype=torch.long, device=self.dev)
        # per-face pressure multiplier (push caps harder, like the single solver)
        self.face_pscale = torch.ones(self.Ftot, device=self.dev)
        self.face_pscale[self.cap_face] = float(cap_pressure)
        # ---- edges: within-mesh (per block) + inter-mesh springs ----------------------------------------
        E_intra = np.vstack([build_edges(Fs[m]) + offs[m] for m in range(M)])
        cap_edge_intra = ~sheet_v[E_intra].all(1)
        inter_max_n = (float(inter_max_um) * 1e-3) / (self.sim_scale * self.mm_per_vox) if inter_max_um else None
        E_inter = build_inter_edges(Vn, mesh_v, sheet_v, inter_frac=inter_frac, seed=seed,
                                    inter_max_n=inter_max_n, inter_max_um=inter_max_um, log=log)
        self.n_intra, self.n_inter = len(E_intra), len(E_inter)
        E = np.vstack([E_intra, E_inter]) if len(E_inter) else E_intra
        self.E = torch.as_tensor(E, dtype=torch.long, device=self.dev)
        is_inter = np.concatenate([np.zeros(len(E_intra), bool), np.ones(len(E_inter), bool)])
        self.is_inter = torch.as_tensor(is_inter, device=self.dev)
        # ---- state -------------------------------------------------------------------------------------
        va, _ = vertex_areas(Vn, Fcat)
        self.X0 = torch.as_tensor(Vn, dtype=torch.float32, device=self.dev)
        self.X = self.X0.clone()
        self.Xprev = self.X.clone()
        self.vel = torch.zeros_like(self.X)
        mbar = float(va[va > 0].mean())
        self.mbar = mbar
        m = torch.as_tensor(np.maximum(va, 1e-6 * mbar), dtype=torch.float32, device=self.dev)
        self.winv = 1.0 / m
        d0 = self.X0[self.E[:, 0]] - self.X0[self.E[:, 1]]
        self.L0 = torch.linalg.norm(d0, dim=1).clamp_min(1e-12)
        self.com0 = self.X0.mean(0, keepdim=True)
        self.L0_mean_intra = float(self.L0[:self.n_intra].mean().item())
        self.max_move = 3.0 * self.L0_mean_intra
        # per-edge compliance: sheet / cap (intra) + inter. inter defaults to the sheet value ("exactly like
        # the within-mesh springs"); a separate inter_compliance lets us stiffen/soften them later.
        base = float(edge_compliance)
        self.sup_alpha = base                                         # leashes share the membrane edge stiffness
        # COMPRESSION-side compliance (also the value used for every intra edge, symmetrically). Rest length is
        # the INITIAL gap for every edge, so all springs are at zero force at t=0 (their resting position).
        alpha = np.full(len(E), base)
        alpha[:self.n_intra][cap_edge_intra] = float(cap_compliance) if cap_compliance is not None else base
        if len(E_inter):
            alpha[self.n_intra:] = base if inter_compliance is None else float(inter_compliance)
        self.alpha_e = torch.as_tensor(alpha, dtype=torch.float32, device=self.dev)
        # TENSION-side compliance. Intra edges stay symmetric (same as compression). INTER edges are made much
        # SOFTER in tension so a neighbour that inflates faster than the middle is not sucked back toward it --
        # the inter-springs' real job is to stop the balloons INTERPENETRATING (compression, kept stiff), not to
        # hold them at a fixed separation. A gentle tension pull still keeps them loosely connected.
        alpha_t = alpha.copy()
        if len(E_inter):
            alpha_t[self.n_intra:] = base if inter_tension_compliance is None else float(inter_tension_compliance)
        self.alpha_tension = torch.as_tensor(alpha_t, dtype=torch.float32, device=self.dev)
        # per-edge CAP mask (intra cap edges; inter-springs are sheet-to-sheet so False) + ORIGINAL rest lengths
        # (for the plastic-strain radius ceiling). Both needed by the co-mould stage; harmless for inflation.
        cap_edge_all = np.concatenate([cap_edge_intra, np.zeros(self.n_inter, bool)])
        self.cap_edge = torch.as_tensor(cap_edge_all, device=self.dev)
        self.L0_orig = self.L0.clone()
        # NON-LINEAR edge-compliance length scaling (the mould recipe uses power -1 to FREE short edges so the
        # sheet flows onto the wall with uniform strain, cf. inflate._set_edge_compliance). SHEET INTRA edges only
        # (caps keep cap_compliance; inter-springs keep their coupling value). Applied to both compliance sides.
        self.edge_compliance_power = float(edge_compliance_power)
        if self.edge_compliance_power != 0.0:
            sheet_intra_np = np.concatenate([~cap_edge_intra, np.zeros(self.n_inter, bool)])
            sheet_intra = torch.as_tensor(sheet_intra_np, device=self.dev)
            ref = self.L0[sheet_intra].median() if bool(sheet_intra.any()) else self.L0.median()
            sc = (self.L0 / ref.clamp_min(1e-12)).clamp(0.1, 10.0) ** self.edge_compliance_power
            self.alpha_e = torch.where(sheet_intra, self.alpha_e * sc, self.alpha_e)
            self.alpha_tension = torch.where(sheet_intra, self.alpha_tension * sc, self.alpha_tension)
        # Jacobi averaging denominator: incident edge count per vertex (incl. inter edges)
        cnt = torch.zeros(self.Ntot, device=self.dev)
        cnt.scatter_add_(0, self.E[:, 0], torch.ones(len(E), device=self.dev))
        cnt.scatter_add_(0, self.E[:, 1], torch.ones(len(E), device=self.dev))
        self.ecount = cnt.clamp_min(1.0)
        # ---- params -----------------------------------------------------------------------------------
        self.pressure = float(pressure)
        self.damping = float(damping)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.iters = int(iters)
        self.sor = float(sor)
        self.contact_k = float(contact)
        self.contact_cur = 0.0
        self.d_hat = float(contact_dist) * self.L0_mean_intra
        self.contact_refresh = int(contact_refresh)
        self.contact_dot = float(contact_dot)
        self.contact_start = int(contact_start)
        self.contact_ramp = int(contact_ramp)
        self.contact_pairs = torch.empty((0, 2), dtype=torch.long, device=self.dev)
        self.axial_stretch = float(axial_stretch)
        self.axial_stretch_cur = 0.0
        # cosine ramp-down of the AXIAL COMPONENT of pressure (mould only): 1.0 = no change (full axial); a floor
        # < 1.0 ramps the axial push 1.0 -> floor over the mould (stops the caps/webs being pumped down the axis
        # after the body seats, WITHOUT touching the radial push that drives the sheet onto the wall).
        self.axial_pressure_floor = float(axial_pressure_floor)
        self.axial_p_cur = 1.0
        # ---- co-mould (CONCENTRIC cylinders, fit lazily at mould_start) --------------------------------
        self.mould_k = float(mould)
        self.mould_cur = 0.0
        self.mould_scale = float(mould_scale)
        self.mould_wall = float(mould_wall)
        self.mould_start = int(mould_start)
        self.mould_ramp = int(mould_ramp)
        self.mould_friction = float(mould_friction)
        self.plastic = float(plastic)
        self.plastic_cur = 0.0
        self.mould_c = None                                   # per-vertex mould radius set by _fit_concentric_cylinders
        self.mould_cyls_fit = []                              # (c,a,R) per mesh, for a mould render (OPEN cylinders)
        # ---- NEW concentric-cylinder fit: ONE shared axis+centre, LOCKED and reused for the support (inflation)
        # AND the mould cylinders, so the stack never re-orients between phases. Per-wrap radius = radius_pct
        # quantile of the radial distance + a strictly-increasing min-gap safeguard. No area, no axial length L,
        # no capsule span -- robust to runaway verts by construction. -------------------------------------------
        self.radius_pct = float(radius_pct)
        self.cylinder_from_local_median = bool(cylinder_from_local_median)   # size support+mould cyls from median local radius
        self.cylinder_blend = bool(cylinder_blend)                           # solidity-keyed blend median<->P90 (thin->med, fat->g*P90)
        self.cylinder_blend_s0 = float(cylinder_blend_s0)                    # solidity s=r_med/r_p90 below which R = pure median
        self.cylinder_blend_s1 = float(cylinder_blend_s1)                    # solidity above which R = g*P90
        self.cylinder_blend_g = float(cylinder_blend_g)                      # outer overshoot: fat round wraps sit at g*P90
        self.min_gap_n = (float(min_gap_um) * 1e-3) / (self.sim_scale * self.mm_per_vox)   # um floor -> normalised units
        if locked_axis_centre_world is not None:              # inherit the axis+centre fixed during inflation
            c_w, a_w = locked_axis_centre_world
            ctr = torch.as_tensor(np.asarray(self.center), dtype=torch.float32, device=self.dev)
            c0 = (torch.as_tensor(np.asarray(c_w), dtype=torch.float32, device=self.dev) - ctr) / self.sim_scale
            a0 = torch.as_tensor(np.asarray(a_w), dtype=torch.float32, device=self.dev)
            self.mould_c0, self.mould_a0 = c0, a0 / torch.linalg.norm(a0).clamp_min(1e-12)
        else:
            self.mould_c0, self.mould_a0 = self._fit_axis_centre(self.X0)
        # ---- support/harness cylinders (NEW concentric fit) + axial-stretch axes ------------------------
        self._build_supports(Vn, mesh_v, sheet_v, n_orig, offs, support_cylinder, support_frac, support_slack, seed)
        # ---- LOCAL-radius membrane relax: loosen each sheet edge where the wrap is locally THIN ----------
        # Per-wrap LOCAL tube radius (per-slice centreline, robust to off-axis/bent wraps -- NOT the shared-axis
        # radial). factor = clamp((r_ref/r_loc)^pow, 1, cap), r_ref = wrap's P90 local radius: fat parts stay at
        # base, thin cross-sections up to `cap`x looser so they can expand to the wall. Both phases (own geometry);
        # sheet-intra edges only; uniform wrap ~unchanged.
        self.local_radius_pow = float(local_radius_pow)
        self.local_radius_cap = float(local_radius_cap)
        if self.local_radius_pow != 0.0:
            self._apply_local_radius_compliance(self.local_radius_pow, self.local_radius_cap, log)
        # ---- diffeo watchdog ---------------------------------------------------------------------------
        a0, n0 = self._face_normals(self.X)
        self.nprev = n0
        sheetf = ~self.cap_face
        self.area_med0 = float(a0[sheetf].median().item()) if sheetf.any() else float(a0.median())
        self.step_flip_sheet = 0.0
        self.max_flip_sheet = 0.0
        self.max_flip_per_mesh = np.zeros(M)
        self.n_sliver_sheet = 0
        log(f"MultiInflator: {M} meshes, {self.Ntot:,} verts ({int(self.sheet_v.sum()):,} sheet), "
            f"{self.Ftot:,} faces, {self.n_intra:,} intra + {self.n_inter:,} inter edges; "
            f"shared frame centre={np.round(self.center,1)} scale={self.sim_scale:.3f}")

    # ------------------------------------------------------------------------------------------------------
    def _fit_axis_centre(self, Xn):
        """Shared tube axis + centre: PCA on ALL pooled SHEET vertices (normalised frame). LOCKED once at
        construction and reused for BOTH the support (inflation) and mould cylinders -- so the stack never
        re-orients between phases."""
        P = Xn[self.sheet_v]
        c = P.mean(0)
        Q = P - c
        cov = (Q.T @ Q) / max(1, len(P) - 1)
        _, evecs = torch.linalg.eigh(cov)
        a = evecs[:, -1]
        return c, a / torch.linalg.norm(a).clamp_min(1e-12)

    def _fit_radii(self, Xn):
        """Per-wrap concentric radius, then a strictly-increasing safeguard R_m = max(R_self_m, R_{m-1}+min_gap)
        (needed for a proper multi-wrap diffeomorphism -- concentric, non-crossing). R_self is one of three modes:
          * default (P90): the radius_pct quantile of the SHARED-AXIS radial -- the outer envelope, fold-tip-inflated;
          * cylinder_from_local_median: each wrap's MEDIAN LOCAL tube radius (per-slice centreline -- the real thin
            tube, so a crumpled near-umbilicus wrap gets a reachable wall instead of an oversized fold-tip one);
          * cylinder_blend: a SOLIDITY-KEYED blend of the two. s = r_med / r_p90 is the wrap's fold-solidity (what
            fraction of the P90 envelope is solid tube vs fold-tip air): thin crumpled wraps have small s, fat round
            wraps s->1. With w = smoothstep((s-s0)/(s1-s0)), R = r_med + w*(g*r_p90 - r_med) -- thin wraps (w~0) get
            their reachable median wall, fat wraps (w~1) get g*P90 (at/above the inflated bulk, so no compression),
            and the transition is sharp enough to keep inner~=median while mid/outer~=g*P90.
        Returns (R_by_mesh[M], R_self[M])."""
        c, a = self.mould_c0, self.mould_a0

        def r_p90_of(m):
            rel = Xn[(self.mesh_v == m) & self.sheet_v] - c
            s = rel @ a
            return torch.quantile(torch.linalg.norm(rel - s[:, None] * a, dim=1), self.radius_pct).clamp_min(1e-6)

        R_self = torch.empty(self.M, device=self.dev)
        blend_rows = None
        if self.cylinder_from_local_median:                                # explicit pure-median (overrides the default blend)
            r_loc = self._local_tube_radius(Xn)
            for m in range(self.M):
                R_self[m] = torch.median(r_loc[(self.mesh_v == m) & self.sheet_v]).clamp_min(1e-6)
        elif self.cylinder_blend:                                          # DEFAULT: solidity-keyed median<->P90 blend
            r_loc = self._local_tube_radius(Xn)
            s0, s1, g = self.cylinder_blend_s0, self.cylinder_blend_s1, self.cylinder_blend_g
            blend_rows = []
            for m in range(self.M):
                r_med = torch.median(r_loc[(self.mesh_v == m) & self.sheet_v]).clamp_min(1e-6)
                r_p90 = r_p90_of(m)
                sol = (r_med / r_p90).clamp(0.0, 1.0)
                t = ((sol - s0) / max(s1 - s0, 1e-6)).clamp(0.0, 1.0)
                w = t * t * (3.0 - 2.0 * t)                                 # smoothstep
                R_self[m] = r_med + w * (g * r_p90 - r_med)
                blend_rows.append((float(r_med), float(r_p90), float(sol), float(w)))
        else:                                                              # --no-cylinder-blend: plain P90 envelope
            for m in range(self.M):
                R_self[m] = r_p90_of(m)
        R = R_self.clone()
        for m in range(1, self.M):
            R[m] = torch.maximum(R_self[m], R[m - 1] + self.min_gap_n)
        mmm = self.sim_scale * self.mm_per_vox
        if blend_rows is not None:
            nat = bool(np.all(np.diff(R_self.detach().cpu().numpy()) > 0)) if self.M > 1 else True
            self.log(f"  cylinder R from SOLIDITY BLEND (s0={self.cylinder_blend_s0:g} s1={self.cylinder_blend_s1:g} "
                     f"g={self.cylinder_blend_g:g}) -> "
                     f"{'naturally increasing (diffeo OK)' if nat else 'NOT monotonic -> min-gap ENFORCED (check wraps)'}")
            for m, (rm, rp, sol, w) in enumerate(blend_rows):
                self.log(f"    wrap {m}: r_med={rm * mmm:.2f}mm r_p90={rp * mmm:.2f}mm s={sol:.3f} w={w:.2f} "
                         f"-> R={float(R_self[m]) * mmm:.2f}mm ({100 * w:.0f}% toward {self.cylinder_blend_g:g}xP90)")
        elif self.cylinder_from_local_median and self.M > 1:               # diffeo check: naturally increasing?
            raw = R_self.detach().cpu().numpy()
            nat = bool(np.all(np.diff(raw) > 0))
            self.log(f"  cylinder R from MEDIAN local radius: raw={np.round(raw * mmm, 3)} mm -> "
                     f"{'naturally increasing (diffeo OK)' if nat else 'NOT monotonic -> min-gap ENFORCED (check wraps)'}")
        return R, R_self

    def _local_tube_radius(self, Xn, nbins=60, smooth=5):
        """Per-vertex LOCAL tube radius on geometry Xn: for each wrap, slice along ITS OWN PCA axis, per-slice
        centroid (smoothed) = local centreline, local radius = perpendicular distance to it. Robust to a wrap being
        offset/bent from the shared axis -- a genuinely thin loop sitting off-axis reads thin, not large. Returns a
        per-vertex tensor [Ntot] (cap verts filled too, from their mesh's centreline)."""
        r_loc = torch.zeros(self.Ntot, device=self.dev)
        for m in range(self.M):
            vm = (self.mesh_v == m) & self.sheet_v; gm = (self.mesh_v == m)
            sv = Xn[vm]; c = sv.mean(0)
            _, _, Vt = torch.linalg.svd(sv - c, full_matrices=False)
            a = Vt[0]; a = a / a.norm().clamp_min(1e-12)
            ss = (sv - c) @ a
            lo = torch.quantile(ss, 0.005); hi = torch.quantile(ss, 0.995)
            edges = torch.linspace(float(lo), float(hi), nbins + 1, device=self.dev)
            bis = torch.clamp(torch.bucketize(ss, edges) - 1, 0, nbins - 1)
            cen = torch.zeros(nbins, 3, device=self.dev); cnt = torch.zeros(nbins, device=self.dev)
            cen.index_add_(0, bis, sv); cnt.index_add_(0, bis, torch.ones(len(sv), device=self.dev))
            cen = cen / cnt.clamp_min(1.0)[:, None]; cen[cnt < 1] = c
            if smooth > 0:
                pad = torch.cat([cen[:1].repeat(smooth, 1), cen, cen[-1:].repeat(smooth, 1)], 0)
                ker = torch.ones(1, 1, 2 * smooth + 1, device=self.dev) / (2 * smooth + 1)
                cen = torch.cat([torch.conv1d(pad[:, d].view(1, 1, -1), ker).view(-1, 1) for d in range(3)], 1)
            Xm = Xn[gm]; sm = (Xm - c) @ a
            bi = torch.clamp(torch.bucketize(sm, edges) - 1, 0, nbins - 1)
            rel = Xm - cen[bi]; sp = (rel * a).sum(1)
            r_loc[gm] = (rel - sp[:, None] * a).norm(dim=1).clamp_min(1e-6)
        return r_loc

    def _apply_local_radius_compliance(self, pow, cap, log):
        """Per-WRAP LOCAL-radius membrane relax: factor = clamp((r_ref/r_loc)^pow, 1, cap), r_ref = that wrap's P90
        local radius. Looser where locally thin; fat parts and uniform wraps ~unchanged. Sheet-intra edges only."""
        r_loc = self._local_tube_radius(self.X0)
        membrane = (~self.is_inter) & (~self.cap_edge)
        edge_mesh = self.mesh_v[self.E[:, 0]]
        r_e = 0.5 * (r_loc[self.E[:, 0]] + r_loc[self.E[:, 1]])
        fac = torch.ones(len(self.E), device=self.dev)
        for m in range(self.M):
            em = membrane & (edge_mesh == m)
            if bool(em.any()):
                r_ref = torch.quantile(r_loc[(self.mesh_v == m) & self.sheet_v], 0.90).clamp_min(1e-6)
                fac[em] = ((r_ref / r_e[em].clamp_min(1e-6)) ** float(pow)).clamp(1.0, float(cap))
        self.alpha_e = torch.where(membrane, self.alpha_e * fac, self.alpha_e)
        self.alpha_tension = torch.where(membrane, self.alpha_tension * fac, self.alpha_tension)
        ff = fac[membrane]
        log(f"  local-radius relax pow={pow:g} cap={cap:g}: sheet compliance x[{float(ff.min()):.2f}.."
            f"{float(ff.max()):.2f}] (median x{float(ff.median()):.2f}) over {self.M} wraps")

    def _build_supports(self, Vn, mesh_v, sheet_v, n_orig, offs, support_cylinder, support_frac, support_slack, seed):
        """Harness leashes on support_frac of each wrap's molecules, about the ONE shared (locked) CONCENTRIC
        cylinder family: shared axis+centre, per-wrap radius = support_cylinder * (radius_pct-quantile radial),
        strictly increasing. Tensile-only, slack at rest -- a sparse backstop that catches a molecule bolting past
        its wrap's wall; it does not otherwise shape the inflation. Only the cylinder geometry changed vs before."""
        self.sup_v = None
        self.mould_cyls = []                                          # (c,a,R,smin,smax) per mesh, for the render
        self.stretch_axis_m = np.zeros((self.M, 3))
        if not (support_cylinder and support_frac > 0):
            return
        c = self.mould_c0.detach().cpu().numpy()                     # shared locked centre + axis
        a = self.mould_a0.detach().cpu().numpy()
        R_by_mesh, _ = self._fit_radii(self.X0)
        R_by_mesh = (R_by_mesh * float(support_cylinder)).detach().cpu().numpy()
        self.stretch_axis_m = np.tile(a, (self.M, 1))
        rng = np.random.default_rng(seed)
        sv, sg, scc, sax, sR, sL0 = [], [], [], [], [], []
        ax_v, half_v, s0_v = [], [], []
        for m in range(self.M):
            vmask = (mesh_v == m) & sheet_v
            gids = np.where(vmask)[0]
            R_sup = float(R_by_mesh[m])
            s_all = (Vn[gids] - c) @ a
            smin, smax = float(s_all.min()), float(s_all.max())
            self.mould_cyls.append((c, a, R_sup, smin, smax))
            half = max(0.5 * (smax - smin), 1e-9)
            # leash a uniform support_frac of this mesh's sheet molecules
            N = min(max(1, int(round(support_frac * len(gids)))), len(gids))
            vi = gids[rng.choice(len(gids), size=N, replace=False)]
            Qi = Vn[vi] - c; si = Qi @ a
            radial = Qi - si[:, None] * a[None, :]
            ri = np.linalg.norm(radial, axis=1)
            ru = radial / np.maximum(ri[:, None], 1e-9)
            near = ri < 1e-6
            if near.any():
                tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
                perp = tmp - a * (tmp @ a); perp /= (np.linalg.norm(perp) + 1e-12)
                ru[near] = perp
            Li = np.maximum(np.abs(R_sup - ri), 1e-6)
            sv.append(vi); sg.append(ru)
            scc.append(np.tile(c, (N, 1))); sax.append(np.tile(a, (N, 1)))
            sR.append(np.full(N, R_sup)); sL0.append(float(support_slack) * Li)
            ax_v.append(np.tile(a, (N, 1))); half_v.append(np.full(N, half))
            s0_v.append((Vn[vi] @ a))                                 # initial axial coord along the shared axis
        dev = self.dev
        self.sup_v = torch.as_tensor(np.concatenate(sv), dtype=torch.long, device=dev)
        self.sup_g = torch.as_tensor(np.concatenate(sg), dtype=torch.float32, device=dev)
        self.sup_cc = torch.as_tensor(np.concatenate(scc), dtype=torch.float32, device=dev)
        self.sup_ax = torch.as_tensor(np.concatenate(sax), dtype=torch.float32, device=dev)
        self.sup_R = torch.as_tensor(np.concatenate(sR), dtype=torch.float32, device=dev)
        self.sup_L0 = torch.as_tensor(np.concatenate(sL0), dtype=torch.float32, device=dev)
        self.sup_axv = torch.as_tensor(np.concatenate(ax_v), dtype=torch.float32, device=dev)
        self.sup_half = torch.as_tensor(np.concatenate(half_v), dtype=torch.float32, device=dev)
        self.sup_s0 = torch.as_tensor(np.concatenate(s0_v), dtype=torch.float32, device=dev)
        cntv = torch.zeros(self.Ntot, device=dev)
        cntv.index_add_(0, self.sup_v, torch.ones(len(self.sup_v), device=dev))
        self.sup_vcount = cntv.clamp_min(1.0)
        mm = self.sim_scale * self.mm_per_vox
        self.log(f"support: {len(self.sup_v)} leashes over {self.M} CONCENTRIC harness cylinders (P"
                 f"{int(round(self.radius_pct*100))} radial, R/mesh = "
                 f"{np.round(np.array([cc[2] for cc in self.mould_cyls]) * mm, 3)} mm)")

    def _face_normals(self, X):
        A, B, C = X[self.F[:, 0]], X[self.F[:, 1]], X[self.F[:, 2]]
        cr = torch.linalg.cross(B - A, C - A)
        two_area = torch.linalg.norm(cr, dim=1).clamp_min(1e-20)
        return 0.5 * two_area, cr / two_area[:, None]

    def refresh_contacts(self):
        """IPC self-contact WITHIN each mesh: KD-tree pairs within d_hat, same mesh, opposing (facing) normals.
        Cross-mesh non-penetration is left to the inter-mesh compression springs (per the design), so cross-mesh
        pairs are dropped here."""
        if self.contact_k <= 0:
            return
        from scipy.spatial import cKDTree
        X = self.X.detach().cpu().numpy()
        pairs = cKDTree(X).query_pairs(self.d_hat, output_type="ndarray")
        if len(pairs) == 0:
            self.contact_pairs = torch.empty((0, 2), dtype=torch.long, device=self.dev); return
        same = self.mesh_v_np[pairs[:, 0]] == self.mesh_v_np[pairs[:, 1]]      # within-mesh only
        pairs = pairs[same]
        if len(pairs):
            nrm = _vertex_normals(X, self.Fnp)
            dot = (nrm[pairs[:, 0]] * nrm[pairs[:, 1]]).sum(1)
            pairs = pairs[dot < self.contact_dot]
        self.contact_pairs = torch.as_tensor(pairs, dtype=torch.long, device=self.dev)
        self.log(f"contacts: {len(pairs)} facing-wall pairs (within-mesh) within {self.d_hat:.4f}")

    def _contact_force(self, X):
        P = self.contact_pairs
        if self.contact_cur <= 0 or len(P) == 0:
            return None
        a, b = P[:, 0], P[:, 1]
        dv = X[a] - X[b]
        d = torch.linalg.norm(dv, dim=1).clamp_min(1e-9)
        mag = (self.contact_cur * self.mbar * ((self.d_hat - d) / self.d_hat)).clamp_min(0.0)
        fc = (mag / d)[:, None] * dv
        f = torch.zeros_like(X)
        f.index_add_(0, a, fc)
        f.index_add_(0, b, -fc)
        return f

    # ---------------------------------------------------------------- co-mould (concentric) ----
    def _fit_concentric_cylinders(self):
        """Mould fit: RE-COMPUTE the per-wrap radii on the CURRENT (de-folded) shape about the LOCKED shared
        axis+centre, with the SAME P90-radial + monotone formula as the support cylinders ('axis fixed, re-compute
        radii'). The CAPSULE geometry (robust axial span + hemispherical ends) is UNCHANGED from the past runs --
        only the radius computation is new (no area, no length L for the radius)."""
        R_by_mesh, R_self = self._fit_radii(self.X)
        c, a = self.mould_c0, self.mould_a0
        self.mould_c, self.mould_a = c, a
        self.mould_R_v = R_by_mesh[self.mesh_v]                                # per-vertex radius (its cylinder)
        self.edge_R = R_by_mesh[self.mesh_v[self.E[:, 0]]]                     # per-edge radius (endpoint i's mesh)
        # capsule axial span (robust band about the locked axis), exactly as before -- the mould is still a capsule
        # for this run (open-cylinder / end-cap removal is a later change).
        s_all = (self.X[self.sheet_v] - c) @ a
        s_lo = float(torch.quantile(s_all, 0.005).item()); s_hi = float(torch.quantile(s_all, 0.995).item())
        L = max(s_hi - s_lo, 1e-9); pad = 0.25 * L
        self.mould_smin, self.mould_smax = s_lo - pad, s_hi + pad
        c0 = c.detach().cpu().numpy(); a0 = a.detach().cpu().numpy()
        self.mould_cyls_fit = [(c0, a0, float(R_by_mesh[m].item()), self.mould_smin, self.mould_smax)
                               for m in range(self.M)]
        mm = self.sim_scale * self.mm_per_vox                                  # normalised -> world voxels -> mm
        Rmm = (R_by_mesh * mm).detach().cpu().numpy()
        self.log(f"{_C['tot']}[mould] concentric fit (P{int(round(self.radius_pct*100))} radial, axis LOCKED, "
                 f"capsule L={L*mm:.2f}mm): R={np.round(Rmm, 3)} mm  gaps={np.round(np.diff(Rmm), 3)} mm{_C['r']}")

    def _mould_force(self, X):
        """One-sided CONCENTRIC-capsule containment: push every vertex back onto ITS mesh's cylinder (shared
        axis/centre/span, per-vertex radius mould_R_v) only once it reaches the wall; inside, pressure does the
        work. Caps included (they pack into the rounded ends). Fully vectorised across all meshes."""
        if self.mould_cur <= 0 or self.mould_c is None:
            return None
        rel = X - self.mould_c
        s = rel @ self.mould_a
        s_cl = s.clamp(self.mould_smin, self.mould_smax)          # clamp onto the spine -> capsule, not infinite cyl
        dvec = rel - s_cl[:, None] * self.mould_a
        dist = torch.linalg.norm(dvec, dim=1).clamp_min(1e-9)
        Rv = self.mould_R_v
        d_wall = (self.mould_wall * Rv).clamp_min(1e-9)
        over = (dist - (Rv - d_wall)).clamp_min(0.0)
        mag = self.mould_cur * self.mbar * (over / d_wall).clamp(max=1.0)      # saturated (far-out verts not flung)
        return (-(mag / dist))[:, None] * dvec

    def _apply_mould_friction(self, dts):
        """Coulomb friction on the concentric walls (SHEET vertices only, like the single solver): cut each contact
        vertex's tangential velocity by at most mu*|N|*winv*dts about its own cylinder (stick below, slip above)."""
        if self.mould_friction <= 0 or self.mould_cur <= 0 or self.mould_c is None:
            return
        rel = self.X - self.mould_c
        s = rel @ self.mould_a
        dvec = rel - s[:, None] * self.mould_a
        r = torch.linalg.norm(dvec, dim=1).clamp_min(1e-9)
        rhat = dvec / r[:, None]
        Rv = self.mould_R_v
        d_wall = (self.mould_wall * Rv).clamp_min(1e-9)
        N = (self.mould_cur * self.mbar * ((r - (Rv - d_wall)) / d_wall)).clamp_min(0.0)   # normal repulsion
        v = self.vel
        vr = (v * rhat).sum(1, keepdim=True) * rhat
        vt = v - vr                                                            # tangential
        vtmag = torch.linalg.norm(vt, dim=1).clamp_min(1e-12)
        max_dv = self.mould_friction * N * self.winv * dts
        scale = (1.0 - max_dv / vtmag).clamp_min(0.0)
        self.vel = torch.where(self.sheet_v[:, None], vr + vt * scale[:, None], self.vel)

    def _plastic_creep(self):
        """Relax rest length toward current for STRETCHED sheet-intra edges (tensile-only) so the sheet flows onto
        the wall and SETS; caps + inter-springs never creep. RADIUS CEILING: once an edge is at its mesh's wall AND
        relaxed (strain~1) freeze its rest length (the set against the cold mould), so it cannot billow past R."""
        if self.plastic_cur <= 0:
            return
        i, j = self.E[:, 0], self.E[:, 1]
        ln = torch.linalg.norm(self.X[i] - self.X[j], dim=1)
        grow = (ln - self.L0).clamp_min(0.0)
        newL0 = (self.L0 + self.plastic_cur * grow).minimum(5.0 * self.L0_orig)
        freeze = self.cap_edge | self.is_inter                                 # sheet intra edges only
        newL0 = torch.where(freeze, self.L0, newL0)
        if self.mould_c is not None and self.mould_cur > 0:
            mid = 0.5 * (self.X[i] + self.X[j]) - self.mould_c
            sm = mid @ self.mould_a
            sm_cl = sm.clamp(self.mould_smin, self.mould_smax)
            dmid = torch.linalg.norm(mid - sm_cl[:, None] * self.mould_a, dim=1)
            d_wall = (self.mould_wall * self.edge_R).clamp_min(1e-9)
            at_wall = dmid >= (self.edge_R - d_wall)
            relaxed = ln <= 1.05 * self.L0
            newL0 = torch.where(at_wall & relaxed, self.L0, newL0)
        self.L0 = newL0

    def _pressure_force(self, X):
        area, n = self._face_normals(X)
        pf = (self.pressure * area * self.face_pscale)[:, None] * n
        f = torch.zeros_like(X)
        third = pf / 3.0
        f.index_add_(0, self.F[:, 0], third)
        f.index_add_(0, self.F[:, 1], third)
        f.index_add_(0, self.F[:, 2], third)
        if self.axial_p_cur < 1.0:                               # ramp DOWN the axial component of pressure (mould):
            a = self.mould_a0                                    #   remove (1-cur) of the NET axial push per vertex,
            f = f - (1.0 - self.axial_p_cur) * (f @ a)[:, None] * a   # keeping the radial push onto the wall intact
        return f

    def _solve_edges(self, X):
        dt2 = (self.dt / self.substeps) ** 2
        i, j = self.E[:, 0], self.E[:, 1]
        wi, wj = self.winv[i], self.winv[j]
        # Pick each edge's compliance ONCE from the incoming state: a STRETCHED edge uses the tension-side value
        # (soft for inter edges -> no 'sucking' the outer toward the middle), a COMPRESSED edge the stiff
        # compression value (inter: anti-interpenetration). Intra edges are symmetric (both equal). The sign
        # barely flips within the iterations, so fixing it per step is stable and cheap.
        d0 = X[i] - X[j]
        ln0 = torch.linalg.norm(d0, dim=1).clamp_min(1e-12)
        a_e = torch.where(ln0 > self.L0, self.alpha_tension, self.alpha_e)
        a_tilde = a_e / dt2
        lam = torch.zeros(len(self.E), device=self.dev)
        for _ in range(self.iters):
            d = X[i] - X[j]
            ln = torch.linalg.norm(d, dim=1).clamp_min(1e-12)
            Cc = ln - self.L0                                          # rest = initial length (zero force at t=0)
            grad = d / ln[:, None]
            dlam = (-Cc - a_tilde * lam) / (wi + wj + a_tilde)
            lam = lam + dlam
            corr = dlam[:, None] * grad
            dX = torch.zeros_like(X)
            dX.index_add_(0, i, wi[:, None] * corr)
            dX.index_add_(0, j, -wj[:, None] * corr)
            X = X + self.sor * dX / self.ecount[:, None]
        return X

    def _solve_support(self, X):
        """Per-leash XPBD to z-sliding wall anchors (tensile-only, slack at rest): a backstop that catches a
        molecule bolting away from its own mesh's harness cylinder. Each leash uses ITS mesh's centre/axis/R."""
        dt2 = (self.dt / self.substeps) ** 2
        a_tilde = self.alpha_e[0].clamp_min(1e-9) / dt2 if False else (1e-3 / dt2)
        v = self.sup_v
        wv = self.winv[v]
        sv = ((X[v] - self.sup_cc) * self.sup_ax).sum(1)              # per-leash axial height (anchor tracks z)
        anchor = self.sup_cc + sv[:, None] * self.sup_ax + self.sup_R[:, None] * self.sup_g
        lam = torch.zeros(len(v), device=self.dev)
        for _ in range(self.iters):
            d = X[v] - anchor
            ln = torch.linalg.norm(d, dim=1).clamp_min(1e-12)
            Cc = (ln - self.sup_L0).clamp_min(0.0)                    # tensile-only (slack -> zero force)
            grad = d / ln[:, None]
            dlam = (-Cc - a_tilde * lam) / (wv + a_tilde)
            lam = lam + dlam
            corr = dlam[:, None] * grad
            dX = torch.zeros_like(X)
            dX.index_add_(0, v, wv[:, None] * corr)
            X = X + self.sor * dX / self.sup_vcount[:, None]
        return X

    def _strain_limit(self, X, lo=0.2, hi=5.0, iters=4):
        i, j = self.E[:, 0], self.E[:, 1]
        wi, wj = self.winv[i], self.winv[j]
        wsum = (wi + wj).clamp_min(1e-20)
        for _ in range(iters):
            d = X[i] - X[j]
            ln = torch.linalg.norm(d, dim=1).clamp_min(1e-12)
            target = ln.clamp(lo * self.L0, hi * self.L0)
            corr = d * ((ln - target) / ln)[:, None]
            dX = torch.zeros_like(X)
            dX.index_add_(0, i, -(wi / wsum)[:, None] * corr)
            dX.index_add_(0, j, (wj / wsum)[:, None] * corr)
            X = X + dX / self.ecount[:, None]
        return X

    def step(self):
        dts = self.dt / self.substeps
        for _ in range(self.substeps):
            f = self._pressure_force(self.X)
            cf = self._contact_force(self.X)
            if cf is not None:
                f = f + cf
            mf = self._mould_force(self.X)                              # concentric-capsule containment (co-mould)
            if mf is not None:
                f = f + mf
            if self.axial_stretch_cur != 0.0 and self.sup_v is not None:   # distributed axial spring (per mesh axis)
                v = self.sup_v
                cur = (self.X[v] * self.sup_axv).sum(1)
                pull = self.sup_s0 - cur                              # restoring toward initial axial position
                f[v] = f[v] + (self.axial_stretch_cur * self.mbar / self.sup_half)[:, None] * pull[:, None] * self.sup_axv
            self.vel = self.vel + dts * self.winv[:, None] * f
            self.vel = self.vel * self.damping
            self._apply_mould_friction(dts)                            # finite Coulomb friction vs the wall
            self.Xprev = self.X
            pred = self.X + dts * self.vel
            pred = self._solve_edges(pred)
            if self.sup_v is not None:
                pred = self._solve_support(pred)
            pred = self._strain_limit(pred)
            self.vel = (pred - self.Xprev) / dts
            self.X = pred - (pred.mean(0, keepdim=True) - self.com0)  # remove net rigid translation of the stack
            dXs = self.X - self.Xprev
            nrm = torch.linalg.norm(dXs, dim=1, keepdim=True)
            self.X = self.Xprev + dXs * (self.max_move / nrm.clamp_min(1e-12)).clamp(max=1.0)
            self.vel = (self.X - self.Xprev) / dts
        # per-step diffeo check: fraction of REAL (non-sliver) sheet faces that flipped, overall + per mesh
        area, n = self._face_normals(self.X)
        dot = (n * self.nprev).sum(1)
        self.nprev = n
        sheet = ~self.cap_face
        sliver = area < 1e-3 * self.area_med0
        self.n_sliver_sheet = int((sliver & sheet).sum().item())
        real = sheet & (~sliver)
        flipped = (dot < 0) & real
        nrs = int(real.sum().item())
        self.step_flip_sheet = (int(flipped.sum().item()) / nrs) if nrs else 0.0
        self.max_flip_sheet = max(self.max_flip_sheet, self.step_flip_sheet)
        fm = self.face_mesh
        for m in range(self.M):
            rm = real & (fm == m)
            nm = int(rm.sum().item())
            if nm:
                fr = int((flipped & (fm == m)).sum().item()) / nm
                self.max_flip_per_mesh[m] = max(self.max_flip_per_mesh[m], fr)
        self._plastic_creep()                                          # set the drape against the cold mould

    def diagnostics(self):
        area, _ = self._face_normals(self.X)
        d = self.X[self.E[:self.n_intra, 0]] - self.X[self.E[:self.n_intra, 1]]
        stretch = torch.linalg.norm(d, dim=1) / self.L0[:self.n_intra]
        q = torch.quantile(stretch, torch.tensor([0.5, 0.99], device=self.dev))
        out = dict(pct_diffeo=100.0 * (1.0 - self.step_flip_sheet),
                   max_flip=self.max_flip_sheet, n_sliver=self.n_sliver_sheet,
                   stretch_p50=q[0].item(), stretch_p99=q[1].item(), stretch_max=stretch.max().item(),
                   mean_speed=torch.linalg.norm(self.vel, dim=1).mean().item(),
                   axial_ext=float((self.X.amax(0) - self.X.amin(0)).amax().item()))
        if self.n_inter:                                              # inter-mesh spring stretch (coupling health)
            di = self.X[self.E[self.n_intra:, 0]] - self.X[self.E[self.n_intra:, 1]]
            si = torch.linalg.norm(di, dim=1) / self.L0[self.n_intra:]
            out["inter_p50"] = float(si.median().item())
            out["inter_min"] = float(si.min().item()); out["inter_max"] = float(si.max().item())
        if self.mould_c is not None:                                  # co-mould: is each wrap reaching its wall?
            rel = self.X[self.sheet_v] - self.mould_c
            s = rel @ self.mould_a
            r = torch.linalg.norm(rel - s[:, None] * self.mould_a, dim=1)
            Rv = self.mould_R_v[self.sheet_v]
            out["meanr_over_R"] = float((r / Rv).mean().item())
            out["fill_frac"] = float((r >= Rv * (1.0 - self.mould_wall)).float().mean().item())
            out["plastic_p50"] = float((self.L0[:self.n_intra] / self.L0_orig[:self.n_intra]).median().item())
            out["axial_p"] = self.axial_p_cur                         # current axial-pressure fraction (cosine ramp)
        return out

    def numpy(self):
        return self.X.detach().cpu().numpy().astype(np.float64)

    def world(self):
        return self.numpy() * self.sim_scale + self.center


# ---------------------------------------------------------------- render (translucent) --
# distinct, colour-blind-friendly solid colours per mesh (inner -> outer)
_MESH_COLOURS = [(0.11, 0.47, 0.84), (0.95, 0.55, 0.12), (0.18, 0.63, 0.35),
                 (0.78, 0.22, 0.62), (0.60, 0.42, 0.20)]


def _side_views(axis, n=3):
    """n SIDE-ON viewpoints equally rotated around the AXIS (0/120/240 deg for n=3): each looks perpendicular to
    the axis with the axis VERTICAL, so you see the tube from all sides at even angles. No top-down, no oblique."""
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, ref); e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(a, e1);  e2 /= np.linalg.norm(e2) + 1e-12
    return [(f"side {int(round(np.degrees(2 * np.pi * k / n)))}°",
             np.cos(2 * np.pi * k / n) * e1 + np.sin(2 * np.pi * k / n) * e2, a) for k in range(n)]


def _fit_scale(ctr, half, d, up, aspect):
    """Per-view parallel_scale that TIGHTLY fits the robust box (ctr +/- half) in a subplot of the given aspect
    (= subplot_width / subplot_height): project the 8 box corners onto the view's right/up and size to whichever
    axis the frame binds on. Returns (parallel_scale, orthonormalised up)."""
    d = np.asarray(d, float); d /= np.linalg.norm(d) + 1e-12
    up = np.asarray(up, float); up = up - d * (up @ d); up /= np.linalg.norm(up) + 1e-12
    right = np.cross(d, up); right /= np.linalg.norm(right) + 1e-12
    S = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    corners = S * np.asarray(half, float)
    pu = corners @ up; pr = corners @ right
    h = float(pu.max() - pu.min()); w = float(pr.max() - pr.min())
    return max(h / 2.0, (w / 2.0) / max(aspect, 1e-6)) * 1.10, up


def _avail_ram_bytes():
    """Best-effort available system RAM (bytes): /proc/meminfo MemAvailable, else sysconf, else 8 GB."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except Exception:
        return 8 * 1024 ** 3


def _plan_render_workers(requested, total_faces, nviews, nframes, log=_log):
    """Cap the parallel-render worker count so RAM stays bounded REGARDLESS of #level-sets. Each spawn worker
    re-imports the stack (~2 GB) and holds the whole VTK scene (all wraps x nviews), so a naive ``workers`` fans
    out meshes*faces*workers and OOMed the box for a tall stack. Fit the workers under ~40% of CURRENT free RAM;
    a big scene drops to a single worker (serial), a small one keeps the requested fan-out."""
    base = 2.0e9                                              # spawn re-import of torch/pyvista/numpy/scipy per worker
    per_worker = base + float(total_faces) * max(1, int(nviews)) * 500.0   # + conservative VTK bytes / face / view
    budget = 0.40 * _avail_ram_bytes()
    w = max(1, min(int(requested), os.cpu_count() or 1, int(nframes), int(budget // per_worker)))
    log(f"render workers: {w} (requested {requested}; ~{per_worker/1e9:.1f}GB/worker for {int(total_faces):,} faces "
        f"x{nviews} views; budget {budget/1e9:.1f}GB of {_avail_ram_bytes()/1e9:.1f}GB free)")
    return w


def _total_faces(blocks):
    return int(sum(len(sF) + (len(cF) if cF is not None else 0) for (sF, cF, _c) in blocks))


def _render_chunk_multi(job):
    import pyvista as pv
    pv.OFF_SCREEN = True
    chunk, blocks, ctr, half, axis, nviews, window, title, frames_dir, opacity = job
    # blocks = list of (sheetF, capF, colour) per mesh; chunk items = (k, step, pos_file, diag)
    views = _side_views(axis, nviews)
    aspect = (window[0] / len(views)) / window[1]
    reach = float(np.linalg.norm(half)) * 6.0 + 1.0           # parallel projection: distance only affects clipping
    X0 = np.load(chunk[0][2])
    sheets = []
    caps = []
    for (sheetF, capF, colour) in blocks:
        sheets.append(pv.PolyData(X0.copy(), _vtk_faces(sheetF)))
        caps.append(pv.PolyData(X0.copy(), _vtk_faces(capF)) if len(capF) else None)
    pl = pv.Plotter(off_screen=True, shape=(1, len(views)), window_size=list(window), border=False)
    pl.set_background("white")
    for vi, (vlabel, dd, up0) in enumerate(views):
        pl.subplot(0, vi)
        for bi, (sheetF, capF, colour) in enumerate(blocks):
            pl.add_mesh(sheets[bi], color=colour, opacity=opacity, smooth_shading=True, show_scalar_bar=False)
            if caps[bi] is not None:
                pl.add_mesh(caps[bi], color=colour, opacity=opacity * 0.7, smooth_shading=True)
        pl.add_text(vlabel, font_size=11, color="black", position="upper_left", name=f"lbl{vi}")
        ps, up = _fit_scale(ctr, half, dd, up0, aspect)
        dd = np.asarray(dd, float); dd /= np.linalg.norm(dd) + 1e-12
        cam = pl.camera
        cam.focal_point = ctr; cam.position = ctr + dd * reach; cam.up = up
        cam.enable_parallel_projection(); cam.parallel_scale = ps
    for (k, step, pos_file, diag) in chunk:
        X = np.load(pos_file)
        for bi in range(len(blocks)):
            sheets[bi].points = X
            if caps[bi] is not None:
                caps[bi].points = X
        if diag:
            hud = (f"{title}   step {step}   diffeo {diag.get('pct_diffeo', float('nan')):.2f}% "
                   f"(worst {100*(1-diag.get('max_flip',0)):.2f}%)   stretch p50={diag.get('stretch_p50',0):.2f} "
                   f"p99={diag.get('stretch_p99',0):.2f}   inter[min/p50/max]="
                   f"{diag.get('inter_min',float('nan')):.2f}/{diag.get('inter_p50',float('nan')):.2f}/"
                   f"{diag.get('inter_max',float('nan')):.2f}")
        else:
            hud = f"{title}   step {step}"              # re-render from a kept traj has no per-frame diag
        pl.subplot(0, 0); pl.add_text(hud, font_size=9, color="black", position="lower_left", name="hud")
        pl.screenshot(f"{frames_dir}/f{k:04d}.png")
    pl.close()
    return len(chunk)


def render_animation_multi(snaps, blocks, path, title="co-inflation", fps=14, window=None, nviews=3,
                           workers=4, opacity=0.45, log=_log):
    """snaps = [(step, pos_file, diag)]; blocks = [(sheetF, capF, colour)] per mesh. All wraps alpha-blended
    together in ``nviews`` side-on views equally rotated around the axis (the DEFAULT co-inflation render). Frames
    streamed from disk, rendered in parallel, ffmpeg -> mp4. Framing is ROBUST: fit to the LAST (largest) frame's
    0.5-99.5 percentile box so a few runaway verts (the scroll bottom bolting out) don't zoom everything tiny."""
    Xl = np.load(snaps[-1][1])                                # last frame = stack at its largest
    lo = np.percentile(Xl, 0.5, axis=0); hi = np.percentile(Xl, 99.5, axis=0)   # clip runaway outliers
    ctr = 0.5 * (lo + hi); half = np.maximum(0.5 * (hi - lo), 1e-6)
    Q = Xl - Xl.mean(0); axis = np.linalg.eigh(Q.T @ Q)[1][:, -1]               # stack axis
    if window is None:
        window = (nviews * 520, 1500)                         # tall panels suit the side-on (axis-vertical) views
    log(f"render framing: robust centre={np.round(ctr,2)} half-extent={np.round(half,2)} axis={np.round(axis,2)}")
    import tempfile, shutil, multiprocessing as mp
    frames_dir = tempfile.mkdtemp(prefix="multinflate_frames_", dir=(os.path.dirname(path) or None))   # DISK, not tmpfs
    items = [(k, snaps[k][0], snaps[k][1], snaps[k][2]) for k in range(len(snaps))]
    W = _plan_render_workers(workers, _total_faces(blocks), nviews, len(items), log=log)
    chunks = [items[i::W] for i in range(W)]
    jobs = [(c, blocks, ctr, half, axis, nviews, window, title, frames_dir, opacity) for c in chunks if c]
    log(f"rendering {len(items)} frames ({len(blocks)} meshes, {nviews} side views, {len(jobs)} workers) -> {frames_dir}")
    if len(jobs) == 1:
        _render_chunk_multi(jobs[0])
    else:
        try:
            with mp.get_context("spawn").Pool(len(jobs)) as pool:
                pool.map(_render_chunk_multi, jobs)
        except Exception as e:
            log(f"parallel render failed ({type(e).__name__}: {e}); serial fallback")
            for j in jobs:
                _render_chunk_multi(j)
    from ..progress import encode_frames_mp4
    ok = encode_frames_mp4(frames_dir, path, fps=fps, crf=18, log=log)
    shutil.rmtree(frames_dir, ignore_errors=True)
    if ok:
        log(f"wrote {path}")
    return path


# ---------------------------------------------------------------- per-mesh GRID (experimental) --
def _render_chunk_grid(job):
    """Worker for the experimental grid: M rows (one wrap EACH, rendered ALONE so you see inside it) x nviews
    side-on columns equally rotated around the axis. Same robust framing as the combined render."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    chunk, mesh_blocks, offs, ctr, half, axis, nviews, labs, window, title, frames_dir, opacity, cap_every = job
    M = len(mesh_blocks)
    views = _side_views(axis, nviews)
    aspect = (window[0] / nviews) / (window[1] / M)
    reach = float(np.linalg.norm(half)) * 6.0 + 1.0
    X0 = np.load(chunk[0][1])
    polys = []
    for m, (sheetF, capF, colour) in enumerate(mesh_blocks):
        Xm = X0[offs[m]:offs[m + 1]]
        sp = pv.PolyData(Xm.copy(), _vtk_faces(sheetF))
        cp = pv.PolyData(Xm.copy(), _vtk_faces(capF)) if len(capF) else None
        polys.append((sp, cp, colour))
    cams = []
    for (vlabel, dd, up0) in views:
        ps, up = _fit_scale(ctr, half, dd, up0, aspect)
        d = np.asarray(dd, float); d /= np.linalg.norm(d) + 1e-12
        cams.append((ps, up, d, vlabel))
    pl = pv.Plotter(off_screen=True, shape=(M, nviews), window_size=list(window), border=False)
    pl.set_background("white")
    for m in range(M):
        sp, cp, colour = polys[m]
        for vi, (ps, up, d, vlabel) in enumerate(cams):
            pl.subplot(m, vi)
            pl.add_mesh(sp, color=colour, opacity=opacity, smooth_shading=True, show_scalar_bar=False)
            if cp is not None:
                pl.add_mesh(cp, color=colour, opacity=opacity * 0.7, smooth_shading=True)
            if m == 0:
                pl.add_text(vlabel, font_size=10, color="black", position="upper_left", name=f"v{vi}")
            if vi == 0:
                pl.add_text(labs[m], font_size=13, color=[c * 0.55 for c in colour], position="upper_right", name=f"r{m}")
            cam = pl.camera
            cam.focal_point = ctr; cam.position = ctr + d * reach; cam.up = up
            cam.enable_parallel_projection(); cam.parallel_scale = ps
    for (k, pos_file) in chunk:
        X = np.load(pos_file)
        for m in range(M):
            sp, cp, _ = polys[m]
            Xm = X[offs[m]:offs[m + 1]]
            sp.points = Xm
            if cp is not None:
                cp.points = Xm
        pl.subplot(0, 0)
        pl.add_text(f"{title}  step {max(1, k * cap_every)}", font_size=10, color="black",
                    position="lower_left", name="hud")
        pl.screenshot(f"{frames_dir}/f{k:04d}.png")
    pl.close()
    return len(chunk)


def _grid_render(posf, mesh_blocks, offs, labs, out, *, nviews=3, opacity=0.5, fps=14, capture_every=20,
                 workers=4, window=None, log=_log):
    Xl = np.load(posf[-1])
    lo = np.percentile(Xl, 0.5, 0); hi = np.percentile(Xl, 99.5, 0)
    ctr = 0.5 * (lo + hi); half = np.maximum(0.5 * (hi - lo), 1e-6)
    Q = Xl - Xl.mean(0); axis = np.linalg.eigh(Q.T @ Q)[1][:, -1]
    M = len(mesh_blocks)
    if window is None:
        window = (nviews * 460, M * 760)
    log(f"grid render: {M} rows x {nviews} side views, framing half={np.round(half,2)} axis={np.round(axis,2)}")
    import tempfile, shutil, multiprocessing as mp
    frames_dir = tempfile.mkdtemp(prefix="multinflate_grid_", dir=(os.path.dirname(out) or None))   # DISK, not tmpfs
    items = [(k, posf[k]) for k in range(len(posf))]
    W = _plan_render_workers(workers, _total_faces(mesh_blocks), nviews, len(items), log=log)
    chunks = [items[i::W] for i in range(W)]
    title = os.path.splitext(os.path.basename(out))[0]
    jobs = [(c, mesh_blocks, offs, ctr, half, axis, nviews, labs, window, title, frames_dir, opacity, capture_every)
            for c in chunks if c]
    if len(jobs) == 1:
        _render_chunk_grid(jobs[0])
    else:
        try:
            with mp.get_context("spawn").Pool(len(jobs)) as pool:
                pool.map(_render_chunk_grid, jobs)
        except Exception as e:
            log(f"parallel grid render failed ({type(e).__name__}: {e}); serial")
            for j in jobs:
                _render_chunk_grid(j)
    from ..progress import encode_frames_mp4
    encode_frames_mp4(frames_dir, out, fps=fps, crf=18, log=log)
    shutil.rmtree(frames_dir, ignore_errors=True)
    log(f"wrote {out}")
    return out


def rerender(traj_dir, ready_plys, out, *, mode="combined", nviews=3, opacity=0.45, fps=14,
             capture_every=20, labels=None, workers=4, log=_log):
    """Re-render an mp4 from a KEPT --keep-traj dir (pos_*.npy) + the ready PLYs (faces), WITHOUT re-running the
    sim. ``mode='combined'`` = all wraps alpha-blended together (the default render); ``mode='grid'`` = one row per
    wrap rendered alone (experimental, to see inside each). Both use ``nviews`` side-on views (equal rotations)."""
    import glob
    posf = sorted(glob.glob(os.path.join(traj_dir, "pos_*.npy")))
    if not posf:
        raise SystemExit(f"no pos_*.npy in {traj_dir}")
    Fs, caps, vcounts = [], [], []
    for p in ready_plys:
        V, F = read_ply(p)
        cf = p.replace(".ply", "_capverts.npy")
        cap = np.load(cf) if os.path.exists(cf) else np.zeros(len(V), bool)
        Fs.append(np.asarray(F, np.int64)); caps.append(cap); vcounts.append(len(V))
    offs = np.cumsum([0] + vcounts)
    nvert = int(np.load(posf[-1], mmap_mode="r").shape[0])
    if nvert != offs[-1]:
        raise SystemExit(f"traj frame has {nvert}v but the ready PLYs sum to {offs[-1]}v (wrong meshes?)")
    labs = labels or [f"m{i}" for i in range(len(ready_plys))]
    log(f"rerender [{mode}] {len(posf)} frames from {traj_dir}")
    if mode == "grid":
        mesh_blocks = [(Fs[m][~caps[m][Fs[m]].any(1)], Fs[m][caps[m][Fs[m]].any(1)],
                        _MESH_COLOURS[m % len(_MESH_COLOURS)]) for m in range(len(Fs))]
        return _grid_render(posf, mesh_blocks, offs, labs, out, nviews=nviews, opacity=opacity, fps=fps,
                            capture_every=capture_every, workers=workers, log=log)
    blocks = []                                                 # combined: faces into the STACKED index space
    for m in range(len(Fs)):
        Fl = Fs[m] + offs[m]; capf = caps[m][Fs[m]].any(1)
        blocks.append((Fl[~capf], Fl[capf], _MESH_COLOURS[m % len(_MESH_COLOURS)]))
    snaps = [(max(1, k * capture_every), posf[k], {}) for k in range(len(posf))]
    return render_animation_multi(snaps, blocks, out, title=os.path.splitext(os.path.basename(out))[0],
                                  fps=fps, nviews=nviews, opacity=opacity, workers=workers, log=log)


# ---------------------------------------------------------------- shared loop + helpers --
def _axial_pressure_cos(sim, s, total):
    """Step-scheduled COSINE ramp-down of the axial pressure component over the mould run: flat-high at the start
    (keeps full axial push while the body is still seating), steepest near the middle, settling toward the floor by
    the end. `axial_p_cur` = floor + (1-floor)·½(1+cos(π·s/total)); floor 1.0 = disabled (no ramp)."""
    fl = sim.axial_pressure_floor
    if fl < 1.0:
        sim.axial_p_cur = fl + (1.0 - fl) * 0.5 * (1.0 + float(np.cos(np.pi * s / max(1, total))))


def _contact_schedule(sim, s):
    """Contact ramp/refresh schedule -- identical in inflation and mould (off until contact_start, then ramp +
    periodic KD refresh)."""
    if sim.contact_k <= 0:
        return
    if s < sim.contact_start:
        sim.contact_cur = 0.0
    else:
        sim.contact_cur = sim.contact_k * min(1.0, (s - sim.contact_start) / max(1, sim.contact_ramp))
        if s == sim.contact_start or s % sim.contact_refresh == 0:
            sim.refresh_contacts()


def _run_phase(sim, steps, schedule, label, *, snaps, traj_dir, world=False,
               report_every=25, capture_every=0, log=_log):
    """The ONE per-step loop every driver reuses: ``schedule(sim, s)`` sets the time-varying params (pressure ramp
    / axial / contact / mould), then ``sim.step()``, then the UNIFIED progress line + snapshot capture into the
    shared ``snaps`` list (world coords when ``world`` -- so phases share one frame for a continuous video -- else
    normalised). Ends with a per-phase timing + diffeo summary. Returns sim."""
    t0 = time.time(); last_t, last_s = t0, 0
    for s in range(1, steps + 1):
        schedule(sim, s)
        sim.step()
        logit = (s % report_every == 0 or s == 1)
        capit = capture_every and (s % capture_every == 0 or s == 1)
        if logit or capit:
            d = sim.diagnostics()
            if logit:
                now = time.time(); rate = (s - last_s) / max(now - last_t, 1e-9); last_t, last_s = now, s
                log(_progress_line(label, s, steps, rate, d, len(sim.contact_pairs)))
            if capit and traj_dir is not None:
                X = (sim.world() if world else sim.numpy()).astype(np.float32)
                pf = os.path.join(traj_dir, f"pos_{len(snaps):04d}.npy")
                np.save(pf, X)
                snaps.append((s, pf, d))
    dt = time.time() - t0
    ok = sim.max_flip_sheet < 0.005; dc = _C['ok'] if ok else _C['bad']
    log(f"{_C['tot']}{label}: {steps} steps in {_fmt_hms(dt)} ({1000*dt/max(steps,1):.1f} ms/step, "
        f"{steps/max(dt,1e-9):.1f} st/s){_C['r']}; {dc}DIFFEO worst {100*(1-sim.max_flip_sheet):.3f}% per mesh "
        f"{[round(100*(1-x),3) for x in sim.max_flip_per_mesh]} {'OK' if ok else 'WATCH'}{_C['r']}")
    return sim


def _traj_dir(keep_traj, anim, capture_every, prefix):
    """Resolve the trajectory dir: the kept dir if requested, a tempdir if only an anim is wanted, else None."""
    import tempfile as _tf
    if keep_traj and capture_every:
        os.makedirs(keep_traj, exist_ok=True); return keep_traj
    # put the (large) pos_*.npy trajectory on DISK next to the output video, NOT in /tmp (often tmpfs -> RAM -> OOM)
    return _tf.mkdtemp(prefix=prefix, dir=(os.path.dirname(anim) or None)) if (anim and capture_every) else None


def _write_per_mesh(base, Vout, meshes, offs, suffix, kind, log):
    """Write each mesh's slice of the stacked world verts to ``{base}{suffix}_m{m}.ply`` (+ capverts)."""
    for m, (V, F, n_orig) in enumerate(meshes):
        pm = f"{base}{suffix}_m{m}.ply"
        write_ply(pm, Vout[offs[m]:offs[m + 1]], np.asarray(F, np.int64))
        np.save(pm.replace(".ply", "_capverts.npy"), np.arange(offs[m + 1] - offs[m]) >= n_orig)
    log(f"wrote {len(meshes)} {kind} meshes -> {base}{suffix}_m0..{len(meshes)-1}.ply (+capverts)")


def _blocks_for(meshes, offs, sheet_v_np):
    """Per-mesh (sheet-faces, cap-faces, colour) in the STACKED index space, for render_animation_multi."""
    blocks = []
    for m, (V, F, n_orig) in enumerate(meshes):
        Fl = np.asarray(F, np.int64) + offs[m]
        capf = ~(sheet_v_np[Fl]).all(1)
        blocks.append((Fl[~capf], Fl[capf], _MESH_COLOURS[m % len(_MESH_COLOURS)]))
    return blocks


def _finish_render(anim, snaps, blocks, keep_traj, traj_dir, fps, log):
    """Render all captured snaps to ONE mp4, then drop the tempdir unless the traj was kept."""
    import shutil as _sh
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    render_animation_multi(snaps, blocks, anim, title=os.path.splitext(os.path.basename(anim))[0], fps=fps, log=log)
    if not keep_traj:
        _sh.rmtree(traj_dir, ignore_errors=True)


# ---------------------------------------------------------------- driver ----------------
def run_multi(meshes, steps=5000, ramp=500, report_every=25, out=None, anim=None, capture_every=0,
              keep_traj=None, fps=14, device="cuda", voxel_um=8.64, log=_log, **kw):
    """Co-inflate ``meshes`` (list of (V,F,n_orig), radial order) with the settled single-wrap recipe + inter-mesh
    springs. Writes per-mesh inflated PLYs (``out`` with _m{idx}.ply) and, with ``anim``, a translucent mp4."""
    sim = MultiInflator(meshes, device=device, voxel_um=voxel_um, log=log, **kw)
    target_p = sim.pressure
    log(f"device={sim.dev} pressure={target_p} (ramp {ramp}) substeps={sim.substeps} dt={sim.dt} "
        f"damping={sim.damping} contact_start={sim.contact_start}")
    offs = np.cumsum([0] + [len(V) for (V, F, n) in meshes])
    traj_dir = _traj_dir(keep_traj, anim, capture_every, "multinflate_traj_")
    snaps = []

    def schedule(sim, s):
        frac = min(1.0, s / float(ramp)) if ramp else 1.0
        sim.pressure = target_p * frac
        sim.axial_stretch_cur = sim.axial_stretch * frac
        _contact_schedule(sim, s)

    _run_phase(sim, steps, schedule, "step", snaps=snaps, traj_dir=traj_dir, world=False,
               report_every=report_every, capture_every=capture_every, log=log)
    if out:
        _write_per_mesh(out[:-4] if out.endswith(".ply") else out, sim.world(), meshes, offs, "", "inflated", log)
    if anim and snaps:
        blocks = _blocks_for(meshes, offs, sim.sheet_v_np)
        del sim
        _finish_render(anim, snaps, blocks, keep_traj, traj_dir, fps, log)
        return None
    return sim


# ---------------------------------------------------------------- co-mould driver -------
def run_multi_mould(meshes, steps=1500, ramp=30, report_every=25, out=None, anim=None, capture_every=0,
                    keep_traj=None, fps=14, device="cuda", voxel_um=8.64, log=_log, **kw):
    """Co-MOULD pre-inflated (de-folded) nested wraps onto CONCENTRIC cylinders (one shared axis + centre, per-mesh
    radii, equal spacing) so they form ONE coherent nested-cylinder stack. The inter-mesh springs are KEPT ON
    (soft tension lets each wrap reach its own radius; stiff compression stops it crossing a neighbour -- right,
    since the cylinders are only ~1 pitch apart). Uses the settled mould recipe (MOULD_DEFAULTS). Writes per-mesh
    moulded PLYs (<out>_m{idx}.ply + capverts) and, with ``anim``, a translucent multi-colour render."""
    sim = MultiInflator(meshes, device=device, voxel_um=voxel_um, log=log, **kw)
    target_p = sim.pressure
    log(f"device={sim.dev} CO-MOULD: pressure={target_p}(ramp {ramp}) mould_k={sim.mould_k} scale={sim.mould_scale} "
        f"wall={sim.mould_wall} start={sim.mould_start} ramp={sim.mould_ramp} friction={sim.mould_friction} "
        f"plastic={sim.plastic} contact_start={sim.contact_start}")
    offs = np.cumsum([0] + [len(V) for (V, F, n) in meshes])
    traj_dir = _traj_dir(keep_traj, anim, capture_every, "multimould_traj_")
    snaps = []

    def schedule(sim, s):
        sim.pressure = target_p * (min(1.0, s / float(ramp)) if ramp else 1.0)
        _axial_pressure_cos(sim, s, steps)
        _contact_schedule(sim, s)
        if sim.mould_k > 0:
            if s == sim.mould_start:
                sim._fit_concentric_cylinders()                        # fit the concentric stack on the de-folded wraps
            if s >= sim.mould_start:
                sim.mould_cur = sim.mould_k * min(1.0, (s - sim.mould_start) / max(1, sim.mould_ramp))
                sim.plastic_cur = sim.plastic

    _run_phase(sim, steps, schedule, "step", snaps=snaps, traj_dir=traj_dir, world=False,
               report_every=report_every, capture_every=capture_every, log=log)
    df = sim.diagnostics()
    if sim.mould_c is not None:
        log(f"{_C['tot']}MOULD fill={df.get('fill_frac',0):.3f} meanR/R={df.get('meanr_over_R',0):.3f} "
            f"plastic_p50={df.get('plastic_p50',1):.3f} stretch_p99={df['stretch_p99']:.3f}{_C['r']}")
    if out:
        _write_per_mesh(out[:-4] if out.endswith(".ply") else out, sim.world(), meshes, offs, "", "moulded", log)
    if anim and snaps:
        blocks = _blocks_for(meshes, offs, sim.sheet_v_np)
        del sim
        _finish_render(anim, snaps, blocks, keep_traj, traj_dir, fps, log)
        return None
    return sim


# ---------------------------------------------------------------- fused continuous driver
def run_multi_inflate_mould(meshes, out=None, anim=None, capture_every=0, keep_traj=None, fps=14,
                            device="cuda", voxel_um=8.64, inter_max_um=1000.0,
                            local_radius_pow=0.0, local_radius_cap=8.0, cylinder_from_local_median=False,
                            cylinder_blend=True, cylinder_blend_s0=0.45, cylinder_blend_s1=0.70, cylinder_blend_g=1.0,
                            log=_log,
                            inflate_kw=None, mould_kw=None, inflate_steps=5000, inflate_ramp=500, mould_steps=1500,
                            mould_ramp=30, report_every=25):
    """ONE continuous co-inflation -> co-mould in a SHARED WORLD frame: inflate the nested wraps, then (with the
    axis+centre LOCKED from the inflation fit) co-mould them -- captured into a SINGLE trajectory in world coords
    and rendered as ONE continuous video, so there is no upside-down flip between the two phases. Physics of each
    phase is exactly the standalone recipe; only the cylinder radii/axis computation is the new concentric fit."""
    inflate_kw = dict(inflate_kw or {}); mould_kw = dict(mould_kw or {})
    inflate_kw["voxel_um"] = voxel_um; mould_kw["voxel_um"] = voxel_um   # both phases share the scan's L0 um pitch
    inflate_kw["inter_max_um"] = inter_max_um; mould_kw["inter_max_um"] = inter_max_um   # cut cross-region inter-springs
    inflate_kw["local_radius_pow"] = local_radius_pow; mould_kw["local_radius_pow"] = local_radius_pow  # thin-membrane relax (both)
    inflate_kw["cylinder_from_local_median"] = cylinder_from_local_median                               # size cyls from median local radius
    mould_kw["cylinder_from_local_median"] = cylinder_from_local_median
    for kk, vv in (("cylinder_blend", cylinder_blend), ("cylinder_blend_s0", cylinder_blend_s0),          # solidity-keyed median<->P90 blend
                   ("cylinder_blend_s1", cylinder_blend_s1), ("cylinder_blend_g", cylinder_blend_g)):
        inflate_kw[kk] = vv; mould_kw[kk] = vv
    inflate_kw["local_radius_cap"] = local_radius_cap; mould_kw["local_radius_cap"] = local_radius_cap
    offs = np.cumsum([0] + [len(V) for (V, F, n) in meshes])
    traj_dir = _traj_dir(keep_traj, anim, capture_every, "multi_im_traj_")
    snaps = []                                                         # shared across BOTH phases -> one video
    base = (out[:-4] if out.endswith(".ply") else out) if out else None

    # ===================== PHASE 1: co-inflation =====================
    log(f"{_C['tot']}===== PHASE 1 / co-inflation ({inflate_steps} steps) ====={_C['r']}")
    sim = MultiInflator(meshes, device=device, log=log, **inflate_kw)
    tp_i = sim.pressure

    def inflate_sched(sim, s):
        frac = min(1.0, s / float(inflate_ramp)) if inflate_ramp else 1.0
        sim.pressure = tp_i * frac
        sim.axial_stretch_cur = sim.axial_stretch * frac
        _contact_schedule(sim, s)

    _run_phase(sim, inflate_steps, inflate_sched, "inflate", snaps=snaps, traj_dir=traj_dir, world=True,
               report_every=report_every, capture_every=capture_every, log=log)
    c0_world = sim.mould_c0.detach().cpu().numpy() * sim.sim_scale + sim.center    # lock axis+centre (WORLD) for mould
    a0_world = sim.mould_a0.detach().cpu().numpy()
    Vout = sim.world()
    inflated = [(Vout[offs[m]:offs[m + 1]], np.asarray(meshes[m][1], np.int64), meshes[m][2]) for m in range(len(meshes))]
    if base:
        _write_per_mesh(base, Vout, meshes, offs, "_inflated", "inflated", log)
    log(f"{_C['ok']}inflation done; locked axis={np.round(a0_world/np.linalg.norm(a0_world),3)}{_C['r']}")
    del sim
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ===================== PHASE 2: co-mould (axis locked from inflation) =====================
    log(f"{_C['tot']}===== PHASE 2 / co-mould ({mould_steps} steps, axis locked) ====={_C['r']}")
    msim = MultiInflator(inflated, device=device, log=log,
                         locked_axis_centre_world=(c0_world, a0_world), **mould_kw)
    tp_m = msim.pressure

    def mould_sched(sim, s):
        sim.pressure = tp_m * (min(1.0, s / float(mould_ramp)) if mould_ramp else 1.0)
        _axial_pressure_cos(sim, s, mould_steps)
        _contact_schedule(sim, s)
        if sim.mould_k > 0:
            if s == sim.mould_start:
                sim._fit_concentric_cylinders()
            if s >= sim.mould_start:
                sim.mould_cur = sim.mould_k * min(1.0, (s - sim.mould_start) / max(1, sim.mould_ramp))
                sim.plastic_cur = sim.plastic

    _run_phase(msim, mould_steps, mould_sched, "mould", snaps=snaps, traj_dir=traj_dir, world=True,
               report_every=report_every, capture_every=capture_every, log=log)
    df = msim.diagnostics()
    if msim.mould_c is not None:
        log(f"{_C['tot']}MOULD fill={df.get('fill_frac',0):.3f} meanR/R={df.get('meanr_over_R',0):.3f} "
            f"plastic_p50={df.get('plastic_p50',1):.3f} stretch_p99={df['stretch_p99']:.3f}{_C['r']}")
    if base:
        _write_per_mesh(base, msim.world(), inflated, offs, "", "moulded", log)

    # ===================== ONE continuous render over ALL world snaps (both phases) =====================
    if anim and snaps:
        blocks = _blocks_for(inflated, offs, msim.sheet_v_np)
        del msim
        _finish_render(anim, snaps, blocks, keep_traj, traj_dir, fps, log)
        return None
    return msim


# ---------------------------------------------------------------- synthetic validation --
def synthetic_nested_tubes(radii=(1.0, 1.6, 2.2), length=6.0, bend=0.8, squash=0.3, log=_log):
    """Three CONCENTRIC bent+squashed tubes at increasing radius, CONSTANT radial spacing, and the SAME length +
    bend + squash -- so at generation they are wider-only as they go out, never taller (all span the same z). The
    bend gives real de-folding work; the axial extent then GROWS as the tubes unbend (expected -- the support
    springs bound it). Each is capped watertight. Cheap end-to-end check: nesting preserved, no interpenetration,
    diffeo OK."""
    from .inflate import synthetic_bent_tube, close_holes
    meshes = []
    for R in radii:
        V, F = synthetic_bent_tube(length=length, radius=R, bend=bend, squash=squash)
        ext = V.max(0) - V.min(0)
        log(f"[synthetic] tube r={R}: {len(V):,}v  extent dx,dy,dz = {ext[0]:.2f}, {ext[1]:.2f}, {ext[2]:.2f}")
        V2, F2, n = close_holes(V, F, log=lambda *_: None)
        meshes.append((V2, F2, n))
    return meshes


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Co-inflate nested winding-level wraps (multi-balloon).")
    ap.add_argument("plys", nargs="*", help="preprocessed ready PLYs in RADIAL order (inner->outer)")
    ap.add_argument("--capverts", nargs="*", default=None, help="matching _capverts.npy per PLY (sets n_orig)")
    ap.add_argument("--synthetic", action="store_true", help="use 3 synthetic nested tubes instead of PLYs")
    ap.add_argument("--out", help="output PLY base (writes <base>_m{idx}.ply)")
    ap.add_argument("--anim", help="output mp4 (translucent multi-colour)")
    ap.add_argument("--capture-every", type=int, default=0)
    ap.add_argument("--keep-traj", default=None)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--ramp", type=int, default=500)
    ap.add_argument("--pressure", type=float, default=0.5)
    ap.add_argument("--inter-frac", type=float, default=0.10)
    ap.add_argument("--inter-compliance", type=float, default=None,
                    help="inter-mesh spring COMPRESSION compliance (anti-interpenetration); default = membrane edge")
    ap.add_argument("--inter-tension-compliance", type=float, default=3e-2,
                    help="inter-mesh spring TENSION compliance (soft so a neighbour isn't sucked toward the middle)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fps", type=int, default=14)
    a = ap.parse_args()
    if a.synthetic:
        meshes = synthetic_nested_tubes()
    else:
        if not a.plys:
            ap.error("give preprocessed PLYs in radial order, or --synthetic")
        meshes = []
        for i, p in enumerate(a.plys):
            V, F = read_ply(p)
            if a.capverts and i < len(a.capverts):
                mask = np.load(a.capverts[i]); n = int(np.argmax(mask)) if mask.any() else len(mask)
            else:
                n = len(V)
            meshes.append((V, F, n))
    run_multi(meshes, steps=a.steps, ramp=a.ramp, out=a.out, anim=a.anim, capture_every=a.capture_every,
              keep_traj=a.keep_traj, fps=a.fps, device=a.device, pressure=a.pressure,
              inter_frac=a.inter_frac, inter_compliance=a.inter_compliance,
              inter_tension_compliance=a.inter_tension_compliance)


if __name__ == "__main__":
    main()
