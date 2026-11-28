"""Balloon inflation of a genus-0 sheet mesh (Stage A: pure inflation, diffeomorphism watchdog).

Core idea (thermoforming, phase 1 only): take the genus-0 trimesh AS IS, treat its NODES as molecules of an
elastic membrane and its EDGES as the molecular links (springs at the original edge length), and push every
FACE outward with a pressure force. No hole filling, no caps, no centreline/axis fit, no parametrisation, no
end-loop pulling or planarity, no shape assumptions. The sheet just stretches and billows; folded/spiralled
layers get pushed apart. The whole point is to keep the deformation a DIFFEOMORPHISM so we can later suck it
onto an ideal cylinder, remesh there, and carry the grid back by vertex identity.

Model (one-sided normal pressure + elastic edges, solved with XPBD on the GPU):
  - edges = distance constraints, rest length = ORIGINAL edge length (XPBD compliance = 1/stiffness).
  - pressure = per-face f = p * A_f * n_f (A_f area, n_f the consistently-oriented face normal), split to its
    three vertices. An open disk has no enclosed volume, so this is a one-sided normal push, not a volume term.
  - inverse mass = 1 / (barycentric vertex area); boundary vertices are FREE (no pinning).
  - integrator: substepped XPBD, distance constraints solved Jacobi-style (fully parallel) with under-relax.

Diffeomorphism watchdog (per substep):
  - face-normal flip vs the PREVIOUS step: min_f dot(n_t, n_{t-1}); < 0 means a triangle flipped -> not a diffeo.
  - min face area (degeneracy guard) and edge-stretch distribution (how evenly the grid will come out).
Stage A does NOT include self-contact; in free space a single non-touching sheet cannot self-intersect, so the
watchdog above is sufficient to validate inflation itself. Stage B adds the IPC barrier (vertex-triangle
log-barrier + CCD step filter) before running on the real self-touching spiral.

Solver choice: PyTorch CUDA (already in the stack; autodiff helps the later fit). ~1M verts wants decimation
on an 8 GB card; validate small first (--synthetic, then a decimated real patch).
"""
import os
import time
import argparse
import collections

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .handle_removal import read_ply, write_ply, genus_stats, _vertex_normals


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------- topology / masses ----
def build_edges(F):
    """Unique undirected edges (M,2) and, for each, the incident-edge count per vertex (for Jacobi averaging)."""
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E = np.unique(E, axis=0)
    return E


def vertex_areas(V, F):
    """Barycentric vertex area: 1/3 of each incident face area (for mass)."""
    fa = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    va = np.zeros(len(V))
    np.add.at(va, F[:, 0], fa / 3.0)
    np.add.at(va, F[:, 1], fa / 3.0)
    np.add.at(va, F[:, 2], fa / 3.0)
    return va, fa


# ---------------------------------------------------------------- hole closing ---------
def _boundary_loops_ordered(F):
    """Ordered vertex loops of every open boundary (edges used by exactly one face)."""
    from collections import defaultdict
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(E, axis=0, return_counts=True)
    Eb = uniq[cnt == 1]
    adj = defaultdict(list)
    for a, b in Eb:
        adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
    seen, loops = set(), []
    for start in list(adj):
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            cur, prev = nxt[0], cur
            loop.append(cur); seen.add(cur)
        if len(loop) >= 3:
            loops.append(np.array(loop, np.int64))
    return loops


def fix_normals(V, F, log=_log):
    """BACKSTOP that orients a CLOSED mesh so face normals point OUTWARD, via the enclosed-volume sign. The
    PRIMARY, principled orientation is done upstream against the winding field itself (increasing theta =
    outward) in marching_cubes._orient_toward_increasing_field; this is the defence-in-depth check for meshes
    that reached inflation from elsewhere (hand-made, re-exported, a tool that re-wound faces, or a raw PLY).
    WHY IT MATTERS: inflation pressure is p*A*n, so it inflates ONLY when n is outward; with inward normals
    (negative signed volume) pressure SUCKS the balloon through a degenerate collapsed state and re-inflates it
    INSIDE-OUT, mangling high-area/high-curvature regions (it silently wrecked the scroll bottom). The winding
    is globally consistent, so one global flip fixes the sign. Signed volume via the divergence theorem
    (origin-independent for a closed surface). Returns F (winding flipped iff it was inward). See CLAUDE.md
    "Mesh orientation convention"."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol6 = float(np.einsum('ij,ij->i', np.cross(A, B), C).sum())   # 6 * signed enclosed volume (divergence theorem)
    if vol6 < 0:                                                   # <0 => normals point INWARD => pressure would SUCK
        log(f"fix_normals: signed volume {vol6/6:.3e} < 0 (normals INWARD) -> flipping winding to point OUTWARD")
        return F[:, [0, 2, 1]]                                     # swap two cols => reverse winding => flip normals
    log(f"fix_normals: signed volume {vol6/6:.3e} >= 0 (normals already outward)")
    return F


def _count_inconsistent(V, F):
    """Number of MANIFOLD edges (shared by exactly 2 faces) whose two faces traverse the edge in the SAME
    direction. For a consistently-wound surface this is 0: neighbours share an edge as u->v and v->u, so their
    normals agree. A nonzero count means some face's winding is reversed relative to its neighbour -> its normal
    points the opposite way -> under pressure it inflates INWARD (a local collapse/spike). Non-manifold edges
    (>2 faces, or boundary) are ignored -- their orientation is intrinsically ambiguous."""
    nV = len(V)
    de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])   # directed edges of every face
    lo = np.minimum(de[:, 0], de[:, 1]); hi = np.maximum(de[:, 0], de[:, 1])
    key = lo.astype(np.int64) * nV + hi.astype(np.int64)             # undirected edge id
    sign = (de[:, 0] < de[:, 1]).astype(np.int8)                     # direction the face traverses it
    o = np.argsort(key, kind="stable"); ks = key[o]; ss = sign[o]
    start = np.concatenate([[0], np.where(np.diff(ks) != 0)[0] + 1, [len(ks)]])
    man = np.where(np.diff(start) == 2)[0]                           # edges used by exactly 2 faces
    return int((ss[start[man]] == ss[start[man] + 1]).sum())         # same direction => inconsistent


def orient_consistent(V, F, log=_log):
    """GUARD: make winding LOCALLY consistent (every manifold edge's two faces agree) BEFORE the global sign fix.
    close_holes' fan caps are built to match the sheet winding, so this is normally a no-op (0 inconsistent);
    but a SINGLE reversed face normal makes that one face inflate INWARD under pressure -- a local collapse/spike
    that fix_normals' GLOBAL sign flip cannot repair (a global flip preserves relative inconsistency). So we
    check, and if any inconsistency is found we repair it by orientation propagation (igl.bfs_orient: BFS over
    face adjacency, flipping any neighbour whose shared edge is co-directed), then re-count to confirm. Returns
    consistently-wound F; pair with fix_normals (sets the global OUTWARD sign)."""
    nbad = _count_inconsistent(V, F)
    if nbad == 0:
        log(f"orient_consistent: 0 inconsistent manifold edges (winding is locally consistent)")
        return F
    log(f"orient_consistent: {nbad} INCONSISTENT manifold edges -> repairing by orientation propagation")
    try:
        import igl                                                   # same libigl binding handle_removal uses
        FF, _ = igl.bfs_orient(np.ascontiguousarray(F, np.int64))    # consistently orient each component
        F = np.asarray(FF, np.int64)
    except Exception as e:                                           # fail LOUD: inflating an inconsistent mesh is worse
        raise RuntimeError(f"orient_consistent: {nbad} inconsistent edges but could not repair "
                           f"(igl.bfs_orient unavailable: {e}); install igl or fix the mesh before inflating")
    nbad2 = _count_inconsistent(V, F)
    log(f"orient_consistent: after repair {nbad2} inconsistent manifold edges remain")
    return F


def close_holes(V, F, log=_log):
    """Make the mesh watertight (TRUE balloon) by fan-capping EVERY boundary loop with one centroid vertex.
    Watertight by construction (each boundary edge gets exactly one cap triangle), and we keep every cap face
    (dropping slivers re-opens holes; slivers are force-free via area-weighting). Caps are scaffolding appended
    after the real vertices (indices untouched for read-off) and dropped at read-off. Orientation is then made
    locally consistent (orient_consistent) and set outward (fix_normals). NOTE: big holes cone into large
    triangles whose apex can cross the sheet -- a known, SEPARATE issue (disk caps are the eventual fix but need
    non-exploding handling; soft disks blew up and rigid caps twist the sheet).
    Returns (V2, F2, n_orig): real sheet is V2[:n_orig]; every vertex index >= n_orig is fill."""
    n_orig = len(V)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    # drop degenerate (near-zero-area) sliver faces -- real decimated meshes have them and their undefined
    # normals poison the pressure/watchdog. Any gap this opens is re-closed by the fan-cap below.
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area2 = np.linalg.norm(cr, axis=1)
    good = area2 > 1e-4 * np.median(area2[area2 > 0])
    if (~good).any():
        log(f"close_holes: dropping {int((~good).sum())} degenerate faces")
        F = F[good]
    # directed face edges; a boundary edge is one whose undirected key is used by exactly one face
    de = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(de, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bde = de[cnt[inv] == 1]                                   # directed boundary edges u->v
    if len(bde) == 0:
        log("close_holes: already watertight")
        Vf = np.asarray(V, float)
        return Vf, fix_normals(Vf, orient_consistent(Vf, F, log), log), n_orig   # local-consistent, then outward
    # Group boundary vertices into loops (connected components) and fan-cap each with one centroid vertex.
    # Watertight by construction; we KEEP every cap face (even near-degenerate slivers -- dropping them re-opens
    # the hole; slivers are force-free via area-weighting). This is the stable, proven-nice baseline. Big holes
    # cone into large triangles whose apex can cross the sheet -- that is a known, separate issue (caps are
    # dropped at read-off); a subdivided/disk cap is the eventual fix but needs careful, non-exploding handling.
    V = np.asarray(V, float)
    bv = np.unique(bde)
    remap = -np.ones(bv.max() + 1, np.int64); remap[bv] = np.arange(len(bv))
    A = coo_matrix((np.ones(len(bde)), (remap[bde[:, 0]], remap[bde[:, 1]])), shape=(len(bv),) * 2)
    nloops, lab = connected_components(A + A.T, directed=False)
    cent = np.zeros((nloops, 3)); np.add.at(cent, lab, V[bv]); cent /= np.bincount(lab, minlength=nloops)[:, None]
    apex = n_orig + lab[remap[bde[:, 0]]]                     # each boundary edge's loop centroid (a fill vertex)
    cap = np.stack([bde[:, 1], bde[:, 0], apex], axis=1)      # (v, u, centroid): watertight fan, matching winding
    V2 = np.vstack([V, cent]); F2 = np.vstack([F, cap]).astype(np.int64)
    log(f"close_holes: capped {nloops} hole(s) with {len(bde)} fan cap faces; "
        f"verts {len(V)}->{len(V2)} ({nloops} fill) faces {len(F)}->{len(F2)}")
    F2 = orient_consistent(V2, F2, log)                     # GUARD: locally consistent (no lone reversed cap face)
    F2 = fix_normals(V2, F2, log)                            # then set the GLOBAL sign so normals point OUTWARD
    return V2, F2, n_orig


# ---------------------------------------------------------------- the GPU simulation ---
class Inflator:
    def __init__(self, V, F, device="cuda",
                 pressure=0.02, edge_compliance=1e-5, edge_compliance_power=0.0,
                 local_radius_pow=0.0, local_radius_cap=8.0, plastic=0.0, damping=0.985,
                 dt=0.02, substeps=1, iters=24, sor=1.0, n_orig=None,
                 cap_compliance=None, cap_planar=False, cap_rigid=False, cap_pressure=1.0, end_pull=0.0,
                 axial_stretch=0.0,
                 contact=0.0, contact_dist=3.0, contact_refresh=25, contact_dot=-0.5,
                 contact_start=0, contact_ramp=300,
                 mould=0.0, mould_scale=1.05, mould_start=0, mould_ramp=400, mould_axis_refresh=0,
                 mould_wall=0.12, mould_set=0.0, mould_friction=0.0, friction_fill_power=0.0, set_freeze=False,
                 nonmanifold_pressure=0.0, zero_pressure_faces=None, flow_damp=0.0,
                 support_cylinder=0.0, support_frac=0.02, support_slack=1.0, support_creep=False,
                 support_mould=False, support_pull_soft=30.0):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        Fnp = np.asarray(F, np.int64)
        self.Fnp = Fnp
        self.F = torch.as_tensor(F, dtype=torch.long, device=self.dev)
        # which faces are fill scaffolding (touch a cap vertex, index >= n_orig) vs the real sheet
        self.n_orig = int(n_orig) if n_orig is not None else len(V)
        cap_face_np = (Fnp >= self.n_orig).any(1)
        self.cap_face = torch.as_tensor(cap_face_np, device=self.dev)
        # per-face pressure multiplier: push the caps harder so they stretch the sheet ends taut
        self.face_pscale = torch.ones(len(Fnp), device=self.dev)
        self.face_pscale[self.cap_face] = float(cap_pressure)
        # AMBIGUOUS-FACE SAFEGUARD: a face incident to a NON-MANIFOLD edge (an edge shared by >2 faces, i.e. a
        # self-touch junction) has no well-defined outward side, so pressure p*A*n there could push the WRONG
        # way (a local inward suck / spike). We give those faces ZERO pressure (nonmanifold_pressure, default 0)
        # and let them be dragged into place purely by their edge-springs to well-defined neighbours -- the mesh
        # stays connected, so those nodes still move; they just are not DRIVEN by an untrustworthy normal. A
        # wrong-direction push is far worse than none. (Sliver faces are already ~force-free via area-weighting.)
        de = np.concatenate([Fnp[:, [0, 1]], Fnp[:, [1, 2]], Fnp[:, [2, 0]]])
        fid = np.tile(np.arange(len(Fnp)), 3)
        key = np.minimum(de[:, 0], de[:, 1]).astype(np.int64) * len(V) + np.maximum(de[:, 0], de[:, 1])
        o = np.argsort(key, kind="stable"); ks = key[o]; fo = fid[o]
        start = np.concatenate([[0], np.where(np.diff(ks) != 0)[0] + 1, [len(ks)]]); cnt = np.diff(start)
        amb = np.zeros(len(Fnp), bool)
        for e in np.where(cnt > 2)[0]:                              # each non-manifold edge: flag all its faces
            amb[fo[start[e]:start[e] + cnt[e]]] = True
        if amb.any():
            self.face_pscale[torch.as_tensor(amb, device=self.dev)] = float(nonmanifold_pressure)  # 0 => no push
            _log(f"ambiguous faces (non-manifold-incident): {int(amb.sum())}/{len(Fnp)} -> pressure x{nonmanifold_pressure}")
        # INWARD-FACE GUARD: faces whose normal points inward (n.grad(theta)<0; precomputed against the field in
        # preprocess, see marching_cubes.field_inward_mask) get ZERO pressure. Pressure p*A*n would drive them the
        # WRONG way (inward) and make them cross/wrap -- huge jumps. With no push they are just dragged OUTWARD by
        # their edge-springs to the outward-pushed majority (the mesh is connected), which is the whole point.
        if zero_pressure_faces is not None:
            zpf = np.asarray(zero_pressure_faces, bool)
            assert len(zpf) == len(Fnp), f"zero_pressure_faces has {len(zpf)} entries, mesh has {len(Fnp)} faces"
            self.face_pscale[torch.as_tensor(zpf, device=self.dev)] = 0.0
            _log(f"inward-face guard: {int(zpf.sum())}/{len(Fnp)} inward-pointing faces -> zero pressure")
        E = build_edges(F)
        self.E = torch.as_tensor(E, dtype=torch.long, device=self.dev)
        # Normalise to a canonical extent (~6, matching the synthetic) so the tuned pressure/compliance/dt
        # transfer across meshes: the pressure acceleration is ~p/3 in ABSOLUTE units (A_f/A_v is scale-free),
        # so on a 23k-voxel scroll it would be invisible without this. Output is rescaled back to world coords.
        Vc = np.asarray(V, float)
        self.center = Vc.mean(0)
        self.sim_scale = max(float((Vc.max(0) - Vc.min(0)).max()) / 6.0, 1e-9)
        Vn = (Vc - self.center) / self.sim_scale
        va, _ = vertex_areas(Vn, F)
        self.X0 = torch.as_tensor(Vn, dtype=torch.float32, device=self.dev)
        self.X = self.X0.clone()
        self.Xprev = self.X.clone()
        self.vel = torch.zeros_like(self.X)
        # AREA-WEIGHTED mass, only a TINY NaN-guard floor (NOT a sane cap). With area-weighted force this gives
        # accel = p/rho UNIFORMLY for every face regardless of size -> small bend-faces push exactly as hard as
        # big ones, so bends aren't muted. It's self-limiting: a vertex ringed by slivers has ~0 force AND ~0
        # mass -> ~0 accel (no blowup), while a real small bend-face gets the full p/rho push. (A hard floor
        # instead raised small-face mass without raising their force -> they under-accelerated -> stiff patches.)
        mbar = float(va[va > 0].mean())
        self.mbar = mbar
        m = torch.as_tensor(np.maximum(va, 1e-6 * mbar), dtype=torch.float32, device=self.dev)
        self.winv = 1.0 / m
        # rest lengths
        d0 = self.X0[self.E[:, 0]] - self.X0[self.E[:, 1]]
        self.L0 = torch.linalg.norm(d0, dim=1).clamp_min(1e-12)
        self.com0 = self.X0.mean(0, keepdim=True)   # original centroid, to remove rigid drift
        self.max_move = 3.0 * float(self.L0.mean())  # per-substep displacement cap (speed limit)
        # PLASTICITY (thermoforming): a stretched sheet edge lets its REST length creep toward the current length
        # (tensile-only, stress relaxation), so the sheet FLOWS onto the mould wall and SETS there with low stress
        # instead of springing back -- a pure-elastic membrane cannot inflate ~1.4x (it sits at a low-stretch
        # equilibrium / goes unstable). Self-limiting: once the sheet is against the wall, ln stops growing and L0
        # catches up so the creep -> 0. L0_orig is kept so 'plastic strain' (L0/L0_orig) is reported separately
        # from the elastic stretch (ln/L0, which stays ~1). Clamped so no edge grows past 5x its original length.
        self.plastic = float(plastic)
        self.plastic_cur = 0.0                        # ramped value set by run()
        self.L0_orig = self.L0.clone()
        # per-edge compliance: cap (fill) edges can be a different material than the sheet
        self.cap_edge = (self.E >= self.n_orig).any(1)
        self.cap_compliance = cap_compliance
        self.edge_compliance_power = float(edge_compliance_power)
        self._set_edge_compliance(float(edge_compliance))        # fills self.alpha_e (rebuilt at stage 2 if looser)
        self.local_radius_pow = float(local_radius_pow)
        self.local_radius_cap = float(local_radius_cap)
        if self.local_radius_pow != 0.0:
            self._apply_local_radius_compliance(self.local_radius_pow, self.local_radius_cap)
        # cap treatments (the fill is now a SUBDIVIDED disk, no single apex -> no coning singularity).
        #   cap_rigid : snap each cap (one connected fill component + its rim) to a best-fit SIMILARITY of
        #               its rest shape each step -- a rigid flat disk free to translate, rotate AND grow.
        #   otherwise : the cap is just soft material (set cap_compliance high) -> it bulges into a dome.
        self.cap_rigid = bool(cap_rigid)
        self.cap_nbodies = 0
        if self.cap_rigid and cap_face_np.any():
            capF = Fnp[cap_face_np]
            vids = np.unique(capF)
            remap = -np.ones(int(vids.max()) + 1, np.int64); remap[vids] = np.arange(len(vids))
            e = np.vstack([capF[:, [0, 1]], capF[:, [1, 2]], capF[:, [2, 0]]])   # vectorised, no py loop
            ii, jj = remap[e[:, 0]], remap[e[:, 1]]
            G = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(vids),) * 2)
            ncomp, lab = connected_components(G + G.T, directed=False)            # one body per connected cap
            order = np.argsort(lab, kind="stable")                               # group vertices by body
            self.cap_flat = torch.as_tensor(vids[order], dtype=torch.long, device=self.dev)
            self.cap_seg = torch.as_tensor(lab[order], dtype=torch.long, device=self.dev)
            self.cap_nbodies = int(ncomp)
            self.cap_cnt = torch.bincount(self.cap_seg, minlength=ncomp).clamp_min(1)
            P0 = self.X0[self.cap_flat]
            c0 = torch.zeros(ncomp, 3, device=self.dev); c0.index_add_(0, self.cap_seg, P0)
            c0 /= self.cap_cnt[:, None]
            self.cap_Q0 = P0 - c0[self.cap_seg]                                   # centred rest shape, flat
            self.cap_q0sq = torch.zeros(ncomp, device=self.dev)
            self.cap_q0sq.index_add_(0, self.cap_seg, (self.cap_Q0 ** 2).sum(1))
            self.cap_q0sq = self.cap_q0sq.clamp_min(1e-12)
        # AXIAL END-PULL: pull the two tube MOUTHS apart to straighten hairpin folds (pressure can't open them).
        # The two ends = the cap components at the extremes of the longest (tube) axis.
        self.end_pull = float(end_pull)
        self.end_pull_cur = float(end_pull)
        # AXIAL STRETCH FIELD (gentle DISTRIBUTED replacement for end-pull): every vertex gets a small force along
        # the tube axis proportional to its signed distance from the axial centre (ends pulled outward, middle ~0),
        # so the tube stays extended as a UNIFORM stretch instead of yanking the 2 end-caps through the sheet. Kept
        # small so it can't overpower an S-bend and drag a fold the wrong way in z (which would undo the debending).
        self.axial_stretch = float(axial_stretch)
        self.axial_stretch_cur = float(axial_stretch)
        _Qs = self.X0[:self.n_orig] - self.X0[:self.n_orig].mean(0, keepdim=True)
        _evec = torch.linalg.eigh(_Qs.T @ _Qs)[1][:, -1]           # principal eigenvector = tube axis
        self.stretch_axis = _evec / torch.linalg.norm(_evec).clamp_min(1e-9)
        _s0 = self.X0[:self.n_orig] @ self.stretch_axis
        self.stretch_half = float((0.5 * (_s0.max() - _s0.min())).clamp_min(1e-9).item())
        _s0_all = self.X0 @ self.stretch_axis                     # FIXED initial axial coord per vertex (all verts),
        self.stretch_s0 = _s0_all - _s0_all.mean()                # centred. Using the INITIAL (not current) z avoids
        #   the positive-feedback runaway where force grows as a vertex moves out and the end-caps fly off.
        if self.end_pull > 0 and cap_face_np.any():
            capF = Fnp[cap_face_np]
            vids = np.unique(capF)
            remap = -np.ones(int(vids.max()) + 1, np.int64); remap[vids] = np.arange(len(vids))
            e = np.vstack([capF[:, [0, 1]], capF[:, [1, 2]], capF[:, [2, 0]]])
            G = coo_matrix((np.ones(len(e)), (remap[e[:, 0]], remap[e[:, 1]])), shape=(len(vids),) * 2)
            nc, lab = connected_components(G + G.T, directed=False)
            cent = np.zeros((nc, 3)); np.add.at(cent, lab, Vn[vids]); cent /= np.bincount(lab, minlength=nc)[:, None]
            axis = int(np.argmax(Vn.max(0) - Vn.min(0)))          # longest extent = the tube axis
            lo_c, hi_c = int(np.argmin(cent[:, axis])), int(np.argmax(cent[:, axis]))
            self.pull_lo = torch.as_tensor(vids[lab == lo_c], dtype=torch.long, device=self.dev)
            self.pull_hi = torch.as_tensor(vids[lab == hi_c], dtype=torch.long, device=self.dev)
        # incident-edge count per vertex (Jacobi averaging denom)
        cnt = torch.zeros(len(V), device=self.dev)
        cnt.scatter_add_(0, self.E[:, 0], torch.ones(len(E), device=self.dev))
        cnt.scatter_add_(0, self.E[:, 1], torch.ones(len(E), device=self.dev))
        self.ecount = cnt.clamp_min(1.0)
        # params
        self.pressure = float(pressure)
        self.alpha = float(edge_compliance)
        self.damping = float(damping)
        self.flow_damp = float(flow_damp)                   # damp vertices moving AGAINST the local flow (see _damp_against_flow)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.iters = int(iters)
        self.sor = float(sor)
        # IPC-style self-contact: repel close OPPOSING-normal (facing-wall) vertex pairs so folds can't clamp
        # or interpenetrate. Pairs are (re)detected every contact_refresh steps by KD-tree + normal test.
        self.contact_k = float(contact)
        self.contact_cur = float(contact)                          # ramped value (set by run())
        self.d_hat = float(contact_dist) * float(self.L0.mean())   # activation distance (multiple of mean edge)
        self.contact_refresh = int(contact_refresh)
        self.contact_dot = float(contact_dot)
        self.contact_start = int(contact_start)     # warm-up: IPC stays OFF until this step (inflate first)
        self.contact_ramp = int(contact_ramp)       # then ramp contact stiffness in over this many steps
        self.contact_pairs = torch.empty((0, 2), dtype=torch.long, device=self.dev)
        a0, n0 = self._face_normals(self.X)
        self.nprev = n0
        self.area_med0 = float(a0[~self.cap_face].median().item()) if (~self.cap_face).any() else float(a0.median())
        self.worst_sheet = 1.0; self.worst_cap = 1.0          # min n.n' (kept for reference; dominated by slivers)
        self.step_dot_sheet = 1.0; self.step_dot_cap = 1.0
        # DIFFEO QUALITY = FRACTION of REAL (non-sliver) sheet faces that flipped this step (min-dot is useless:
        # a few degenerate slivers always sit at n.n'<0, so the min always trips). We count only faces whose area
        # is a real fraction of the median -- slivers have meaningless normals -- and track the WORST (max) flip
        # fraction over the run. 'pct diffeo' = 100*(1 - that fraction).
        self.step_flip_sheet = 0.0; self.max_flip_sheet = 0.0
        self.n_sliver_sheet = 0
        # CYLINDER MOULD (thermoforming step 2): suck the (already-inflated) sheet radially OUTWARD onto an
        # ideal straight cylinder. Axis = PCA of the SHEET vertices (moments); radius = mould_scale * P99(radial)
        # so the cylinder sits just OUTSIDE the mesh and the pull is outward everywhere (a 'suck'). Only the real
        # sheet is pulled (caps excluded). The cylinder is scaffolding to define the (theta,z) lattice -- it needs
        # the map to stay INJECTIVE, not isometric, so 'slightly larger' is safe. Pulling off-axis excursions of a
        # residual bend toward a straight axis also straightens the tube. IPC + the diffeo watchdog stay on.
        self.mould_k = float(mould)
        self.mould_cur = 0.0
        self.mould_scale = float(mould_scale)
        self.mould_start = int(mould_start)
        self.mould_ramp = int(mould_ramp)
        self.mould_axis_refresh = int(mould_axis_refresh)
        self.mould_wall = float(mould_wall)          # containment band (fraction of R) just inside the wall
        # SET-ON-CONTACT (thermoforming): the mould wall is frictionless, so with continued pressure/plastic flow
        # the stuck sheet SLIDES on the wall and un-stuck folds get pushed inward (a wrong equilibrium). Fix =
        # freeze each vertex where it first touches the cold mould: once in contact, ramp its set_frac 0->1 at
        # mould_set/step; a set vertex is pinned onto the wall (radial snap to R, kept (theta,z)) and immobilised
        # (inverse mass -> 0, velocity killed), so it can neither slide nor retract while the free material drapes
        # into the gaps. This is friction taken to its limit (stick), i.e. vacuum-forming's contact-freeze.
        self.mould_set = float(mould_set)
        self.set_freeze = bool(set_freeze)                          # True = old hard infinite-stick; else snap+friction
        self.set_frac = torch.zeros(self.n_orig, device=self.dev)   # per sheet vertex, 0=free 1=committed
        self.winv0 = self.winv.clone()
        # COULOMB mould friction (finite, the proper model vs the infinite 'set'): the wall resists TANGENTIAL
        # motion of a contact vertex up to mu * |normal force|. Below that it sticks; a strongly-driven region can
        # still creep along the wall, but not enough to let other parts fold in. mu = mould_friction; 0 = frictionless.
        # friction_fill_power>0 ramps mu UP with the global fill (mu_eff = mu * fill^power): low friction early so the
        # sheet flows freely to the wall (reaches high fill), rising as it sticks to lock the drape in (annealing).
        self.mould_friction = float(mould_friction)
        self.friction_fill_power = float(friction_fill_power)
        # The cylinder is fit at the STAGE-2 boundary (mould_start), on the DE-FOLDED tube -- not here on the raw
        # folded mesh. Until then mould_cyl is None and every mould term no-ops (stage 1 = pure inflation).
        self.mould_cyl = None

        # SUPPORT CYLINDER (opt-in): a large, FIXED virtual cylinder around the whole sheet, with a LEASH from
        # ~support_frac of the sheet vertices to a fixed point on its wall. A leash does NOTHING at rest -- it is
        # slack (rest length = its own initial length), zero force, no pull and no push. It only engages when its
        # molecule tries to move FURTHER from its fixed anchor than that -- then it goes taut with the same tensile
        # stiffness as a mesh edge and holds, a backstop against runaway / super-stretch. The anchor being IMMOVABLE
        # is the whole point: a mesh edge to a neighbour cannot catch a fold that runs away as a block (its internal
        # edges don't stretch), but the fold cannot run away from the fixed frame. Bound ONCE at the initial state
        # and never re-bound; the cylinder never moves. Vertices are sampled UNIFORMLY over the sheet (one leash
        # each) so coverage is even and inner folds are caught too -- NOT nearest-to-cylinder, which collapses onto
        # the outer envelope and leaves the folds we care about untethered.
        self.sup_v = None
        self.sup_alpha = float(edge_compliance)                      # strings share the membrane edge stiffness
        self.sup_creep = bool(support_creep)
        self.support_mould = bool(support_mould)
        self._support_frac = float(support_frac)
        self._support_slack = float(support_slack)
        self.sup_soft_max = float(support_pull_soft)   # peak softness (x edge compliance) at the start of the pull
        self.sup_soft = 1.0                            # current string softness multiplier (1 = edge stiffness)
        if support_cylinder and support_frac > 0:
            # STAGE-1 harness cylinder: fit by moments on the crumpled mesh, radius = support_cylinder x sheet radius.
            P0 = self.X0[:self.n_orig].detach().cpu().numpy()
            c = P0.mean(0); Q = P0 - c
            cov = (Q.T @ Q) / max(1, len(P0) - 1)
            _, evecs = np.linalg.eigh(cov)
            a = evecs[:, -1]; a = a / (np.linalg.norm(a) + 1e-12)
            sproj = Q @ a; smin, smax = float(sproj.min()), float(sproj.max())
            r = np.linalg.norm(Q - sproj[:, None] * a[None, :], axis=1)
            R_sup = float(support_cylinder) * float(np.percentile(r, 99))
            n = self._build_support(self.X0.detach().cpu().numpy(), (c, a, R_sup, smin, smax), support_slack)
            _log(f"support cylinder (stage-1 harness): R_sup={R_sup:.3f}; {n} z-sliding leashes on {n} uniform "
                 f"verts, slack={support_slack}, compliance={edge_compliance}")

    def _face_normals(self, X):
        A, B, C = X[self.F[:, 0]], X[self.F[:, 1]], X[self.F[:, 2]]
        cr = torch.linalg.cross(B - A, C - A)   # normal direction is PURE WINDING: set only by vertex order in self.F
        two_area = torch.linalg.norm(cr, dim=1).clamp_min(1e-20)
        n = cr / two_area[:, None]              # sign assumes F is oriented normals-OUTWARD (fix_normals / mc orient)
        return 0.5 * two_area, n  # area, unit normal (its sign = the inflation direction; MUST point outward)

    def refresh_contacts(self):
        """Detect self-contacts: KD-tree pairs within d_hat whose vertex normals OPPOSE (facing walls). The
        opposing-normal test drops mesh-local neighbours (aligned normals) automatically. Cheap; run every
        contact_refresh steps. Stores pairs on the GPU for the per-step repulsion."""
        if self.contact_k <= 0:
            return
        from scipy.spatial import cKDTree
        X = self.X.detach().cpu().numpy()
        pairs = cKDTree(X).query_pairs(self.d_hat, output_type="ndarray")
        if len(pairs) == 0:
            self.contact_pairs = torch.empty((0, 2), dtype=torch.long, device=self.dev); return
        nrm = _vertex_normals(X, self.Fnp)
        dot = (nrm[pairs[:, 0]] * nrm[pairs[:, 1]]).sum(1)
        pairs = pairs[dot < self.contact_dot]                      # keep only opposing (facing) walls
        self.contact_pairs = torch.as_tensor(pairs, dtype=torch.long, device=self.dev)
        _log(f"contacts: {len(pairs)} facing-wall pairs within {self.d_hat:.4f}")

    def _contact_force(self, X):
        """Soft repulsion: facing-wall pairs settle at a gap ~d_hat, never touching. Force ramps from 0 at
        d_hat to ~contact*mbar at contact (scale-normalised so accel ~ contact, like pressure)."""
        P = self.contact_pairs
        if self.contact_cur <= 0 or len(P) == 0:
            return None
        a, b = P[:, 0], P[:, 1]
        dv = X[a] - X[b]
        d = torch.linalg.norm(dv, dim=1).clamp_min(1e-9)
        mag = (self.contact_cur * self.mbar * ((self.d_hat - d) / self.d_hat)).clamp_min(0.0)  # 0 at d_hat
        fc = (mag / d)[:, None] * dv
        f = torch.zeros_like(X)
        f.index_add_(0, a, fc)
        f.index_add_(0, b, -fc)
        return f

    def _local_tube_radius(self, nbins=60, smooth=5):
        """Per-vertex LOCAL tube radius: slice sheet verts along the PCA axis, take each slice's centroid as the
        LOCAL centre (smoothed along the axis), then the perpendicular distance to that local centre. Robust to the
        tube being offset/bent from a single global axis -- a genuinely thin loop sitting off-axis reads thin, not
        large (the shared-axis radial gets that wrong)."""
        sv = self.X0[:self.n_orig]
        c = sv.mean(0)
        _, _, Vt = torch.linalg.svd(sv - c, full_matrices=False)
        a = Vt[0]; a = a / a.norm().clamp_min(1e-12)
        s = (self.X0 - c) @ a
        lo = torch.quantile(s[:self.n_orig], 0.005); hi = torch.quantile(s[:self.n_orig], 0.995)
        edges = torch.linspace(float(lo), float(hi), nbins + 1, device=self.dev)
        bi = torch.clamp(torch.bucketize(s, edges) - 1, 0, nbins - 1)      # per-vertex slice index (all verts)
        bis = bi[:self.n_orig]
        cen = torch.zeros(nbins, 3, device=self.dev); cnt = torch.zeros(nbins, device=self.dev)
        cen.index_add_(0, bis, sv); cnt.index_add_(0, bis, torch.ones(self.n_orig, device=self.dev))
        cen = cen / cnt.clamp_min(1.0)[:, None]
        cen[cnt < 1] = c                                                   # empty slices -> global centre
        if smooth > 0:                                                     # smooth the centreline along the axis
            pad = torch.cat([cen[:1].repeat(smooth, 1), cen, cen[-1:].repeat(smooth, 1)], 0)
            ker = torch.ones(1, 1, 2 * smooth + 1, device=self.dev) / (2 * smooth + 1)
            cen = torch.cat([torch.conv1d(pad[:, d].view(1, 1, -1), ker).view(-1, 1) for d in range(3)], 1)
        rel = self.X0 - cen[bi]; sp = (rel * a).sum(1)
        return (rel - sp[:, None] * a).norm(dim=1).clamp_min(1e-6)         # per-vertex local tube radius

    def _apply_local_radius_compliance(self, pow, cap):
        """Relax membrane compliance where the LOCAL tube radius is small so thin cross-sections can expand to the
        wall. factor = clamp((r_ref/r_loc)^pow, 1, cap); r_ref = P90 local radius (the wrap's full thickness) -> fat
        parts stay at base, thin parts up to `cap`x looser. Only ever looser (clamp min 1). Sheet edges only. A
        uniform wrap (r_loc ~ r_ref everywhere) is ~unchanged."""
        r_loc = self._local_tube_radius()
        r_ref = torch.quantile(r_loc[:self.n_orig], 0.90).clamp_min(1e-6)
        r_e = 0.5 * (r_loc[self.E[:, 0]] + r_loc[self.E[:, 1]])
        sheet_e = ~self.cap_edge
        fac = ((r_ref / r_e.clamp_min(1e-6)) ** float(pow)).clamp(1.0, float(cap))
        self.alpha_e = torch.where(sheet_e, self.alpha_e * fac, self.alpha_e)
        f = fac[sheet_e]
        _log(f"local-radius relax pow={pow:g} cap={cap:g}: sheet compliance x[{float(f.min()):.2f}..{float(f.max()):.2f}] "
             f"(median x{float(f.median()):.2f}; r_ref={float(r_ref):.4f})")

    def _set_edge_compliance(self, base):
        """(Re)build per-edge compliance (self.alpha_e). Sheet edges get ``base``; cap edges keep cap_compliance
        (or base). NON-LINEAR length scaling: XPBD compliance acts on ABSOLUTE length error while area-weighted
        pressure ~ L0^2, so equilibrium STRAIN ~ alpha*p*L0 -- a constant alpha lets short edges pin the sheet;
        scaling alpha by (L0/median)^power (power<0) frees short edges so strain is uniform. Called at init and
        again at the mould stage (to loosen the sheet so it can flow onto the wall)."""
        self.alpha_e = torch.full((len(self.E),), float(base), device=self.dev)
        if self.cap_compliance is not None:
            self.alpha_e[self.cap_edge] = float(self.cap_compliance)
        if self.edge_compliance_power != 0.0:
            ref = self.L0[~self.cap_edge].median() if (~self.cap_edge).any() else self.L0.median()
            scale = (self.L0 / ref.clamp_min(1e-12)).clamp(0.1, 10.0) ** self.edge_compliance_power
            sheet_e = ~self.cap_edge
            self.alpha_e[sheet_e] = self.alpha_e[sheet_e] * scale[sheet_e]

    def _fit_cylinder(self, fix_radius=None):
        """Fit the mould cylinder to the current SHEET by moments: axis point = centroid, axis direction =
        principal eigenvector (longest extent = tube axis). Radius is AREA-MATCHED, not a radial percentile: a
        cylinder of radius R and length L has lateral area 2*pi*R*L, so R = mould_scale * A_sheet/(2*pi*L) gives
        a wall the sheet can wrap with NO net stretch or buckle (the sheet's own lateral area = the wall's). That
        is the radius the bulk actually reaches, so pressure presses it flush and it rounds. (A radial percentile
        sits far outside the bulk -> the sheet never touches it -> no rounding.) Pass fix_radius for axis-only
        refresh. Stores c/a/R (+ axial span) and self.mould_cyl (numpy, normalised) for the render."""
        P = self.X[:self.n_orig].detach()
        c = P.mean(0)
        Q = P - c
        cov = (Q.T @ Q) / max(1, len(P) - 1)
        _, evecs = torch.linalg.eigh(cov)                         # ascending eigenvalues
        a = evecs[:, -1]                                          # largest = tube axis
        a = a / torch.linalg.norm(a).clamp_min(1e-12)
        s = Q @ a
        smin, smax = float(s.min().item()), float(s.max().item())
        if fix_radius is not None:
            R = float(fix_radius)
        else:
            area, _ = self._face_normals(self.X)                  # area-matched radius (metric-preserving)
            A_sheet = float(area[~self.cap_face].sum())
            L = max(smax - smin, 1e-9)                            # R uses the TRUE sheet length (unpadded)
            R = float(self.mould_scale * A_sheet / (2.0 * np.pi * L))
        pad = 0.25 * (smax - smin)                     # 50% taller mould (25% each end) to hold axial growth
        smin -= pad; smax += pad
        self.mould_c, self.mould_a, self.mould_R = c, a, R
        self.mould_smin, self.mould_smax = smin, smax
        self.mould_cyl = (c.detach().cpu().numpy(), a.detach().cpu().numpy(), R, smin, smax)

    def _build_support(self, Xsrc, cyl, slack):
        """(Re)build the support strings: sample ~support_frac of the sheet vertices UNIFORMLY and leash each to a
        z-SLIDING anchor on cylinder ``cyl``=(c,a,R,smin,smax). The anchor tracks its molecule's axial height each
        step (string perpendicular to the axis -> never resists axial motion) but keeps a fixed angle+radius (g, R).
        Used at init (big stage-1 harness on the crumpled mesh) and again at mould-start (tight area-matched cylinder
        on the de-folded mesh). Resets sup_pull=0. Returns the string count."""
        c, a, R_sup, smin, smax = cyl
        c = np.asarray(c, float); a = np.asarray(a, float); a = a / (np.linalg.norm(a) + 1e-12)
        Q = np.asarray(Xsrc, float) - c
        sproj = Q @ a
        radial = Q - sproj[:, None] * a[None, :]
        r = np.linalg.norm(radial, axis=1)
        npool = len(np.asarray(Xsrc))                              # sample over ALL verts PASSED (sheet + caps):
        N = min(max(1, int(round(self._support_frac * npool))), npool)   # internal hole-fill caps are woven through
        vi = np.random.default_rng(0).choice(npool, size=N, replace=False)   # the sheet -> they must be drawn in too
        ru = radial[vi] / np.maximum(r[vi][:, None], 1e-9)                          # radial-outward unit per vertex
        near = r[vi] < 1e-6
        if near.any():
            tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
            perp = tmp - a * (tmp @ a); perp /= (np.linalg.norm(perp) + 1e-12)
            ru[near] = perp
        Li = np.maximum(np.abs(float(R_sup) - r[vi]), 1e-6)   # |gap|: verts OUTSIDE the wall get a slack leash too
        #                                                       (not rest~0 -> no yank-in at mould-start; drawn in gently)
        self.sup_v = torch.as_tensor(vi, dtype=torch.long, device=self.dev)
        self.sup_g = torch.as_tensor(ru, dtype=torch.float32, device=self.dev)      # fixed angle+radius direction
        self.sup_c = torch.as_tensor(c, dtype=torch.float32, device=self.dev)
        self.sup_ax = torch.as_tensor(a, dtype=torch.float32, device=self.dev)
        self.sup_Rsup = float(R_sup)
        self.sup_L0 = torch.as_tensor(float(slack) * Li, dtype=torch.float32, device=self.dev)
        self.sup_pull = 0.0
        cntv = torch.zeros(len(self.X0), device=self.dev)
        cntv.index_add_(0, self.sup_v, torch.ones(len(self.sup_v), device=self.dev))
        self.sup_vcount = cntv.clamp_min(1.0)
        self.sup_cyl = (c, a, float(R_sup), float(smin), float(smax))
        return N

    def _mould_rebuild_support(self):
        """Inflate->mould boundary: re-bind the strings to the freshly-fit TIGHT area-matched mould cylinder on the
        DE-FOLDED mesh, so they pull the sheet onto a wall it can actually reach (not the oversized stage-1 harness)."""
        old_R = self.sup_Rsup
        Xnp = self.X.detach().cpu().numpy()                      # ALL verts incl. caps (caps must mould in too)
        cyl = (self.mould_c.detach().cpu().numpy(), self.mould_a.detach().cpu().numpy(),
               float(self.mould_R), float(self.mould_smin), float(self.mould_smax))
        n = self._build_support(Xnp, cyl, self._support_slack)
        _log(f"[stage2] re-bound {n} support strings onto the tight mould cylinder R={self.mould_R:.3f} "
             f"(was harness R={old_R:.3f})")

    def _mould_force(self, X):
        """ONE-SIDED CLOSED-CAPSULE containment (thermoforming): the mould is a wall the inflating balloon sticks
        to, NOT a set of targets. The wall is a CAPSULE -- a cylinder of radius R over the axial span
        [smin,smax] closed by a hemisphere of radius R at each end -- so the balloon cannot squirt out the open
        tube ends (the old infinite cylinder had no axial wall: the end billowed out and plasticity made it
        permanent). Implemented by clamping the axial coord onto the spine segment before measuring the offset:
        in the middle the offset is radial (cylinder), beyond an end it is the distance to that end-centre
        (hemisphere). A vertex feels a force ONLY when it reaches/exceeds the wall (dist > R - d_wall), pushed
        back onto the capsule; inside it feels nothing (pressure does the outward work). Because NO target
        correspondence is imposed, neighbours are never sent to crossing targets -> no mismatch flips, and
        interior vertices (small dist) are untouched -> no yank. Applied to ALL vertices, caps INCLUDED: the
        hole-fill caps are what dome out past an open end and drag the real rim with them, so they must be
        contained too (they just pack into the rounded ends). Pair with raised pressure + looser edges."""
        if self.mould_cur <= 0 or self.mould_cyl is None:
            return None
        rel = X - self.mould_c                                    # ALL vertices (sheet + caps)
        s = rel @ self.mould_a
        s_cl = s.clamp(self.mould_smin, self.mould_smax)         # clamp onto the spine segment -> capsule, not cyl
        dvec = rel - s_cl[:, None] * self.mould_a               # offset from nearest spine point (radial OR polar)
        dist = torch.linalg.norm(dvec, dim=1).clamp_min(1e-9)
        d_wall = max(self.mould_wall * self.mould_R, 1e-9)        # activation band just inside the wall
        over = (dist - (self.mould_R - d_wall)).clamp_min(0.0)    # >0 only near/beyond the capsule surface, else 0
        # SATURATE the force: over/d_wall grows UNBOUNDED for a vertex far outside the wall (the cap cone apexes
        # poke way out), so the raw force launches them inward in one step -> render "explosion". Clamp it so a
        # far-outside vertex gets the SAME bounded push as one at the wall, and is drawn in gradually, not flung.
        mag = self.mould_cur * self.mbar * (over / d_wall).clamp(max=1.0)   # 0 at band start -> k*mbar at/beyond wall
        return (-(mag / dist))[:, None] * dvec                  # push back onto the capsule; one-sided (outer only)

    def _mould_set_update(self):
        """Contact-commit (call at the START of step): ramp set_frac for vertices that have reached the wall. This
        drives the radial SNAP in _mould_set_snap (a ratchet that commits vertices onto the wall so the fill keeps
        climbing -- pressure alone plateaus ~0.7). With set_freeze it ALSO immobilises them (winv->0, the old hard
        'infinite stick' -- gives the highest fill but rigid-boundary slivers + locks a section out); by default the
        freeze is OFF and the TANGENTIAL hold is left to finite Coulomb friction, so committed vertices can still
        creep to make room for the un-stuck section."""
        if self.mould_set <= 0 or self.mould_cur <= 0 or self.mould_cyl is None:
            return
        rel = self.X[:self.n_orig] - self.mould_c
        s = rel @ self.mould_a
        r = torch.linalg.norm(rel - s[:, None] * self.mould_a, dim=1)
        in_contact = r >= self.mould_R * (1.0 - self.mould_wall)
        self.set_frac[in_contact] = (self.set_frac[in_contact] + self.mould_set).clamp(max=1.0)
        if self.set_freeze:                                        # optional hard freeze (infinite stick)
            self.winv[:self.n_orig] = self.winv0[:self.n_orig] * (1.0 - self.set_frac)
            self.vel[:self.n_orig] = self.vel[:self.n_orig] * (1.0 - self.set_frac)[:, None]

    def _mould_set_snap(self):
        """Pin set vertices onto the wall (call at the END of step): blend radial coord to R, keeping (theta,z)."""
        if self.mould_set <= 0 or self.mould_cyl is None or float(self.set_frac.max()) <= 0:
            return
        rel = self.X[:self.n_orig] - self.mould_c
        s = rel @ self.mould_a
        dvec = rel - s[:, None] * self.mould_a
        r = torch.linalg.norm(dvec, dim=1).clamp_min(1e-9)
        target = self.mould_c + s[:, None] * self.mould_a + self.mould_R * dvec / r[:, None]
        w = self.set_frac[:, None]
        self.X[:self.n_orig] = (1.0 - w) * self.X[:self.n_orig] + w * target

    def _apply_mould_friction(self, dts):
        """Coulomb friction on the mould wall (call per substep, after the velocity update): reduce each contact
        vertex's TANGENTIAL velocity by at most mu*|N|*winv*dts, where |N| is the wall's normal repulsion. Below
        that cap the tangential velocity is fully killed (stick); above it only the excess survives (slip)."""
        if self.mould_friction <= 0 or self.mould_cur <= 0 or self.mould_cyl is None:
            return
        rel = self.X[:self.n_orig] - self.mould_c
        s = rel @ self.mould_a
        dvec = rel - s[:, None] * self.mould_a
        r = torch.linalg.norm(dvec, dim=1).clamp_min(1e-9)
        rhat = dvec / r[:, None]
        d_wall = max(self.mould_wall * self.mould_R, 1e-9)
        at_wall = self.mould_R * (1.0 - self.mould_wall)
        N = (self.mould_cur * self.mbar * ((r - (self.mould_R - d_wall)) / d_wall)).clamp_min(0.0)  # normal force
        mu = self.mould_friction
        if self.friction_fill_power > 0:                                  # ramp mu UP with global fill (anneal)
            fill = (r >= at_wall).float().mean()
            mu = mu * fill.clamp(0.0, 1.0) ** self.friction_fill_power
        v = self.vel[:self.n_orig]
        vr = (v * rhat).sum(1, keepdim=True) * rhat
        vt = v - vr                                                       # tangential velocity
        vtmag = torch.linalg.norm(vt, dim=1).clamp_min(1e-12)
        max_dv = mu * N * self.winv[:self.n_orig] * dts                   # friction's max tangential dv
        scale = (1.0 - max_dv / vtmag).clamp_min(0.0)                     # 0 -> stick, >0 -> slip remainder
        self.vel[:self.n_orig] = vr + vt * scale[:, None]

    def _pressure_force(self, X):
        # TRUE balloon pressure: per-face p*A*n (the enclosed-volume gradient), distributed to its 3 vertices.
        # Area-weighted => uniform expansion AND naturally sliver-robust (A~0 faces contribute ~0 force, so a
        # degenerate face's garbage normal is multiplied away). Caps can push harder via face_pscale.
        # ORIENTATION IS LOAD-BEARING: p>0 pushes each face ALONG n, so this inflates ONLY if n points OUTWARD.
        # If F were oriented normals-inward, this same force SUCKS the balloon through a degenerate collapse and
        # re-inflates it INSIDE-OUT (mangles high-curvature regions). Outward orientation is guaranteed upstream
        # by marching_cubes._orient_toward_increasing_field + close_holes->fix_normals. See CLAUDE.md.
        area, n = self._face_normals(X)                        # n = outward unit normal (sign set upstream)
        pf = (self.pressure * area * self.face_pscale)[:, None] * n   # p>0 => force OUTWARD along n => inflate
        f = torch.zeros_like(X)
        third = pf / 3.0
        f.index_add_(0, self.F[:, 0], third)
        f.index_add_(0, self.F[:, 1], third)
        f.index_add_(0, self.F[:, 2], third)
        return f

    def _solve_edges(self, X):
        """Jacobi XPBD distance constraints; returns corrected X (in place on a clone)."""
        dt2 = (self.dt / self.substeps) ** 2
        a_tilde = self.alpha_e / dt2                  # per-edge (sheet vs cap material)
        lam = torch.zeros(len(self.E), device=self.dev)
        i, j = self.E[:, 0], self.E[:, 1]
        wi, wj = self.winv[i], self.winv[j]
        for _ in range(self.iters):
            d = X[i] - X[j]
            ln = torch.linalg.norm(d, dim=1).clamp_min(1e-12)
            Cc = ln - self.L0
            grad = d / ln[:, None]
            dlam = (-Cc - a_tilde * lam) / (wi + wj + a_tilde)
            lam = lam + dlam
            corr = (dlam)[:, None] * grad
            dX = torch.zeros_like(X)
            dX.index_add_(0, i, (wi)[:, None] * corr)
            dX.index_add_(0, j, -(wj)[:, None] * corr)
            X = X + self.sor * dX / self.ecount[:, None]
        return X

    def _solve_support(self, X):
        """Jacobi XPBD leashes to z-SLIDING wall anchors: each anchor tracks its molecule's current AXIAL height
        (c + s_v*a + R_sup*g) but keeps a FIXED angle+radius (g, R_sup). So the string lies in the plane
        perpendicular to the axis and never resists axial unbending, yet still catches a molecule bolting to the
        far side / punching out radially. Tensile-only AND slack at rest (rest = initial in-plane leash length):
        zero force until a molecule over-stretches it, then it holds -- a safety harness, not a pull. In the mould
        stage (sup_pull ramps 0->1) the rest length shrinks toward 0, turning each leash into an active PULL that
        drags its molecule radially onto the wall -- string-driven thermoforming on the same cylinder."""
        dt2 = (self.dt / self.substeps) ** 2
        a_tilde = (self.sup_alpha * self.sup_soft) / dt2            # sup_soft>1 softens the pull (force-ramp, stage 2)
        v = self.sup_v
        wv = self.winv[v]
        sv = (X[v] - self.sup_c) @ self.sup_ax                      # molecule axial height -> anchor tracks it (z free)
        anchor = self.sup_c + sv[:, None] * self.sup_ax + self.sup_Rsup * self.sup_g
        rest = self.sup_L0 * (1.0 - self.sup_pull)                  # leash (sup_pull=0) -> pull-to-wall (sup_pull=1)
        lam = torch.zeros(len(v), device=self.dev)
        for _ in range(self.iters):
            d = X[v] - anchor                                       # in-plane (perp to axis): axial motion unresisted
            ln = torch.linalg.norm(d, dim=1).clamp_min(1e-12)
            Cc = (ln - rest).clamp_min(0.0)                        # tensile-only (slack -> no force; pull when rest<ln)
            grad = d / ln[:, None]
            dlam = (-Cc - a_tilde * lam) / (wv + a_tilde)
            lam = lam + dlam
            corr = dlam[:, None] * grad
            dX = torch.zeros_like(X)
            dX.index_add_(0, v, wv[:, None] * corr)
            X = X + self.sor * dX / self.sup_vcount[:, None]
        return X

    def _strain_limit(self, X, lo=0.5, hi=2.0, iters=4):
        """Hard-cap every edge length to [lo,hi]*rest (Jacobi projection). Stops any localized edge from
        exploding on messy real geometry, regardless of the driving force -- bounds stretch at hi."""
        i, j = self.E[:, 0], self.E[:, 1]
        wi, wj = self.winv[i], self.winv[j]
        wsum = (wi + wj).clamp_min(1e-20)
        for _ in range(iters):
            d = X[i] - X[j]
            ln = torch.linalg.norm(d, dim=1).clamp_min(1e-12)
            target = ln.clamp(lo * self.L0, hi * self.L0)
            corr = (d * ((ln - target) / ln)[:, None])
            dX = torch.zeros_like(X)
            dX.index_add_(0, i, -(wi / wsum)[:, None] * corr)
            dX.index_add_(0, j, (wj / wsum)[:, None] * corr)
            X = X + dX / self.ecount[:, None]
        return X

    def _damp_against_flow(self):
        """Detect vertices moving AGAINST their neighbourhood's flow and damp them -- removing their drive and
        letting the well-behaved neighbours DRAG them into place, instead of letting them whip off. This is the
        dynamic version of the inward-face guard: a cap apex whipping across the scroll, or a patch diving inward
        while everything around it expands, has a velocity that OPPOSES the mean velocity of its edge-neighbours
        (the local flow). We flag those (cosine < -0.3, both motions meaningful) and scale their velocity down by
        flow_damp. Unlike self-intersection (which tells you a PAIR crossed but not which one is wrong), the
        velocity-vs-flow sign points straight at the misbehaving vertex. Cheap: one scatter-add over edges."""
        if self.flow_damp <= 0:
            return
        v = self.vel
        i, j = self.E[:, 0], self.E[:, 1]
        acc = torch.zeros_like(v); deg = torch.zeros(len(v), device=self.dev)
        acc.index_add_(0, i, v[j]); acc.index_add_(0, j, v[i])          # sum of neighbour velocities
        one = torch.ones(len(i), device=self.dev)
        deg.index_add_(0, i, one); deg.index_add_(0, j, one)
        nbr = acc / deg.clamp_min(1.0)[:, None]                         # mean neighbour velocity = local flow
        vmag = v.norm(dim=1); nmag = nbr.norm(dim=1)
        cos = (v * nbr).sum(1) / (vmag * nmag).clamp_min(1e-12)
        bad = (cos < -0.3) & (vmag > 0.1 * float(self.L0.mean())) & (nmag > 1e-9)   # against a real flow, moving for real
        if bad.any():
            self.vel[bad] = v[bad] * (1.0 - self.flow_damp)            # damp the offenders (flow_damp in [0,1]; 1=freeze)

    def step(self):
        dts = self.dt / self.substeps
        self._mould_set_update()                        # freeze/anchor vertices already stuck to the mould wall
        for _ in range(self.substeps):
            f = self._pressure_force(self.X)
            cf = self._contact_force(self.X)           # IPC self-contact repulsion (facing walls)
            if cf is not None:
                f = f + cf
            mf = self._mould_force(self.X)             # cylinder-mould radial suck (thermoforming step 2)
            if mf is not None:
                f = f + mf
            if self.end_pull > 0:                      # pull the two mouths apart along their current axis
                d = self.X[self.pull_hi].mean(0) - self.X[self.pull_lo].mean(0)
                d = d / torch.linalg.norm(d).clamp_min(1e-9)
                f[self.pull_hi] += self.end_pull_cur * self.mbar * d
                f[self.pull_lo] -= self.end_pull_cur * self.mbar * d
            if self.axial_stretch_cur != 0.0 and self.sup_v is not None:   # axial NUDGE via the SUPPORT STRINGS only,
                # as a self-limiting SPRING toward each string's INITIAL axial position. A CONSTANT force gives a
                # terminal velocity -> LINEAR runaway (the tube flies apart); a restoring spring -> 0 as the molecule
                # reaches its target, so it holds the tube extended / un-collapsed WITHOUT exploding. A molecule above
                # its target is pulled down, below is pulled up. Only ~support_frac molecules get it; membrane spreads it.
                _v = self.sup_v
                _sc = self.X @ self.stretch_axis
                _sc = _sc - _sc.mean()                                     # current centred axial coord
                _pull = self.stretch_s0[_v] - _sc[_v]                      # restoring toward initial axial position
                f[_v] = f[_v] + (self.axial_stretch_cur * self.mbar / self.stretch_half) * _pull[:, None] * self.stretch_axis
            self.vel = self.vel + dts * self.winv[:, None] * f
            self.vel = self.vel * self.damping
            self._damp_against_flow()                  # damp vertices moving against the local flow (anti-wraparound)
            self._apply_mould_friction(dts)            # finite Coulomb friction vs the frictionless wall
            self.Xprev = self.X
            pred = self.X + dts * self.vel
            pred = self._solve_edges(pred)
            if self.sup_v is not None:
                pred = self._solve_support(pred)                      # fixed-cylinder tensile tendons (outward pull)
            pred = self._strain_limit(pred, lo=0.2, hi=5.0, iters=4)   # loose safety backstop, not a throttle
            self.vel = (pred - self.Xprev) / dts
            # remove net rigid translation (a no-op for a closed balloon; guards open-mesh drift)
            self.X = pred - (pred.mean(0, keepdim=True) - self.com0)
            if self.cap_rigid and self.cap_nbodies:   # ALL caps as rigid grow/move disks, in one batched op
                B, seg, flat = self.cap_nbodies, self.cap_seg, self.cap_flat
                P = self.X[flat]
                c = torch.zeros(B, 3, device=self.dev); c.index_add_(0, seg, P); c /= self.cap_cnt[:, None]
                Q = P - c[seg]
                A = torch.zeros(B, 3, 3, device=self.dev)
                A.index_add_(0, seg, Q[:, :, None] * self.cap_Q0[:, None, :])    # per-body cross-covariance
                U, _, Vt = torch.linalg.svd(A)
                R = U @ Vt
                det = torch.linalg.det(R)                                        # drop reflections
                if (det < 0).any():
                    U2 = U.clone(); U2[det < 0, :, -1] = -U2[det < 0, :, -1]
                    R = torch.where((det < 0)[:, None, None], U2 @ Vt, R)
                RQ0 = torch.einsum("nij,nj->ni", R[seg], self.cap_Q0)
                num = torch.zeros(B, device=self.dev); num.index_add_(0, seg, (Q * RQ0).sum(1))
                s = (num / self.cap_q0sq).clamp(0.5, 2.0)                        # scale (grow), clamped vs blow-up
                self.X[flat] = s[seg, None] * RQ0 + c[seg]
            # per-substep speed limit: no vertex moves more than ~3 rest-edges in one substep (stability +
            # a cheap injectivity guard until real IPC lands). Catches degenerate-cap/overshoot explosions.
            dXs = self.X - self.Xprev
            nrm = torch.linalg.norm(dXs, dim=1, keepdim=True)
            self.X = self.Xprev + dXs * (self.max_move / nrm.clamp_min(1e-12)).clamp(max=1.0)
            self.vel = (self.X - self.Xprev) / dts
        if self.sup_v is not None and self.sup_creep:               # leash 'sets' at the reached length (one-way)
            sv = (self.X[self.sup_v] - self.sup_c) @ self.sup_ax
            anchor = self.sup_c + sv[:, None] * self.sup_ax + self.sup_Rsup * self.sup_g
            self.sup_L0 = torch.maximum(self.sup_L0, torch.linalg.norm(self.X[self.sup_v] - anchor, dim=1))
        # PER-STEP diffeomorphism check. A face whose normal flips >90 deg in one step (dot<0) inverted. The MIN
        # dot is dominated by a few degenerate slivers (meaningless normals) and always trips, so it says nothing
        # about quality -- we report the FRACTION of REAL (non-sliver) sheet faces that flipped, and its worst
        # (max) over the run. Slivers (area below a small fraction of the median) are excluded and counted.
        area, n = self._face_normals(self.X)
        dot = (n * self.nprev).sum(1)
        self.nprev = n
        sheet = ~self.cap_face
        sliver = area < 1e-3 * self.area_med0                      # degenerate -> unreliable normal
        self.n_sliver_sheet = int((sliver & sheet).sum().item())
        real_sheet = sheet & (~sliver)
        nrs = int(real_sheet.sum().item())
        flipped = (dot < 0) & real_sheet
        self.step_flip_sheet = (int(flipped.sum().item()) / nrs) if nrs else 0.0
        self.max_flip_sheet = max(self.max_flip_sheet, self.step_flip_sheet)
        # keep the min-dot too (reference only, not a verdict)
        self.step_dot_sheet = dot[sheet].min().item() if sheet.any() else dot.min().item()
        self.step_dot_cap = dot[self.cap_face].min().item() if self.cap_face.any() else float("nan")
        self.worst_sheet = min(self.worst_sheet, self.step_dot_sheet)
        self.worst_cap = min(self.worst_cap, self.step_dot_cap)
        # PLASTIC CREEP: relax rest length toward current length for STRETCHED sheet edges (tensile-only), so the
        # sheet flows onto the mould and sets. Clamp L0 <= 5x original so nothing runs away.
        if self.plastic_cur > 0:
            i, j = self.E[:, 0], self.E[:, 1]
            ln = torch.linalg.norm(self.X[i] - self.X[j], dim=1)
            grow = (ln - self.L0).clamp_min(0.0)                   # only when stretched
            newL0 = (self.L0 + self.plastic_cur * grow).minimum(5.0 * self.L0_orig)
            newL0 = torch.where(self.cap_edge, self.L0, newL0)     # sheet edges only (caps handled separately)
            # RADIUS CEILING: once an edge's region has reached the capsule wall, STOP its creep. In the cavity
            # (dist < R - band) creep still runs, so inflation grows the sheet out to the wall as before; but the
            # moment a region meets the wall its rest length freezes (the physical 'set' against the cold mould),
            # so it cannot keep lengthening and billow past R. Without this, a region with no wall to stop it
            # (the open ends, pre-capsule) crept without bound; now every region self-limits at the wall.
            if self.mould_cyl is not None and self.mould_cur > 0:
                mid = 0.5 * (self.X[i] + self.X[j]) - self.mould_c
                sm = mid @ self.mould_a
                sm_cl = sm.clamp(self.mould_smin, self.mould_smax)
                dmid = torch.linalg.norm(mid - sm_cl[:, None] * self.mould_a, dim=1)
                # Freeze creep ONLY where the edge is at the wall AND already RELAXED (strain ~1). The original
                # ceiling froze the instant an edge touched the wall -- but when the STRINGS pull an edge onto the
                # wall while it is still stretched, that locks in the elastic strain and it never plastic-relaxes
                # ("retains balloon physics instead of plasticity"). Letting stretched edges keep creeping until
                # strain ~1, then freezing, gives a relaxed, low-strain drape.
                at_wall = dmid >= (self.mould_R - max(self.mould_wall * self.mould_R, 1e-9))
                relaxed = ln <= 1.05 * self.L0                     # within 5% of rest -> safe to set
                newL0 = torch.where(at_wall & relaxed, self.L0, newL0)  # freeze only relaxed edges at the wall
            self.L0 = newL0
        self._mould_set_snap()                          # pin set vertices onto the mould wall

    def diagnostics(self):
        area, _ = self._face_normals(self.X)
        d = self.X[self.E[:, 0]] - self.X[self.E[:, 1]]
        stretch = (torch.linalg.norm(d, dim=1) / self.L0)
        q = torch.quantile(stretch, torch.tensor([0.01, 0.5, 0.99], device=self.dev))
        ext = (self.X.amax(0) - self.X.amin(0))                 # bbox extent per axis (normalised units)
        plastic_p50 = float((self.L0 / self.L0_orig)[~self.cap_edge].median().item()) if (~self.cap_edge).any() \
            else float((self.L0 / self.L0_orig).median().item())
        fill_frac = float("nan"); meanr_over_R = float("nan"); fill_area = float("nan")
        if self.mould_cyl is not None:                          # is the sheet reaching the mould wall?
            rel = self.X[:self.n_orig] - self.mould_c
            s = rel @ self.mould_a
            r = torch.linalg.norm(rel - s[:, None] * self.mould_a, dim=1)
            meanr_over_R = float((r.mean() / max(self.mould_R, 1e-9)).item())
            at_wall = self.mould_R * (1.0 - self.mould_wall)
            fill_frac = float((r >= at_wall).float().mean().item())            # vertex fraction on the wall
            fc = self.X[self.F].mean(1)                                        # face centroids
            relf = fc - self.mould_c; sf = relf @ self.mould_a
            rf = torch.linalg.norm(relf - sf[:, None] * self.mould_a, dim=1)
            sheetf = ~self.cap_face
            denom = area[sheetf].sum().clamp_min(1e-12)
            fill_area = float((area[sheetf & (rf >= at_wall)].sum() / denom).item())  # SHEET AREA on the wall
        return dict(min_area=area.min().item(),
                    min_dot_sheet=self.step_dot_sheet, min_dot_cap=self.step_dot_cap,
                    worst_sheet=self.worst_sheet, worst_cap=self.worst_cap,
                    flip_sheet=self.step_flip_sheet, max_flip_sheet=self.max_flip_sheet,
                    pct_diffeo=100.0 * (1.0 - self.step_flip_sheet), n_sliver=self.n_sliver_sheet,
                    stretch_p01=q[0].item(), stretch_p50=q[1].item(), stretch_p99=q[2].item(),
                    stretch_max=stretch.max().item(), plastic_p50=plastic_p50,
                    fill_frac=fill_frac, fill_area=fill_area, meanr_over_R=meanr_over_R,
                    n_contact=int(self.contact_pairs.shape[0]),
                    pct_set=100.0 * float((self.set_frac > 0.99).float().mean().item()),
                    mean_speed=torch.linalg.norm(self.vel, dim=1).mean().item(),   # kinetic -> settles to ~0
                    axial_ext=float(ext.amax().item()))                            # grows while unbending

    def numpy(self):
        return self.X.detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------- synthetic test data ---
def synthetic_corrugated(nu=120, nv=70, waves=3.0, amp=0.35, span=6.0):
    """A flat rectangular sheet bent into sinusoidal corrugations along u (folded but NOT self-touching).
    Inflation under pressure + tension should flatten the corrugations out while staying flip-free."""
    u = np.linspace(0, span, nu)
    v = np.linspace(0, span * nv / nu, nv)
    U, Vv = np.meshgrid(u, v, indexing="ij")
    Z = amp * np.sin(2 * np.pi * waves * U / span)
    V = np.stack([U, Vv, Z], axis=-1).reshape(-1, 3)
    idx = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3),
                   np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.int64)
    return V.astype(np.float64), F


def synthetic_bent_tube(nz=200, nth=110, length=6.0, radius=1.0, bend=1.4, squash=0.5):
    """An OPEN cylinder bent in x and y and squashed to a varying ellipse along z -- i.e. the real target:
    a bent, squashed tube with two open mouths. close_holes() caps it; a true-balloon inflation should
    round the ellipses back to circles and take out the bends, diffeomorphically."""
    s = np.linspace(0, 1, nz)
    cx = bend * np.sin(np.pi * s); cy = 0.4 * bend * np.sin(2 * np.pi * s); cz = s * length
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    a = radius * (1.0 + squash * np.sin(3 * np.pi * s))
    b = radius * (1.0 - squash * np.sin(3 * np.pi * s))
    X = cx[:, None] + a[:, None] * np.cos(th)[None, :]
    Y = cy[:, None] + b[:, None] * np.sin(th)[None, :]
    Z = cz[:, None] + np.zeros_like(th)[None, :]
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(nz * nth).reshape(nz, nth)
    jp = np.roll(idx, -1, axis=1)                      # wrap in theta (seamless tube)
    a_, b_, c_, d_ = idx[:-1], idx[1:], jp[1:], jp[:-1]
    F = np.vstack([np.stack([a_, b_, c_], -1).reshape(-1, 3),
                   np.stack([a_, c_, d_], -1).reshape(-1, 3)]).astype(np.int64)
    return V.astype(np.float64), F


def synthetic_rolled(nu=240, nv=60, turns=0.75, r0=1.0, span=4.0):
    """A sheet rolled into a partial spiral (a 'C'), not self-touching. Pressure+tension should open it."""
    t = np.linspace(0, turns * 2 * np.pi, nu)
    r = r0 + 0.12 * t                      # gentle spiral so wraps don't touch
    v = np.linspace(0, span, nv)
    T, Vv = np.meshgrid(t, v, indexing="ij")
    R = (r0 + 0.12 * T)
    X = R * np.cos(T); Y = R * np.sin(T); Z = Vv
    V = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    idx = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3),
                   np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.int64)
    return V.astype(np.float64), F


# ---------------------------------------------------------------- visualisation --------
def _per_face_stretch(X, F, L0_face):
    e = np.linalg.norm(X[F[:, [0, 1, 2]]] - X[F[:, [1, 2, 0]]], axis=2)
    return (e / L0_face).mean(axis=1)


#   label,        direction camera->sees (from focal to camera),  up    (2 views; no top-down)
_VIEWS = [("isometric", (1.0, 0.6, 0.8), (0, 0, 1)),
          ("isometric (back)", (-1.0, -0.6, 0.8), (0, 0, 1)),   # opposite side, so back-facing caps aren't hidden
          ("side (along Y)", (0.0, 1.0, 0.02), (0, 0, 1))]


def _vtk_faces(F):
    return np.hstack([np.full((len(F), 1), 3, np.int64), F]).ravel()


def _render_chunk(job):
    """Worker: render a contiguous set of frames to PNGs. Own offscreen VTK context so chunks run in parallel.
    Smooth shading kept (shows the bends); 2 views in a 1x2 layout."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    chunk, sheetF, capF, L0s, ctr, rad, window, clim, title, frames_dir, cylinder = job
    X0 = np.load(chunk[0][2])                                   # chunk items: (k, step, pos_file, diag)
    sheet = pv.PolyData(X0.copy(), _vtk_faces(sheetF))
    sheet.cell_data["stretch"] = _per_face_stretch(X0, sheetF, L0s)
    caps = pv.PolyData(X0.copy(), _vtk_faces(capF)) if len(capF) else None
    pl = pv.Plotter(off_screen=True, shape=(1, len(_VIEWS)), window_size=list(window), border=False)
    pl.set_background("white")
    for vi, (vlabel, d, up) in enumerate(_VIEWS):
        pl.subplot(0, vi)
        pl.add_mesh(sheet, scalars="stretch", cmap="turbo", clim=clim, smooth_shading=True,
                    show_scalar_bar=(vi == 0),
                    scalar_bar_args=dict(title="edge stretch", vertical=True, height=0.6, position_x=0.90))
        if caps is not None:
            pl.add_mesh(caps, color=(0.62, 0.62, 0.62), smooth_shading=True)
        if cylinder is not None:                                 # translucent mould cylinder overlay
            import pyvista as _pv
            cc, ca, cR, smin, smax = cylinder
            cyl = _pv.Cylinder(center=cc + 0.5 * (smin + smax) * ca, direction=ca, radius=cR, height=(smax - smin),
                               resolution=96, capping=False)
            pl.add_mesh(cyl, color=(1.0, 0.0, 1.0), opacity=0.20, style="surface", show_edges=False)
        pl.add_text(vlabel, font_size=11, color="black", position="upper_left", name=f"lbl{vi}")
        d = np.asarray(d, float); d /= np.linalg.norm(d)
        cam = pl.camera
        cam.focal_point = ctr; cam.position = ctr + d * rad * 4; cam.up = up
        cam.enable_parallel_projection(); cam.parallel_scale = rad * 1.02
    for (k, step, pos_file, diag) in chunk:
        X = np.load(pos_file)                                   # load this frame from disk (low memory)
        sheet.points = X
        sheet.cell_data["stretch"] = _per_face_stretch(X, sheetF, L0s)
        if caps is not None:
            caps.points = X
        hud = (f"{title}   step {step}    diffeo {diag.get('pct_diffeo', float('nan')):.2f}% of real faces "
               f"(worst {100*(1-diag.get('max_flip_sheet',0)):.2f}%, {diag.get('n_sliver',0)} slivers)    "
               f"stretch p50={diag['stretch_p50']:.2f} max={diag['stretch_max']:.2f}")
        pl.subplot(0, 0); pl.add_text(hud, font_size=10, color="black", position="lower_left", name="hud")
        pl.screenshot(f"{frames_dir}/f{k:04d}.png")
    pl.close()
    return len(chunk)


def render_still(X, F, cap_face, cylinder, path, window=(2400, 1200)):
    """One still of the mesh + the mould cylinder (translucent blue), 2 views -- to inspect how the initialised
    cylinder sits relative to the inflated mesh before the suck. Sheet tan, caps grey. No stretch colouring."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    cap_face = np.asarray(cap_face, bool)
    sheetF, capF = F[~cap_face], F[cap_face]
    cc, ca, cR, smin, smax = cylinder
    ctr = 0.5 * (X.min(0) + X.max(0)); rad = 0.5 * float((X.max(0) - X.min(0)).max())
    sheet = pv.PolyData(X.copy(), _vtk_faces(sheetF))
    caps = pv.PolyData(X.copy(), _vtk_faces(capF)) if len(capF) else None
    cyl = pv.Cylinder(center=cc + 0.5 * (smin + smax) * ca, direction=ca, radius=cR, height=(smax - smin),
                      resolution=96, capping=False)
    pl = pv.Plotter(off_screen=True, shape=(1, len(_VIEWS)), window_size=list(window), border=False)
    pl.set_background("white")
    for vi, (vlabel, d, up) in enumerate(_VIEWS):
        pl.subplot(0, vi)
        pl.add_mesh(sheet, color=(0.80, 0.68, 0.45), smooth_shading=True)
        if caps is not None:
            pl.add_mesh(caps, color=(0.62, 0.62, 0.62), smooth_shading=True)
        pl.add_mesh(cyl, color=(1.0, 0.0, 1.0), opacity=0.20, style="surface", show_edges=False)
        pl.add_text(vlabel, font_size=11, color="black", position="upper_left", name=f"lbl{vi}")
        d = np.asarray(d, float); d /= np.linalg.norm(d)
        cam = pl.camera
        cam.focal_point = ctr; cam.position = ctr + d * rad * 4; cam.up = up
        cam.enable_parallel_projection(); cam.parallel_scale = rad * 1.02
    pl.screenshot(path)
    pl.close()
    _log(f"wrote {path}")
    return path


def render_animation(snaps, F, path, title="inflation", fps=14, max_faces=3_000_000, cap_face=None,
                     window=(2400, 1200), workers=4, ctr=None, rad=None, cylinder=None):
    """snaps = list of (step, pos_file, diag): the diffeomorphism streamed to disk. pyvista/VTK, 2 viewpoints,
    edge-stretch colour, caps grey. Frames rendered in parallel workers that LOAD positions from disk (so the
    long trajectory is never all in RAM, and the animation is re-renderable without re-running the sim)."""
    cap_face = np.zeros(len(F), bool) if cap_face is None else np.asarray(cap_face, bool)
    sheetF, capF = F[~cap_face], F[cap_face]
    X0 = np.load(snaps[0][1])
    L0s = np.linalg.norm(X0[sheetF[:, [0, 1, 2]]] - X0[sheetF[:, [1, 2, 0]]], axis=2)
    if ctr is None:                                           # fall back: scan frames for the bbox (low memory)
        blo = np.full(3, np.inf); bhi = np.full(3, -np.inf)
        for _, pf, _ in snaps:
            Xi = np.load(pf); blo = np.minimum(blo, Xi.min(0)); bhi = np.maximum(bhi, Xi.max(0))
        ctr = 0.5 * (blo + bhi); rad = 0.5 * float((bhi - blo).max())

    import tempfile, shutil, multiprocessing as mp
    frames_dir = tempfile.mkdtemp(prefix="inflate_frames_")   # temp -> deleted after the mp4; keeps results clean
    items = [(k, snaps[k][0], snaps[k][1], snaps[k][2]) for k in range(len(snaps))]
    W = max(1, min(int(workers), os.cpu_count() or 1, len(items)))
    chunks = [items[i::W] for i in range(W)]                  # round-robin split -> balanced load
    jobs = [(c, sheetF, capF, L0s, ctr, rad, window, (0.85, 1.6), title, frames_dir, cylinder)
            for c in chunks if c]
    _log(f"rendering {len(items)} frames ({len(sheetF)} sheet + {len(capF)} cap faces, "
         f"{window[0]}x{window[1]}, {len(_VIEWS)} views, {len(jobs)} parallel workers) -> {frames_dir}")
    if len(jobs) == 1:
        _render_chunk(jobs[0])
    else:
        try:
            with mp.get_context("spawn").Pool(len(jobs)) as pool:
                pool.map(_render_chunk, jobs)
        except Exception as e:                               # fall back to serial if parallel contexts fail
            _log(f"parallel render failed ({type(e).__name__}: {e}); falling back to serial")
            for j in jobs:
                _render_chunk(j)
    from ..progress import encode_frames_mp4
    encode_frames_mp4(frames_dir, path, fps=fps, crf=18, log=_log)
    shutil.rmtree(frames_dir, ignore_errors=True)             # clean up the temp frames
    _log(f"wrote {path}")
    return path


# ---------------------------------------------------------------- driver ----------------
def run(V, F, steps=400, report_every=25, out=None, capture_every=0, anim=None, close=False,
        ramp=0, fps=14, early_stop=0.0, n_orig=None, init_still=None, stage2_edge_compliance=None,
        keep_traj=None, field_npz=None, **kw):
    _log(f"mesh: {len(V)} verts, {len(F)} faces")
    if close:
        V, F, n_orig = close_holes(V, F)
    elif n_orig is None:
        n_orig = len(V)
    if field_npz is not None:                                # INWARD-FACE guard: compute the mask inline from the
        from . import marching_cubes as _mc                  # field (no separate npy on disk) on the FINAL faces
        _d = np.load(field_npz)
        kw["zero_pressure_faces"] = _mc.field_inward_mask(
            V, F, np.asarray(_d["theta_cart"], np.float32), 1 << int(_d["level"]), int(_d["z0_l0"]))
    gs = genus_stats(V, F)
    _log(f"topology: components={gs['components']} chi={gs['chi']} boundary_loops={gs['boundary_loops']} "
         f"genus={gs['genus']:.1f}")
    sim = Inflator(V, F, n_orig=n_orig, **kw)
    target_p = sim.pressure
    _log(f"device={sim.dev}  pressure={target_p} (ramp over {ramp} steps) edge_compliance={sim.alpha} "
         f"iters={sim.iters} substeps={sim.substeps} dt={sim.dt} damping={sim.damping}  "
         f"cap_faces={int(sim.cap_face.sum())}/{len(F)}")
    if sim.mould_k > 0:
        _log(f"THERMOFORM two-stage: STAGE 1 inflate (steps 1..{sim.mould_start-1}), then STAGE 2 mould "
             f"(cylinder fit on the de-folded tube at step {sim.mould_start}; wall_k={sim.mould_k} "
             f"band={sim.mould_wall} friction={sim.mould_friction} plastic={sim.plastic} "
             f"stage2_edge_compliance={stage2_edge_compliance})")
    # Stream the diffeomorphism (vertex trajectory) to disk frame-by-frame instead of hoarding it in RAM.
    # Keeps memory flat on long runs (the in-RAM snapshot list was crashing 5000-step --anim runs) and makes
    # the animation re-renderable from disk without re-running the sim.
    import tempfile as _tf
    # keep_traj: persist the per-frame geometry (pos_*.npy + faces + cap mask) to this dir and DON'T delete it,
    # so cross-section / other views can be rendered later without re-running the sim (see xsection.py).
    if keep_traj and capture_every:
        traj_dir = keep_traj
        os.makedirs(traj_dir, exist_ok=True)
        np.save(os.path.join(traj_dir, "faces.npy"), np.asarray(F))
        np.save(os.path.join(traj_dir, "capverts.npy"), np.arange(len(V)) >= n_orig)
    else:
        traj_dir = _tf.mkdtemp(prefix="inflate_traj_") if (anim and capture_every) else None
    snaps = []                                   # now holds (step, pos_file, diag) -- small
    metrics = []                                 # convergence time-series (step, speed, axial_ext, p50, p99, worst)
    blo = np.full(3, np.inf); bhi = np.full(3, -np.inf)
    t0 = time.time()
    for s in range(1, steps + 1):
        if ramp:
            frac = min(1.0, s / float(ramp))
            sim.pressure = target_p * frac
            sim.end_pull_cur = sim.end_pull * frac   # ramp the end-pull in lockstep with pressure
            sim.axial_stretch_cur = sim.axial_stretch * frac   # same ramp for the distributed axial-stretch substitute
        # IPC WARM-UP: stay off until contact_start (let pressure inflate/open folds first), then ramp in
        if sim.contact_k > 0:
            if s < sim.contact_start:
                sim.contact_cur = 0.0
            else:
                sim.contact_cur = sim.contact_k * min(1.0, (s - sim.contact_start) / max(1, sim.contact_ramp))
                if s == sim.contact_start or s % sim.contact_refresh == 0:
                    sim.refresh_contacts()           # re-detect facing-wall self-contacts (only once active)
        # MOULD SUCK warm-up/ramp (and optional axis re-fit as the tube straightens; radius kept fixed)
        if sim.mould_k > 0:
            if s < sim.mould_start:
                sim.mould_cur = 0.0
            else:
                if s == sim.mould_start:                 # STAGE-2 boundary: fit the TIGHT area-matched cylinder on
                    sim._fit_cylinder()                  # the DE-FOLDED tube (reachable radius), and show it
                    if getattr(sim, "support_mould", False) and sim.sup_v is not None:
                        sim._mould_rebuild_support()     # re-bind the strings onto THAT tight cylinder, then pull on
                    if stage2_edge_compliance is not None:
                        sim._set_edge_compliance(float(stage2_edge_compliance))
                    cc, ca, cR, smin, smax = sim.mould_cyl
                    _log(f"[stage2] capsule mould fit @ step {s}: axis {np.round(ca,3)} R={cR:.1f} len={smax-smin:.1f}"
                         f" (closed ends, caps contained)"
                         f"  edge_compliance -> {stage2_edge_compliance if stage2_edge_compliance else 'unchanged'}")
                    if init_still:
                        render_still(sim.numpy().astype(np.float32), F, sim.cap_face.cpu().numpy(),
                                     sim.mould_cyl, init_still)
                sim.mould_cur = sim.mould_k * min(1.0, (s - sim.mould_start) / max(1, sim.mould_ramp))
                if getattr(sim, "support_mould", False) and sim.sup_v is not None:
                    sim.sup_pull = min(1.0, (s - sim.mould_start) / max(1, sim.mould_ramp))   # leashes -> pull onto wall
                    sim.sup_soft = 1.0 + (sim.sup_soft_max - 1.0) * (1.0 - sim.sup_pull)   # ease in soft -> firm (fully seats)
                elif sim.mould_axis_refresh and s % sim.mould_axis_refresh == 0:
                    sim._fit_cylinder(fix_radius=sim.mould_R)
        # PLASTIC creep active once the mould engages (so the inflation phase, if any, stays elastic)
        if sim.plastic > 0:
            sim.plastic_cur = sim.plastic if (sim.mould_k <= 0 or s >= sim.mould_start) else 0.0
        sim.step()                                   # per-step diffeo check runs inside step()
        logit = (s % report_every == 0 or s == 1)
        capit = capture_every and (s % capture_every == 0 or s == 1)
        if logit or capit:
            d = sim.diagnostics()
            if logit:
                metrics.append((s, d['mean_speed'], d['axial_ext'], d['stretch_p50'], d['stretch_p99'],
                                sim.worst_sheet))
                _log(f"step {s:4d}  speed={d['mean_speed']:.2e}  fill_v={d['fill_frac']:.3f} "
                     f"fill_area={d['fill_area']:.3f} set={d['pct_set']:.1f}% meanR/R={d['meanr_over_R']:.3f}  "
                     f"ipc_pairs={d['n_contact']}  plastic_p50={d['plastic_p50']:.3f}  "
                     f"elastic[p50/p99]={d['stretch_p50']:.3f}/{d['stretch_p99']:.3f}  "
                     f"diffeo={d['pct_diffeo']:.3f}% (worst {100*(1-d['max_flip_sheet']):.3f}%, {d['n_sliver']} sl)")
                # early-stop: axial extent has peaked (unbending done, about to crunch) OR motion settled
                if early_stop and len(metrics) >= 6:
                    ax = [m[2] for m in metrics]; sp = [m[1] for m in metrics]
                    # during the mould suck the signal is 'motion settled' (rounding), not axial-peak (unbending)
                    peaked = (sim.mould_k <= 0) and (ax[-1] < 0.999 * max(ax))   # axial extent fell back from peak
                    settled = sp[-1] < early_stop                          # mean speed below tolerance
                    if peaked or settled:
                        _log(f"EARLY STOP at step {s}: {'axial extent peaked (unbending done, crunch starting)' if peaked else 'motion settled'}")
                        break
            if capit and traj_dir is not None:
                X = sim.numpy().astype(np.float32)                 # normalised coords (nice framing)
                pf = os.path.join(traj_dir, f"pos_{len(snaps):04d}.npy")
                np.save(pf, X)                                     # stream to disk, don't keep in RAM
                blo = np.minimum(blo, X.min(0)); bhi = np.maximum(bhi, X.max(0))
                snaps.append((s, pf, d))
    dt = time.time() - t0
    _log(f"done {steps} steps in {dt:.1f}s ({1000*dt/steps:.1f} ms/step)")
    _log(f"DIFFEO (sheet, real non-sliver faces): worst step kept {100*(1-sim.max_flip_sheet):.3f}% non-flipped "
         f"(max flip fraction {100*sim.max_flip_sheet:.3f}%, {sim.n_sliver_sheet} slivers excluded). "
         f"{'OK' if sim.max_flip_sheet < 0.005 else 'WATCH: non-trivial flip fraction'} "
         f"(NOTE: per-step local flip; self-intersection handled by IPC)")
    _log(f"  (reference only, dominated by slivers) worst min n·n' sheet={sim.worst_sheet:+.4f} "
         f"cap={sim.worst_cap:+.4f}")
    Vout = sim.numpy() * sim.sim_scale + sim.center              # back to world (scroll) coords for output
    if out:
        write_ply(out, Vout, F)                                   # full balloon incl. caps
        sheet_faces = F[(F < n_orig).all(1)]                      # faces that touch only real vertices
        nocaps = out.replace(".ply", "_nocaps.ply")
        write_ply(nocaps, Vout[:n_orig], sheet_faces)             # the real sheet, caps cut
        capmask = out.replace(".ply", "_capverts.npy")
        np.save(capmask, np.arange(len(Vout)) >= n_orig)          # True = fill vertex
        if metrics:                                               # convergence time-series for plotting/early-stop
            mcsv = out.replace(".ply", "_metrics.csv")
            with open(mcsv, "w") as fh:
                fh.write("step,mean_speed,axial_ext,stretch_p50,stretch_p99,worst_sheet\n")
                for m in metrics:
                    fh.write(",".join(f"{v:.6g}" for v in m) + "\n")
            _log(f"wrote {out}  +  {nocaps} (caps cut)  +  {capmask}  +  {mcsv}")
        else:
            _log(f"wrote {out}  +  {nocaps} (caps cut)  +  {capmask}")
    if anim and snaps:
        cap_face_np = sim.cap_face.cpu().numpy()
        cyl = sim.mould_cyl if sim.mould_k > 0 else getattr(sim, "sup_cyl", None)   # mould or support cylinder
        import shutil as _sh
        del sim                                                   # free the GPU so VTK render contexts have room
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ctr = (0.5 * (blo + bhi)).astype(float); rad = 0.5 * float((bhi - blo).max())
        render_animation(snaps, F, anim, title=os.path.splitext(os.path.basename(anim))[0],
                         cap_face=cap_face_np, fps=fps, ctr=ctr, rad=rad, cylinder=cyl)
        if not keep_traj:
            _sh.rmtree(traj_dir, ignore_errors=True)
        else:
            _log(f"kept trajectory frames in {traj_dir} ({len(snaps)} frames) for re-rendering")
        return None
    return sim


def main():
    ap = argparse.ArgumentParser(description="Balloon inflation of a genus-0 sheet (Stage A).")
    ap.add_argument("input", nargs="?", help="input PLY (omit with --synthetic)")
    ap.add_argument("--synthetic", choices=["corrugated", "rolled", "bent_tube"],
                    help="generate a synthetic test sheet/tube")
    ap.add_argument("--close-holes", action="store_true",
                    help="make watertight (trimesh) before inflating -> a TRUE balloon (enclosed volume)")
    ap.add_argument("--cap-compliance", type=float, default=5e-3,
                    help="compliance of the fill-cap edges (default = sheet); high=flexible, ~0=rigid")
    ap.add_argument("--cap-rigid", action="store_true",
                    help="each cap is a rigid flat disk free to move/rotate/grow (similarity shape-match)")
    ap.add_argument("--cap-pressure", type=float, default=1.0,
                    help="pressure multiplier on cap faces (push the ends harder to stretch the sheet)")
    ap.add_argument("--nonmanifold-pressure", type=float, default=0.0,
                    help="pressure multiplier on NON-MANIFOLD-incident faces (ambiguous normal); 0=no push, let "
                    "edge-springs drag them (safeguard against a wrong-direction suck at self-touch junctions)")
    ap.add_argument("--field-npz", default=None, help="winding-field .npz (theta_cart/level/z0_l0); if given, "
                    "INWARD-pointing faces (n.grad(theta)<0) get ZERO pressure so they are dragged outward by "
                    "neighbours instead of driven inward and wrapping around. Computed inline (no sidecar file).")
    ap.add_argument("--flow-damp", type=float, default=0.0, help="damp vertices moving AGAINST the local flow "
                    "(velocity opposes the neighbourhood mean); 0=off, ~0.9=strong. Catches cap apexes/patches "
                    "whipping across or diving inward and dragging the mesh (anti-wraparound).")
    ap.add_argument("--end-pull", type=float, default=0.0,
                    help="axial force pulling the two tube mouths apart (straightens hairpin folds); 0=off")
    ap.add_argument("--axial-stretch", type=float, default=0.3,
                    help="DISTRIBUTED replacement for --end-pull: small axial force on EVERY vertex proportional to "
                         "its signed distance from the axial centre (ends +/-, middle ~0). Keeps the tube extended "
                         "without yanking the end-caps. Keep SMALL (e.g. 0.1-0.3) so it can't drag S-bends in z. 0=off")
    ap.add_argument("--contact", type=float, default=1.0,
                    help="IPC self-contact repulsion stiffness (pushes facing walls apart); 0=off")
    ap.add_argument("--contact-dist", type=float, default=1.0,
                    help="contact activation distance, in multiples of mean edge length")
    ap.add_argument("--contact-refresh", type=int, default=40, help="re-detect contacts every N steps")
    ap.add_argument("--contact-start", type=int, default=1800,
                    help="warm-up: keep IPC OFF until this step (inflate first), then ramp it in")
    ap.add_argument("--contact-ramp", type=int, default=600, help="steps to ramp IPC stiffness after it starts")
    ap.add_argument("--mould", type=float, default=0.0,
                    help="cylinder outer-WALL containment stiffness (thermoforming step 2); 0=off. The cylinder "
                    "is a one-sided wall the inflating balloon sticks to (no radial targets). Raise --pressure "
                    "and --edge-compliance so the balloon drives out to it.")
    ap.add_argument("--mould-scale", type=float, default=1.05,
                    help="cylinder radius = scale * P99(radial dist) -> the wall sits just outside the mesh")
    ap.add_argument("--mould-wall", type=float, default=0.12,
                    help="containment band as a fraction of R (force ramps from 0 at R-band to full at the wall)")
    ap.add_argument("--mould-set", type=float, default=0.0,
                    help="contact-set rate (INFINITE stick): once a vertex reaches the wall, ramp it to immobile "
                    "over ~1/this steps so it pins and can't slide; 0=off. Prefer --mould-friction for finite stick.")
    ap.add_argument("--mould-friction", type=float, default=0.0,
                    help="Coulomb friction coefficient mu on the mould wall (finite): tangential resistance up to "
                    "mu*|normal force| -- sticks below that, slips under stronger drive; 0=frictionless")
    ap.add_argument("--friction-fill-power", type=float, default=0.0,
                    help="ramp friction UP with global fill: mu_eff = mu * fill^power (low early so the sheet flows "
                    "to the wall, high late to lock the drape; annealing). 0=constant friction")
    ap.add_argument("--mould-set-freeze", action="store_true",
                    help="with --mould-set, also hard-FREEZE committed vertices (infinite stick; highest fill but "
                    "rigid-boundary slivers). Default: snap-commit only, tangential hold via --mould-friction")
    ap.add_argument("--mould-start", type=int, default=0,
                    help="STAGE-2 boundary: inflate (stage 1) for this many steps, then fit the cylinder on the "
                    "de-folded tube and begin moulding (stage 2)")
    ap.add_argument("--stage2-edge-compliance", type=float, default=None,
                    help="at --mould-start, loosen the sheet springs to this compliance so it can flow onto the "
                    "wall (stage 1 stays at --edge-compliance); default = keep stage-1 value")
    ap.add_argument("--mould-ramp", type=int, default=400, help="steps to ramp the wall stiffness in")
    ap.add_argument("--mould-axis-refresh", type=int, default=0,
                    help="re-fit the cylinder AXIS every N steps as it straightens (radius kept); 0=off")
    ap.add_argument("--capverts", help="npy bool cap-vertex mask: start from an already-capped/inflated ply "
                    "(skips --close-holes, sets n_orig from the mask)")
    ap.add_argument("--init-still", help="render a still of the initial mesh + mould cylinder to this path (png)")
    ap.add_argument("--out", help="output PLY of the inflated mesh")
    ap.add_argument("--anim", help="output mp4 showing the inflation developing")
    ap.add_argument("--capture-every", type=int, default=0, help="snapshot stride for --anim (e.g. 10)")
    ap.add_argument("--keep-traj", default=None, help="persist per-frame geometry (pos_*.npy + faces.npy + "
                    "capverts.npy) to this dir and do NOT delete it, so cross-section/other views can be "
                    "rendered later without re-running (needs --capture-every)")
    ap.add_argument("--early-stop", type=float, default=0.0,
                    help="stop when axial extent peaks (unbending done) or mean speed < this tol; 0=off")
    ap.add_argument("--fps", type=int, default=14, help="playback frame rate of --anim")
    # NOTE: defaults below are the SETTLED INFLATION recipe (2026-11-09), so a bare run inflates correctly with no
    # flags. See results/inflate_balloon/THERMOFORM_LOG.md. Mould params stay off by default (add --mould... to mould).
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--ramp", type=int, default=500, help="ramp pressure from 0 to target over N steps")
    ap.add_argument("--pressure", type=float, default=0.5)
    ap.add_argument("--edge-compliance", type=float, default=1e-3)
    ap.add_argument("--edge-compliance-power", type=float, default=0.0,
                    help="scale per-edge compliance by (L0/median)^power (power<0 frees short edges); 0=constant")
    ap.add_argument("--plastic", type=float, default=0.0,
                    help="plastic creep rate: stretched sheet edges relax rest length toward current (thermoforming "
                    "flow so the balloon drapes onto the mould and sets); 0=purely elastic. Active from --mould-start.")
    ap.add_argument("--support-cylinder", type=float, default=2.0,
                    help="enclose the sheet in a FIXED virtual cylinder of this radius-multiple of the sheet radius "
                         "and leash --support-frac of vertices (sampled uniformly over the sheet) to fixed points on "
                         "its wall -- slack at rest, a backstop that only catches runaway/super-stretch. 0 = off.")
    ap.add_argument("--support-frac", type=float, default=0.02,
                    help="fraction of sheet vertices leashed to the support cylinder (default 0.02)")
    ap.add_argument("--support-slack", type=float, default=1.0,
                    help="leash rest length as a multiple of its initial length (1.0 = slack at rest / zero force "
                         "until over-stretched; >1 = looser backstop; <1 = pre-tension into an outward pull)")
    ap.add_argument("--support-creep", action="store_true",
                    help="let each tendon's rest length follow the reached length (sets the sheet out; default off)")
    ap.add_argument("--support-mould", action="store_true",
                    help="stage 2: at --mould-start re-fit a TIGHT area-matched cylinder on the de-folded tube and "
                         "RE-BIND the strings onto it, then pull them on (rest->0 over --mould-ramp) -- string-driven "
                         "thermoforming. Needs --mould>0 (its force/plasticity/set act on the same cylinder).")
    ap.add_argument("--support-pull-soft", type=float, default=30.0,
                    help="how much softer than a mesh edge the strings pull during stage 2 (compliance x this). "
                         "Higher = gentler drape onto the wall (membrane can catch up); 1 = as stiff as edges (snaps).")
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--damping", type=float, default=0.985)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.synthetic == "corrugated":
        V, F = synthetic_corrugated()
    elif a.synthetic == "rolled":
        V, F = synthetic_rolled()
    elif a.synthetic == "bent_tube":
        V, F = synthetic_bent_tube()
    else:
        if not a.input:
            ap.error("give an input PLY or --synthetic {corrugated,rolled}")
        V, F = read_ply(a.input)
    n_orig = None
    if a.capverts:
        mask = np.load(a.capverts)
        n_orig = int(np.argmax(mask)) if mask.any() else len(mask)   # caps are appended after reals (contiguous)
    run(V, F, steps=a.steps, out=a.out, anim=a.anim, capture_every=a.capture_every, close=a.close_holes,
        ramp=a.ramp, fps=a.fps, early_stop=a.early_stop, n_orig=n_orig, init_still=a.init_still,
        stage2_edge_compliance=a.stage2_edge_compliance, keep_traj=a.keep_traj, field_npz=a.field_npz,
        pressure=a.pressure, edge_compliance=a.edge_compliance,
        edge_compliance_power=a.edge_compliance_power, plastic=a.plastic,
        cap_compliance=a.cap_compliance, cap_rigid=a.cap_rigid, cap_pressure=a.cap_pressure,
        nonmanifold_pressure=a.nonmanifold_pressure, flow_damp=a.flow_damp,
        end_pull=a.end_pull, axial_stretch=a.axial_stretch,
        contact=a.contact, contact_dist=a.contact_dist, contact_refresh=a.contact_refresh,
        contact_start=a.contact_start, contact_ramp=a.contact_ramp,
        mould=a.mould, mould_scale=a.mould_scale, mould_wall=a.mould_wall, mould_start=a.mould_start,
        mould_ramp=a.mould_ramp, mould_axis_refresh=a.mould_axis_refresh, mould_set=a.mould_set,
        mould_friction=a.mould_friction, friction_fill_power=a.friction_fill_power, set_freeze=a.mould_set_freeze,
        support_cylinder=a.support_cylinder, support_frac=a.support_frac,
        support_slack=a.support_slack, support_creep=a.support_creep, support_mould=a.support_mould,
        support_pull_soft=a.support_pull_soft,
        iters=a.iters, substeps=a.substeps, dt=a.dt, damping=a.damping, device=a.device)


if __name__ == "__main__":
    main()
