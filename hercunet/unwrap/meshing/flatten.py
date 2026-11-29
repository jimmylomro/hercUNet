"""Mould mesh(es) -> VC3D tifxyz, by cylinder unroll (single/per-mesh) or spiral interpolation (whole-scroll).

A moulded wrap is a developable cylinder, so we unroll it ISOMETRICALLY by its axis -- (u,v)=(R*theta, axial) --
NOT with LSCM (a conformal map squishes a long wrap's height into a sliver: DEAD END). Then the ORIGINAL scroll
xyz (same vertex identity) is rasterised onto a regular (u,v) grid -> x/y/z.tif.

Multi-wrap: ALL wraps share ONE axis+centre+in-plane frame (PCA on the pooled moulded sheet verts), so (theta,z)
is a COMMON coordinate across wraps. Given N radially-ordered mould cylinders:
  * no --spiral  -> one plain cylinder tifxyz per wrap (N segments), each about the shared axis.
  * --spiral L   -> ONE whole-scroll spiral tifxyz: between consecutive cylinders the spiral makes L (float)
                    windings per level-set while migrating radially; the scroll-xyz is the PARAMETRIC blend of the
                    two bracketing wraps by winding fraction (never nearest-face).
(The lscm() helper is kept only for reference; read-off uses the cylinder unroll.)
"""
import os
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr


def triangulate(quads):
    return np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int64)


def _local_coords(V, F):
    """Isometric 2-D unfold of each triangle: A->(0,0), B->(x2,0), C->(x3,y3)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    AB = B - A
    x2 = np.linalg.norm(AB, axis=1)
    ab = AB / np.maximum(x2, 1e-20)[:, None]
    AC = C - A
    x3 = (AC * ab).sum(1)
    y3 = np.linalg.norm(AC - x3[:, None] * ab, axis=1)
    return x2, x3, y3


def lscm(V, F, log=print):
    """Least-squares conformal (u,v) per vertex (kept for reference; NOT used by the read-off -- see module docstring)."""
    t = time.time()
    nv, nf = len(V), len(F)
    x2, x3, y3 = _local_coords(V, F)
    dT = np.sqrt(np.maximum(x2 * y3, 1e-20))
    W = np.stack([np.stack([(x3 - x2), y3], 1),
                  np.stack([-x3, -y3], 1),
                  np.stack([x2, np.zeros_like(x2)], 1)], 1)
    W = W / dT[:, None, None]
    rows_r = np.repeat(np.arange(nf), 3)
    rows_i = rows_r + nf
    cu = F.reshape(-1)
    cv = F.reshape(-1) + nv
    Wr = W[:, :, 0].reshape(-1)
    Wi = W[:, :, 1].reshape(-1)
    R = np.concatenate([rows_r, rows_r, rows_i, rows_i])
    Cc = np.concatenate([cu, cv, cu, cv])
    Vv = np.concatenate([Wr, -Wi, Wi, Wr])
    M = sp.csr_matrix((Vv, (R, Cc)), shape=(2 * nf, 2 * nv))
    ax = (V.max(0) - V.min(0)).argmax()
    p, q = int(V[:, ax].argmin()), int(V[:, ax].argmax())
    free = np.ones(2 * nv, bool)
    free[[p, q, p + nv, q + nv]] = False
    pin_cols = np.array([p, q, p + nv, q + nv])
    pin_vals = np.array([0.0, 1.0, 0.0, 0.0])
    b = -M[:, pin_cols] @ pin_vals
    Mf = M[:, free]
    sol = lsqr(Mf, np.asarray(b).ravel(), atol=1e-8, btol=1e-8, iter_lim=4000)
    x = np.zeros(2 * nv)
    x[pin_cols] = pin_vals
    x[free] = sol[0]
    uv = np.stack([x[:nv], x[nv:]], 1)
    log(f"[lscm] {nv:,}v {nf:,}tri solved in {time.time() - t:.1f}s")
    return uv


def _mad_thresh(x, k):
    """Robust upper threshold median + k*1.4826*MAD (falls back to std if MAD~0)."""
    x = np.asarray(x, float)
    med = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - med)))
    if s < 1e-9:
        s = float(x.std()) + 1e-9
    return med + k * s, med, s


def _clean_params(method, radial_k, stretch_ratio, contamination, seed):
    """Bundle the spiral-cleanup knobs into the dict `_TriInterp(clean=...)` expects,
    or None to disable (method in {None,'none','off'})."""
    if not method or str(method).lower() in ("none", "off"):
        return None
    return dict(method=method, radial_k=radial_k, stretch_ratio=stretch_ratio,
                contamination=contamination, seed=seed)


def spiral_cleanup_mask(simplices, uv, V_out, r, Rw, *, extra_out=None, method="robust",
                        radial_k=4.0, stretch_ratio=8.0, contamination=0.02,
                        seed=0, voxel_um=8.64, log=print, tag=""):
    """Flag poorly-solved spiral samples by two geometric criteria (shared by the
    actual read-off AND the viz), returning (tri_bad (T,), vert_bad (nV,)) to drop:

    (1) RADIAL (per-node) -- a vertex whose radial distance ``r`` sits too far off the
        fitted mould-cylinder wall ``Rw`` (|r-Rw|): the mould never seated it, so its
        read-off value is meaningless. Drops the vertex + its incident triangles.
        Robust threshold median + ``radial_k``*MAD.
    (2) SPURIOUS LINK (per-triangle, SURGICAL) -- a Delaunay EDGE whose endpoints are
        CLOSE in ideal (param) space yet far apart in the DEFORMED world (``V_out`` +
        every frame in ``extra_out``): deformed/ideal length > ``stretch_ratio``. The
        (theta,z) projection reconnects across folds; such an edge bridges a fold, so
        the diffeo "fails" on it. A triangle is dropped iff it USES a spurious edge --
        only the faces that bridge a fold go, not every node that merely touches one
        (which holed the spiral). The deformed length is the max over the frames, so a
        link that only tears open once the spiral is walked back is caught too.

    ``method='iforest'`` decides the spurious-link cut with a small IsolationForest on
    the per-edge log(deformed/ideal) feature (fixed ``seed``, ``contamination`` =
    expected spurious fraction) instead of the fixed ``stretch_ratio``; the radial
    criterion stays the robust per-node threshold."""
    s = np.asarray(simplices)
    uv = np.asarray(uv, float)
    frames = [np.asarray(V_out, float)] + ([np.asarray(e, float) for e in extra_out]
                                           if extra_out else [])
    nV, T = len(uv), len(s)
    mm = voxel_um * 1e-3                                          # L0 vox -> mm (scan-dependent; 8.64 = PHerc1447)
    resid = np.abs(np.asarray(r, float) - float(Rw)) if r is not None else np.zeros(nV)
    # per-triangle MAX over its 3 edges of (deformed / ideal) edge length -- the worst
    # spurious link the triangle uses (deformed length = max over frames).
    tri_ratio = np.zeros(T)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        pe = np.linalg.norm(uv[s[:, i]] - uv[s[:, j]], axis=1)
        de = np.zeros(T)
        for Vf in frames:
            de = np.maximum(de, np.linalg.norm(Vf[s[:, i]] - Vf[s[:, j]], axis=1))
        tri_ratio = np.maximum(tri_ratio, de / np.maximum(pe, 1e-9))

    thr_r, _, _ = _mad_thresh(resid, radial_k)                   # radial: robust per-node
    rad_bad = (resid > thr_r) if r is not None else np.zeros(nV, bool)
    if method == "iforest":
        from sklearn.ensemble import IsolationForest
        x = np.log(np.maximum(tri_ratio, 1e-6))
        m = float(np.median(x)); d = 1.4826 * float(np.median(np.abs(x - m)))
        feats = ((x - m) / (d if d > 1e-9 else (float(x.std()) + 1e-9)))[:, None]
        clf = IsolationForest(n_estimators=100, contamination=contamination,
                              random_state=seed)
        tri_stretch = clf.fit_predict(feats) == -1
        how = f"iforest contamination={contamination}"
    else:
        tri_stretch = tri_ratio > stretch_ratio                  # surgical ratio cutoff
        how = f"link deformed/ideal>{stretch_ratio:.0f}x"
    tri_bad = tri_stretch | rad_bad[s].any(1)
    log(f"[clean{tag}] {len(frames)} frame(s): radial |r-R|>{thr_r*mm:.2f}mm -> {int(rad_bad.sum()):,} "
        f"nodes ({100*rad_bad.mean():.1f}%); spurious-link ({how}) -> {int(tri_stretch.sum()):,} tris "
        f"({100*tri_stretch.mean():.1f}%); dropped {int(tri_bad.sum()):,}/{T:,} tris")
    return tri_bad, rad_bad


class _TriInterp:
    """Hole/seam/fold-respecting barycentric interpolator over a Delaunay of the
    moulded (u,v)=(theta*R, z) points -- the shared read-off primitive. A query is
    no-data unless it lands in a KEPT triangle; dropped are holes/gaps (> hole_factor
    x median edge), seam-spanning triangles (> seam/2 in u), and -- when ``clean`` is
    given -- the spiral-cleanup outliers (``spiral_cleanup_mask``: radial-off-wall
    verts + moulded-compact-but-output-stretched tris).

    ``.eval(qu,qv)`` -> (M,3) xyz for the fixed ``V3`` (also ``__call__``). ``.query
    (qu,qv)`` -> (vtx (M,3) int64, bary (M,3) f32, ok (M,) bool): the vertex indices +
    barycentric weights, so ANY deformation of the mesh verts can be re-gathered
    through the SAME triangulation (what the render animates on -- not a reimpl)."""

    def __init__(self, u, v, V3, seam=None, hole_factor=8.0, *, clean=None,
                 r=None, Rw=None, clean_extra=None, voxel_um=8.64, log=print, tag=""):
        from scipy.spatial import Delaunay
        pts = np.stack([np.asarray(u, float), np.asarray(v, float)], 1)
        self.dt = dt = Delaunay(pts)
        self.s = s = dt.simplices
        su, sv = pts[s, 0], pts[s, 1]
        emax = np.max([np.hypot(su[:, i] - su[:, j], sv[:, i] - sv[:, j])
                       for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)
        bad = emax > hole_factor * float(np.median(emax))        # holes / gaps
        if seam is not None:
            bad |= (su.max(1) - su.min(1)) > 0.5 * seam          # seam-spanning
        self.V3 = np.asarray(V3, float)
        if clean:
            tri_bad, _ = spiral_cleanup_mask(s, pts, self.V3, r, Rw, extra_out=clean_extra,
                                             voxel_um=voxel_um, log=log, tag=tag, **clean)
            bad = bad | tri_bad
        self.bad = bad

    def query(self, qu, qv):
        q = np.stack([np.asarray(qu, float).ravel(), np.asarray(qv, float).ravel()], 1)
        si = self.dt.find_simplex(q)
        ok = si >= 0
        ok[ok] &= ~self.bad[si[ok]]
        vtx = np.zeros((len(q), 3), np.int64)
        bary = np.zeros((len(q), 3), np.float32)
        if ok.any():
            Tf = self.dt.transform[si[ok]]
            b = np.einsum('ijk,ik->ij', Tf[:, :2, :], q[ok] - Tf[:, 2, :])
            bary[ok] = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1)
            vtx[ok] = self.s[si[ok]]
        return vtx, bary, ok

    def eval(self, qu, qv):
        vtx, bary, ok = self.query(qu, qv)
        out = np.full((len(ok), 3), np.nan)
        if ok.any():
            out[ok] = np.einsum('mj,mjc->mc', bary[ok].astype(float), self.V3[vtx[ok]])
        return out

    __call__ = eval


def _make_tri_interp(u, v, V3, seam=None, hole_factor=8.0, *, clean=None,
                     r=None, Rw=None, clean_extra=None, voxel_um=8.64, log=print, tag=""):
    """Build the shared read-off triangulation primitive (see ``_TriInterp``)."""
    return _TriInterp(u, v, V3, seam=seam, hole_factor=hole_factor, clean=clean,
                      r=r, Rw=Rw, clean_extra=clean_extra, voxel_um=voxel_um, log=log, tag=tag)


def rasterize(V, F, uv, target_cells=None, seam=None, *, clean=None, r=None, Rw=None, voxel_um=8.64, log=print):
    """Rasterise the mesh onto a regular (u,v) grid, RESPECTING faces (holes/outside -> no-data) and the angular
    seam (faces spanning > seam/2 in u are dropped). Grid cell = the mesh's native edge length in (u,v), so the grid
    face size matches the mesh. ``clean`` (+ ``r``/``Rw``) forwards the spiral cleanup to the triangulation. Returns
    X,Y,Z (H,W) + (scale_u, scale_v) grid-px-per-L0-voxel."""
    t = time.time()
    lo, hi = uv.min(0), uv.max(0); span = np.maximum(hi - lo, 1e-9)
    el = float(np.median(np.linalg.norm(uv[F[:, 1]] - uv[F[:, 0]], axis=1)))
    cell = el if not target_cells else float(np.sqrt(span[0] * span[1] / target_cells))
    W = max(int(round(span[0] / cell)), 2); H = max(int(round(span[1] / cell)), 2)
    f = _make_tri_interp(uv[:, 0], uv[:, 1], V, seam=seam, clean=clean, r=r, Rw=Rw, voxel_um=voxel_um, log=log)
    uu = lo[0] + (np.arange(W) + 0.5) / W * span[0]
    vv = lo[1] + (np.arange(H) + 0.5) / H * span[1]
    UU, VV = np.meshgrid(uu, vv)
    out = f(UU.ravel(), VV.ravel()).reshape(H, W, 3)
    X, Y, Z = out[..., 0], out[..., 1], out[..., 2]
    filled = np.isfinite(X).sum()
    log(f"[raster] grid {H}x{W}={H*W:,}, filled {filled:,} ({100*filled/(H*W):.0f}%) cell={cell:.1f}vox in {time.time()-t:.1f}s")
    return X, Y, Z, (W / span[0], H / span[1])


def clean_grid_tears(X, Y, Z, max_jump_factor=8.0, keep_largest=True, keep_frac=0.05, log=print):
    """Grid-space 'carve': flag cells whose xyz jumps > max_jump_factor x median neighbour spacing (handle/fold
    tears), set to no-data, keep the largest connected valid region. Preserves the diffeomorphism (no vertex moves).
    In-place on X/Y/Z (NaN = no-data). Returns (X, Y, Z)."""
    from scipy.ndimage import label
    P = np.stack([X, Y, Z], -1)
    valid = np.isfinite(X)
    dh = np.linalg.norm(np.diff(P, axis=1), axis=-1); gh = valid[:, 1:] & valid[:, :-1]
    dv = np.linalg.norm(np.diff(P, axis=0), axis=-1); gv = valid[1:, :] & valid[:-1, :]
    both = np.concatenate([dh[gh], dv[gv]])
    if len(both) == 0:
        return X, Y, Z
    med = float(np.median(both))
    thr = max_jump_factor * med
    bad = np.zeros(X.shape, bool)
    bh = gh & (dh > thr); bad[:, 1:] |= bh; bad[:, :-1] |= bh
    bv = gv & (dv > thr); bad[1:, :] |= bv; bad[:-1, :] |= bv
    kill = valid & bad
    for A in (X, Y, Z):
        A[kill] = np.nan
    valid2 = valid & ~bad
    extra = 0
    if keep_largest and valid2.any():
        lab, n = label(valid2)
        if n > 1:
            sizes = np.bincount(lab.ravel()); sizes[0] = 0
            # keep EVERY component >= keep_frac of the largest, not just the single largest: a whole-scroll spiral
            # FUNNELS (inner windings don't span the full height), so the inner half is a legitimate 2nd component,
            # not a spurious tear fragment. Only tiny fragments (< keep_frac x largest) are culled.
            keep_ids = np.where(sizes >= max(keep_frac * sizes.max(), 1.0))[0]
            drop = valid2 & ~np.isin(lab, keep_ids)
            for A in (X, Y, Z):
                A[drop] = np.nan
            extra = int(drop.sum())
    log(f"[clean] tear-mask jump>{max_jump_factor}x med({med:.0f}): dropped {int(kill.sum()):,} torn cells"
        f"{f' + {extra:,} off-component' if extra else ''}; valid {100*valid.mean():.0f}%->{100*np.isfinite(X).mean():.0f}%")
    return X, Y, Z


def _shared_frame(Vs_sheet):
    """ONE axis + centre + in-plane (e1,e2) frame for the whole stack: PCA on the pooled moulded SHEET vertices.
    Deterministic e1 (from e_x or e_y, whichever is less parallel to the axis), so theta has a common origin across
    all wraps -- the basis of the (theta,z) correspondence used by the spiral."""
    P = np.concatenate([np.asarray(V, float) for V in Vs_sheet], 0)
    c = P.mean(0); Q = P - c
    a = np.linalg.eigh(Q.T @ Q)[1][:, -1]; a = a / (np.linalg.norm(a) + 1e-12)
    tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = tmp - a * (tmp @ a); e1 /= (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(a, e1)
    return c, a, e1, e2


def _theta_z(V, frame):
    """(theta in [-pi,pi], z axial, r radial) of V about the shared frame."""
    c, a, e1, e2 = frame
    rel = np.asarray(V, float) - c
    z = rel @ a
    pr = rel - z[:, None] * a
    return np.arctan2(pr @ e2, pr @ e1), z, np.linalg.norm(pr, axis=1)


def clean_grid_crossings(X, Y, Z, box=5, log=print):
    """Drop spurious CROSSING / fold-over cells (the surface doubles back on itself without a big jump, so the
    tear-mask misses them, but the faces cross and break the VC3D segment). Per cell: local normal n = du x dv
    (forward differences); compare to the SMOOTHED local-consensus normal; a cell whose normal OPPOSES the
    consensus (dot < 0) has flipped orientation -> set to no-data. The consensus varies slowly along the spiral
    (~10 deg over a few columns) while a fold is ~180 deg, so flips are unambiguous. In-place; returns (X,Y,Z)."""
    from scipy.ndimage import uniform_filter
    P = np.stack([X, Y, Z], -1)
    du = np.full_like(P, np.nan); dv = np.full_like(P, np.nan)
    du[:, :-1] = P[:, 1:] - P[:, :-1]
    dv[:-1, :] = P[1:, :] - P[:-1, :]
    n = np.cross(du, dv)
    nu = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    ok = np.isfinite(nu).all(-1)
    nf = np.where(ok[..., None], nu, 0.0)
    cnt = uniform_filter(ok.astype(float), size=box, mode="nearest")
    sm = np.stack([uniform_filter(nf[..., k], size=box, mode="nearest") for k in range(3)], -1) / np.maximum(cnt[..., None], 1e-6)
    smn = sm / np.maximum(np.linalg.norm(sm, axis=-1, keepdims=True), 1e-12)
    bad = ok & ((nu * smn).sum(-1) < 0.0)
    for A in (X, Y, Z):
        A[bad] = np.nan
    log(f"[cross] flipped/crossing cells dropped: {int(bad.sum()):,} ({100*bad.mean():.1f}%)")
    return X, Y, Z


def _interior_hole_mask(valid, max_bridge=2):
    """No-data cells to fill = (1) connected components of ~valid that are INTERIOR
    (touch none of the four borders) UNION (2) the branch-cut SEAM: no-data cells
    bounded by valid data within ``max_bridge`` columns on BOTH the left AND the right.

    (2) exists because unrolling a CLOSED loop must cut it once (theta=+/-pi), leaving a
    zero-width seam; whether a grid column lands on that seam is pure raster-phase
    quantisation of the (theta,z) mapping, so it shows up as an occasional full-height
    1-column gap. The sheet is physically CONTINUOUS across the cut (the columns either
    side are adjacent on the spiral), so those thin gaps are interpolated, not treated as
    an edge -- the component test (1) misses them because a full-height column reaches the
    top & bottom borders. A WIDE boundary bay (valid on only one side) is never bridged,
    and the left/right arc-ends + true top/bottom sheet edges stay no-data."""
    from scipy.ndimage import label
    holes = ~valid
    if not holes.any():
        return np.zeros_like(valid)
    lab, n = label(holes, np.ones((3, 3), int))              # 8-connectivity
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    fill = np.isin(lab, np.setdiff1d(np.arange(1, n + 1), border))   # interior components
    H, W = valid.shape                                       # narrow horizontal bridge (seam):
    lo = np.zeros((H, W), bool); ro = np.zeros((H, W), bool)  # valid within max_bridge L and R
    for d in range(1, max_bridge + 1):
        lo[:, d:] |= valid[:, :-d]
        ro[:, :-d] |= valid[:, d:]
    return fill | (holes & lo & ro)


def inpaint_grid_holes(X, Y, Z, *, fill=None, iters=64, unit=None, log=print, tag=""):
    """Fill the INTERIOR no-data holes of a (row,col) coordinate grid with a smooth,
    metric-preserving patch -- flatboi's hole IN-PAINT (NOT its SLIM/Dirichlet
    flatten): an EDT-nearest-valid seed, then a relaxation toward unit grid-edge
    length + straight grid-lines, with the surrounding valid ring held FIXED. The
    seed is one ``distance_transform_edt`` call and the relaxation touches ONLY the
    hole cells (gathered through precomputed neighbour indices), so it stays cheap on
    a big grid. Border-touching no-data (the real sheet boundary) is left alone,
    unless an explicit ``fill`` mask is given (then exactly those currently-invalid
    cells are filled -- the render passes its fixed interior-hole mask so the video
    matches the read-off's own in-paint).

    Returns NEW arrays ``(Xi, Yi, Zi, n_filled)`` -- the inputs are UNTOUCHED, so the
    caller always keeps the pre-inpaint grid. **Robust**: any cell that comes out
    non-finite or wildly outside the valid data bbox is left as no-data rather than
    written, so a partial divergence cannot poison the output."""
    from scipy.ndimage import distance_transform_edt
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64); Z = np.asarray(Z, np.float64)
    H, W = X.shape
    P = np.stack([X, Y, Z], -1)
    valid = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
    fill = _interior_hole_mask(valid) if fill is None else (np.asarray(fill, bool) & ~valid)
    if not fill.any():
        log(f"[inpaint{tag}] no interior holes -- nothing to fill")
        return X.copy(), Y.copy(), Z.copy(), 0
    active = valid | fill
    if unit is None or not np.isfinite(unit) or unit <= 0:
        dh = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1); gh = valid[:, 1:] & valid[:, :-1]
        dv = np.linalg.norm(P[1:, :] - P[:-1, :], axis=-1); gv = valid[1:, :] & valid[:-1, :]
        d = np.concatenate([dh[gh], dv[gv]])
        unit = float(np.median(d)) if len(d) else 1.0

    # 1) seed every hole cell with its nearest VALID cell's xyz (one EDT call)
    _, (ir, ic) = distance_transform_edt(~valid, return_indices=True)
    Pf = P.reshape(-1, 3).copy()
    fi = np.flatnonzero(fill.ravel())
    Pf[fi] = P[ir.ravel()[fi], ic.ravel()[fi]]

    # 2) precompute the 4 grid-neighbour flat indices of the hole cells (+ active mask)
    r, c = fi // W, fi % W; nf = len(fi); actflat = active.ravel()
    nbr = np.zeros((nf, 4), np.int64); nok = np.zeros((nf, 4), bool)
    for j, (dr, dc) in enumerate(((0, -1), (0, 1), (-1, 0), (1, 0))):
        rr, cc = r + dr, c + dc
        ib = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        f = np.where(ib, rr * W + cc, 0)
        a = np.zeros(nf, bool); a[ib] = actflat[f[ib]]
        nbr[:, j] = f; nok[:, j] = a

    # 3) relax ONLY the hole cells toward unit edge length + straight grid-lines
    for _ in range(max(int(iters), 0)):
        p = Pf[fi]; NP = Pf[nbr]                              # (nf,3), (nf,4,3)
        tgt = np.zeros((nf, 3)); cnt = np.zeros(nf)
        for ja, jb in ((0, 1), (2, 3)):                      # straightness: midpoint of each opposite pair
            m = nok[:, ja] & nok[:, jb]
            mid = 0.5 * (NP[:, ja] + NP[:, jb])
            tgt[m] += mid[m]; cnt[m] += 1
        for j in range(4):                                   # edge length: `unit` from each neighbour
            m = nok[:, j]; nb = NP[:, j]
            dd = p - nb; L = np.linalg.norm(dd, axis=1, keepdims=True)
            et = nb + unit * dd / np.maximum(L, 1e-9)
            tgt[m] += et[m]; cnt[m] += 1
        Pf[fi] = tgt / np.maximum(cnt[:, None], 1e-9)
    Pw = Pf.reshape(H, W, 3)

    lo = P[valid].min(0); hi = P[valid].max(0); mg = np.maximum(hi - lo, unit)  # 4) divergence guard
    bad = (~np.isfinite(Pw).all(-1)) | ((Pw < lo - mg) | (Pw > hi + mg)).any(-1)
    filled = fill & ~bad
    Xi, Yi, Zi = X.copy(), Y.copy(), Z.copy()
    Xi[filled] = Pw[filled, 0]; Yi[filled] = Pw[filled, 1]; Zi[filled] = Pw[filled, 2]
    dropped = int((fill & bad).sum())
    log(f"[inpaint{tag}] interior holes {int(fill.sum()):,} -> filled {int(filled.sum()):,}"
        f"{f', {dropped:,} left no-data (diverged)' if dropped else ''}; unit={unit:.0f}vox iters={iters}")
    return Xi, Yi, Zi, int(filled.sum())


def read_tifxyz_segment(seg_dir):
    """Read a VC3D tifxyz segment back to (X, Y, Z, meta): the -1 no-data sentinel ->
    NaN. For re-running the in-paint on an already-written read-off output."""
    import tifffile, json
    X = tifffile.imread(os.path.join(seg_dir, "x.tif")).astype(np.float64)
    Y = tifffile.imread(os.path.join(seg_dir, "y.tif")).astype(np.float64)
    Z = tifffile.imread(os.path.join(seg_dir, "z.tif")).astype(np.float64)
    meta = json.load(open(os.path.join(seg_dir, "meta.json")))
    for A in (X, Y, Z):
        A[A == -1.0] = np.nan
    return X, Y, Z, meta


def inpaint_segment(in_seg_dir, out_seg_dir=None, *, name=None, iters=64, log=print):
    """Re-run ONLY the in-paint on an existing read-off segment (so a failed vanity
    in-paint never means re-running the whole pipeline). Reads ``in_seg_dir``, fills
    its interior holes, writes a NEW segment (default ``<in_seg_dir>_inpaint``), and
    leaves the input untouched. Returns the output dir, or None if nothing was filled
    or the in-paint failed (the input remains the usable output)."""
    from .. import mesh as _mesh
    X, Y, Z, meta = read_tifxyz_segment(in_seg_dir)
    nm = name or (meta.get("name", os.path.basename(in_seg_dir)) + "_inpaint")
    if out_seg_dir is None:
        out_seg_dir = os.path.join(os.path.dirname(os.path.abspath(in_seg_dir)), nm)
    try:
        Xi, Yi, Zi, nf = inpaint_grid_holes(X, Y, Z, iters=iters, log=log)
    except Exception as e:                                   # never let the fill crash the caller
        log(f"[inpaint] FAILED on {in_seg_dir}: {e!r} -- input kept as the output")
        return None
    if nf == 0:
        log(f"[inpaint] {in_seg_dir}: nothing filled -- not writing a second segment")
        return None
    seg = _mesh.write_tifxyz_segment(out_seg_dir, nm, Xi, Yi, Zi,
                                     scale=meta["scale"],
                                     coord_space=meta.get("vc_open_data_coordinate_space"))
    log(f"[inpaint] wrote {seg} ({nf:,} cells filled)")
    return seg


def _write_readoff(out_dir, name, X, Y, Z, *, scale, coord_space, inpaint, inpaint_iters, log):
    """Write the cleaned read-off tifxyz (ALWAYS -- the durable output), then, if
    ``inpaint``, fill its interior holes and write a SECOND ``<name>_inpaint`` segment.
    The in-paint runs on COPIES and is wrapped, so a crash / divergence / empty fill
    can never lose or corrupt the cleaned output. Returns the cleaned segment dir."""
    from .. import mesh as _mesh
    seg = _mesh.write_tifxyz_segment(os.path.join(out_dir, name), name, X, Y, Z,
                                     scale=scale, coord_space=coord_space)
    log(f"[readoff] wrote {seg} (grid {np.asarray(X).shape}, cleaned / pre-inpaint)")
    if inpaint:
        try:
            Xi, Yi, Zi, nf = inpaint_grid_holes(X, Y, Z, iters=inpaint_iters, log=log)
            if nf > 0:
                ip = _mesh.write_tifxyz_segment(os.path.join(out_dir, name + "_inpaint"),
                                                name + "_inpaint", Xi, Yi, Zi,
                                                scale=scale, coord_space=coord_space)
                log(f"[readoff] wrote {ip} (in-painted, {nf:,} cells)")
        except Exception as e:                               # vanity step must never sink the run
            log(f"[readoff] in-paint FAILED ({e!r}); cleaned output {name} kept, re-run with "
                f"flatten.inpaint_segment('{os.path.join(out_dir, name)}')")
    return seg


def read_off_segment(moulded_V, orig_V, F, n_orig, out_dir, name, *, coord_space, frame=None,
                     target_cells=None, jump_factor=8.0, clean_method="robust", radial_k=4.0,
                     stretch_ratio=8.0, contamination=0.02, clean_seed=0, voxel_um=8.64,
                     inpaint=True, inpaint_iters=64, log=print):
    """One plain CYLINDER tifxyz for a single wrap: unroll (u,v)=(R*theta, z) about ``frame`` (the SHARED axis;
    if None it is fit from this wrap alone), branch cut in the largest angular gap, rasterise the ORIGINAL scroll
    xyz onto the grid. Caps (index >= n_orig) dropped. ``clean_method`` runs the two-criteria spiral cleanup on the
    triangulation (radial-off-wall verts + output-stretched tris). Returns the segment dir."""
    from .. import mesh as _mesh
    sheetF = F[(F < n_orig).all(1)]
    Vc = np.asarray(moulded_V[:n_orig], float)
    if frame is None:
        frame = _shared_frame([Vc])
    theta, z, r = _theta_z(Vc, frame)
    R = float(r.mean())
    th = np.sort(theta)                                          # branch cut -> largest angular gap (phi-seam)
    gaps = np.diff(np.concatenate([th, [th[0] + 2 * np.pi]]))
    cut = th[int(gaps.argmax())] + float(gaps.max()) / 2.0
    theta = np.mod(theta - cut + np.pi, 2 * np.pi) - np.pi
    uv = np.stack([theta * R, z], 1)
    log(f"[cyl] {name}: R={R:.1f} z[{z.min():.0f},{z.max():.0f}] theta-span {np.degrees(theta.max()-theta.min()):.0f}deg")
    clean = _clean_params(clean_method, radial_k, stretch_ratio, contamination, clean_seed)
    X, Y, Z, scale = rasterize(np.asarray(orig_V[:n_orig], float), sheetF, uv, target_cells=target_cells,
                               seam=2 * np.pi * R, clean=clean, r=r, Rw=R, voxel_um=voxel_um, log=log)
    if jump_factor and jump_factor > 0:
        X, Y, Z = clean_grid_tears(X, Y, Z, max_jump_factor=jump_factor, log=log)
        X, Y, Z = clean_grid_crossings(X, Y, Z, log=log)
    return _write_readoff(out_dir, name, X, Y, Z, scale=scale, coord_space=coord_space,
                          inpaint=inpaint, inpaint_iters=inpaint_iters, log=log)


class SpiralGrid:
    """The whole-scroll spiral read-off grid -- the SINGLE source of truth for BOTH the
    solver read-off (``read_off_spiral``) and the viz (``SpiralReadoff``), so the grid
    logic is never duplicated and cannot diverge. Holds the fixed (arc x z) grid + the
    per-gap PROVENANCE (each cell's mould triangle vertices + barycentric weights for the
    two bracketing wraps), so ``gather(per_wrap_verts)`` blends ANY deformation of the
    mould meshes (the read-off output, or any trajectory step) onto the same grid."""

    def __init__(self, frame, cell, loops, cw, Rw, Th, ang, zs_grid, gg, tt, blocks, valid,
                 interps, total_arc, zrange):
        self.frame, self.cell, self.loops, self.cw = frame, cell, float(loops), cw
        self.Rw, self.N = Rw, len(Rw)
        self.Th, self.ang, self.zs_grid, self.gg, self.tt = Th, ang, zs_grid, gg, tt
        self.blocks, self.valid, self.interps = blocks, valid, interps
        self.total_arc, self.zrange = total_arc, zrange
        self.H, self.W = valid.shape

    @property
    def scale(self):
        return (self.W / max(self.total_arc, 1e-9), self.H / max(self.zrange, 1e-9))

    def gather(self, per_wrap_verts):
        """Blend per-wrap vertex arrays (same identity as the mould meshes) onto the grid
        via the stored provenance: xyz = (1-t)*M_g + t*M_{g+1}. Invalid cells -> NaN.
        Returns (H, W, 3)."""
        out = np.full((self.H, self.W, 3), np.nan, float)
        for bk in self.blocks:
            Vg = np.asarray(per_wrap_verts[bk["gap"]], float)
            Vh = np.asarray(per_wrap_verts[bk["gap"] + 1], float)
            lo = (bk["blo"][..., None] * Vg[bk["vlo"]]).sum(2)
            hi = (bk["bhi"][..., None] * Vh[bk["vhi"]]).sum(2)
            res = (1 - bk["t"]) * lo + bk["t"] * hi
            res[~bk["ok"]] = np.nan
            out[:, bk["cols"], :] = res
        return out


def build_spiral_grid(moulded_Vs, orig_Vs, Fs, n_origs, loops, *, cw=True, target_cells=None,
                      hole_factor=8.0, clean_method="robust", radial_k=4.0, stretch_ratio=8.0,
                      contamination=0.02, clean_seed=0, voxel_um=8.64, log=print):
    """Build the shared whole-scroll spiral ``SpiralGrid`` -- the ONE place the spiral grid
    is defined (used by ``read_off_spiral`` AND the viz ``SpiralReadoff``).

    All wraps share one axis/centre/in-plane frame, so (theta,z) is common. Each wrap w is a
    periodic diffeomorphism M_w:(theta,z)->scroll-xyz. With ``loops`` (float) windings per
    level-set, the whole scroll is parametrised by a continuous winding Theta over
    [0,(N-1)*loops]; in gap g (= floor(Theta/loops), fraction t) the angle is theta=2*pi*Theta
    and the scroll-xyz is the PARAMETRIC blend (1-t)*M_g + t*M_{g+1} between the CYLINDERS
    (never nearest-face). The grid is uniform in ARC LENGTH along the winding (u) x z (v)."""
    N = len(moulded_Vs)
    frame = _shared_frame([moulded_Vs[w][:n_origs[w]] for w in range(N)])
    thetas, zs_w, Rw, rs, cells = [], [], [], [], []
    for w in range(N):
        nV = n_origs[w]
        theta, z, r = _theta_z(moulded_Vs[w][:nV], frame)
        sheetF = Fs[w][(Fs[w] < nV).all(1)]
        mv = np.asarray(moulded_Vs[w][:nV], float)
        thetas.append(theta); zs_w.append(z); Rw.append(float(r.mean())); rs.append(r)
        cells.append(float(np.median(np.linalg.norm(mv[sheetF[:, 1]] - mv[sheetF[:, 0]], axis=1))))
        log(f"[spiral] wrap {w}: R={r.mean():.1f} z[{z.min():.0f},{z.max():.0f}] "
            f"theta-span {np.degrees(theta.max()-theta.min()):.0f}deg cell={cells[w]:.1f}vox")
    Rw = np.array(Rw); cell = float(np.median(cells))
    clean = _clean_params(clean_method, radial_k, stretch_ratio, contamination, clean_seed)
    # per-wrap FACE-respecting (theta*R, z) -> scroll-xyz interpolator (seam-spanning faces masked;
    # NO periodic pad, NO convex-hull fill) + the two-criteria spiral cleanup (clean)
    interps = [_make_tri_interp(thetas[w] * Rw[w], zs_w[w], np.asarray(orig_Vs[w][:n_origs[w]], float),
                                seam=2 * np.pi * Rw[w], hole_factor=hole_factor, clean=clean,
                                r=rs[w], Rw=Rw[w], voxel_um=voxel_um, log=log, tag=f":w{w}") for w in range(N)]
    zlo = min(float(np.quantile(zz, 0.005)) for zz in zs_w)      # UNION z-span: each winding fills only where it exists
    zhi = max(float(np.quantile(zz, 0.995)) for zz in zs_w)      # (was intersection -> a short inner wrap clamped the WHOLE spiral)
    if zhi <= zlo:
        raise SystemExit(f"[spiral] degenerate z-range (zlo={zlo:.0f} >= zhi={zhi:.0f})")
    Tmax = (N - 1) * float(loops)                               # cumulative arc along the winding
    Tf = np.linspace(0, Tmax, 20000)
    g = np.clip((Tf / loops).astype(int), 0, N - 2); t = Tf / loops - g
    rf = (1 - t) * Rw[g] + t * Rw[g + 1]
    arc = np.concatenate([[0.0], np.cumsum(0.5 * (rf[1:] + rf[:-1]) * np.diff(Tf) * 2 * np.pi)])
    total_arc = float(arc[-1]); zrange = zhi - zlo
    cg = cell if not target_cells else float(np.sqrt(total_arc * zrange / target_cells))
    W = max(int(round(total_arc / cg)), 2); H = max(int(round(zrange / cg)), 2)
    u = (np.arange(W) + 0.5) / W * total_arc                     # grid uniform in ARC length
    Th = np.interp(u, arc, Tf)
    zs = zlo + (np.arange(H) + 0.5) / H * zrange
    gg = np.clip((Th / loops).astype(int), 0, N - 2); tt = Th / loops - gg
    sgn = -1.0 if cw else 1.0                                    # default CW (real scroll sense); cw=False (--ccw) flips it
    ang = np.mod(sgn * 2 * np.pi * Th + np.pi, 2 * np.pi) - np.pi
    blocks = []; valid = np.zeros((H, W), bool)                  # per-gap provenance (vtx+bary+ok)
    for gap in range(N - 1):
        cols = np.where(gg == gap)[0]
        if len(cols) == 0:
            continue
        ANG, ZS = np.meshgrid(ang[cols], zs)                     # (H, ncol)
        nc = len(cols)
        vlo, blo, oklo = interps[gap].query((ANG * Rw[gap]).ravel(), ZS.ravel())
        vhi, bhi, okhi = interps[gap + 1].query((ANG * Rw[gap + 1]).ravel(), ZS.ravel())
        ok = (oklo & okhi).reshape(H, nc)
        blocks.append(dict(gap=gap, cols=cols,
                           vlo=vlo.reshape(H, nc, 3), blo=blo.reshape(H, nc, 3),
                           vhi=vhi.reshape(H, nc, 3), bhi=bhi.reshape(H, nc, 3),
                           t=tt[cols][None, :, None], ok=ok))
        valid[:, cols] = ok
    mm = voxel_um * 1e-3                                          # L0 vox -> mm (scan-dependent; 8.64 = PHerc1447)
    log(f"[spiral] grid {H}x{W}={H*W:,} valid {100*valid.mean():.0f}% arc={total_arc*mm:.1f}mm "
        f"z={zrange*mm:.1f}mm cell={cell:.1f}vox loops/level={loops} cw={cw}")
    return SpiralGrid(frame, cell, loops, cw, Rw, Th, ang, zs, gg, tt.astype(np.float32),
                      blocks, valid, interps, total_arc, zrange)


def read_off_spiral(moulded_Vs, orig_Vs, Fs, n_origs, loops, out_dir, name, *, coord_space,
                    cw=True, target_cells=None, jump_factor=8.0, clean_method="robust",
                    radial_k=4.0, stretch_ratio=8.0, contamination=0.02, clean_seed=0, voxel_um=8.64,
                    inpaint=True, inpaint_iters=64, log=print):
    """ONE whole-scroll spiral tifxyz across N concentric mould cylinders (radial order inner->
    outer), via the shared ``build_spiral_grid`` + a blend of the ``orig`` meshes onto it."""
    sg = build_spiral_grid(moulded_Vs, orig_Vs, Fs, n_origs, loops, cw=cw, target_cells=target_cells,
                           clean_method=clean_method, radial_k=radial_k, stretch_ratio=stretch_ratio,
                           contamination=contamination, clean_seed=clean_seed, voxel_um=voxel_um, log=log)
    out = sg.gather([np.asarray(orig_Vs[w][:n_origs[w]], float) for w in range(len(moulded_Vs))])
    X, Y, Z = out[..., 0], out[..., 1], out[..., 2]
    if jump_factor and jump_factor > 0:
        X, Y, Z = clean_grid_tears(X, Y, Z, max_jump_factor=jump_factor, log=log)
        X, Y, Z = clean_grid_crossings(X, Y, Z, log=log)
    return _write_readoff(out_dir, name, X, Y, Z, scale=sg.scale, coord_space=coord_space,
                          inpaint=inpaint, inpaint_iters=inpaint_iters, log=log)


def read_off_from_plys(mould_plys, orig_plys, capvert_npys, out_dir, name=None, *, spiral=None, cw=True,
                       coord_space="PHerc1447/20250521151220@L0", target_cells=None, jump_factor=8.0,
                       clean_method="robust", radial_k=4.0, stretch_ratio=8.0,
                       contamination=0.02, clean_seed=0, voxel_um=8.64, inpaint=True, inpaint_iters=64, log=print):
    """Load the mould/ready PLYs (radial order) + cap masks and read off tifxyz: with ``spiral`` (float windings per
    level-set) -> ONE whole-scroll spiral segment ``name``; without it -> one plain cylinder segment per wrap (about
    the shared axis), named by each mould PLY's basename (or ``name``_m{i}). Shared by the CLI and the pipeline.
    ``clean_method`` ('robust'|'iforest'|'none') + k/contamination tune the spiral node cleanup; ``inpaint`` writes a
    second hole-filled ``<name>_inpaint`` segment beside the always-written cleaned one."""
    from .handle_removal import read_ply
    ck = dict(clean_method=clean_method, radial_k=radial_k, stretch_ratio=stretch_ratio,
              contamination=contamination, clean_seed=clean_seed, voxel_um=voxel_um,
              inpaint=inpaint, inpaint_iters=inpaint_iters)
    Ms, Fs, Os, Ns = [], [], [], []
    for mp, op, cp in zip(mould_plys, orig_plys, capvert_npys):
        V, F = read_ply(mp); V0, _ = read_ply(op); cap = np.load(cp)
        if len(V) != len(V0):
            raise SystemExit(f"[readoff] vertex mismatch {mp}({len(V)}) vs {op}({len(V0)})")
        Ms.append(V); Fs.append(F.astype(np.int64)); Os.append(V0)
        Ns.append(int(np.argmax(cap)) if cap.any() else len(cap))
    os.makedirs(out_dir, exist_ok=True)
    if spiral is not None:
        if len(Ms) < 2:
            raise SystemExit("[readoff] --spiral needs >= 2 meshes")
        if not name:
            raise SystemExit("[readoff] --spiral needs a segment name")
        return read_off_spiral(Ms, Os, Fs, Ns, spiral, out_dir, name, coord_space=coord_space, cw=cw,
                               target_cells=target_cells, jump_factor=jump_factor, log=log, **ck)
    frame = _shared_frame([Ms[i][:Ns[i]] for i in range(len(Ms))])
    segs = []
    for i in range(len(Ms)):
        seg = (name + f"_m{i}") if name else os.path.splitext(os.path.basename(mould_plys[i]))[0]
        segs.append(read_off_segment(Ms[i], Os[i], Fs[i], Ns[i], out_dir, seg, coord_space=coord_space,
                                     frame=frame, target_cells=target_cells, jump_factor=jump_factor, log=log, **ck))
    return segs


def main(argv=None):
    """CLI: mould mesh(es) -> VC3D tifxyz.

      python -m hercunet.unwrap.meshing.flatten --mould M0 [M1 ...] --orig O0 [O1 ...] --capverts C0 [C1 ...] \
          --out-dir DIR --name NAME [--spiral LOOPS_PER_LEVELSET]

    ``mould`` = moulded (de-folded) PLYs (radial order inner->outer); ``orig`` = the matching pre-inflation PLYs
    (ORIGINAL scroll xyz, same vertex identity); ``capverts`` = their npy cap masks. Without ``--spiral``: one plain
    cylinder segment per wrap (named by the mould PLY's basename), all about the shared axis. With ``--spiral L``:
    one whole-scroll spiral segment named ``NAME``."""
    import argparse
    ap = argparse.ArgumentParser(description="Thermoform mould mesh(es) -> VC3D tifxyz (cylinder unroll or spiral).")
    ap.add_argument("--mould", nargs="+", help="moulded PLYs, radial order inner->outer")
    ap.add_argument("--orig", nargs="+", help="matching pre-inflation (ready) PLYs, same identity")
    ap.add_argument("--capverts", nargs="+", help="matching npy cap masks")
    ap.add_argument("--out-dir", help="output dir (each segment at <out-dir>/<seg-name>)")
    ap.add_argument("--name", default=None, help="segment name (required with --spiral; per-mesh uses the PLY basename)")
    ap.add_argument("--spiral", type=float, default=None,
                    help="windings per level-set (float). Given -> ONE whole-scroll spiral; absent -> per-mesh cylinders")
    ap.add_argument("--ccw", action="store_true", help="spiral COUNTER-CLOCKWISE (default is clockwise, the real scroll sense)")
    ap.add_argument("--coord-space", default="PHerc1447/20250521151220@L0")
    ap.add_argument("--target-cells", type=int, default=None)
    ap.add_argument("--jump-factor", type=float, default=8.0, help="grid tear mask (0 = off)")
    ap.add_argument("--clean-method", default="robust", choices=["robust", "iforest", "none"],
                    help="spiral node cleanup: robust thresholds (default), IsolationForest, or off")
    ap.add_argument("--radial-k", type=float, default=4.0, help="robust: MAD multiple for the |r-R| off-wall drop")
    ap.add_argument("--stretch-ratio", type=float, default=8.0,
                    help="robust: drop a node whose linked neighbours end up > this x farther in the deformed world")
    ap.add_argument("--contamination", type=float, default=0.02, help="iforest: expected outlier fraction")
    ap.add_argument("--clean-seed", type=int, default=0, help="iforest random_state")
    ap.add_argument("--no-inpaint", dest="inpaint", action="store_false",
                    help="do NOT write the hole-filled <name>_inpaint segment (the cleaned one is always written)")
    ap.add_argument("--inpaint-iters", type=int, default=64, help="in-paint edge+straight relaxation iterations")
    ap.add_argument("--inpaint-segment", default=None,
                    help="RE-TRY mode: in-paint this existing tifxyz segment dir only (skips the read-off); writes "
                         "<dir>_inpaint (or --out-dir/--name). Lets a failed vanity in-paint be redone without re-running")
    a = ap.parse_args(argv)
    if a.inpaint_segment:                                    # standalone re-try, no read-off
        out = os.path.join(a.out_dir, a.name) if (a.out_dir and a.name) else None
        inpaint_segment(a.inpaint_segment, out, name=a.name, iters=a.inpaint_iters)
        return
    if not (a.mould and a.orig and a.capverts and a.out_dir):
        ap.error("--mould, --orig, --capverts and --out-dir are required (or use --inpaint-segment)")
    if not (len(a.mould) == len(a.orig) == len(a.capverts)):
        ap.error(f"--mould/--orig/--capverts count mismatch ({len(a.mould)}/{len(a.orig)}/{len(a.capverts)})")
    read_off_from_plys(a.mould, a.orig, a.capverts, a.out_dir, a.name, spiral=a.spiral, cw=not a.ccw,
                       coord_space=a.coord_space, target_cells=a.target_cells, jump_factor=a.jump_factor,
                       clean_method=a.clean_method, radial_k=a.radial_k, stretch_ratio=a.stretch_ratio,
                       contamination=a.contamination, clean_seed=a.clean_seed,
                       inpaint=a.inpaint, inpaint_iters=a.inpaint_iters)


if __name__ == "__main__":
    main()
