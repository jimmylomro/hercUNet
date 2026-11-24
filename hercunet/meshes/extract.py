"""Per-window sheet-mesh extraction — turn one window's instance output into fitted sheet meshes, and write them.

The bridge from HercuViT's per-window prediction (``owner`` = argmax-query ownership, ``gate`` = surface mask) to the
geometry stored in an .asv. The fit is the fast KNN-free field solver (:func:`hercunet.meshes.field_fit.fit_sheets_field`
— per-sheet blurred-mask field + explicit gradient ascent), NOT the herculabels slab fit; it runs on the GPU next to
inference and returns ``{sheet_id: mesh}`` in window-local voxel coordinates (z,y,x).
"""
from __future__ import annotations

import numpy as np

from .field_fit import fit_sheets_field


def window_name(z, y, x) -> str:
    """The canonical per-window id string ``'z{z}_y{y}_x{x}'`` from a window's (z,y,x) START on the working-level
    grid — the SAME ints that go into the emb-zarr ``origin`` row. This is the format half of the pair whose parse
    half is :func:`hercunet.hercuvit.stitch.infer._parse_window`; the stitcher reconstructs this exact string to
    look a window's sheets up by the indexed ``sheets.window`` column, so the two must never drift."""
    return f"z{int(z)}_y{int(y)}_x{int(x)}"


def prune_sheet_masks(owner, gate, memb, *, mass_frac: float = 0.10, conf_thr: float = 0.70):
    """Drop spurious sheet masks from ``gate`` BEFORE mesh fitting, returning a new gate with the dropped sheets'
    voxels cleared. A sheet (an id in ``owner`` within ``gate``) is dropped **iff it is both small and unconfident**:

        ``self_mass < mass_frac * max(self_mass)``  AND  ``mean_own_conf < conf_thr``

    where ``self_mass`` is the sum of per-voxel own-membership (``memb``, the max softmax-over-queries probability)
    over the sheet's gated voxels, and ``mean_own_conf = self_mass / n_voxels``. This is the confidence-weighted
    fragment filter: a confident thin sheet (high ``mean_own_conf``) survives even when small, and any large sheet
    (high ``self_mass``) survives even when its confidence is modest — the two-sided guard against pruning real thin
    sheets that a bare size/voxel cut would eat. The absolute/relative voxel floor is applied separately by the fit's
    ``min_pts``; this only removes confidence-weighted fragments."""
    import torch
    owner_t = torch.as_tensor(owner)
    gate_t = torch.as_tensor(gate, dtype=torch.bool)
    g = gate_t.reshape(-1)
    if not bool(g.any()):
        return gate_t
    ow = owner_t.reshape(-1)[g]
    mm = torch.as_tensor(memb, dtype=torch.float32, device=ow.device).reshape(-1)[g]
    ids, inv = torch.unique(ow, return_inverse=True)
    sm = torch.zeros(ids.numel(), device=mm.device).index_add_(0, inv, mm)                 # self-mass per sheet
    cnt = torch.zeros(ids.numel(), device=mm.device).index_add_(0, inv, torch.ones_like(mm))
    conf = sm / cnt.clamp_min(1.0)                                                         # mean own-confidence
    drop_ids = ids[(sm < mass_frac * sm.max()) & (conf < conf_thr)]                        # small AND unconfident
    if drop_ids.numel() == 0:
        return gate_t
    return gate_t & ~(torch.isin(owner_t, drop_ids) & gate_t)


def merge_confused_sheets(owner, gate, mask_logits, *, thresh: float = 1.0 / 3):
    """Merge sheet masks the decoder **over-split** — one physical wrap the model spread across two queries, each
    claiming ~half the voxels. The signature is *symmetric* cross-confidence: averaged over sheet i's gated voxels,
    the mean softmax-over-queries probability given to query j, ``M[i,j]``, is large **and** ``M[j,i]`` is large too
    (as opposed to a sliver, which leaks one-sidedly and is handled by :func:`prune_sheet_masks`). For every mutual
    pair with ``M[i,j] > thresh`` and ``M[j,i] > thresh`` we relabel the smaller-self-mass sheet into the larger.

    ``thresh = 1/3`` makes the merge **provably pairwise**: a row of ``M`` is a probability distribution summing to
    ≤ 1 and its diagonal (own membership) is the row max (a voxel's own query is its argmax), so no sheet can give
    more than 1/3 to *two* different others — mutual ``> 1/3`` edges therefore form a matching (disjoint pairs), never
    a 3-way chain. Returns the relabelled ``owner`` (unchanged if nothing merges). ``mask_logits`` is the per-query
    mask logits ``[Q, D, H, W]`` (the same tensor whose argmax is ``owner``)."""
    import torch
    owner_t = torch.as_tensor(owner)
    gate_t = torch.as_tensor(gate, dtype=torch.bool)
    g = gate_t.reshape(-1)
    if not bool(g.any()):
        return owner_t
    ml = torch.as_tensor(mask_logits)
    Q = ml.shape[0]
    ow = owner_t.reshape(-1)[g]
    ids = torch.unique(ow)
    K = int(ids.numel())
    if K < 2:
        return owner_t
    prob = torch.softmax(ml.reshape(Q, -1)[:, g], 0)                         # [Q, Ng] softmax over queries
    inv = torch.searchsorted(ids, ow)                                        # [Ng] -> 0..K-1
    onehot = torch.zeros(ow.numel(), K, device=ow.device, dtype=prob.dtype)
    onehot[torch.arange(ow.numel(), device=ow.device), inv] = 1.0
    cnt = onehot.sum(0).float().clamp_min(1.0)                              # [K] voxels per sheet
    Msum = (onehot.t() @ prob[ids].t()).float()                            # [K row sheet, K col query] (float: bf16-safe)
    M = (Msum / cnt[:, None]).cpu().numpy()                                 # mean cross-confidence
    self_mass = Msum.diagonal().cpu().numpy()                              # Σ own-membership per sheet
    parent = list(range(K))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i in range(K):
        for j in range(i + 1, K):
            if M[i, j] > thresh and M[j, i] > thresh:                       # symmetric confusion -> same wrap
                ri, rj = find(i), find(j)
                if ri != rj:                                               # attach smaller-self-mass root to larger
                    big = ri if self_mass[ri] >= self_mass[rj] else rj
                    parent[rj if big == ri else ri] = big
    comp: dict[int, list[int]] = {}
    for k in range(K):
        comp.setdefault(find(k), []).append(k)
    relabel = {}
    for root, members in comp.items():
        if len(members) > 1:
            tgt = max(members, key=lambda k: self_mass[k])
            for k in members:
                if k != tgt:
                    relabel[int(ids[k])] = int(ids[tgt])
    if not relabel:
        return owner_t
    owner2 = owner_t.clone()
    for src, dst in relabel.items():
        owner2[owner_t == src] = dst
    return owner2


def sheet_stats(owner, gate, memb):
    """Per-sheet quality stats over the gated voxels, keyed by sheet id:
    ``{sid: dict(n_voxels, self_mass, confidence, mass_frac)}``. ``self_mass`` = Σ per-voxel own-membership
    (confidence-weighted size); ``confidence`` = self_mass / n_voxels (mean own-membership); ``mass_frac`` =
    self_mass / the window's max self_mass. These are the per-sheet quantities the prune rule thresholds on."""
    import torch
    ow = torch.as_tensor(owner).reshape(-1)
    g = torch.as_tensor(gate, dtype=torch.bool, device=ow.device).reshape(-1)
    if int(g.sum()) == 0:
        return {}
    mm = torch.as_tensor(memb, dtype=torch.float32, device=ow.device).reshape(-1)[g]
    og = ow[g]
    ids = torch.unique(og)
    remap = torch.full((int(ow.max().item()) + 1,), -1, dtype=torch.long, device=ow.device)
    remap[ids] = torch.arange(ids.numel(), device=ow.device)
    inv = remap[og]
    sm = torch.zeros(ids.numel(), device=mm.device).index_add_(0, inv, mm)
    cnt = torch.zeros(ids.numel(), device=mm.device).index_add_(0, inv, torch.ones_like(mm))
    conf = sm / cnt.clamp_min(1.0)
    mfrac = sm / sm.max().clamp_min(1e-6)
    idn = ids.cpu().numpy()
    smn, cntn, confn, mfn = (t.float().cpu().numpy() for t in (sm, cnt, conf, mfrac))
    return {int(idn[k]): dict(n_voxels=int(cntn[k]), self_mass=float(smn[k]),
                              confidence=float(confn[k]), mass_frac=float(mfn[k])) for k in range(len(idn))}


def confident_sheet_masks(mask_logits, sem_logits, *, thresh: float = 0.4, merge_thr: float = 1.0 / 3,
                          mass_frac: float = 0.10, conf_thr: float = 0.70):
    """One window's instance output → the CONFIDENT per-voxel sheet **masks** that survive detection, as used both
    before mesh fitting and by the stitcher's query extraction. From the per-query mask logits ``mask_logits``
    ``[Q, D, H, W]`` (whose argmax is the raw owner) and the surface semantic logits ``sem_logits`` ``[2, D, H, W]``:
    argmax ownership + per-voxel own-membership + surface gate, then :func:`merge_confused_sheets` (over-split) and
    :func:`prune_sheet_masks` (small-and-unconfident). Returns ``(owner[D,H,W] long, gate[D,H,W] bool, memb[D,H,W])``.

    The single source of the 'surviving sheets' definition — shared by ``forward_meshes`` (→ mesh geometry) and the
    stitcher label extractor (→ one query per surviving sheet) so the two never diverge."""
    import torch
    ml = torch.as_tensor(mask_logits)
    owner = ml.argmax(0)                                                            # (D,H,W) raw ids
    memb = torch.exp(ml.amax(0) - torch.logsumexp(ml, 0))                           # (D,H,W) own-membership
    gate = torch.softmax(torch.as_tensor(sem_logits).float(), 0)[1] > thresh        # (D,H,W) surface gate
    owner = merge_confused_sheets(owner, gate, ml, thresh=merge_thr)                # merge over-split sheets
    gate = prune_sheet_masks(owner, gate, memb, mass_frac=mass_frac, conf_thr=conf_thr)  # drop small+unconfident
    return owner, gate, memb


def extract_window_sheets(owner, gate, *, voxel_um: float, sigma: float = 3.0, iters: int = 40, lr: float = 1.0,
                          lam: float = 0.3, step_um: float = 30.0, min_pts: int = 400, device: str = "cuda"):
    """Fit sheet meshes for one window from ``owner`` (D,H,W int sheet ids) and ``gate`` (D,H,W bool surface keep).
    Thin wrapper over the hercuvit field fit (see :func:`fit_sheets_field` for the parameters and the min-points /
    degenerate drops). Returns ``{sheet_id: mesh}`` (empty if no fittable sheet); verts are window-local voxel
    coords (z,y,x)."""
    return fit_sheets_field(owner, gate, voxel_um=voxel_um, sigma=sigma, iters=iters, lr=lr, lam=lam,
                            step_um=step_um, min_pts=min_pts, device=device)


class EmbSink:
    """Append per-window pooled PCA embeddings to a zarr GROUP (one shard per worker; the leader concatenates shards).
    Written by ``--store-embeddings``: ``emb`` = (n_win, G, G, G, D) float16 per-window 1/8-grid normalised-PCA tokens
    (the stitcher's spatial memory), ``origin`` = (n_win, 3) int32 window (z,y,x) start on the working-level grid.
    Arrays are created lazily on the first window (G/D taken from its grid)."""

    def __init__(self, path: str, *, meta: dict | None = None):
        import zarr
        self.path = str(path)
        self.z = zarr.open_group(self.path, mode="w", zarr_format=2)
        self.z.attrs.update(dict(meta or {}))
        self.emb = self.origin = None
        self.n = 0

    def add_window(self, origin_zyx, emb_grid) -> None:
        import numcodecs
        e = np.asarray(emb_grid, np.float16)
        if self.emb is None:
            G0, G1, G2, D = e.shape
            comp = numcodecs.Blosc("zstd", clevel=3, shuffle=1)
            self.emb = self.z.create_array("emb", shape=(0, G0, G1, G2, D), chunks=(16, G0, G1, G2, D),
                                           dtype="float16", compressors=comp)
            self.origin = self.z.create_array("origin", shape=(0, 3), chunks=(8192, 3), dtype="int32")
        self.emb.append(e[None], axis=0)
        self.origin.append(np.asarray([[int(v) for v in origin_zyx]], np.int32), axis=0)
        self.n += 1

    def close(self) -> None:
        self.z.attrs["n_windows"] = int(self.n)


def merge_emb_shards(shards, final: str) -> int:
    """Leader step: concatenate per-worker ``{out}_emb.{pid}.zarr`` shards into one ``{out}_emb.zarr``. One shard is
    just renamed; several are appended window-by-window. Returns the total window count."""
    import os
    import shutil
    import zarr
    shards = [s for s in shards if os.path.isdir(s) and s != final]
    if not shards:
        return 0
    if os.path.exists(final):
        shutil.rmtree(final)
    if len(shards) == 1:
        os.rename(shards[0], final)
        g = zarr.open_group(final, mode="r")
        return int(g.attrs.get("n_windows", g["emb"].shape[0] if "emb" in g else 0))
    out = zarr.open_group(final, mode="w", zarr_format=2); emb_out = org_out = None; n = 0
    for i, s in enumerate(shards):
        g = zarr.open_group(s, mode="r")
        if "emb" not in g:
            continue
        if i == 0:
            out.attrs.update(dict(g.attrs))
        e, o = g["emb"][:], g["origin"][:]
        if emb_out is None:
            import numcodecs
            comp = numcodecs.Blosc("zstd", clevel=3, shuffle=1)
            emb_out = out.create_array("emb", shape=(0,) + e.shape[1:], chunks=(16,) + e.shape[1:],
                                       dtype="float16", compressors=comp)
            org_out = out.create_array("origin", shape=(0, 3), chunks=(8192, 3), dtype="int32")
        emb_out.append(e, axis=0); org_out.append(o, axis=0); n += int(e.shape[0])
    out.attrs["n_windows"] = int(n)
    for s in shards:
        shutil.rmtree(s, ignore_errors=True)
    return n


class MeshSink:
    """Write per-window sheet meshes into an open :class:`~hercunet.meshes.asv.AsvWriter`, converting window-local
    voxel coords (z,y,x, at the working level) to global native-L0 XYZ. ``downsample`` is the working level's L0
    downsample factor (1.0 at level 0). One sink per worker shard; the engine calls :meth:`add_window` per window.
    With ``emb_path`` it ALSO opens an :class:`EmbSink`: per window, the sentinel ``meshes['_emb_grid']`` grid is
    written to the zarr and each sheet's median embedding (``mesh['emb']``) is stored in the sheet's .asv annotation."""

    def __init__(self, writer, downsample: float = 1.0, name_prefix: str = "", emb_path: str | None = None,
                 emb_meta: dict | None = None):
        self.w = writer
        self.ds = float(downsample)
        self.pre = name_prefix
        self.n_windows = 0
        self.n_sheets = 0
        self.emb = EmbSink(emb_path, meta=emb_meta) if emb_path else None

    def add_window(self, origin_zyx, meshes) -> None:
        """``origin_zyx`` = the window's (z,y,x) start on the working-level grid; ``meshes`` = ``{sid: mesh}`` from
        :func:`extract_window_sheets` (verts window-local z,y,x), optionally carrying a ``'_emb_grid'`` sentinel and
        per-sheet ``'emb'`` medians. Each sheet is stored in global L0 XYZ."""
        oz, oy, ox = (float(v) for v in origin_zyx)
        off = np.array([oz, oy, ox], np.float32)
        wname = window_name(oz, oy, ox)
        self.n_windows += 1
        meshes = dict(meshes)
        emb_grid = meshes.pop("_emb_grid", None)                                      # sentinel: the window's pooled grid
        if self.emb is not None and emb_grid is not None:
            self.emb.add_window(origin_zyx, emb_grid)
        for sid, m in meshes.items():
            g_zyx = (m["verts"] + off) * self.ds                                     # window-local -> global L0 (z,y,x)
            ann = {"emb": list(m["emb"])} if m.get("emb") is not None else None
            self.w.add_sheet(m["foot"], g_zyx[:, ::-1], name=f"{self.pre}{wname}_s{int(sid)}", window=wname,
                             n_voxels=m.get("n_voxels"), self_mass=m.get("self_mass"),
                             confidence=m.get("confidence"), mass_frac=m.get("mass_frac"),
                             fit_rms_um=m.get("fit_rms_um"), coverage=m.get("coverage"), annotation=ann)
            self.n_sheets += 1

    def close(self) -> None:
        if self.emb is not None:
            self.emb.close()
