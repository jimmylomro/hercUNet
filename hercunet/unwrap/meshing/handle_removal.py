"""Drive the largest marching-cubes component to GENUS 0 (zero handles), keeping holes.

Why: to lay one global (theta,z) / (row,col) grid on a sheet it must be topologically flat -- genus 0.
Every handle is a holonomy generator (a tunnel where the iso-sheet bridges across to itself), and it is
exactly what forces a field-aligned remesher (QuadriFlow / Instant Meshes) to place singularities and what
made the lattice walk jump. Holes (extra boundary loops) do NOT obstruct flattening, so we never fill or cap:
we only SEVER handles by deleting a thin band of faces across each one, which opens it into (free) holes.

Euler characteristic of a mesh with c components, b boundary loops, total genus G:
    chi = V - E + F = 2c - 2G - b   ->   G = (2c - chi - b) / 2.

Two strategies, both verified by re-measuring G:

  method="cut"   (recommended): libigl cut_to_disk + cut_mesh (C++). cut_to_disk finds edge cuts that carve the
                               surface into a topological disk (every handle severed) without disconnecting it;
                               cut_mesh applies them by VERTEX-SPLITTING -- opens seams along existing edges and
                               deletes no faces, so zero geometry is lost. Exact (genus 0) and ~seconds even at
                               4M faces. Result is a disk (one boundary); the holes are slit open into it.
  method="carve" (geometric)  : the handles here are thin self-contacts (the one iso-sheet folding back onto
                               itself; neighbouring wraps are a DIFFERENT theta and not in this mesh, so there
                               are no false contacts). Find opposing-normal, Euclidean-near vertex patches and
                               cut only those whose removal provably drops G; iterate. Slower and approximate
                               (may leave a few handles with no tight self-contact); kept as a no-libigl fallback.

Timings (full PHerc1447 L8 sheet, 4.16M faces, genus 427): cut -> genus 0 in ~13s of surgery (~57s incl. load).
Run memory-capped (systemd-run --user --scope -p MemoryMax=20G) on the full tube."""
import os
import sys
import time
import argparse
from collections import deque

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------- PLY IO (binary LE) ---
def read_ply(path):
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


def write_ply(path, V, F):
    V = np.ascontiguousarray(V, "<f4")
    F = np.ascontiguousarray(F, "<i4")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    rec = np.empty(len(F), dtype=[("n", "u1"), ("v", "<i4", 3)])
    rec["n"] = 3
    rec["v"] = F
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(V.tobytes())
        fh.write(rec.tobytes())


# ---------------------------------------------------------------- topology helpers -----
def _unique_edges(F):
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0, return_counts=True)


def largest_component(V, F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    G = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    ncomp, lab = connected_components(G + G.T, directed=False)
    big = np.argmax(np.bincount(lab[np.unique(F)]))
    keep = (lab[F] == big).all(1)
    F = F[keep]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], ncomp


def genus_stats(V, F):
    """Return dict(components, chi, boundary_loops, genus, nonmanifold_edges). Genus via G=(2c-chi-b)/2."""
    nv = len(V)
    Eu, cnt = _unique_edges(F)
    ne = len(Eu)
    # components (over vertices touched by faces)
    G = coo_matrix((np.ones(len(Eu)), (Eu[:, 0], Eu[:, 1])), shape=(nv, nv))
    c, lab = connected_components(G + G.T, directed=False)
    used = np.unique(F)
    c = len(np.unique(lab[used]))
    chi = len(used) - ne + len(F)
    # boundary loops
    Eb = Eu[cnt == 1]
    if len(Eb):
        bv = np.unique(Eb)
        rm = {v: i for i, v in enumerate(bv)}
        ii = np.fromiter((rm[v] for v in Eb[:, 0]), np.int64, len(Eb))
        jj = np.fromiter((rm[v] for v in Eb[:, 1]), np.int64, len(Eb))
        Ab = coo_matrix((np.ones(len(Eb)), (ii, jj)), shape=(len(bv), len(bv)))
        b, _ = connected_components(Ab + Ab.T, directed=False)
    else:
        b = 0
    g = (2 * c - chi - b) / 2.0
    return dict(components=int(c), chi=int(chi), boundary_loops=int(b),
                genus=g, nonmanifold_edges=int((cnt >= 3).sum()))


def _vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    n = np.linalg.norm(vn, axis=1)
    return vn / np.maximum(n, 1e-20)[:, None]


def split_bowties(V, F):
    """Split non-manifold (bow-tie) vertices so every vertex star is a single fan -> clean 2-manifold,
    integer genus. Fully vectorised (no per-vertex scans). Returns V2, F2."""
    nv = len(V)
    nf = len(F)
    i, j, k = F[:, 0], F[:, 1], F[:, 2]
    # directed corners (vertex, other); 6 blocks of length nf, block s has vertex slot s//2
    corners = np.concatenate([np.stack([i, j], 1), np.stack([i, k], 1),
                              np.stack([j, i], 1), np.stack([j, k], 1),
                              np.stack([k, i], 1), np.stack([k, j], 1)])
    key = corners[:, 0] * np.int64(nv) + corners[:, 1]
    uk, inv = np.unique(key, return_inverse=True)
    ij, ik, ji, jk, ki, kj = (inv[s * nf:(s + 1) * nf] for s in range(6))
    # link graph: within each face, the two corners at a vertex are connected (share that face)
    le = np.vstack([np.stack([ij, ik], 1), np.stack([ji, jk], 1), np.stack([ki, kj], 1)])
    Al = coo_matrix((np.ones(len(le)), (le[:, 0], le[:, 1])), shape=(len(uk),) * 2)
    _, clab = connected_components(Al + Al.T, directed=False)
    K = int(clab.max()) + 1
    comp_corner = clab[inv]                         # fan component per corner
    cv = corners[:, 0]                              # vertex per corner
    ckey = cv.astype(np.int64) * K + comp_corner    # (vertex, fan) key per corner
    uval, first = np.unique(ckey, return_index=True)
    uvert = cv[first]                               # vertex of each unique (vertex,fan)
    fcount = np.bincount(uvert, minlength=nv)
    if (fcount <= 1).all():
        return V, F
    # order unique (vertex,fan) by vertex; fan 0 keeps the vertex id, later fans get fresh ids
    order = np.argsort(uvert, kind="stable")
    uvert_s, uval_s = uvert[order], uval[order]
    later = np.zeros(len(uvert_s), bool)
    later[1:] = uvert_s[1:] == uvert_s[:-1]
    newid = uvert_s.copy()
    n_extra = int(later.sum())
    newid[later] = nv + np.arange(n_extra)
    V2 = np.vstack([V, V[uvert_s[later]]])
    # searchsorted table (vertex,fan)->newid
    s2 = np.argsort(uval_s)
    uval_sorted, newid_sorted = uval_s[s2], newid[s2]
    F2 = F.copy()
    for slot in range(3):
        seg = comp_corner[(2 * slot) * nf:(2 * slot + 1) * nf]   # first block carrying this slot
        ck = F[:, slot].astype(np.int64) * K + seg
        F2[:, slot] = newid_sorted[np.searchsorted(uval_sorted, ck)]
    _log(f"split {int((fcount > 1).sum())} bow-tie vertices (+{n_extra} copies)")
    return V2, F2


def cut_handles(V, F, log=_log):
    """Drive the largest component to genus 0 with libigl's cut_to_disk + cut_mesh (C++).

    cut_to_disk finds a set of edge cuts that carve the surface into a topological disk (every handle severed),
    without disconnecting it; cut_mesh applies them by VERTEX-SPLITTING -- it opens seams along existing edges
    and deletes no faces, so zero geometry is lost. Exact (genus 0, verified) and ~seconds even at 4M faces.
    The result is a disk (one boundary): the holes are slit open into that boundary. Genus 0 is what matters
    for flattening; if the holes must be kept as holes instead, that needs a handle-only cut (not this)."""
    import igl
    V, F = split_bowties(V, F)
    V, F, _ = largest_component(V, F)
    st = genus_stats(V, F)
    log(f"start: genus {st['genus']:.0f}  b={st['boundary_loops']}  comp={st['components']}")
    if st["genus"] <= 0:
        return V, F
    import time as _t
    t = _t.time()
    cuts = igl.cut_to_disk(F.astype(np.int64))
    log(f"cut_to_disk: {len(cuts)} cut paths in {_t.time()-t:.1f}s")
    # cut paths (vertex sequences) -> per-face-edge bool mask (vectorised)
    N = len(V)

    def _code(a, b):
        a = a.astype(np.int64); b = b.astype(np.int64)
        return np.minimum(a, b) * N + np.maximum(a, b)
    fc = _code(F, F[:, [1, 2, 0]])
    cc = [_code(np.asarray(p[:-1]), np.asarray(p[1:])) for p in cuts if len(p) > 1]
    cutcodes = np.unique(np.concatenate(cc)) if cc else np.empty(0, np.int64)
    C = np.ascontiguousarray(np.isin(fc, cutcodes))
    t = _t.time()
    V, F, _ = igl.cut_mesh(V.astype(np.float64), F.astype(np.int64), C)
    log(f"cut_mesh: {_t.time()-t:.1f}s -> {len(V):,}v {len(F):,}f (no faces removed)")
    V, F, _ = largest_component(V, F)
    st = genus_stats(V, F)
    log(f"done cut: genus {st['genus']:.0f}  b={st['boundary_loops']}  comp={st['components']}  faces {len(F):,}")
    return V, F


# ---------------------------------------------------------------- geometric: carve ------
def _contact_patches(V, F, eps, normal_dot):
    """Opposing-normal, Euclidean-near vertex pairs, clustered (via mesh adjacency among them) into patches.
    Each patch is a candidate neck; folds and handles both appear here and the topology test tells them apart.
    Returns a list of face-index arrays (the faces touching each patch) -- precomputed so the per-patch trial
    is an O(1) lookup instead of an O(F) scan."""
    nrm = _vertex_normals(V, F)
    pairs = cKDTree(V).query_pairs(eps, output_type="ndarray")
    if len(pairs) == 0:
        return []
    dot = (nrm[pairs[:, 0]] * nrm[pairs[:, 1]]).sum(1)
    pairs = pairs[dot < normal_dot]                      # opposing walls only (drops same-patch neighbours)
    if len(pairs) == 0:
        return []
    cverts = np.unique(pairs)
    nv = len(V)
    vlab = -np.ones(nv, np.int64)
    vlab[cverts] = np.arange(len(cverts))
    # cluster contact verts via the mesh edges that run between two contact verts
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    both = (vlab[e[:, 0]] >= 0) & (vlab[e[:, 1]] >= 0)
    ec = e[both]
    A = coo_matrix((np.ones(len(ec)), (vlab[ec[:, 0]], vlab[ec[:, 1]])), shape=(len(cverts),) * 2)
    npatch, lab = connected_components(A + A.T, directed=False)
    vpatch = -np.ones(nv, np.int64)
    vpatch[cverts] = lab                                 # patch id per contact vertex (-1 otherwise)
    # faces -> patches they touch (vectorised group-by)
    fl = vpatch[F]                                       # (nf,3)
    fid = np.repeat(np.arange(len(F)), 3)
    pid = fl.reshape(-1)
    m = pid >= 0
    fid, pid = fid[m], pid[m]
    order = np.argsort(pid, kind="stable")
    pid, fid = pid[order], fid[order]
    bounds = np.searchsorted(pid, np.arange(npatch + 1))
    return [np.unique(fid[bounds[p]:bounds[p + 1]]) for p in range(npatch)]


def _base_topo(V, F):
    """Precompute edge structure so a patch's trial genus is a LOCAL delta, not a full-mesh solve.
    Returns edge array, per-face edge indices, edge multiplicities, boundary-edge indices, base chi, and the
    global per-vertex face count (to tell which verts a cut leaves unreferenced)."""
    nf = len(F)
    fe = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    Eu, inv = np.unique(fe, axis=0, return_inverse=True)
    FE = inv.reshape(3, nf).T                              # (nf,3) edge id per face edge
    cnt = np.bincount(inv, minlength=len(Eu))
    bnd = np.where(cnt == 1)[0]
    chi = len(np.unique(F)) - len(Eu) + nf
    vcount = np.bincount(F.reshape(-1), minlength=len(V))
    return dict(F=F, Eu=Eu, FE=FE, cnt=cnt, bnd=bnd, chi=chi, vcount=vcount)


def _trial_genus(fidx, T):
    """Genus of (mesh minus faces fidx), assuming it stays connected. Boundary loops are recomputed on the
    small boundary-edge graph only; chi is updated by local counts. ~tens of ms regardless of mesh size."""
    FE, cnt, Eu = T["FE"], T["cnt"], T["Eu"]
    aff, used = np.unique(FE[fidx].reshape(-1), return_counts=True)
    new = cnt[aff] - used
    a_now1 = aff[new == 1]
    a_rem = aff[new == 0]
    # trial boundary = base boundary (minus any affected) + edges newly exposed to count 1
    base_bnd = T["bnd"]
    bnd_idx = np.concatenate([base_bnd[~np.isin(base_bnd, aff)], a_now1])
    ep = Eu[bnd_idx]
    if len(ep):
        uv, inv2 = np.unique(ep, return_inverse=True)
        inv2 = inv2.reshape(-1, 2)
        Ab = coo_matrix((np.ones(len(ep)), (inv2[:, 0], inv2[:, 1])), shape=(len(uv),) * 2)
        b, _ = connected_components(Ab + Ab.T, directed=False)
    else:
        b = 0
    pv, pc = np.unique(T["F"][fidx].reshape(-1), return_counts=True)
    rV = int((T["vcount"][pv] == pc).sum())               # verts the cut leaves unreferenced
    chi = T["chi"] - rV + len(a_rem) - len(fidx)
    return (2 - chi - b) / 2.0, b


def carve_handles(V, F, eps, normal_dot=-0.4, max_iter=15, log=_log):
    """Each contact patch is tentatively cut against a FIXED base; a cut is a 'winner' only if its LOCAL trial
    genus drops (folds/plain holes don't). Winners are applied together and the result is verified with a full
    genus+component solve; then we re-scan for handles the new topology exposes."""
    V, F = split_bowties(V, F)
    V, F, _ = largest_component(V, F)
    st = genus_stats(V, F)
    log(f"start: genus {st['genus']:.0f}  b={st['boundary_loops']}  (eps={eps} L0)")
    for it in range(max_iter):
        if st["genus"] <= 0:
            break
        t0 = time.time()
        pfaces = _contact_patches(V, F, eps, normal_dot)
        if not pfaces:
            log(f"  iter {it}: no contacts at eps={eps:.0f}; raising"); eps *= 1.4; continue
        pfaces.sort(key=len)                              # small necks first (least collateral)
        T = _base_topo(V, F)
        winners = np.zeros(len(F), bool)
        won_faces = []
        nwin = 0
        base_g = st["genus"]
        for fidx in pfaces:
            # test against base + already-won faces (so overlapping necks compound correctly)
            test = np.concatenate([fidx] + won_faces) if won_faces else fidx
            g_t, _ = _trial_genus(test, T)
            if g_t <= base_g - 0.9:
                won_faces.append(fidx)
                winners[fidx] = True
                base_g = g_t
                nwin += 1
                if base_g <= 0:
                    break
        if nwin == 0:
            log(f"  iter {it}: {len(pfaces)} patches, none reduced genus; raising eps"); eps *= 1.4; continue
        V, F, _ = largest_component(V, F[~winners])
        st = genus_stats(V, F)                            # full verify (components included)
        log(f"  iter {it}: {len(pfaces)} patches, {nwin} cuts in {time.time()-t0:.1f}s -> "
            f"genus {st['genus']:.0f}  b={st['boundary_loops']}  comp {st['components']}  faces {len(F):,}")
    log(f"done carve: final genus {st['genus']:.0f}  faces {len(F):,}")
    return V, F


# ---------------------------------------------------------------- driver ----------------
def run(ply, out=None, method="cut", eps=25.0, log=_log):
    V, F = read_ply(ply)
    log(f"loaded {len(V):,}v {len(F):,}f from {ply}")
    V, F, nc = largest_component(V, F)
    log(f"largest of {nc} components: {len(V):,}v {len(F):,}f")
    st = genus_stats(V, F)
    log(f"BEFORE: genus {st['genus']:.1f}  boundary_loops {st['boundary_loops']}  "
        f"non-manifold_edges {st['nonmanifold_edges']}")
    if method == "carve":
        V, F = carve_handles(V, F, eps=eps, log=log)
    else:
        V, F = cut_handles(V, F, log=log)
    st = genus_stats(V, F)
    log(f"AFTER : genus {st['genus']:.1f}  boundary_loops {st['boundary_loops']}  "
        f"components {st['components']}  faces {len(F):,}")
    if out is None:
        base, ext = os.path.splitext(ply)
        out = f"{base}_g0_{method}{ext}"
    write_ply(out, V, F)
    log(f"wrote {out}")
    return out, st


def main(argv=None):
    p = argparse.ArgumentParser(description="Remove handles from an MC mesh (drive largest component to genus 0).")
    p.add_argument("ply", help="triangle-mesh PLY (binary LE)")
    p.add_argument("--method", choices=["cut", "carve"], default="cut",
                   help="cut = libigl cut_to_disk (C++, exact genus 0, no faces lost -- recommended); "
                        "carve = geometric self-contact necks (topology-verified, slower, approximate)")
    p.add_argument("--out", default=None, help="output PLY (default <ply>_g0_<method>.ply)")
    p.add_argument("--eps", type=float, default=25.0, help="carve only: self-contact radius in L0 voxels")
    a = p.parse_args(argv)
    run(a.ply, out=a.out, method=a.method, eps=a.eps)


if __name__ == "__main__":
    main()
