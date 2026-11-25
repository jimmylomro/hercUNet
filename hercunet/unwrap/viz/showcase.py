"""Composed showcase scenes for the hercunwrap method video.

Scene 1 (`render_field_intro`): the masked winding field appears back-to-front
as a turntable slowly spins at an oblique angle, coloured by winding value in a
spectral heatmap. The reveal plane is always perpendicular to the view
direction, so the newest-revealed slice always faces the viewer and shows the
internal winding spiral on the advancing cut-face.
"""
from __future__ import annotations

import os
import time
import numpy as np

from .render import OrthoTurntable, PointCloud, SoftwareSplatRenderer, colorize


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# load the masked field as a centred, coloured point cloud
# --------------------------------------------------------------------------- #
def load_field_cloud(npz_path, key="theta_cart", max_points=12_000_000,
                     cmap="Spectral", vmin=None, vmax=None, vpct=None,
                     seed=0, log=_log):
    """Load a masked scalar field (NaN = outside) as a centred PointCloud (mm).

    vpct : (lo, hi) percentiles for colour range; overridden by explicit
           vmin/vmax. If both None, uses the field's global min/max.
    """
    log(f"loading {npz_path} [{key}]")
    f = np.load(npz_path)
    a = f[key]
    vox_mm = float(f["voxel_um"]) / 1000.0
    fin = np.isfinite(a)
    zz, yy, xx = np.nonzero(fin)
    vals = a[zz, yy, xx].astype(np.float32)
    log(f"  valid voxels: {vals.size:,}  vox={vox_mm*1000:.2f} um")

    # world coords (mm), centred on the bbox centre; z is the vertical axis.
    xyz = np.empty((vals.size, 3), np.float32)
    xyz[:, 0] = xx; xyz[:, 1] = yy; xyz[:, 2] = zz
    xyz *= vox_mm
    xyz -= 0.5 * (xyz.min(0) + xyz.max(0))

    if vmin is None and vmax is None and vpct is not None:
        vmin, vmax = np.percentile(vals, vpct)
    rgb = colorize(vals, cmap=cmap, vmin=vmin, vmax=vmax)
    log(f"  colour range: [{(vmin if vmin is not None else vals.min()):.2f}, "
        f"{(vmax if vmax is not None else vals.max()):.2f}]  cmap={cmap}")

    cloud = PointCloud(xyz, rgb)
    cloud = cloud.subsample(max_points, seed=seed)
    log(f"  cloud points: {len(cloud):,}  (extent z={np.ptp(xyz[:,2]):.1f}mm "
        f"xy~{max(np.ptp(xyz[:,0]), np.ptp(xyz[:,1])):.1f}mm)")
    return cloud


def load_sheet_mesh(ply_path, capverts_path=None, drop_caps=True, log=_log):
    """Load a sheet mesh, optionally dropping the hole-filling CAP faces so the
    sheet renders as a clean open surface (its real holes stay holes).

    Caps are marked by a per-vertex bool mask (`*_capverts.npy`); any face that
    touches a cap vertex is a cap fan and is removed, then unreferenced vertices
    are dropped and faces remapped. Returns (V (n,3) f32, F (m,3) int64).
    """
    import trimesh
    m = trimesh.load(ply_path, process=False)
    V = np.asarray(m.vertices, np.float32)
    F = np.asarray(m.faces, np.int64)
    if drop_caps and capverts_path:
        cap = np.load(capverts_path)
        if cap.dtype != bool:
            mask = np.zeros(len(V), bool); mask[cap] = True; cap = mask
        keep = ~cap[F].any(axis=1)
        F = F[keep]
        used = np.unique(F)
        remap = np.full(len(V), -1, np.int64); remap[used] = np.arange(len(used))
        V = V[used]; F = remap[F]
        log(f"  {ply_path.split('/')[-1]}: dropped caps -> V={len(V):,} F={len(F):,}")
    return V, F


def load_spiral_grid_mesh(spiral_dir, log=_log):
    """Load a read-off spiral tifxyz (x/y/z.tif grids of scroll-xyz, no-data<0 or
    NaN) as a triangle grid mesh (V (n,3) f32, F (m,3) int64) in that read-off's
    coordinate frame. A cell becomes two triangles only when all four of its grid
    corners carry data, so real holes/tears stay holes."""
    import tifffile
    X = tifffile.imread(f"{spiral_dir}/x.tif").astype(np.float64)
    Y = tifffile.imread(f"{spiral_dir}/y.tif").astype(np.float64)
    Z = tifffile.imread(f"{spiral_dir}/z.tif").astype(np.float64)
    valid = (np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
             & (X > -0.5) & (Y > -0.5) & (Z > -0.5))
    H, W = X.shape
    vid = np.full((H, W), -1, np.int64)
    vid[valid] = np.arange(int(valid.sum()))
    V = np.stack([X[valid], Y[valid], Z[valid]], 1).astype(np.float32)
    c00, c10 = vid[:-1, :-1], vid[1:, :-1]        # (H-1,W-1) corner id grids
    c01, c11 = vid[:-1, 1:], vid[1:, 1:]
    full = (c00 >= 0) & (c10 >= 0) & (c01 >= 0) & (c11 >= 0)
    a, b = c00[full], c10[full]
    c, d = c11[full], c01[full]                    # quad a-b-c-d (ccw in grid)
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)], 0)
    log(f"  spiral grid {H}x{W}: V={len(V):,} F={len(F):,} "
        f"({100*valid.mean():.0f}% valid)")
    return V, F.astype(np.int64)


def _grid_faces(valid):
    """Two triangles per grid cell whose four corners are all valid. Returns
    (faces (m,3) int64) indexing the FLAT (H*W) grid-vertex array (row-major)."""
    H, W = valid.shape
    idx = np.arange(H * W).reshape(H, W)
    cell = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a = idx[:-1, :-1][cell]; b = idx[1:, :-1][cell]
    c = idx[1:, 1:][cell]; d = idx[:-1, 1:][cell]
    return np.concatenate([np.stack([a, b, c], 1),
                           np.stack([a, c, d], 1)], 0).astype(np.int64)


def _area_scheme(V, F, n_samples, seed=0, vert_ids=None):
    """Area-weighted barycentric sampling scheme (tri_vidx (n,3), bary (n,3)) over
    a mesh, PLUS a set of its vertices (``vert_ids``, default all), so
    GPUMeshRenderer.update_from_verts can recompute the sample positions for ANY
    deformation of the same vertex array. Pass only the VALID vertex ids when the
    array has no-data entries so NaNs are never sampled."""
    V = np.asarray(V, np.float32); F = np.asarray(F, np.int64)
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                         tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    vids = (np.arange(len(V)) if vert_ids is None
            else np.asarray(vert_ids, np.int64))
    nf = max(n_samples - len(vids), 0)
    fi = rng.choice(len(F), size=nf, p=area / max(area.sum(), 1e-12))
    u = rng.random(nf, np.float32); w = rng.random(nf, np.float32)
    over = (u + w) > 1.0; u[over] = 1.0 - u[over]; w[over] = 1.0 - w[over]
    bary = np.stack([1.0 - u - w, u, w], 1).astype(np.float32)
    tvi = F[fi].astype(np.int64)
    # also the exact vertices (degenerate tri -> bary picks corner 0)
    vtx_tvi = np.repeat(vids[:, None], 3, axis=1)
    vtx_bary = np.zeros((len(vids), 3), np.float32); vtx_bary[:, 0] = 1.0
    return (np.concatenate([tvi, vtx_tvi], 0),
            np.concatenate([bary, vtx_bary], 0))


class SpiralReadoff:
    """Whole-scroll spiral as a fixed (arc x z) grid built from the mould
    CYLINDERS, with the (theta,z)->mesh-triangle correspondence precomputed ONCE.

    - ``ideal()``            : the smooth analytic cylinder spiral (no mesh bumps,
                               no holes; the pink 'mould cylinders' start state).
    - ``read_frame(verts)``  : the spiral read onto ANY deformation of the mesh
                               vertices (a trajectory step) via the SAME fixed
                               triangulation -> walking the diffeomorphism.
    Both return a flat (H*W, 3) vertex array in the same row-major order, so a
    single face set + sampling scheme animates ideal->mould->...->folded by a
    plain vertex lerp / swap. ``valid`` (H*W bool) marks grid points that land in
    a kept mesh triangle of BOTH bracketing wraps (fixed across frames).

    Mirrors ``flatten.read_off_spiral``'s model (blend between consecutive
    cylinders at matched (theta,z)); reuses its frame fit + triangulation helpers.
    """

    def __init__(self, mould_plys, capvert_npys, *, loops=1.0, cw=False,
                 hole_factor=8.0, clean="robust", radial_k=4.0, stretch_ratio=8.0,
                 contamination=0.02, seed=0, jump_factor=8.0,
                 orig_frame=None, log=_log):
        from ..meshing import flatten as _flat
        from ..meshing.handle_removal import read_ply
        Ms, Fs, nO = [], [], []
        for mp, cp in zip(mould_plys, capvert_npys):
            V, F = read_ply(mp); cap = np.load(cp)
            n = int(np.argmax(cap)) if cap.any() else len(cap)
            Ms.append(np.asarray(V, np.float64)); Fs.append(np.asarray(F, np.int64))
            nO.append(n)
        self.Ms = Ms
        self.nvert = [len(V) for V in Ms]                 # full per-wrap counts
        self.nO = nO
        self.N = N = len(Ms)
        # The read-off OUTPUT frame (``flatten.read_off_spiral``'s ``orig``): the
        # DEFORMED-scroll xyz the cleanup is measured against and the grid is read
        # into. Passing it here makes the render's cleanup BYTE-IDENTICAL to the real
        # read-off (same V_out, same criteria) -- a method fix, not just a render fix.
        # None -> fall back to the moulded verts (standalone use without the orig).
        off = np.concatenate([[0], np.cumsum(self.nvert)])
        if orig_frame is not None:
            of = np.asarray(orig_frame, np.float64).reshape(-1, 3)
            orig_full = [of[off[w]:off[w + 1]] for w in range(N)]
        else:
            orig_full = Ms
        self.orig_full = orig_full
        self.loops, self.cw = float(loops), cw
        # Build the SINGLE shared spiral grid via flatten.build_spiral_grid -- the SAME
        # code path the production read-off (flatten.read_off_spiral) uses. The grid, the
        # per-gap provenance (vtx/bary/ok) and the cleanup ALL live there, so the render
        # grid can NEVER diverge from the real read-off (this is why there is one copy).
        # The viz only wraps it + adds the animation-specific helpers below.
        sg = _flat.build_spiral_grid(
            Ms, orig_full, Fs, nO, loops, cw=cw, hole_factor=hole_factor,
            clean_method=clean, radial_k=radial_k, stretch_ratio=stretch_ratio,
            contamination=contamination, clean_seed=seed, log=log)
        self.sg = sg; self._flat = _flat
        self.frame, self.cell, self.Rw = sg.frame, sg.cell, sg.Rw
        self.H, self.W = sg.H, sg.W
        self.Th, self.ang, self.zs_grid = sg.Th, sg.ang, sg.zs_grid
        self.gg, self.tt = sg.gg, sg.tt
        self.blocks, self.interps = sg.blocks, sg.interps
        self.valid = sg.valid.copy()
        self.faces = _grid_faces(self.valid)
        # the ACTUAL read-off also drops torn + crossing/fold cells on the OUTPUT grid;
        # apply the SAME flatten cleanups so the fixed valid/faces the render animates are
        # exactly the real read-off's final valid set.
        if jump_factor and jump_factor > 0:
            g = self.read_frame(orig_full).reshape(self.H, self.W, 3)
            X, Y, Z = g[..., 0].copy(), g[..., 1].copy(), g[..., 2].copy()
            _flat.clean_grid_tears(X, Y, Z, max_jump_factor=jump_factor, log=log)
            _flat.clean_grid_crossings(X, Y, Z, log=log)
            self.valid = self.valid & np.isfinite(X)      # self.valid is (H,W)
            self.faces = _grid_faces(self.valid)
        # the read-off's INTERIOR holes (what its `<name>_inpaint` fills) + the faces
        # that span them, so the render can show the IN-PAINTED spiral (same cells the
        # real read-off fills); `inpaint_frame` fills any animation frame on this mask.
        self.fill = _flat._interior_hole_mask(self.valid)
        self.faces_full = _grid_faces(self.valid | self.fill)
        log(f"  spiral readoff: {N} wraps R={np.round(self.Rw,0)} grid "
            f"{self.H}x{self.W} valid {100*self.valid.mean():.0f}% "
            f"(+{int(self.fill.sum()):,} inpaint cells) cell={self.cell:.0f}vox")

    def inpaint_frame(self, flat):
        """Fill this spiral's fixed interior-hole cells on a flat (H*W,3) animation
        frame, by the SAME `flatten.inpaint_grid_holes` the read-off uses (ring held
        fixed, metric-preserving). Non-fill no-data (the real boundary) is left. Use
        with `faces_full`. Returns a flat (H*W,3) f32 frame."""
        g = np.asarray(flat, np.float64).reshape(self.H, self.W, 3).copy()
        g[~self.valid] = np.nan                           # keep only cleaned-valid as the fixed ring
        Xi, Yi, Zi, _ = self._flat.inpaint_grid_holes(
            g[..., 0], g[..., 1], g[..., 2], fill=self.fill, log=lambda *a: None)
        return np.stack([Xi, Yi, Zi], -1).reshape(-1, 3).astype(np.float32)

    def ideal(self, style_pitch=None):
        """Analytic cylinder spiral: c + R(Θ)·(cosθ e1 + sinθ e2) + z·a.

        ``style_pitch=(r_in, r_out)`` (fractions of the mean radius) overrides the
        true per-wrap radii with a radius that grows LINEARLY along the winding
        (r_in at the core -> r_out at the rim). The real moulded wraps sit at
        almost the same radius (turns ~0.25 mm apart, invisible), so this opens
        the spiral out so it reads as a spiral; morphing to a read frame then
        collapses it back onto the true geometry. ``None`` = true radii."""
        c0, a0, e1, e2 = self.frame
        if style_pitch is None:
            r = ((1 - self.tt) * self.Rw[self.gg]
                 + self.tt * self.Rw[self.gg + 1])        # (W,) true radii
        else:
            Tmax = max((self.N - 1) * self.loops, 1e-9)
            f = self.Th / Tmax                            # 0..1 along the winding
            Rm = float(self.Rw.mean())
            r = Rm * (style_pitch[0] + (style_pitch[1] - style_pitch[0]) * f)
        ANG, ZS = np.meshgrid(self.ang, self.zs_grid)    # (H,W)
        RR = np.meshgrid(r, self.zs_grid)[0]
        base = np.cos(ANG)[..., None] * e1 + np.sin(ANG)[..., None] * e2
        out = c0 + RR[..., None] * base + ZS[..., None] * a0
        return out.reshape(self.H * self.W, 3).astype(np.float32)

    def outer_tail(self, *, base_T=None, turns=0.45, lift=0.6, straighten=0.55,
                   ncols=26, style_pitch=None):
        """A short loose FLAP continuing off the spiral at winding ``base_T`` (the
        reveal front; default = the outer rim), peeling outward and straightening,
        so the spiral reads as a sheet 'placed wrapping around' (a scroll's loose
        end). Ride ``base_T`` with the reveal so the fold follows the last-revealed
        column. Ideal-only decoration (no mesh correspondence); returns (V (m,3)
        f32 flat, F (k,3) int64) as a strip mesh sharing the main z rows + frame.

        base_T     : winding (loop units) where the flap attaches (0..(N-1)*loops).
        turns      : how far (in windings) the flap extends past base_T.
        lift       : how far it peels outward (fraction of the base radius).
        straighten : how much the angular rate eases off (0 keeps winding, 1 stops)."""
        c0, a0, e1, e2 = self.frame
        Tmax = (self.N - 1) * self.loops
        if base_T is None:
            base_T = Tmax
        base_T = float(np.clip(base_T, 0.0, Tmax))
        Rm = float(self.Rw.mean())
        if style_pitch is not None:
            r_base = Rm * (style_pitch[0] + (style_pitch[1] - style_pitch[0])
                           * base_T / max(Tmax, 1e-9))
        else:
            g = int(np.clip(base_T / self.loops, 0, self.N - 2)); t = base_T / self.loops - g
            r_base = float((1 - t) * self.Rw[g] + t * self.Rw[g + 1])
        sgn = -1.0 if self.cw else 1.0
        u = np.linspace(0.0, 1.0, ncols)
        Th_t = base_T + u * turns * (1.0 - straighten * u)    # angular rate eases
        ang_t = sgn * 2 * np.pi * Th_t
        r_t = r_base * (1.0 + lift * u * u)                   # peels outward
        H = self.H; zrow = self.zs_grid
        base = np.cos(ang_t)[:, None] * e1 + np.sin(ang_t)[:, None] * e2  # (nc,3)
        pts = (c0 + r_t[:, None] * base)                      # (nc,3) radial part
        V = (pts[None, :, :] + zrow[:, None, None] * a0)      # (H,nc,3)
        V = V.reshape(H * ncols, 3).astype(np.float32)
        return V, _grid_faces(np.ones((H, ncols), bool))

    def read_frame(self, per_wrap_verts):
        """Spiral read onto a deformation of the mesh (list of per-wrap vertex arrays,
        same identity as the mould) -- a pure gather+blend through the shared grid's
        provenance (``flatten.SpiralGrid.gather``), so it is the SAME blend the read-off
        writes. Invalid grid points -> NaN (same set every frame). Flat (H*W,3) f32."""
        return self.sg.gather(per_wrap_verts).reshape(self.H * self.W, 3).astype(np.float32)

    def split_traj(self, pos):
        """Split a concatenated trajectory frame (sum nvert, 3) into per-wrap."""
        off = np.concatenate([[0], np.cumsum(self.nvert)])
        return [pos[off[w]:off[w + 1]] for w in range(self.N)]


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _frame_pose(i, n, *, az0, spin_deg, reveal_frac):
    u = i / max(n - 1, 1)                      # 0..1 over the clip
    az = az0 + spin_deg * u
    reveal = _smoothstep(u / reveal_frac) if reveal_frac > 0 else 1.0
    return az, float(reveal)


# fork-shared render context for parallel frame workers (set in the parent
# before the Pool is created; children inherit it copy-on-write).
_RENDER_CTX = {}


def _frame_worker(task):
    import imageio.v2 as imageio
    i, az, reveal = task
    r = _RENDER_CTX["renderer"]
    img = r.render(az, reveal=reveal)
    imageio.imwrite(f"{_RENDER_CTX['framedir']}/f{i:06d}.png", img)
    return i


# --------------------------------------------------------------------------- #
# scene 1: back-to-front reveal while spinning
# --------------------------------------------------------------------------- #
def render_field_intro(npz_path, out_path, *, key="theta_cart",
                       width=1280, height=720, fps=30, duration=9.0,
                       spin_deg=150.0, az0=-60.0, elevation_deg=18.0,
                       reveal_frac=0.72, cmap="Spectral",
                       vmin=None, vmax=None, vpct=None,
                       max_points=12_000_000, supersample=2, splat_radius=1,
                       bg=(32, 59, 78), shade=0.55, shade_floor=0.5,
                       crf=16, cloud=None, workers=None, device="cpu",
                       log=_log):
    """Render the field turntable-reveal intro to an mp4.

    reveal_frac : fraction of the clip over which the reveal eases 0->1; the
                  remainder holds the full solid while it keeps spinning.
    spin_deg    : total azimuth swept across the whole clip (slow turntable).
    device      : 'cuda' uses the GPU z-buffer renderer (fast, single process,
                  `workers` ignored); 'cpu' uses the numpy renderer.
    workers     : CPU only; if >1, render frames in parallel fork processes
                  (cloud shared copy-on-write) to PNGs, then mux with ffmpeg.
    Returns the output path.
    """
    if cloud is None:
        cloud = load_field_cloud(npz_path, key=key, max_points=max_points,
                                 cmap=cmap, vmin=vmin, vmax=vmax, vpct=vpct,
                                 log=log)
    cam = OrthoTurntable(elevation_deg=elevation_deg)
    use_gpu = str(device).startswith("cuda")
    if use_gpu:
        from .render import GPUSplatRenderer
        r = GPUSplatRenderer(cloud, cam, width=width, height=height,
                             supersample=supersample, splat_radius=splat_radius,
                             bg=bg, shade=shade, shade_floor=shade_floor,
                             device=device)
        workers = None                          # GPU path is single-process
    else:
        r = SoftwareSplatRenderer(cloud, cam, width=width, height=height,
                                  supersample=supersample,
                                  splat_radius=splat_radius, bg=bg, shade=shade,
                                  shade_floor=shade_floor)
    n = int(round(duration * fps))
    log(f"renderer fitted: scale={r.scale:.3f} px/mm  ss={supersample} "
        f"out={width}x{height}  {n} frames  device={device} "
        f"workers={workers or 1}")

    poses = [(i, *_frame_pose(i, n, az0=az0, spin_deg=spin_deg,
                              reveal_frac=reveal_frac)) for i in range(n)]
    t0 = time.time()

    if workers and workers > 1:
        _render_parallel(r, poses, out_path, fps=fps, crf=crf,
                         workers=int(workers), log=log)
    else:
        import imageio.v2 as imageio
        writer = imageio.get_writer(
            out_path, fps=fps, codec="libx264", quality=None,
            macro_block_size=None,
            ffmpeg_params=["-crf", str(crf), "-pix_fmt", "yuv420p",
                           "-preset", "medium"])
        try:
            for i, az, reveal in poses:
                writer.append_data(r.render(az, reveal=reveal))
                if i % 15 == 0 or i == n - 1:
                    rate = (i + 1) / (time.time() - t0)
                    log(f"  frame {i+1}/{n}  az={az:6.1f}  reveal={reveal:4.2f}  "
                        f"{rate:4.1f} fps  ETA {(n-i-1)/max(rate,1e-6):5.1f}s")
        finally:
            writer.close()
    log(f"done -> {out_path}  ({time.time()-t0:.1f}s, {n} frames)")
    return out_path


def _render_parallel(renderer, poses, out_path, *, fps, crf, workers, log):
    """Render frames to PNGs across fork workers, then mux with ffmpeg."""
    import multiprocessing as mp
    import subprocess
    import tempfile
    import shutil

    framedir = tempfile.mkdtemp(prefix="hw_intro_frames_")
    _RENDER_CTX["renderer"] = renderer      # inherited by fork children (COW)
    _RENDER_CTX["framedir"] = framedir
    n = len(poses)
    t0 = time.time()
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(_frame_worker, poses,
                                                      chunksize=1)):
                if (k + 1) % 15 == 0 or k == n - 1:
                    rate = (k + 1) / (time.time() - t0)
                    log(f"  {k+1}/{n} frames  {rate:4.1f} fps  "
                        f"ETA {(n-k-1)/max(rate,1e-6):5.1f}s")
        log(f"  muxing {n} frames -> mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps),
             "-i", f"{framedir}/f%06d.png",
             "-c:v", "libx264", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-preset", "medium", out_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        shutil.rmtree(framedir, ignore_errors=True)
        _RENDER_CTX.clear()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="hercunet.unwrap.viz.showcase",
        description="Render the winding-field turntable-reveal showcase intro.")
    p.add_argument("npz", help="field npz (expects key `theta_cart`, `voxel_um`)")
    p.add_argument("out", help="output .mp4 path")
    p.add_argument("--mode", choices=["intro", "full"], default="intro",
                   help="'intro' = field reveal only; 'full' = field reveal + "
                        "pan-left + scan + meshes (needs --mesh-dir)")
    p.add_argument("--mesh-dir",
                   help="dir with ready_L{7,8,9}.ply + _capverts.npy (full mode)")
    p.add_argument("--key", default="theta_cart")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--duration", type=float, default=9.0)
    p.add_argument("--spin-deg", type=float, default=150.0)
    p.add_argument("--az0", type=float, default=-60.0)
    p.add_argument("--elevation-deg", type=float, default=18.0)
    p.add_argument("--reveal-frac", type=float, default=0.72)
    p.add_argument("--cmap", default="Spectral")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--max-points", type=int, default=10_000_000)
    p.add_argument("--supersample", type=int, default=2)
    p.add_argument("--splat-radius", type=int, default=1)
    p.add_argument("--shade", type=float, default=0.55)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--device", default="cpu",
                   help="'cuda' for the GPU z-buffer renderer, else 'cpu'")
    p.add_argument("--workers", type=int, default=1,
                   help="CPU parallel frame workers (fork; cloud shared COW)")
    p.add_argument("--threads", type=int, default=1,
                   help="BLAS threads per worker (keep 1 when --workers>1)")
    a = p.parse_args(argv)

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(a.threads)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.mode == "full":
        if not a.mesh_dir:
            p.error("--mode full requires --mesh-dir")
        render_showcase(
            a.npz, a.mesh_dir, a.out, width=a.width, height=a.height, fps=a.fps,
            reveal_frac=a.reveal_frac, elevation_deg=a.elevation_deg,
            cmap=a.cmap, field_points=a.max_points, supersample=a.supersample,
            crf=a.crf, device=a.device)
    else:
        render_field_intro(
            a.npz, a.out, key=a.key, width=a.width, height=a.height, fps=a.fps,
            duration=a.duration, spin_deg=a.spin_deg, az0=a.az0,
            elevation_deg=a.elevation_deg, reveal_frac=a.reveal_frac, cmap=a.cmap,
            vmin=a.vmin, vmax=a.vmax, max_points=a.max_points,
            supersample=a.supersample, splat_radius=a.splat_radius, shade=a.shade,
            crf=a.crf, workers=a.workers, device=a.device)




# =========================================================================== #
# FULL SHOWCASE (shot 1: field reveal  +  shot 2: pan-left + scan + meshes)
# =========================================================================== #
def _ease(x):                                   # smoothstep 0..1
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _blit_over(frame, panel, cx, cy, bg, alpha=1.0):
    """Composite `panel` centred at (cx,cy) onto `frame`, only where panel != bg
    (so the panel's own background is transparent). alpha<1 fades it in."""
    H, W = frame.shape[:2]; ph, pw = panel.shape[:2]
    x0 = int(round(cx - pw / 2)); y0 = int(round(cy - ph / 2))
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(W, x0 + pw), min(H, y0 + ph)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    sub = panel[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    dst = frame[fy0:fy1, fx0:fx1]
    mask = np.any(np.abs(sub.astype(np.int16) - bg) > 6, axis=2)
    if alpha >= 1.0:
        dst[mask] = sub[mask]
    else:
        dst[mask] = (dst[mask] * (1.0 - alpha) + sub[mask] * alpha).astype(np.uint8)


def _draw_scan_disk(panel, field_depth, *, center3d, u1, u2, R, d, right, up,
                    scale, color=(240, 45, 185), alpha=0.6):
    """Composite a magenta DISK that passes THROUGH the volume (depth-occluded).

    The disk is a real 3D circle of radius R centred at `center3d`, in the plane
    (u1,u2) perpendicular to the cylinder/principal axis, projected with the
    camera's (right,up). It is depth-tested against `field_depth` (the field's
    per-pixel nearest-surface depth, same panel resolution, raw view-depth units,
    -inf where no field): a disk pixel is drawn only where it is at least as near
    as the field surface (disk_s >= field_s) or the field is absent. So the half
    of the disk behind the volume is OCCLUDED by the material and only the front
    arc + the bit sticking out past the volume show -> it reads as a plane
    cutting through the volume. Flat constant alpha, no ring.
    """
    ph, pw = panel.shape[:2]
    cs = np.array([pw * 0.5 + (center3d @ right) * scale,
                   ph * 0.5 - (center3d @ up) * scale])
    V1 = np.array([(R * u1) @ right * scale, -((R * u1) @ up) * scale])
    V2 = np.array([(R * u2) @ right * scale, -((R * u2) @ up) * scale])
    M = np.array([[V1[0], V2[0]], [V1[1], V2[1]]], float)
    if abs(np.linalg.det(M)) < 1e-6:
        return
    Minv = np.linalg.inv(M)
    rad = np.abs(V1) + np.abs(V2)
    x0 = max(0, int(cs[0] - rad[0] - 1)); x1 = min(pw, int(cs[0] + rad[0] + 2))
    y0 = max(0, int(cs[1] - rad[1] - 1)); y1 = min(ph, int(cs[1] + rad[1] + 2))
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dx = xs - cs[0]; dy = ys - cs[1]
    uu = Minv[0, 0] * dx + Minv[0, 1] * dy
    vv = Minv[1, 0] * dx + Minv[1, 1] * dy
    inside = (uu * uu + vv * vv) <= 1.0
    # per-pixel disk depth along the view dir (same raw units as field_depth)
    disk_s = (center3d @ d) + R * (uu * (u1 @ d) + vv * (u2 @ d))
    fsub = field_depth[y0:y1, x0:x1]
    sel = inside & (disk_s >= fsub)               # occluded where field is nearer
    if not sel.any():
        return
    sub = panel[y0:y1, x0:x1]
    col = np.array(color, np.float32)
    sub[sel] = (sub[sel] * (1.0 - alpha) + col * alpha).astype(np.uint8)


def _sheet_scheme(V, F, capverts, n_samples, seed=0):
    """Cap-dropped surface sampling that is ANIMATABLE: returns the full vertex
    array (unchanged order, so it matches a trajectory), the kept sheet faces,
    and per-sample (vertex-triplet, barycentric) so sample positions can be
    recomputed for any new vertex array. Caps dropped WITHOUT remapping vertices
    (the trajectory indexes the original vertices)."""
    V = np.asarray(V, np.float32); F = np.asarray(F, np.int64)
    cap = np.load(capverts) if isinstance(capverts, str) else capverts
    if cap.dtype != bool:
        m = np.zeros(len(V), bool); m[cap] = True; cap = m
    F = F[~cap[F].any(axis=1)]                    # drop cap fans, keep vtx order
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                         tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(F), size=n_samples, p=area / max(area.sum(), 1e-12))
    u = rng.random(n_samples, np.float32); w = rng.random(n_samples, np.float32)
    over = (u + w) > 1.0; u[over] = 1 - u[over]; w[over] = 1 - w[over]
    bary = np.stack([1 - u - w, u, w], 1).astype(np.float32)
    tri_vidx = F[fi]                              # (n,3) vertex indices
    return V, F, tri_vidx, bary


def _eval_scheme(verts, tri_vidx, bary):
    """Sample positions + face normals for a vertex array given the scheme."""
    tri = verts[tri_vidx]                         # (n,3,3)
    P = (bary[:, :, None] * tri).sum(1)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
    return P.astype(np.float32), fn.astype(np.float32)


def _umeyama(A, B):
    """Similarity transform mapping A->B (B ~= s*A@R.T + t). Returns (s,R,t)."""
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64)
    muA, muB = A.mean(0), B.mean(0)
    A0, B0 = A - muA, B - muB
    C = (B0.T @ A0) / len(A)
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((A0 ** 2).sum() / len(A))
    t = muB - s * R @ muA
    return s, R, t


def _fit_scale(P, center, cam, avail_h, avail_w):
    """px/mm so points P (centred on `center`) fill avail_h/avail_w across a
    turn (robust 0.5-99.5 percentile span). avail_* in the target pixel units."""
    vspan = hspan = 1e-6
    Q = P - center
    for az in range(0, 360, 20):
        _, right, up = cam.basis(az)
        v = Q @ up; u = Q @ right
        vlo, vhi = np.percentile(v, [0.5, 99.5])
        ulo, uhi = np.percentile(u, [0.5, 99.5])
        vspan = max(vspan, vhi - vlo); hspan = max(hspan, uhi - ulo)
    return min(avail_h / vspan, avail_w / hspan)


MESH_COLORS = {                                  # L7/L8/L9 -> bright triad
    7: (56, 189, 248),    # cyan   #38BDF8
    8: (251, 191, 36),    # amber  #FBBF24
    9: (52, 211, 153),    # emerald#34D399
}


def open_scroll_volume(coord_space, log=_log):
    """Open the CT volume a tifxyz is bound to, BY ID through the data layer (no
    hardcoded URL): parse ``coord_space`` = ``PHerc<id>/<uuid>@L<lvl>``, let the
    backend list ``<pherc>/volumes/`` and pick the ``<uuid>`` store. Returns a
    chunk-aligned, parallel, disk-cached ``ZarrSegment``."""
    from ...config import Config
    from ...data import get_backend, ZarrSegment
    from ...data.zarr_reader import parse_voxel_um
    pherc, rest = coord_space.split("/", 1)
    uuid = rest.split("@")[0]
    be = get_backend(Config.from_env())
    cands = [u.rstrip("/") for u in be._zarr_dirs_under(f"{pherc}/volumes/") if uuid in u]
    if not cands:
        raise ValueError(f"no volume {uuid} under {pherc}/volumes/")
    log(f"  scroll volume: {cands[0].split('/volumes/')[-1]}")
    return ZarrSegment(cands[0], parse_voxel_um(cands[0]) or 8.64)


def sample_scroll_texture(xyz, vol, *, level=3, window=(2, 99), log=_log):
    """Sample the scroll MATERIAL onto surface points -- VC3D's surface-texture read.
    ``xyz`` (N,3) are L0 voxel coords (x,y,z); each is converted to the pyramid
    ``level`` z/y/x index and the CT is **trilinearly** sampled (8 corners) via the
    data layer (parallel, disk-cached), then windowed to 0..1 grayscale. Invalid rows
    (NaN) and air -> NaN. Returns (tex (N,) f32 in [0,1], (lo,hi) window)."""
    import time
    xyz = np.asarray(xyz, np.float64)
    ok = np.isfinite(xyz).all(1)
    ds = vol.meta.downsample_x(level)
    Z, Y, X = vol.meta.level_shapes[level]
    zl = xyz[ok, 2] / ds; yl = xyz[ok, 1] / ds; xl = xyz[ok, 0] / ds   # L0 (x,y,z) -> level (z,y,x)
    z0 = np.floor(zl); y0 = np.floor(yl); x0 = np.floor(xl)
    dz, dy, dx = zl - z0, yl - y0, xl - x0
    n = int(ok.sum()); zz = []; yy = []; xx = []; ww = []
    for a in (0, 1):                                                  # 8 trilinear corners
        for b in (0, 1):
            for c in (0, 1):
                zz.append(np.clip(z0 + a, 0, Z - 1)); yy.append(np.clip(y0 + b, 0, Y - 1)); xx.append(np.clip(x0 + c, 0, X - 1))
                ww.append((dz if a else 1 - dz) * (dy if b else 1 - dy) * (dx if c else 1 - dx))
    t = time.time()
    v = np.asarray(vol.sample_line(level, np.concatenate(zz), np.concatenate(yy),
                                   np.concatenate(xx)), np.float64).reshape(8, n)
    vals = (np.stack(ww) * v).sum(0)                                  # trilinear blend
    pos = vals[vals > 0]
    lo, hi = (np.percentile(pos, window) if pos.size else (0.0, 255.0))
    g = np.clip((vals - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    tex = np.full(len(xyz), np.nan, np.float32); tex[ok] = g.astype(np.float32)
    log(f"  scroll texture: {n:,} pts, L{level}, window=[{lo:.0f},{hi:.0f}] in {time.time()-t:.0f}s")
    return tex, (float(lo), float(hi))


def render_showcase(npz_path, mesh_dir, out_path, *, levels=(7, 8, 9),
                    width=1280, height=720, fps=30,
                    t_intro=8.0, t_pan=1.5, t_disk_in=1.2, t_scan=7.0, t_hold=1.0,
                    t_merge=3.0, t_end_hold=1.5, t_balloon=8.0, traj_dir=None,
                    balloon_inflate_frames=201, balloon_inflate_time=0.6,
                    balloon_frac=0.72,
                    spiral_mould_plys=None, spiral_mould_caps=None,
                    spiral_loops=2.2, spiral_pitch=(0.35, 1.15),
                    spiral_overshoot=0.6, spiral_settle=0.22, spiral_kf=16,
                    spiral_color=(248, 120, 180), spiral_alpha=0.72,
                    spiral_samples=900_000,
                    spiral_clean="robust", spiral_radial_k=4.0, spiral_stretch_ratio=8.0,
                    spiral_contamination=0.02, spiral_clean_seed=0,
                    spiral_texture=True, spiral_tex_coord_space="PHerc1447/20250521151220@L0",
                    spiral_tex_level=3, spiral_tex_window=(2, 99), spiral_tex_alpha=0.97,
                    t_spiral_lay=4.2, t_spiral_settle=1.3, t_spiral_hold=0.5,
                    t_spiral_collapse=1.8, t_spiral_walk=5.5,
                    t_spiral_texhold=0.8, t_spiral_tex=2.4, t_spiral_end=1.2,
                    t_spiral_retraj=2.4, t_spiral_unroll=2.6, t_spiral_final=2.5,
                    spiral_final_cx_frac=0.30, spiral_peel_width=0.35, spiral_unroll_turns=1.5,
                    reveal_frac=0.72, spin_dps=15.0, mesh_spin_dps=36.0,
                    elevation_deg=18.0, cmap="Spectral", bg=(32, 59, 78),
                    field_points=24_000_000, mesh_samples=800_000,
                    disk_radius_factor=1.725, merge_alpha=0.6,
                    supersample=2, crf=16, device="cuda", log=_log):
    """Render the whole showcase so far to one mp4.

    Shot 1 (t_intro): the field materialises back->front on a slow turntable.
    Transition (t_pan): the field slides to the left, still spinning.
    Shot 2 (t_scan): a magenta disk (a cross-section of the volume-wrapping
      cylinder, radius slightly larger so it sticks out) sweeps top->bottom along
      the cylinder axis; the 3 folded wraps materialise+sparkle in top->bottom on
      the right (one row each), rotating, synced to the scan. Then t_hold holds.
    """
    import imageio.v2 as imageio
    from .render import (OrthoTurntable, GPUSplatRenderer, GPUMeshRenderer,
                         GPUSurfaceRenderer, sample_mesh_surface)

    bg_arr = np.array(bg, np.int16)
    cam = OrthoTurntable(elevation_deg=elevation_deg)
    e = np.deg2rad(elevation_deg)
    # resolution-independent layout: all panel geometry below is authored for a
    # 1280x720 base and scaled to the actual frame. 16:9 keeps sx==sy, so at 720p
    # these are the original integers (byte-identical) and 2K (2560x1440) is exact 2x.
    sx, sy = width / 1280.0, height / 720.0

    # ---- field ----
    fw, fh = int(round(560 * sx)), height          # field panel
    cloud = load_field_cloud(npz_path, max_points=field_points, cmap=cmap,
                             log=log)
    xyz = cloud.xyz                               # already centred (bbox mid)
    # Cylinder wrapping the volume, fit the SAME way as the thermoforming code
    # (inflate_multi._fit_axis_centre/_fit_radii): mean-centre -> PCA principal
    # eigenvector = axis; radius = P90 quantile of the radial distance about it.
    cc = xyz.mean(0)
    Q = xyz - cc
    cov = (Q.T @ Q) / max(1, len(Q) - 1)
    _, evec = np.linalg.eigh(cov)
    axis = evec[:, -1].astype(np.float64)
    if axis[2] < 0:
        axis = -axis
    proj = Q @ axis
    t_lo, t_hi = np.percentile(proj, [0.5, 99.5])  # material extent along axis
    r_perp = np.linalg.norm(Q - np.outer(proj, axis), axis=1)
    R_cyl = float(np.quantile(r_perp, 0.90))       # thermoform P90 radius
    R_disk = R_cyl * float(disk_radius_factor)     # sticks out past the volume
    tmp = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(axis, tmp); u1 /= np.linalg.norm(u1)
    u2 = np.cross(axis, u1)
    field = GPUSplatRenderer(cloud, cam, width=fw, height=fh,
                             supersample=supersample, splat_radius=1, bg=bg,
                             device=device)
    log(f"field: scale={field.scale:.3f} axis={np.round(axis,3)} "
        f"material t=[{t_lo:.0f},{t_hi:.0f}] R_cyl={R_cyl:.0f} R_disk={R_disk:.0f}mm")

    # ---- meshes: shared frame, ANIMATABLE (balloon/mould trajectory). Caps
    # dropped. Built from a (vtx-triplet, barycentric) scheme so the surface
    # samples can be recomputed for any trajectory frame. ----
    import trimesh
    from glob import glob
    mps = int(round(760 * sy))                    # mesh panel (square)
    row_h = int(round(232 * sy))                  # effective row height (scan)
    Vfull, schemes, nverts, P0s, N0s, Fsheet = [], [], [], [], [], []
    for lv in levels:
        m = trimesh.load(f"{mesh_dir}/ready_L{lv}.ply", process=False)
        V, _Fs, tvi, bry = _sheet_scheme(
            np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int64),
            f"{mesh_dir}/ready_L{lv}_capverts.npy", mesh_samples, seed=lv)
        P0, N0 = _eval_scheme(V, tvi, bry)
        Vfull.append(V); nverts.append(len(V)); schemes.append((tvi, bry))
        P0s.append(P0); N0s.append(N0); Fsheet.append(_Fs)   # sheet faces (orig idx)
    _plo, _phi = np.percentile(np.concatenate(P0s, 0), [0.5, 99.5], axis=0)
    shared_center = (0.5 * (_plo + _phi)).astype(np.float32)   # robust bbox mid
    meshes, own_center, own_scale = [], [], []
    for k, lv in enumerate(levels):
        col = np.array(MESH_COLORS.get(lv, (220, 220, 220)), np.float32) / 255.0
        tvi, bry = schemes[k]
        r = GPUMeshRenderer(P0s[k], N0s[k], col, cam, width=mps, height=mps,
                            supersample=supersample, splat_radius=1, bg=bg,
                            device=device, sparkle_amp=1.0, seed=lv,
                            center=shared_center, tri_vidx=tvi, bary=bry)
        meshes.append(r)
        oc = (P0s[k].mean(0) - shared_center).astype(np.float32)
        own_center.append(oc)
        own_scale.append(_fit_scale(P0s[k] - shared_center, oc, cam,
                                    avail_h=row_h * supersample * 0.84,
                                    avail_w=mps * supersample * 0.9))
    pooled = np.concatenate(P0s, 0) - shared_center
    shared_scale = _fit_scale(pooled, np.zeros(3, np.float32), cam,
                              avail_h=fh * supersample * 0.9,
                              avail_w=mps * supersample * 0.92)
    mesh_cx = 985 * sx
    mesh_cys = [128 * sy, 360 * sy, 592 * sy]
    frame_center = (width * 0.5, height * 0.5)

    # ---- balloon/mould trajectory, mapped into the ready (shot 1-3) frame ----
    voff = np.concatenate([[0], np.cumsum(nverts)]).astype(int)
    traj_files, final_scale, s_t, R_t, t_t = [], shared_scale, 1.0, np.eye(3), 0
    if traj_dir and t_balloon > 0:
        traj_files = sorted(glob(f"{traj_dir}/pos_*.npy"))
        Vready = np.concatenate(Vfull, 0)
        pos0 = np.load(traj_files[0]).reshape(-1, 3)
        s_t, R_t, t_t = _umeyama(pos0, Vready)            # traj -> ready coords

        def _traj_verts(fidx):
            pos = np.load(traj_files[fidx]).reshape(-1, 3)
            return (s_t * (pos @ R_t.T) + t_t).astype(np.float32)

        for fidx in range(0, len(traj_files), max(1, len(traj_files) // 16)):
            Vr = _traj_verts(fidx)
            Pp = np.concatenate([_eval_scheme(Vr[voff[k]:voff[k+1]], *schemes[k])[0]
                                 for k in range(len(levels))], 0) - shared_center
            lo, hi = np.percentile(Pp, [0.5, 99.5], axis=0)
            sc = _fit_scale(Pp, (0.5 * (lo + hi)).astype(np.float32), cam,
                            avail_h=fh * supersample * 0.9,
                            avail_w=mps * supersample * 0.92)
            final_scale = min(final_scale, sc)
        log(f"meshes: {sum(nverts):,} verts; traj {len(traj_files)} frames; "
            f"umeyama s={s_t:.3f}; shared_scale={shared_scale:.3f} "
            f"final_scale={final_scale:.3f}")
    # retiming: inflation frames [0, split] get `balloon_inflate_time` of the
    # balloon duration, the mould frames the rest -> even the on-screen pace.
    n_traj = len(traj_files)
    split_f = ((balloon_inflate_frames - 1) / (n_traj - 1)
               if balloon_inflate_frames and 0 < balloon_inflate_frames < n_traj
               else None)
    has_balloon = bool(traj_files) and t_balloon > 0

    # ---- frozen final-mould pose (centre+scale) the balloon settles on; the
    # spiral is faded in at EXACTLY this pose so it coincides with the mould ----
    cen_final = np.zeros(3, np.float32)
    scl_final = shared_scale
    if has_balloon:
        Vr_last = _traj_verts(len(traj_files) - 1)
        Pl = np.concatenate([_eval_scheme(Vr_last[voff[k]:voff[k+1]], *schemes[k])[0]
                             for k in range(len(levels))], 0) - shared_center
        Pl = Pl[::6]
        lo, hi = np.percentile(Pl, [0.5, 99.5], axis=0)
        cen_final = (0.5 * (lo + hi)).astype(np.float32)
        scl_final = _fit_scale(Pl, cen_final, cam,
                               avail_h=fh * supersample * balloon_frac,
                               avail_w=mps * supersample * (balloon_frac + 0.02))

    # ---- spiral intro: the IDEAL mould cylinders laid out as a spiral (inner->
    # outer, fresh edge over-radius then settling, sparkly front), then collapsed
    # onto the real geometry and walked BACK through the trajectory (de-mould ->
    # de-balloon). Built with SpiralReadoff from the mould meshes; everything is
    # mapped traj->ready like the balloon so it coincides with the moulded stack
    # (which fades out as the spiral is laid). ----
    spiral_ren = None
    t_spiral_total = (t_spiral_lay + t_spiral_settle + t_spiral_hold
                      + t_spiral_collapse + t_spiral_walk
                      + t_spiral_texhold + t_spiral_tex + t_spiral_end
                      + t_spiral_retraj + t_spiral_unroll + t_spiral_final)
    if (spiral_mould_plys and spiral_mould_caps and has_balloon
            and t_spiral_total > 0):
        # cleanup reference = the read-off OUTPUT frame = the SAME `ready` PLYs
        # flatten.read_off_spiral takes as `orig` (not traj pos_0000, which differs
        # sub-voxel), so the render drops BYTE-IDENTICALLY the cells the real read-off
        # does -- a method fix, not a render-only fix.
        from ..meshing.handle_removal import read_ply as _read_ply
        orig_frame = np.concatenate(
            [_read_ply(f"{mesh_dir}/ready_L{lv}.ply")[0] for lv in levels], 0)
        sp = SpiralReadoff(spiral_mould_plys, spiral_mould_caps,
                           loops=spiral_loops, clean=spiral_clean,
                           radial_k=spiral_radial_k, stretch_ratio=spiral_stretch_ratio,
                           contamination=spiral_contamination,
                           seed=spiral_clean_seed, orig_frame=orig_frame, log=log)
        sp_valid = np.where(sp.valid.ravel())[0]

        def _to_ready(V):
            return (s_t * (np.asarray(V, np.float64) @ R_t.T) + t_t).astype(np.float32)

        ideal_scroll = np.nan_to_num(sp.ideal(style_pitch=spiral_pitch), nan=0.0)
        _c0, _a0, _, _ = sp.frame
        _rel = ideal_scroll - _c0
        _zc = _rel @ _a0
        _radial = _rel - _zc[:, None] * _a0            # per-vertex radial part
        _Wg = sp.W
        _windv = ((np.arange(sp.H * _Wg) % _Wg) / (_Wg - 1)).astype(np.float32)

        def _laying_ready(p):
            """Spiral where columns just behind the reveal front sit at a larger
            radius and shrink to final as the front (p) passes them (p may exceed
            1 to settle the trailing columns smoothly)."""
            m = 1.0 + spiral_overshoot * np.clip(1.0 - (p - _windv) / spiral_settle,
                                                 0.0, 1.0)
            return _to_ready(_c0 + m[:, None] * _radial + _zc[:, None] * _a0)

        ideal_ready = _to_ready(ideal_scroll)
        # reverse-traj keyframes read onto the spiral grid (walk the diffeomorphism)
        kf_idx = [int(round(x))
                  for x in np.linspace(len(traj_files) - 1, 0, spiral_kf)]
        Gk = []
        for k in kf_idx:
            pw = sp.split_traj(np.load(traj_files[k]).reshape(-1, 3))
            gr = sp.inpaint_frame(_to_ready(sp.read_frame(pw)))   # fill interior holes (== read-off in-paint)
            bad = ~np.isfinite(gr).all(1); gr[bad] = ideal_ready[bad]   # boundary -> ideal (unreferenced by faces_full)
            Gk.append(gr.astype(np.float32))
        sp_windv = ((np.arange(sp.H * _Wg) % _Wg) / (_Wg - 1)).astype(np.float32)
        spiral_ren = GPUSurfaceRenderer(               # a real filled SURFACE (faces incl. in-paint cells)
            ideal_ready, sp.faces_full, np.array(spiral_color, np.float32) / 255.0, cam,
            width=mps, height=mps, supersample=supersample, bg=bg, device=device,
            ambient=0.5, diffuse=0.6, sparkle_amp=1.0, seed=17,
            center=shared_center, appear_val=sp_windv)
        # combined moulded-balloon SURFACE (3 wraps, per-face colour) at the final
        # mould frame: shares the spiral's depth buffer in the transition so it
        # OCCLUDES the spiral's back (same 3D space), revealed as the balloon fades.
        Vbal = _traj_verts(len(traj_files) - 1)
        Fbal = np.concatenate([Fsheet[k] + voff[k] for k in range(len(levels))], 0)
        Cbal = np.concatenate([
            np.broadcast_to(np.array(MESH_COLORS.get(lv, (220, 220, 220)),
                                     np.float32) / 255.0, (len(Fsheet[k]), 3))
            for k, lv in enumerate(levels)], 0)
        balloon_surf = GPUSurfaceRenderer(
            Vbal, Fbal, Cbal, cam, width=mps, height=mps, supersample=supersample,
            bg=bg, device=device, sparkle_amp=0.0, seed=1, center=shared_center)
        log(f"spiral: {(sp.N-1)*sp.loops:.1f} turns, {sp.H*_Wg:,} grid verts, "
            f"{len(Gk)} walk keyframes; balloon_surf {len(Fbal):,} faces; "
            f"colour={spiral_color} alpha={spiral_alpha}")
        # bake the scroll MATERIAL onto the folded spiral (VC3D-style surface texture):
        # trilinear CT sample at each folded (de-moulded/de-ballooned) grid cell's L0
        # xyz -> grayscale per vertex, via the data layer (opened BY ID, parallel+cached).
        spiral_gray = None
        if spiral_texture:
            try:
                _vol = open_scroll_volume(spiral_tex_coord_space, log=log)
                _tex, _ = sample_scroll_texture(Gk[-1], _vol, level=spiral_tex_level,
                                                window=spiral_tex_window, log=log)
                # bake a 2D grayscale texture + per-vertex UVs; the renderer samples it
                # BILINEARLY per fragment (VC3D's exact surface-texture method).
                gray_hw = np.nan_to_num(_tex.reshape(sp.H, _Wg), nan=0.0).astype(np.float32)
                _vy, _vx = np.mgrid[0:sp.H, 0:_Wg]
                uv = np.stack([_vx.ravel() / max(_Wg - 1, 1),
                               _vy.ravel() / max(sp.H - 1, 1)], 1).astype(np.float32)
                spiral_ren.set_texture(gray_hw, uv)
                spiral_gray = True
            except Exception as e:
                log(f"  [spiral] texture skipped ({e!r}); staying pink")

    # ---- timeline ----
    segs = [("intro", t_intro), ("pan", t_pan), ("disk_in", t_disk_in),
            ("scan", t_scan), ("hold", t_hold), ("merge", t_merge),
            ("end_hold", t_end_hold)]
    if has_balloon:
        segs.append(("balloon", t_balloon))
    has_spiral = spiral_ren is not None
    if has_spiral:
        segs.append(("spiral", t_spiral_total))
    scan_end_t = t_disk_in + t_scan
    hold_end_t = scan_end_t + t_hold
    merge_end_t = hold_end_t + t_merge
    endhold_end_t = merge_end_t + t_end_hold
    balloon_end_t = endhold_end_t + (t_balloon if has_balloon else 0.0)
    # az the turntable freezes at when the unroll (pan-left + un-deform) begins
    _ts_freeze = (t_spiral_lay + t_spiral_settle + t_spiral_hold + t_spiral_collapse
                  + t_spiral_walk + t_spiral_texhold + t_spiral_tex + t_spiral_end)
    spiral_az_freeze = mesh_spin_dps * (balloon_end_t + _ts_freeze)
    if has_spiral:
        # FLAT target: the (arc x z) grid laid as a flat rectangle, FACE-ON at the frozen
        # az (arc along the camera's right = screen L->R, z along up), so the unroll ends
        # as a readable flattened sheet carrying the material texture. The per-vertex
        # texture rides the verts here, so it is carried back from the folded sample.
        _dq, _rv, _uv = cam.basis(spiral_az_freeze)
        _af = _windv                                         # arc fraction 0..1 per vertex
        _zf = ((np.arange(sp.H * _Wg) // _Wg) / max(sp.H - 1, 1)).astype(np.float32)
        _arcL = sp.W * sp.cell; _zL = sp.H * sp.cell         # physical extent (vox)
        flat_ready = (shared_center
                      + ((_af - 0.5) * _arcL)[:, None] * np.asarray(_rv, np.float32)
                      + ((0.5 - _zf) * _zL)[:, None] * np.asarray(_uv, np.float32)).astype(np.float32)

        def _pose_of(V):                                     # live-fit (centre, scale) of a grid frame
            Vc = (V[sp_valid] - shared_center)[::6]
            lo, hi = np.percentile(Vc, [0.5, 99.5], axis=0)
            c = (0.5 * (lo + hi)).astype(np.float32)
            s = _fit_scale(Vc, c, cam, avail_h=fh * supersample * 0.82,
                           avail_w=mps * supersample * 0.9)
            return c, float(s)
        cen_mould, scl_mould = _pose_of(Gk[0])               # pose at the re-moulded cylinder
        cen_flat, scl_flat = _pose_of(flat_ready)            # pose of the final flat sheet (centred)
        # the ROLLED cylinder's own axis (PCA of the moulded frame), so it can ROTATE
        # about itself as it unrolls -- columns feed off the tangent and lay flat.
        _cp = Gk[0][sp_valid].astype(np.float64)
        cyl_c = _cp.mean(0)
        cyl_a = np.linalg.eigh((_cp - cyl_c).T @ (_cp - cyl_c))[1][:, -1].astype(np.float64)
    total_t = sum(s[1] for s in segs)
    n = int(round(total_t * fps))
    log(f"timeline {total_t:.1f}s -> {n} frames  device={device}")

    writer = imageio.get_writer(
        out_path, fps=fps, codec="libx264", macro_block_size=None,
        ffmpeg_params=["-crf", str(crf), "-pix_fmt", "yuv420p", "-preset", "medium"])
    import time
    t0 = time.time()
    cx_center, cx_left = width * 0.5, fw * 0.5 + 20 * sx
    spiral_frozen = False
    last_texf = -1.0                                  # spiral pink->material cross-fade tracker
    try:
        for i in range(n):
            tt = i / fps
            az = -60.0 + spin_dps * tt            # field keeps spinning throughout
            # phase progress
            p_intro = _ease(min(tt / (reveal_frac * t_intro), 1.0))
            after_intro = tt - t_intro
            pan = _ease(min(max(after_intro, 0.0) / t_pan, 1.0))
            after_pan = tt - t_intro - t_pan
            # disk-in: disk appears at material TOP, grows, THEN scans down.
            grow = 0.0; scan = 0.0
            if after_pan > 0:
                if after_pan <= t_disk_in:
                    grow = _ease(after_pan / t_disk_in) if t_disk_in > 0 else 1.0
                else:
                    grow = 1.0
                    scan = min((after_pan - t_disk_in) / t_scan, 1.0) if t_scan > 0 else 1.0
            # merge progress (after the post-scan hold): 0 at rows, 1 at nested.
            mg = _ease(min(max(after_pan - hold_end_t, 0.0) / t_merge, 1.0)) \
                if t_merge > 0 else (1.0 if after_pan > hold_end_t else 0.0)

            reveal = p_intro
            cx = cx_center + (cx_left - cx_center) * pan

            frame = np.empty((height, width, 3), np.uint8)
            frame[:] = np.array(bg, np.uint8)

            # balloon/mould phase (after the merged stack holds), then spiral.
            in_balloon = (has_balloon and endhold_end_t < after_pan
                          <= balloon_end_t)
            in_spiral = has_spiral and after_pan > balloon_end_t
            b_lin = (min(max(after_pan - endhold_end_t, 0.0) / t_balloon, 1.0)
                     if has_balloon else 0.0)
            field_alpha = 0.0 if (in_balloon or in_spiral) else (1.0 - mg)

            if field_alpha > 3e-3:
                fp, fdepth = field.render(az, reveal=float(reveal), return_depth=True)
                # the scan disk lives only during the disk-in + scan phases
                if 0 < after_pan <= scan_end_t + 1e-3 and grow > 0:
                    disk_fade = 1.0 if scan < 0.97 else max(0.0, (1.0 - scan) / 0.03)
                    dvec, right, up = cam.basis(az)
                    t = t_hi - float(scan) * (t_hi - t_lo)
                    _draw_scan_disk(fp, fdepth, center3d=cc + t * axis, u1=u1, u2=u2,
                                    R=R_disk * grow, d=dvec, right=right, up=up,
                                    scale=field.scale / field.ss,
                                    alpha=0.6 * disk_fade)
                _blit_over(frame, fp, cx, height * 0.5, bg_arr, alpha=field_alpha)

            if in_balloon:
                # play the inflation->mould trajectory; recentre + zoom out each
                # frame so the growing balloon stays in frame, nested translucent.
                if split_f is None:
                    f_norm = b_lin
                elif b_lin <= balloon_inflate_time:
                    f_norm = (b_lin / max(balloon_inflate_time, 1e-6)) * split_f
                else:
                    f_norm = split_f + ((b_lin - balloon_inflate_time) /
                                        max(1 - balloon_inflate_time, 1e-6)) * (1 - split_f)
                fidx = int(round(f_norm * (len(traj_files) - 1)))
                Vr = _traj_verts(fidx)
                for k, r in enumerate(meshes):
                    r.update_from_verts(Vr[voff[k]:voff[k + 1]])
                tm = meshes[0].torch
                Pall = tm.cat([r.P[::6] for r in meshes], 0)
                qq = tm.quantile(Pall, tm.tensor([0.005, 0.995], device=Pall.device),
                                 dim=0)
                cen = (0.5 * (qq[0] + qq[1])).detach().cpu().numpy()
                # scale: let it grow early (ramp near shared), but CAP to a live
                # turn-robust fit whose target eases 0.90 -> balloon_frac of the
                # frame, so the ballooned volume ends ~20% smaller and never
                # spills past the top/bottom of the frame as it inflates.
                Pall_np = Pall.detach().cpu().numpy()
                frac = 0.90 - (0.90 - balloon_frac) * _ease(min(b_lin / 0.15, 1.0))
                live_fit = _fit_scale(Pall_np, cen, cam,
                                      avail_h=fh * supersample * frac,
                                      avail_w=mps * supersample * (frac + 0.02))
                scl_ramp = shared_scale + (final_scale - shared_scale) * _ease(b_lin)
                scl = min(scl_ramp, live_fit)
                az_b = mesh_spin_dps * after_pan
                for k, r in enumerate(meshes):
                    mp = r.render(az_b, appear=1.0, sparkle_width=0.0,
                                  center=cen, scale=scl)
                    _blit_over(frame, mp, frame_center[0], frame_center[1],
                               bg_arr, alpha=merge_alpha)
            elif in_spiral:
                # lay the ideal spiral (inner->outer, fresh edge over-radius then
                # settling, sparkly front) while the moulded-balloon SURFACE fades
                # out; both share ONE depth buffer so the balloon occludes the
                # spiral's back (same 3D space). Then collapse onto the real
                # geometry and walk back the diffeomorphism.
                ts = after_pan - balloon_end_t
                az_b = mesh_spin_dps * after_pan
                appear = 1.0; sw = 0.0; mesh_fade = 0.0; texf = 0.0
                frozen = False; panfrac = 0.0; pose_override = None
                t_l, t_s, t_h = t_spiral_lay, t_spiral_settle, t_spiral_hold
                t_c, t_w = t_spiral_collapse, t_spiral_walk
                if ts < t_l:                          # lay; balloon fades as it lays
                    p = _ease(ts / max(t_l, 1e-6)); appear = p; sw = 0.05
                    G = _laying_ready(p); mesh_fade = 1.0 - p
                elif ts < t_l + t_s:                  # trailing columns settle
                    s = _ease((ts - t_l) / max(t_s, 1e-6)); sw = 0.05 * (1 - s)
                    G = _laying_ready(1.0 + s * spiral_settle)
                elif ts < t_l + t_s + t_h:
                    G = ideal_ready
                elif ts < t_l + t_s + t_h + t_c:      # collapse onto real geometry
                    a = _ease((ts - t_l - t_s - t_h) / max(t_c, 1e-6))
                    G = (1 - a) * ideal_ready + a * Gk[0]
                elif ts < t_l + t_s + t_h + t_c + t_w:  # walk back diffeomorphism
                    f = (ts - t_l - t_s - t_h - t_c) / max(t_w, 1e-6) * (len(Gk) - 1)
                    j = min(int(f), len(Gk) - 2)
                    G = (1 - (f - j)) * Gk[j] + (f - j) * Gk[j + 1]
                else:                                 # folded: texture fade/hold, then UNROLL back to ideal
                    tf = ts - (t_l + t_s + t_h + t_c + t_w)
                    t_tex = t_spiral_texhold + t_spiral_tex + t_spiral_end
                    if tf < t_tex:                    # hold -> fade pink to scroll material -> hold
                        G = Gk[-1]
                        if spiral_gray is None or tf < t_spiral_texhold:
                            texf = 0.0
                        elif tf < t_spiral_texhold + t_spiral_tex:
                            texf = _ease((tf - t_spiral_texhold) / max(t_spiral_tex, 1e-6))
                        else:
                            texf = 1.0
                    else:                             # spin STOPS; carry the TEXTURED mesh back
                        texf = 1.0; frozen = True
                        tu = tf - t_tex
                        if tu < t_spiral_retraj:      # FOLLOW the trajectory: folded -> re-moulded cylinder
                            r_ = _ease(tu / max(t_spiral_retraj, 1e-6))
                            f = (1.0 - r_) * (len(Gk) - 1); j = min(int(f), len(Gk) - 2)
                            G = ((1 - (f - j)) * Gk[j] + (f - j) * Gk[j + 1]).astype(np.float32)
                            panfrac = r_              # pan LEFT while it re-moulds (-> where unrolling begins)
                        else:                         # PEEL the cylinder flat, column-by-column (textured)
                            u = _ease(min((tu - t_spiral_retraj) / max(t_spiral_unroll, 1e-6), 1.0))
                            pw = max(spiral_peel_width, 1e-3)
                            p = u * (1.0 + pw)        # peel front sweeps the winding inner(left)->tail(right)
                            m = np.clip((p - _windv) / pw, 0.0, 1.0)
                            m = (m * m * (3.0 - 2.0 * m))[:, None].astype(np.float32)  # tail lays LAST -> faces away
                            # the still-ROLLED cylinder ROTATES about its own axis as it
                            # unrolls (columns feed off the tangent -> lay flat), synced to the peel
                            phi = spiral_unroll_turns * 2.0 * np.pi * u
                            _rel = Gk[0].astype(np.float64) - cyl_c
                            _zc = _rel @ cyl_a
                            _rad = _rel - _zc[:, None] * cyl_a
                            _rot = (np.cos(phi) * _rad + np.sin(phi) * np.cross(cyl_a, _rad))
                            Gk0_rot = (cyl_c + _rot + _zc[:, None] * cyl_a).astype(np.float32)
                            G = ((1.0 - m) * Gk0_rot + m * flat_ready).astype(np.float32)
                            pose_override = (cen_mould * (1 - u) + cen_flat * u,
                                             scl_mould * (1 - u) + scl_flat * u)
                            panfrac = 1.0 - u         # pan back to CENTRE as the sheet lays flat (centred)
                spiral_ren.tex_mix = float(texf)        # cross-fade pink (shaded) -> bilinear material texture
                a_sp = spiral_alpha + texf * (spiral_tex_alpha - spiral_alpha)
                if frozen:
                    az_b = spiral_az_freeze               # stop the turntable
                spiral_ren.update_from_verts(G)
                Gc = (G[sp_valid] - shared_center)[::6]
                lo, hi = np.percentile(Gc, [0.5, 99.5], axis=0)
                cen_live = (0.5 * (lo + hi)).astype(np.float32)
                scl_live = _fit_scale(Gc, cen_live, cam,
                                      avail_h=fh * supersample * 0.80,
                                      avail_w=mps * supersample * 0.82)
                we = _ease(min(ts / max(t_l, 1e-6), 1.0))   # ease from mould pose
                cen = (cen_final * (1 - we) + cen_live * we).astype(np.float32)
                scl = float(scl_final * (1 - we) + scl_live * we)
                if pose_override is not None:                # fixed mould->flat pose during the peel
                    cen = pose_override[0].astype(np.float32); scl = float(pose_override[1])
                sp_img, sp_d = spiral_ren.render(az_b, appear=float(appear),
                                                 sparkle_width=sw, center=cen,
                                                 scale=scl, return_depth=True)
                # depth-composited panel: balloon (fading) + spiral, nearest in
                # front, spiral attenuated where it sits BEHIND the balloon.
                panel = np.broadcast_to(np.array(bg, np.float32),
                                        sp_img.shape).copy()
                ab = merge_alpha * mesh_fade
                acov = np.zeros(sp_d.shape, np.float32)   # accumulated balloon opacity
                if ab > 3e-3:
                    # OCCLUSION depth from the combined nearest-wins shell...
                    _, bal_d = balloon_surf.render(az_b, center=cen,
                                                   scale=scl, return_depth=True)
                    bpres = bal_d > -1e29
                    # ...but the APPEARANCE is the 3 translucent wraps blended
                    # EXACTLY as shot 5 (same renderers / verts / merge_alpha) so
                    # the mesh colours don't change across the seam. `meshes` still
                    # hold the final mould verts (pos_0261) from the last balloon
                    # frame; draw inner->outer so the outer green sits on top.
                    for r in meshes:
                        mp = r.render(az_b, appear=1.0, sparkle_width=0.0,
                                      center=cen, scale=scl)
                        drew = np.any(np.abs(mp.astype(np.int16) - bg_arr) > 6,
                                      axis=2)
                        panel = np.where(drew[..., None],
                                         (1 - ab) * panel + ab * mp, panel)
                        acov = np.where(drew, ab + (1 - ab) * acov, acov)
                else:
                    bal_d = np.full(sp_d.shape, -1e30, np.float32); bpres = None
                spres = sp_d > -1e29
                if bpres is None:
                    aeff = np.where(spres, a_sp, 0.0).astype(np.float32)
                else:
                    front = spres & ((sp_d >= bal_d) | ~bpres)
                    behind = spres & bpres & (sp_d < bal_d)
                    aeff = np.zeros(sp_d.shape, np.float32)
                    aeff[front] = a_sp
                    aeff[behind] = a_sp * (1 - acov[behind])
                panel = panel * (1 - aeff[..., None]) + sp_img * aeff[..., None]
                spx = frame_center[0] * (1 - panfrac) + (width * spiral_final_cx_frac) * panfrac
                _blit_over(frame, panel.round().clip(0, 255).astype(np.uint8),
                           spx, frame_center[1], bg_arr, alpha=1.0)
            elif after_pan > t_disk_in:
                # 3 rows during scan/hold -> merge into the shared nested frame.
                mesh_appear = scan if after_pan <= scan_end_t else 1.0
                sw = 0.12 if after_pan <= scan_end_t else 0.0
                base_spin = mesh_spin_dps * after_pan
                for k, r in enumerate(meshes):
                    az_k = base_spin + 20.0 * k * (1.0 - mg)
                    cen = own_center[k] * (1.0 - mg)
                    scl = own_scale[k] * (1.0 - mg) + shared_scale * mg
                    px = mesh_cx * (1.0 - mg) + frame_center[0] * mg
                    py = mesh_cys[k] * (1.0 - mg) + frame_center[1] * mg
                    alpha = 1.0 * (1.0 - mg) + merge_alpha * mg
                    mp = r.render(az_k, appear=float(mesh_appear), sparkle_width=sw,
                                  from_top=True, center=cen, scale=scl)
                    _blit_over(frame, mp, px, py, bg_arr, alpha=alpha)

            writer.append_data(frame)
            if i % 20 == 0 or i == n - 1:
                rate = (i + 1) / (time.time() - t0)
                log(f"  frame {i+1}/{n} t={tt:4.1f}s rev={reveal:.2f} pan={pan:.2f} "
                    f"scan={scan:.2f} merge={mg:.2f} bal={b_lin:.2f}  {rate:.1f}fps "
                    f"ETA {(n-i-1)/max(rate,1e-6):.0f}s")
    finally:
        writer.close()
    log(f"done -> {out_path}  ({time.time()-t0:.1f}s, {n} frames)")
    return out_path


if __name__ == "__main__":
    main()
