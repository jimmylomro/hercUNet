"""Reusable GPU-free software renderer for point-sampled volumes / meshes.

Everything here is pure numpy (+ matplotlib only for colormaps). It is designed
for *showcase* rendering of large sparse voxel fields (tens of millions of
points) on the CPU, so it never touches the GPU and needs no X / offscreen GL.

Core pieces, all reusable:
  - `OrthoTurntable`   : an orthographic camera that spins about a vertical axis
                         (turntable) viewed from an oblique elevation.
  - `PointCloud`       : centred world-space points (mm) + per-point RGB colour.
  - `SoftwareSplatRenderer` : paints a `PointCloud` for a given camera pose with
                         a nearest-wins z-buffer, optional depth shading, a
                         back-to-front *reveal* clip, super-sampling and splats.
  - `colorize`         : map a scalar array through a matplotlib colormap.

The renderer is deliberately orthographic: for a turntable the object keeps a
constant size as it spins, and there is no near-plane fuss. "Oblique angle" is
the camera *elevation*.

Coordinate convention (matches the winding npz `theta_cart`, index order z,y,x):
  world x,y are the horizontal plane, world z is the vertical turntable axis.
"""
from __future__ import annotations

import numpy as np

__all__ = ["OrthoTurntable", "PointCloud", "SoftwareSplatRenderer",
           "GPUSplatRenderer", "GPUSurfaceRenderer", "colorize"]


# --------------------------------------------------------------------------- #
# colour
# --------------------------------------------------------------------------- #
def colorize(values, cmap="Spectral", vmin=None, vmax=None):
    """Map a 1-D scalar array to (N,3) float RGB in [0,1] via a mpl colormap."""
    import matplotlib as mpl
    import matplotlib.colors as mcolors

    v = np.asarray(values, np.float32)
    if vmin is None:
        vmin = float(np.nanmin(v))
    if vmax is None:
        vmax = float(np.nanmax(v))
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    try:
        cmap_obj = mpl.colormaps[cmap]            # mpl >= 3.6
    except (AttributeError, KeyError):
        import matplotlib.cm as cm
        cmap_obj = cm.get_cmap(cmap)
    rgba = cmap_obj(norm(v))
    return np.ascontiguousarray(rgba[:, :3], dtype=np.float32)


# --------------------------------------------------------------------------- #
# camera
# --------------------------------------------------------------------------- #
class OrthoTurntable:
    """Orthographic turntable camera about the world-z (vertical) axis.

    elevation_deg : camera tilt above the horizontal (oblique look-down if > 0).
    roll_deg      : optional in-plane roll of the final image.

    For a given `azimuth_deg` the camera basis is:
        dir   : unit vector object->camera
        right : screen +x
        up    : screen +y
    Screen coords of a point P are (P.right, P.up); depth toward camera is P.dir
    (larger = nearer).
    """

    def __init__(self, elevation_deg=18.0, roll_deg=0.0):
        self.elevation = np.deg2rad(elevation_deg)
        self.roll = np.deg2rad(roll_deg)

    def basis(self, azimuth_deg):
        a = np.deg2rad(azimuth_deg)
        e = self.elevation
        # direction object -> camera. z-DOWN convention (world +z = scroll depth, high-z =
        # bottom): the camera sits ABOVE the LOW-z end (-sin e) and looks DOWN toward high-z,
        # so we keep the oblique look-from-above while +z projects to the BOTTOM of the frame.
        d = np.array([np.cos(e) * np.cos(a),
                      np.cos(e) * np.sin(a),
                      -np.sin(e)], np.float64)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(world_up, d)
        rn = np.linalg.norm(right)
        if rn < 1e-9:  # looking straight down; pick arbitrary right
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = right / rn
        up = np.cross(d, right)
        up /= np.linalg.norm(up)
        up = -up          # +z (high-z, scroll bottom) projects DOWNWARD, for EVERY renderer on this camera
        if abs(self.roll) > 1e-9:
            c, s = np.cos(self.roll), np.sin(self.roll)
            right, up = c * right + s * up, -s * right + c * up
        return d, right, up


# --------------------------------------------------------------------------- #
# point cloud
# --------------------------------------------------------------------------- #
class PointCloud:
    """Centred world-space points (mm) with per-point RGB colour in [0,1]."""

    def __init__(self, xyz, rgb):
        self.xyz = np.ascontiguousarray(xyz, np.float32)   # (N,3), centred
        self.rgb = np.ascontiguousarray(rgb, np.float32)   # (N,3) in [0,1]
        assert self.xyz.shape[0] == self.rgb.shape[0]

    def __len__(self):
        return self.xyz.shape[0]

    def subsample(self, max_points, seed=0):
        n = len(self)
        if max_points is None or n <= max_points:
            return self
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=int(max_points), replace=False)
        return PointCloud(self.xyz[idx], self.rgb[idx])

    @property
    def radius(self):
        return float(np.sqrt((self.xyz ** 2).sum(1)).max())


# --------------------------------------------------------------------------- #
# renderer
# --------------------------------------------------------------------------- #
def _disk_offsets(radius):
    if radius <= 0:
        return [(0, 0)]
    r = int(radius)
    offs = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
            if dx * dx + dy * dy <= r * r + 1e-6]
    return offs


class SoftwareSplatRenderer:
    """Paint a PointCloud with a nearest-wins z-buffer (painter's assignment).

    width/height  : OUTPUT size in pixels.
    supersample   : render at this factor then area-downscale (anti-alias).
    splat_radius  : point splat radius in *supersampled* pixels (fills gaps).
    bg            : background RGB (0-255 ints).
    margin        : object fills (1-2*margin) of the frame height.
    shade         : depth-shade strength; 0 = flat colour, 1 = strong near/far.
    shade_floor   : brightness of the farthest points (near points -> ~1).
    """

    def __init__(self, cloud: PointCloud, camera: OrthoTurntable,
                 width=1280, height=720, supersample=2, splat_radius=1,
                 bg=(32, 59, 78), margin=0.05, shade=0.55, shade_floor=0.5):
        self.cloud = cloud
        self.cam = camera
        self.W, self.H = int(width), int(height)
        self.ss = int(supersample)
        self.sw, self.sh = self.W * self.ss, self.H * self.ss
        self.splat = _disk_offsets(splat_radius)   # in supersample pixels
        self.bg = np.array(bg, np.float32)
        self.margin = float(margin)
        self.shade = float(shade)
        self.shade_floor = float(shade_floor)
        self._fit()

    def _fit(self):
        """Pick world->pixel scale so the object fills (1-2*margin) of height
        across a full turn (azimuth-independent, so it never changes size)."""
        xyz = self.cloud.xyz
        vspan = 0.0
        hspan = 0.0
        for az in range(0, 360, 15):
            d, right, up = self.cam.basis(az)
            v = xyz @ up
            u = xyz @ right
            vspan = max(vspan, float(v.max() - v.min()))
            hspan = max(hspan, float(u.max() - u.min()))
        avail_h = self.sh * (1.0 - 2.0 * self.margin)
        avail_w = self.sw * (1.0 - 2.0 * self.margin)
        self.scale = min(avail_h / max(vspan, 1e-6),
                         avail_w / max(hspan, 1e-6))

    def render(self, azimuth_deg, reveal=1.0):
        """Return an (H,W,3) uint8 image for the given pose and reveal (0..1).

        reveal < 1 shows only points from the back up to a plane perpendicular
        to the view direction, advancing toward the camera (back-to-front); the
        nearest-wins z-buffer then shows that advancing cut-plane facing us.
        """
        xyz, rgb = self.cloud.xyz, self.cloud.rgb
        d, right, up = self.cam.basis(azimuth_deg)

        if reveal < 1.0:
            # reveal along the HORIZONTAL view direction -> a vertical, full-height
            # slab sweeps back->front; occlusion still uses true 3D depth.
            dh = np.array([d[0], d[1], 0.0])
            dh /= max(np.linalg.norm(dh), 1e-9)
            sr = xyz @ dh
            thr = float(sr.min()) + float(reveal) * float(sr.max() - sr.min())
            vis = sr <= thr
            xyz = xyz[vis]
            rgb = rgb[vis]

        s = xyz @ d                      # depth toward camera (larger = nearer)
        u = xyz @ right
        v = xyz @ up
        col = rgb

        if s.size == 0:
            return np.broadcast_to(self.bg.astype(np.uint8),
                                   (self.H, self.W, 3)).copy()

        # depth shading
        if self.shade > 0:
            s0, s1 = float(s.min()), float(s.max())
            t = (s - s0) / max(s1 - s0, 1e-6)
            fac = (self.shade_floor + (1.0 - self.shade_floor) * t)
            fac = (1.0 - self.shade) + self.shade * fac
            col = col * fac[:, None]

        # project to supersampled pixels (image y is down -> flip v)
        px = (self.sw * 0.5 + u * self.scale)
        py = (self.sh * 0.5 - v * self.scale)

        # painter's z-buffer: sort far->near, nearest written last wins.
        order = np.argsort(s, kind="stable")      # ascending s (far first)
        px = px[order]; py = py[order]; col = (col[order] * 255.0)
        col = np.clip(col, 0, 255).astype(np.uint8)

        img = np.empty((self.sh * self.sw, 3), np.uint8)
        img[:] = self.bg.astype(np.uint8)

        for dx, dy in self.splat:
            ix = np.floor(px + dx).astype(np.int64)
            iy = np.floor(py + dy).astype(np.int64)
            ok = (ix >= 0) & (ix < self.sw) & (iy >= 0) & (iy < self.sh)
            flat = iy[ok] * self.sw + ix[ok]
            img[flat] = col[ok]           # duplicate idx -> last (nearest) wins

        img = img.reshape(self.sh, self.sw, 3)
        if self.ss > 1:
            img = _area_downscale(img, self.ss)
        return img


class GPUSplatRenderer:
    """Torch/CUDA port of SoftwareSplatRenderer: a packed-int64 z-buffer.

    Same constructor/`render` signature as the CPU renderer, but all per-frame
    work (rotate, reveal, project, z-buffer, shade, downscale) runs on the GPU.
    The nearest-wins z-buffer packs (quantised depth << 32 | point index) into
    int64 and reduces with scatter_reduce 'amax' per pixel, so no sort is
    needed. Memory-light enough for the full ~80M-point field in ~8 GB.
    """

    def __init__(self, cloud: PointCloud, camera: OrthoTurntable,
                 width=1280, height=720, supersample=2, splat_radius=1,
                 bg=(32, 59, 78), margin=0.05, shade=0.55, shade_floor=0.5,
                 device="cuda"):
        import torch
        self.torch = torch
        self.cam = camera
        self.dev = torch.device(device)
        self.W, self.H = int(width), int(height)
        self.ss = int(supersample)
        self.sw, self.sh = self.W * self.ss, self.H * self.ss
        self.splat = _disk_offsets(splat_radius)
        self.bg = torch.tensor(bg, dtype=torch.uint8, device=self.dev)
        self.margin = float(margin)
        self.shade = float(shade)
        self.shade_floor = float(shade_floor)
        self.P = torch.as_tensor(cloud.xyz, device=self.dev)          # (N,3) f32
        self.C = torch.as_tensor(cloud.rgb, device=self.dev)          # (N,3) f32
        self.N = self.P.shape[0]
        self.idx = torch.arange(self.N, device=self.dev, dtype=torch.int64)
        self._fit()

    def _fit(self):
        torch = self.torch
        vspan = hspan = 0.0
        for az in range(0, 360, 15):
            _, right, up = self.cam.basis(az)
            r = torch.as_tensor(right, dtype=torch.float32, device=self.dev)
            u = torch.as_tensor(up, dtype=torch.float32, device=self.dev)
            vv = self.P @ u
            uu = self.P @ r
            vspan = max(vspan, float(vv.max() - vv.min()))
            hspan = max(hspan, float(uu.max() - uu.min()))
        avail_h = self.sh * (1.0 - 2.0 * self.margin)
        avail_w = self.sw * (1.0 - 2.0 * self.margin)
        self.scale = min(avail_h / max(vspan, 1e-6),
                         avail_w / max(hspan, 1e-6))

    def render(self, azimuth_deg, reveal=1.0, return_depth=False):
        torch = self.torch
        dev = self.dev
        d, right, up = self.cam.basis(azimuth_deg)
        dt = torch.as_tensor(d, dtype=torch.float32, device=dev)
        rt = torch.as_tensor(right, dtype=torch.float32, device=dev)
        ut = torch.as_tensor(up, dtype=torch.float32, device=dev)

        s = self.P @ dt                                  # depth toward camera
        visible = None
        if reveal < 1.0:
            dh = torch.as_tensor([d[0], d[1], 0.0], dtype=torch.float32,
                                 device=dev)
            dh = dh / torch.clamp(dh.norm(), min=1e-9)
            sr = self.P @ dh
            lo = sr.min(); thr = lo + float(reveal) * (sr.max() - lo)
            visible = sr <= thr
            del sr

        # screen pixels (free the float projections quickly)
        ix0 = torch.floor(self.sw * 0.5 + (self.P @ rt) * self.scale).to(torch.int64)
        iy0 = torch.floor(self.sh * 0.5 - (self.P @ ut) * self.scale).to(torch.int64)

        # normalised depth t over the visible subset
        s_vis = s[visible] if visible is not None else s
        s0 = s_vis.min(); srange = torch.clamp(s_vis.max() - s0, min=1e-6)
        del s_vis
        t = ((s - s0) / srange).clamp_(0, 1)
        del s

        # shaded colour (uint8), then free the float colour
        if self.shade > 0:
            fac = self.shade_floor + (1.0 - self.shade_floor) * t
            fac = (1.0 - self.shade) + self.shade * fac
            col8 = (self.C * fac[:, None] * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
            del fac
        else:
            col8 = (self.C * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)

        # packed z key: (quantised depth << 32) | point index
        key = (t * ((1 << 31) - 1)).to(torch.int64)
        del t
        key <<= 32
        key |= self.idx
        if visible is not None:
            key[~visible] = -1
            del visible

        npix = self.sh * self.sw
        zbuf = torch.full((npix,), -1, dtype=torch.int64, device=dev)
        for dx, dy in self.splat:
            ix = ix0 + dx; iy = iy0 + dy
            inb = (ix >= 0) & (ix < self.sw) & (iy >= 0) & (iy < self.sh) & (key >= 0)
            pix = iy[inb] * self.sw + ix[inb]
            zbuf.scatter_reduce_(0, pix, key[inb], reduce="amax")
            del ix, iy, inb, pix
        del key, ix0, iy0

        img = self.bg.repeat(npix, 1)                    # (npix,3) uint8
        hit = zbuf >= 0
        win = (zbuf[hit] & 0xFFFFFFFF)
        img[hit] = col8[win]
        img = img.reshape(self.sh, self.sw, 3)
        if self.ss > 1:
            img = (img.reshape(self.H, self.ss, self.W, self.ss, 3)
                   .float().mean(dim=(1, 3)).round().to(torch.uint8))
        if not return_depth:
            return img.cpu().numpy()

        # per-output-pixel nearest field depth s (raw units; -inf = no field),
        # for occluding overlays drawn in the same space as the field.
        MAX = float((1 << 31) - 1)
        dq = (zbuf.clamp_min(0) >> 32).float()
        s_full = s0 + (dq / MAX) * srange
        s_full = torch.where(zbuf >= 0, s_full,
                             torch.full_like(s_full, -1e30))
        s_img = s_full.reshape(self.sh, self.sw)
        if self.ss > 1:                              # nearest surface per block
            s_img = s_img.reshape(self.H, self.ss, self.W, self.ss).amax(dim=(1, 3))
        return img.cpu().numpy(), s_img.cpu().numpy()


def sample_mesh_surface(V, F, n_samples, seed=0, include_verts=True):
    """Area-weighted point samples on a triangle mesh + per-sample face normal.

    Returns (P (n,3) f32, Nrm (n,3) f32). Used to render a mesh as a dense
    shaded point cloud with the fast z-buffer (no triangle rasteriser needed).
    """
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int64)
    tri = V[F]                                   # (M,3,3)
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    fn = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(fn, axis=1)
    fn = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
    rng = np.random.default_rng(seed)
    nf = max(n_samples - (len(V) if include_verts else 0), 0)
    prob = area / max(area.sum(), 1e-12)
    fi = rng.choice(len(F), size=nf, p=prob)
    u = rng.random(nf, dtype=np.float32)
    w = rng.random(nf, dtype=np.float32)
    over = (u + w) > 1.0
    u[over] = 1.0 - u[over]; w[over] = 1.0 - w[over]
    b0 = (1.0 - u - w)[:, None]; b1 = u[:, None]; b2 = w[:, None]
    P = b0 * tri[fi, 0] + b1 * tri[fi, 1] + b2 * tri[fi, 2]
    N = fn[fi]
    if include_verts:
        # also seed the exact vertices (crisper silhouettes); vertex normal =
        # area-weighted face normal average.
        vn = np.zeros_like(V)
        np.add.at(vn, F[:, 0], fn * area[:, None])
        np.add.at(vn, F[:, 1], fn * area[:, None])
        np.add.at(vn, F[:, 2], fn * area[:, None])
        vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
        P = np.concatenate([P, V], 0)
        N = np.concatenate([N, vn], 0)
    return P.astype(np.float32), N.astype(np.float32)


class GPUMeshRenderer:
    """Render a mesh (as shaded surface samples) rotating on a turntable, with a
    bottom->top *appear* sweep and a per-sample sparkle as each bit materialises.

    Reuses the packed-int64 z-buffer. Shading is two-sided lambert (good for
    open folded sheets) under a fixed headlight, so form reads as it spins.
    `appear` in render() is the current height threshold (0..1, bottom->top);
    samples within `sparkle_width` below it flash toward white (grainy twinkle).
    """

    def __init__(self, P, N, rgb, camera: OrthoTurntable, *,
                 width=1280, height=720, supersample=2, splat_radius=1,
                 bg=(32, 59, 78), margin=0.08, device="cuda",
                 ambient=0.35, diffuse=0.75, sparkle_amp=1.0, seed=0,
                 center=None, tri_vidx=None, bary=None):
        import torch
        self.torch = torch
        self.cam = camera
        self.dev = torch.device(device)
        self.W, self.H = int(width), int(height)
        self.ss = int(supersample)
        self.sw, self.sh = self.W * self.ss, self.H * self.ss
        self.splat = _disk_offsets(splat_radius)
        self.bg = torch.tensor(bg, dtype=torch.uint8, device=self.dev)
        self.margin = float(margin)
        self.ambient = float(ambient); self.diffuse = float(diffuse)
        self.sparkle_amp = float(sparkle_amp)

        P = np.asarray(P, np.float32)
        # Centre: a shared frame centre keeps several meshes NESTED in their true
        # relative positions (for the nested-wrap stack); default = this mesh's
        # own robust bbox mid (so it sits centred when rendered alone).
        if center is None:
            lo, hi = np.percentile(P, [1, 99], axis=0)
            center = 0.5 * (lo + hi)
        self.center0 = np.asarray(center, np.float32)
        P = (P - self.center0).astype(np.float32)
        self.P = torch.as_tensor(P, device=self.dev)
        self.N = torch.as_tensor(np.asarray(N, np.float32), device=self.dev)
        rgb = np.asarray(rgb, np.float32)
        if rgb.ndim == 1:
            rgb = np.broadcast_to(rgb, P.shape).copy()
        self.C = torch.as_tensor(rgb, device=self.dev)               # (n,3) 0..1
        self.n = P.shape[0]
        self.idx = torch.arange(self.n, device=self.dev, dtype=torch.int64)
        # appear value along vertical (robust 0..1)
        zlo, zhi = np.percentile(P[:, 2], [1, 99])
        av = np.clip((P[:, 2] - zlo) / max(zhi - zlo, 1e-6), 0, 1)
        self.appear_val = torch.as_tensor(av.astype(np.float32), device=self.dev)
        self.rand = torch.rand(self.n, generator=torch.Generator(
            device=self.dev).manual_seed(seed), device=self.dev)
        # animation scheme: per-sample (vertex-triplet, barycentric) so the
        # surface samples can be recomputed from any new vertex array (a
        # trajectory frame) via update_from_verts().
        self.tri_vidx = (torch.as_tensor(np.asarray(tri_vidx), device=self.dev)
                         if tri_vidx is not None else None)
        self.bary = (torch.as_tensor(np.asarray(bary, np.float32), device=self.dev)
                     if bary is not None else None)
        self._fit()

    def update_from_verts(self, verts):
        """Recompute sample positions + face normals from a new vertex array
        (same topology/order as the mesh was built from). Needs the scheme."""
        torch = self.torch
        V = torch.as_tensor(np.asarray(verts, np.float32), device=self.dev)
        tri = V[self.tri_vidx]                        # (n,3,3)
        P = (self.bary[:, :, None] * tri).sum(1)
        e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
        fn = torch.cross(e1, e2, dim=1)
        fn = fn / fn.norm(dim=1, keepdim=True).clamp_min(1e-12)
        c = torch.as_tensor(self.center0, device=self.dev)
        self.P = (P - c).contiguous()
        self.N = fn.contiguous()

    def _fit(self):
        torch = self.torch
        P = self.P
        vspan = hspan = 0.0
        for az in range(0, 360, 20):
            _, right, up = self.cam.basis(az)
            r = torch.as_tensor(right, dtype=torch.float32, device=self.dev)
            u = torch.as_tensor(up, dtype=torch.float32, device=self.dev)
            vv = P @ u; uu = P @ r
            vlo, vhi = torch.quantile(vv, torch.tensor([0.005, 0.995], device=self.dev))
            ulo, uhi = torch.quantile(uu, torch.tensor([0.005, 0.995], device=self.dev))
            vspan = max(vspan, float(vhi - vlo)); hspan = max(hspan, float(uhi - ulo))
        avail_h = self.sh * (1.0 - 2.0 * self.margin)
        avail_w = self.sw * (1.0 - 2.0 * self.margin)
        self.scale = min(avail_h / max(vspan, 1e-6), avail_w / max(hspan, 1e-6))

    def render(self, azimuth_deg, appear=1.0, sparkle_width=0.10, from_top=False,
               center=None, scale=None):
        torch = self.torch; dev = self.dev
        d, right, up = self.cam.basis(azimuth_deg)
        dt = torch.as_tensor(d, dtype=torch.float32, device=dev)
        rt = torch.as_tensor(right, dtype=torch.float32, device=dev)
        ut = torch.as_tensor(up, dtype=torch.float32, device=dev)
        sc = self.scale if scale is None else float(scale)
        if center is None:
            Pp = self.P
        else:                                  # re-centre (world pt -> panel mid)
            Pp = self.P - torch.as_tensor(np.asarray(center, np.float32), device=dev)

        # `appear` in [0,1] = materialised fraction. from_top: reveal top-first
        # (the just-appeared front rides DOWN); else bottom-first (rides up).
        if from_top:
            thr = 1.0 - appear
            shown = self.appear_val >= thr
            front = (self.appear_val - thr)          # 0 at the advancing front
        else:
            shown = self.appear_val <= appear
            front = (appear - self.appear_val)
        s = self.P @ dt
        ix0 = torch.floor(self.sw * 0.5 + (Pp @ rt) * sc).to(torch.int64)
        iy0 = torch.floor(self.sh * 0.5 - (Pp @ ut) * sc).to(torch.int64)

        # two-sided lambert under a fixed headlight (camera space)
        l = np.array([-0.4, 0.7, 0.6]); l = l / np.linalg.norm(l)
        ncam = (self.N @ rt) * l[0] + (self.N @ ut) * l[1] + (self.N @ dt) * l[2]
        lamb = self.ambient + self.diffuse * ncam.abs()
        col = (self.C * lamb[:, None]).clamp(0, 1)

        # sparkle: grainy flash on just-appeared samples
        if self.sparkle_amp > 0 and sparkle_width > 0:
            env = (1.0 - front / sparkle_width).clamp(0, 1)
            env = env * shown.float()
            blend = (env * self.rand * self.sparkle_amp).clamp(0, 1)[:, None]
            col = col * (1 - blend) + blend        # toward white
        col8 = (col * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)

        s0 = s[shown].min() if shown.any() else s.min()
        srange = torch.clamp((s[shown].max() if shown.any() else s.max()) - s0, min=1e-6)
        depth_q = (((s - s0) / srange).clamp(0, 1) * ((1 << 31) - 1)).to(torch.int64)
        key = (depth_q << 32) | self.idx
        key[~shown] = -1

        npix = self.sh * self.sw
        zbuf = torch.full((npix,), -1, dtype=torch.int64, device=dev)
        for dx, dy in self.splat:
            ix = ix0 + dx; iy = iy0 + dy
            inb = (ix >= 0) & (ix < self.sw) & (iy >= 0) & (iy < self.sh) & (key >= 0)
            zbuf.scatter_reduce_(0, iy[inb] * self.sw + ix[inb], key[inb], reduce="amax")

        img = self.bg.repeat(npix, 1)
        hit = zbuf >= 0
        img[hit] = col8[zbuf[hit] & 0xFFFFFFFF]
        img = img.reshape(self.sh, self.sw, 3)
        if self.ss > 1:
            img = (img.reshape(self.H, self.ss, self.W, self.ss, 3)
                   .float().mean(dim=(1, 3)).round().to(torch.uint8))
        return img.cpu().numpy()


class GPUSurfaceRenderer:
    """Rasterise a TRIANGLE MESH to a clean filled surface (not a point cloud), on
    a turntable, with the same interface as GPUMeshRenderer so it is a drop-in.

    A real triangle rasteriser: each face is projected, expanded over its screen
    bounding-box pixels, barycentric-tested, and written into the packed-int64
    nearest-wins z-buffer (quantised depth << 32 | face index). Flat two-sided
    Lambert per face under a fixed headlight. An ``appear`` sweep (0..1 along a
    per-vertex scalar, default vertical) reveals the surface with an optional
    grainy sparkle on the just-appeared band. Vertices can be swapped per frame
    with ``update_from_verts`` (a trajectory step), keeping F/colour/appear.

    `max_tri_px` caps a single triangle's bbox pixel budget (edge-on slivers are
    skipped rather than exploding memory); the default is ample for a dense grid.
    """

    def __init__(self, V, F, rgb, camera: OrthoTurntable, *,
                 width=1280, height=720, supersample=2, bg=(32, 59, 78),
                 margin=0.08, device="cuda", ambient=0.4, diffuse=0.7,
                 sparkle_amp=1.0, seed=0, center=None, appear_val=None,
                 max_tri_px=4096):
        import torch
        self.torch = torch
        self.cam = camera
        self.dev = torch.device(device)
        self.W, self.H = int(width), int(height)
        self.ss = int(supersample)
        self.sw, self.sh = self.W * self.ss, self.H * self.ss
        self.bg = torch.tensor(bg, dtype=torch.float32, device=self.dev)
        self.margin = float(margin)
        self.ambient = float(ambient); self.diffuse = float(diffuse)
        self.sparkle_amp = float(sparkle_amp)
        self.max_tri_px = int(max_tri_px)

        V = np.asarray(V, np.float32)
        if center is None:
            lo, hi = np.percentile(V, [1, 99], axis=0)
            center = 0.5 * (lo + hi)
        self.center0 = np.asarray(center, np.float32)
        self.V = torch.as_tensor(V - self.center0, device=self.dev)      # (n,3)
        self.F = torch.as_tensor(np.asarray(F, np.int64), device=self.dev)  # (m,3)
        self.shade = 1.0            # 1 = two-sided Lambert (shaded); 0 = raw colour (texture, no lighting)
        self._set_cvert(rgb)        # PER-VERTEX colour -> interpolated PER PIXEL in render()
        self.tex = None; self.uv = None; self.tex_mix = 0.0   # VC3D-exact UV texture (set_texture)
        self.m = self.F.shape[0]
        # per-face appear value (min of its vertices' scalar), 0..1
        if appear_val is None:
            z = (V - self.center0)[:, 2]
            zlo, zhi = np.percentile(z, [1, 99])
            appear_val = np.clip((z - zlo) / max(zhi - zlo, 1e-6), 0, 1)
        av = torch.as_tensor(np.asarray(appear_val, np.float32), device=self.dev)
        self.face_appear = av[self.F].amin(1)
        self.rand = torch.rand(self.m, generator=torch.Generator(
            device=self.dev).manual_seed(seed), device=self.dev)
        self._fit()

    def update_from_verts(self, verts):
        V = np.asarray(verts, np.float32) - self.center0
        self.V = self.torch.as_tensor(V, device=self.dev)

    def _set_cvert(self, rgb):
        """Store the PER-VERTEX colour (n,3), interpolated per pixel in render(). A
        uniform (3,) rgb broadcasts; a wrong-length array (e.g. a per-face colour on a
        depth-only surface) falls back to its mean (colour then unused)."""
        torch = self.torch; nV = int(self.V.shape[0])
        rgb = np.nan_to_num(np.asarray(rgb, np.float32), nan=0.0)
        if rgb.ndim == 1:
            cv = np.broadcast_to(rgb.reshape(3), (nV, 3))
        elif rgb.shape[0] == nV:
            cv = rgb
        else:
            cv = np.broadcast_to(rgb.reshape(-1, 3).mean(0), (nV, 3))
        self.Cvert = torch.as_tensor(np.ascontiguousarray(cv), device=self.dev)

    def update_colors(self, rgb):
        """Swap the surface colour (uniform (3,) or per-vertex (n,3)) without rebuilding
        the renderer -- lets a caller cross-fade the surface (e.g. pink -> material
        texture). Pair with ``self.shade`` to fade off the lighting for a raw texture."""
        self._set_cvert(rgb)

    def set_texture(self, tex, uv):
        """Bind a baked 2D texture + per-vertex UVs, rendered VC3D-style: each fragment's
        UV is the barycentric blend of its triangle's vertex UVs, and the texture is
        sampled **bilinearly** there (not a per-vertex average). ``tex`` (Ht,Wt) or
        (Ht,Wt,C) in [0,1]; ``uv`` (n,2) in [0,1]. Mix in with ``self.tex_mix`` (0..1)."""
        torch = self.torch
        t = np.asarray(tex, np.float32)
        if t.ndim == 2:
            t = t[..., None]
        self.tex = torch.as_tensor(np.ascontiguousarray(t), device=self.dev)   # (Ht,Wt,C)
        self.uv = torch.as_tensor(np.ascontiguousarray(np.asarray(uv, np.float32)), device=self.dev)

    def _sample_tex(self, uvf):
        """Bilinear sample the bound texture at UV coords ``uvf`` (p,2) -> (p,3)."""
        torch = self.torch
        Ht, Wt, C = self.tex.shape
        t = self.tex.reshape(Ht * Wt, C)
        fx = uvf[:, 0].clamp(0, 1) * (Wt - 1); fy = uvf[:, 1].clamp(0, 1) * (Ht - 1)
        x0 = fx.floor().to(torch.int64); y0 = fy.floor().to(torch.int64)
        x1 = (x0 + 1).clamp(0, Wt - 1); y1 = (y0 + 1).clamp(0, Ht - 1)
        x0 = x0.clamp(0, Wt - 1); y0 = y0.clamp(0, Ht - 1)
        wx = (fx - fx.floor())[:, None]; wy = (fy - fy.floor())[:, None]
        c00 = t[y0 * Wt + x0]; c10 = t[y0 * Wt + x1]
        c01 = t[y1 * Wt + x0]; c11 = t[y1 * Wt + x1]
        tc = (c00 * (1 - wx) + c10 * wx) * (1 - wy) + (c01 * (1 - wx) + c11 * wx) * wy
        return tc.expand(-1, 3) if C == 1 else tc[:, :3]

    def _fit(self):
        torch = self.torch
        vspan = hspan = 0.0
        for az in range(0, 360, 20):
            _, right, up = self.cam.basis(az)
            r = torch.as_tensor(right, dtype=torch.float32, device=self.dev)
            u = torch.as_tensor(up, dtype=torch.float32, device=self.dev)
            vv = self.V @ u; uu = self.V @ r
            vlo, vhi = torch.quantile(vv, torch.tensor([0.005, 0.995], device=self.dev))
            ulo, uhi = torch.quantile(uu, torch.tensor([0.005, 0.995], device=self.dev))
            vspan = max(vspan, float(vhi - vlo)); hspan = max(hspan, float(uhi - ulo))
        avail_h = self.sh * (1.0 - 2.0 * self.margin)
        avail_w = self.sw * (1.0 - 2.0 * self.margin)
        self.scale = min(avail_h / max(vspan, 1e-6), avail_w / max(hspan, 1e-6))

    def _emptydepth(self):
        return np.full((self.H, self.W), -1e30, np.float32)

    def render(self, azimuth_deg, appear=1.0, sparkle_width=0.0, from_top=False,
               center=None, scale=None, return_depth=False):
        torch = self.torch; dev = self.dev
        d, right, up = self.cam.basis(azimuth_deg)
        dt = torch.as_tensor(d, dtype=torch.float32, device=dev)
        rt = torch.as_tensor(right, dtype=torch.float32, device=dev)
        ut = torch.as_tensor(up, dtype=torch.float32, device=dev)
        sc = self.scale if scale is None else float(scale)
        Vp = self.V if center is None else \
            self.V - torch.as_tensor(np.asarray(center, np.float32), device=dev)

        # project vertices: screen px (float) + depth toward camera (larger=nearer)
        sx = self.sw * 0.5 + (Vp @ rt) * sc
        sy = self.sh * 0.5 - (Vp @ ut) * sc
        sdepth = self.V @ dt                           # depth uses un-recentred V

        # face reveal mask
        if from_top:
            shown = self.face_appear >= (1.0 - appear)
            front = self.face_appear - (1.0 - appear)
        else:
            shown = self.face_appear <= appear
            front = appear - self.face_appear
        def _empty():
            img = self.bg.expand(self.sh * self.sw, 3).reshape(self.sh, self.sw, 3)
            out = self._down(img)
            return (out, self._emptydepth()) if return_depth else out

        fi = torch.nonzero(shown, as_tuple=False).squeeze(1)
        if fi.numel() == 0:
            return _empty()

        F = self.F[fi]                                  # (k,3)
        x0, x1, x2 = sx[F[:, 0]], sx[F[:, 1]], sx[F[:, 2]]
        y0, y1, y2 = sy[F[:, 0]], sy[F[:, 1]], sy[F[:, 2]]
        s0, s1, s2 = sdepth[F[:, 0]], sdepth[F[:, 1]], sdepth[F[:, 2]]
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

        xmin = torch.floor(torch.minimum(torch.minimum(x0, x1), x2)).clamp(0, self.sw - 1)
        xmax = torch.floor(torch.maximum(torch.maximum(x0, x1), x2)).clamp(0, self.sw - 1)
        ymin = torch.floor(torch.minimum(torch.minimum(y0, y1), y2)).clamp(0, self.sh - 1)
        ymax = torch.floor(torch.maximum(torch.maximum(y0, y1), y2)).clamp(0, self.sh - 1)
        w = (xmax - xmin + 1).to(torch.int64)
        h = (ymax - ymin + 1).to(torch.int64)
        cnt = w * h
        ok = (area2.abs() > 1e-6) & (cnt > 0) & (cnt <= self.max_tri_px)
        if not bool(ok.any()):
            return _empty()
        kept = torch.nonzero(ok, as_tuple=False).squeeze(1)   # into fi/local arrays

        # per-kept-face packed colour (flat two-sided lambert) + sparkle
        V3 = Vp[F[kept]]                                 # (kk,3,3) recentred verts
        n = torch.cross(V3[:, 1] - V3[:, 0], V3[:, 2] - V3[:, 0], dim=1)
        n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
        l = torch.tensor([-0.4, 0.7, 0.6], device=dev); l = l / l.norm()
        ncam = (n @ rt) * l[0] + (n @ ut) * l[1] + (n @ dt) * l[2]
        lamb = self.ambient + self.diffuse * ncam.abs()  # (kk,) two-sided Lambert per kept face

        # expand kept faces over their bbox pixels
        wk = w[kept]; hk = h[kept]; ck = cnt[kept]
        total = int(ck.sum())
        rep = torch.repeat_interleave(torch.arange(kept.numel(), device=dev), ck)
        starts = torch.cumsum(ck, 0) - ck
        local = torch.arange(total, device=dev) - starts[rep]
        lw = wk[rep]
        px = (xmin[kept][rep] + (local % lw).to(torch.float32)) + 0.5
        py = (ymin[kept][rep] + (local // lw).to(torch.float32)) + 0.5

        X0, X1, X2 = x0[kept][rep], x1[kept][rep], x2[kept][rep]
        Y0, Y1, Y2 = y0[kept][rep], y1[kept][rep], y2[kept][rep]
        A2 = area2[kept][rep]
        b0 = (X1 - px) * (Y2 - py) - (X2 - px) * (Y1 - py)
        b1 = (X2 - px) * (Y0 - py) - (X0 - px) * (Y2 - py)
        b2 = (X0 - px) * (Y1 - py) - (X1 - px) * (Y0 - py)
        sg = torch.sign(A2)
        inside = (b0 * sg >= 0) & (b1 * sg >= 0) & (b2 * sg >= 0)
        if not bool(inside.any()):
            return _empty()
        rep = rep[inside]; px = px[inside]; py = py[inside]
        l0 = b0[inside] / A2[inside]; l1 = b1[inside] / A2[inside]
        l2 = 1.0 - l0 - l1
        depth = l0 * s0[kept][rep] + l1 * s1[kept][rep] + l2 * s2[kept][rep]

        # PER-PIXEL colour: barycentric-interpolate the PER-VERTEX colour across the
        # face (the real texture, like VC3D's UV-sampled surface -- NOT a flat per-face
        # average), weighted by the face's Lambert via `shade` (0 = raw texture), + sparkle.
        Fk = F[kept][rep]                                # (p,3) vertex indices per pixel
        cv = self.Cvert
        pc = l0[:, None] * cv[Fk[:, 0]] + l1[:, None] * cv[Fk[:, 1]] + l2[:, None] * cv[Fk[:, 2]]
        light = (1.0 - self.shade) + self.shade * lamb[rep]
        pc = (pc * light[:, None]).clamp(0, 1)
        if self.tex is not None and self.tex_mix > 0.0:  # VC3D-exact: UV + BILINEAR texture sample
            uvf = (l0[:, None] * self.uv[Fk[:, 0]] + l1[:, None] * self.uv[Fk[:, 1]]
                   + l2[:, None] * self.uv[Fk[:, 2]])    # per-pixel UV (barycentric)
            tc = self._sample_tex(uvf)                   # bilinear from the baked 2D texture
            pc = ((1.0 - self.tex_mix) * pc + self.tex_mix * tc).clamp(0, 1)
        if self.sparkle_amp > 0 and sparkle_width > 0:
            env = (1.0 - front[fi[kept]][rep] / sparkle_width).clamp(0, 1)
            blend = (env * self.rand[fi[kept]][rep] * self.sparkle_amp).clamp(0, 1)[:, None]
            pc = pc * (1 - blend) + blend
        pc8 = (pc * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)   # (p,3)

        dmin = depth.min(); drange = (depth.max() - dmin).clamp_min(1e-6)
        q = (((depth - dmin) / drange).clamp(0, 1) * ((1 << 31) - 1)).to(torch.int64)
        cand = torch.arange(pc8.shape[0], device=dev)
        key = (q << 32) | cand                          # winner = nearest per-pixel candidate
        pix = (py.to(torch.int64) * self.sw + px.to(torch.int64))

        npix = self.sh * self.sw
        zbuf = torch.full((npix,), -1, dtype=torch.int64, device=dev)
        zbuf.scatter_reduce_(0, pix, key, reduce="amax")
        img = self.bg.to(torch.uint8).repeat(npix, 1)
        hit = zbuf >= 0
        img[hit] = pc8[zbuf[hit] & 0xFFFFFFFF]
        out = self._down(img.reshape(self.sh, self.sw, 3))
        if not return_depth:
            return out
        MAX = float((1 << 31) - 1)
        dq = (zbuf.clamp_min(0) >> 32).float()
        s_full = dmin + (dq / MAX) * drange
        s_full = torch.where(zbuf >= 0, s_full, torch.full_like(s_full, -1e30))
        s_img = s_full.reshape(self.sh, self.sw)
        if self.ss > 1:
            s_img = s_img.reshape(self.H, self.ss, self.W, self.ss).amax(dim=(1, 3))
        return out, s_img.cpu().numpy()

    def _down(self, img):
        torch = self.torch
        if img.dtype != torch.uint8:
            img = img.to(torch.uint8)
        if self.ss > 1:
            img = (img.reshape(self.H, self.ss, self.W, self.ss, 3)
                   .float().mean(dim=(1, 3)).round().to(torch.uint8))
        return img.cpu().numpy()


def _area_downscale(img, f):
    """Box/area downscale by integer factor f (anti-alias)."""
    h, w, c = img.shape
    h2, w2 = h // f, w // f
    img = img[: h2 * f, : w2 * f]
    return (img.reshape(h2, f, w2, f, c).mean(axis=(1, 3))
            .round().astype(np.uint8))
