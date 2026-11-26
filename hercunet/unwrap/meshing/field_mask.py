"""Mask a winding field's ``theta_cart`` to scroll material -- driven by ANY material-density volume.

PORTABLE masking for a field we did **not** solve (e.g. a third-party winding field). Our own solver masks with
its sheet-PREDICTION volume at solve time; that code is private and stays unchanged, and keeps using the sheets.
This module is the reusable twin: it takes WHATEVER material-density volume you hand it and applies the same
three gates to a field's ``theta_cart`` so a mesh built from it is confined to the papyrus body:

  1. **99%-material in-plane enclosure** (``scroll_mask``, per z-slice): the filled largest component that first
     encloses ``mass_frac`` of the slice's material mass, after a blur that bridges inter-wrap gaps.
  2. **Axial body dip-crop** (``body_band``): crop the dense support end-blobs at the two most prominent mass dips.
  3. **3-D morphological opening** (``morph_open_clean``): trim thin appendages while regrowing the outer windings.

The material volume can be our sheet preds OR the raw CT scan: bright papyrus vs dark air tracks the sheet mass
almost exactly, and every step keys off *relative* mass (a threshold sweep + a median-relative dip prominence),
so the absolute units do not matter. Scale is threaded (``voxel_um`` = um per L0 world voxel, from the field
npz), and the material registers to the field by **physical voxel size** -- a CT at a different pyramid scale
(e.g. 2.4 um Paris4 vs an 8.64 um field frame) still lines up in z; XY is resized to the field grid.

CONTRACT: the material volume covers the SAME physical region as the field (full scroll in XY; the z offset is
the npz ``z0_l0``). A sub-region field needs a correspondingly cropped/registered material volume. Pure
numpy/scipy + the package ``ZarrSegment`` reader; no solver module is imported.
"""

from __future__ import annotations

import numpy as np


def _log(m):
    print(m, flush=True)


# ------------------------------------------------------------------------------- scroll material mask --
def scroll_mask(P: np.ndarray, bridge_vox: float, frac: float = 0.99, steps: int = 24) -> np.ndarray:
    """Filled region enclosing ``frac`` of the material mass of a 2-D slice ``P`` (preds prob OR CT intensity).

    Blur ``P`` to bridge inter-wrap gaps, sweep a threshold from high to low, take the filled largest connected
    component of ``P>t``, and stop when the enclosed mass first reaches ``frac``. Returns a filled bool mask."""
    from scipy.ndimage import gaussian_filter, binary_fill_holes, label
    P = P.astype(np.float32)
    M = float(P.sum()) + 1e-6
    B = gaussian_filter(P, bridge_vox)
    for t in np.linspace(B.max(), B.max() * 1e-3, steps):
        lab, nl = label(B > t)
        if nl == 0:
            continue
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        fh = binary_fill_holes(lab == sizes.argmax())
        if float(P[fh].sum()) / M >= frac:
            return fh
    lab, _ = label(B > B.max() * 1e-3)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return binary_fill_holes(lab == sizes.argmax()) if sizes.sum() else np.zeros(P.shape, bool)


# ------------------------------------------------------------------ axial support-blob crop (dip detector) --
def body_band(mass: np.ndarray, pitch_um: float, *, dip_mm: float = 1.5, log=_log):
    """Threshold-free axial body extent ``[z_lo, z_hi]`` from the per-slice material MASS profile.

    Physical model: a central PLATEAU (the scroll body) bracketed by two big DIPS (near-empty gaps) before the
    dense end-blobs of supporting material. Find the two gaps as the most TOPOGRAPHICALLY PROMINENT local minima
    of the smoothed mass -- one each side of the body centroid -- and crop there. Prominence measures a dip's
    DEPTH, not a slope's steepness, so the fast-ramping support blob cannot masquerade as the boundary. The only
    parameter is physical -- the dip's spatial scale (``dip_mm``) -- set as the smoothing sigma via ``pitch_um``
    (the field node pitch) so it is resolution/level independent. Returns field-z indices; a side with no clear
    dip defaults to that end (no spurious cut)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks, peak_prominences
    Z = len(mass)
    sigma = max(1.0, (float(dip_mm) * 1000.0) / float(pitch_um))     # dip scale (mm) -> field slices (matched filter)
    ms = gaussian_filter1d(mass.astype(np.float64), sigma)
    med = float(np.median(mass))
    bodymask = ms > med
    if not bodymask.any():
        log(f"[axial-crop] no above-median body found -> no crop"); return 0, Z - 1
    centroid = int(round(np.average(np.arange(Z), weights=bodymask)))   # robust centre (NOT argmax: that's the end-blob)
    mins, _ = find_peaks(-ms)
    if len(mins) == 0:
        return 0, Z - 1
    prom = peak_prominences(-ms, mins)[0]
    lo = [(int(mins[k]), prom[k]) for k in range(len(mins)) if mins[k] < centroid]
    hi = [(int(mins[k]), prom[k]) for k in range(len(mins)) if mins[k] > centroid]
    z_lo, pl = max(lo, key=lambda t: t[1]) if lo else (0, 0.0)
    z_hi, ph = max(hi, key=lambda t: t[1]) if hi else (Z - 1, 0.0)
    log(f"[axial-crop] dip sigma={sigma:.1f}sl ({dip_mm}mm) centroid z={centroid} -> body z[{z_lo},{z_hi}] "
        f"of {Z} ({100 * (z_hi - z_lo) / max(Z, 1):.0f}%); dip prominence lo={100 * pl / max(med, 1e-9):.0f}% "
        f"hi={100 * ph / max(med, 1e-9):.0f}% of median mass")
    return int(z_lo), int(z_hi)


def morph_open_clean(valid: np.ndarray, r: int, log=_log) -> np.ndarray:
    """Morphological OPENING with small-component removal: erode by ``r``, DROP the now-disconnected small
    components (weakly-connected junk the erosion severed), then dilate the survivors back by ``r``. Dropping the
    severed pieces BETWEEN erode and dilate kills appendages for good while the dilate regrows the body to its
    original boundary (the outer windings are preserved). Keeps the largest component. Result is a subset of
    ``valid``."""
    from scipy.ndimage import binary_erosion, binary_dilation, label
    if r <= 0:
        return valid
    e = binary_erosion(valid, iterations=r)
    lab, n = label(e)
    if n > 1:
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        e = (lab == int(sizes.argmax()))                       # keep body; drop the severed appendages/stray blobs
        log(f"[mask] opening: erode dropped {n - 1} disconnected component(s), kept largest ({int(sizes.max()):,} vox)")
    d = binary_dilation(e, iterations=r) & valid               # regrow body to the original boundary (subset of valid)
    return d


# ------------------------------------------------------------------------------ material volume helpers --
def _open_material(material):
    """Accept a ``ZarrSegment`` (returned as-is) or a URL/path (opened as one). The package reader handles
    local/s3/http(s) multiscale OME-Zarr with chunk caching."""
    from ...data.zarr_reader import ZarrSegment, parse_voxel_um
    if hasattr(material, "meta") and hasattr(material, "read_window"):
        return material
    return ZarrSegment(str(material), parse_voxel_um(str(material)))


def _vmax_for(dtype, override):
    """Normalisation constant so mass is comparable across volumes. Relative steps make this cosmetic, but keep
    the numbers sane: integer -> dtype max; float/override -> as given (default 1.0)."""
    if override:
        return float(override)
    dt = np.dtype(dtype)
    return float(np.iinfo(dt).max) if dt.kind in "ui" else 1.0


def _z_ratio(field_l0_um, mat_l0_um, log=_log):
    """field L0 voxels -> material L0 voxels. 1.0 when they share a grid; otherwise the physical-size ratio so a
    differently-scaled CT still registers in z (XY is resized separately)."""
    rz = float(field_l0_um) / float(mat_l0_um) if mat_l0_um and mat_l0_um > 0 else 1.0
    if abs(rz - 1.0) > 1e-6:
        log(f"[mask] field L0 {field_l0_um:.3f}um vs material L0 {mat_l0_um:.3f}um -> z scale x{rz:.4f}")
    return rz


def axial_mass_profile(seg, level, z0_l0, Z, *, vmax, rz=1.0, log=_log) -> np.ndarray:
    """Per-field-z-slice MATERIAL MASS: sum of the (normalised) material volume over (y, x) at each z, read at the
    material pyramid level nearest the field level. Returns ``mass`` of length ``Z`` (one per field z-slice)."""
    ml = min(int(level), seg.meta.num_levels - 1)
    Zml, Yml, Xml = (int(s) for s in seg.meta.level_shapes[ml])
    mass = np.zeros(Zml, np.float64)
    for z0 in range(0, Zml, 256):
        z1 = min(z0 + 256, Zml)
        blk, _ = seg.read_window(ml, z0, z1, 0, Yml, 0, Xml)
        P = blk.astype(np.float32) / vmax
        mass[z0:z1] = P.reshape(z1 - z0, -1).sum(1)
    vox = 1 << int(level)
    zp = np.clip(np.floor((int(z0_l0) + np.arange(int(Z)) * vox) * rz / (1 << ml)).astype(np.int64), 0, Zml - 1)
    return mass[zp]


# ---------------------------------------------------------------------------------- the masker ----------
def mask_theta_cart(cart: np.ndarray, material, z0_l0: int, level: int, *, voxel_um: float = 8.64,
                    mass_frac: float = 0.99, bridge_um: float = 400.0, mask_steps: int = 24,
                    mask_every: int = 8, axial_crop: bool = True, dip_mm: float = 1.5,
                    erode_mm: float = 1.1, vmax: float | None = None, material_voxel_um: float | None = None,
                    log=_log) -> np.ndarray:
    """Set voxels of ``cart`` (the field ``theta_cart`` ``(Z, Y, X)`` at ``level``, global z offset ``z0_l0``)
    outside the per-slice ``mass_frac``-material scroll enclosure to ``NaN``, then axial-crop + open. In place.

    ``material`` is a ``ZarrSegment`` or a URL/path (preds OR CT). ``voxel_um`` is um per L0 world voxel (from the
    field npz; 8.64 for our scans). ``material_voxel_um`` overrides the volume's own L0 um for z registration."""
    from skimage.transform import resize
    Z, Y, X = (int(s) for s in cart.shape)
    vox = 1 << int(level)
    pitch_um = float(voxel_um) * vox                       # field node pitch (um) = L0 um x 2**level
    seg = _open_material(material)
    vmax = _vmax_for(seg.meta.dtype, vmax)
    mat_l0 = float(material_voxel_um) if material_voxel_um else float(getattr(seg.meta, "voxel_size_um", 0.0) or 0.0)
    rz = _z_ratio(voxel_um, mat_l0, log=log) if mat_l0 > 0 else 1.0
    ml = min(int(level), seg.meta.num_levels - 1)          # read material at (near) the field level
    Zml, Yml, Xml = seg.meta.level_shapes[ml]
    bvx = max(1.0, bridge_um / pitch_um)                   # bridge inter-wrap gaps, in field px
    log(f"[mask] {mass_frac * 100:.0f}%-material enclosure from {getattr(seg, 'source_id', material)} "
        f"(material L{ml} {Zml}x{Yml}x{Xml}, vmax={vmax:g}, bridge {bvx:.1f}px, every {mask_every} sl) "
        f"over theta_cart {cart.shape}")
    cache: dict = {}
    for i in range(Z):
        key = i // mask_every
        m = cache.get(key)
        if m is None:
            ai = min(key * mask_every, Z - 1)
            zml = int(np.clip(np.floor((z0_l0 + ai * vox) * rz / (1 << ml)), 0, max(Zml - 1, 0)))
            span = max(1, int(round(vox * rz)) >> ml)
            blk, _ = seg.read_window(ml, zml, zml + span, 0, Yml, 0, Xml)
            P = (blk.astype(np.float32).mean(0) / vmax) if blk.size else np.zeros((Yml, Xml), np.float32)
            if P.shape != (Y, X):
                P = resize(P, (Y, X), order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)
            m = scroll_mask(P, bvx, mass_frac, mask_steps)
            if len(cache) > 4:
                cache.clear()
            cache[key] = m
        cart[i][~m] = np.nan
    if axial_crop:                                         # drop the dense support end-blobs beyond the two dips
        mass = axial_mass_profile(seg, level, z0_l0, Z, vmax=vmax, rz=rz, log=log)
        z_lo, z_hi = body_band(mass, pitch_um, dip_mm=dip_mm, log=log)
        cart[:z_lo] = np.nan
        cart[z_hi + 1:] = np.nan
    if erode_mm > 0:                                       # 3-D morphological opening (erode->drop-small->dilate)
        r = int(round(float(erode_mm) * 1000.0 / pitch_um))
        if r > 0:
            v0 = np.isfinite(cart)
            kept = morph_open_clean(v0, r, log=log)
            cart[~kept] = np.nan
            log(f"[mask] opening r={r}vox ({erode_mm}mm): valid {int(v0.sum()):,} -> {int(kept.sum()):,}")
    log(f"[mask] theta_cart finite now {100 * np.isfinite(cart).mean():.0f}%")
    return cart


def mask_field_npz(npz_path, material, out_npz=None, *, voxel_um=None, **mask_kw):
    """Load a field npz, mask its ``theta_cart`` to material via ``mask_theta_cart`` (using ANY ``material``
    volume -- preds or CT), and write a masked npz (``out_npz``, default ``<npz>_masked.npz``). All other keys
    (level, z0_l0, voxel_um, ...) are carried through unchanged. ``voxel_um`` overrides the npz's L0 um (per world
    voxel); otherwise it is read from the npz (field node pitch / 2**level), defaulting to 8.64."""
    from .thermoform import voxel_um_from_npz
    d = dict(np.load(npz_path))
    cart = np.asarray(d["theta_cart"], np.float32)
    level = int(d["level"]); z0_l0 = int(d.get("z0_l0", 0))
    vum = float(voxel_um) if voxel_um is not None else voxel_um_from_npz(npz_path)
    mask_theta_cart(cart, material, z0_l0, level, voxel_um=vum, **mask_kw)
    d["theta_cart"] = cart
    out_npz = out_npz or (str(npz_path)[:-4] + "_masked.npz" if str(npz_path).endswith(".npz")
                          else str(npz_path) + "_masked.npz")
    np.savez(out_npz, **d)
    return out_npz


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        prog="hercunwrap-mask-field",
        description="Mask a winding-field npz's theta_cart to scroll material using ANY material-density volume "
                    "(our sheet preds OR the raw CT scan). Writes a masked npz the thermoform pipeline can consume "
                    "directly. Our solver's own (sheet-preds) masking is separate and unchanged.")
    ap.add_argument("npz", help="field npz (theta_cart/level/z0_l0[/voxel_um])")
    ap.add_argument("material", help="material-density volume: a multiscale OME-Zarr (preds OR CT); local/s3/http(s)")
    ap.add_argument("--out", default=None, help="output masked npz (default <npz>_masked.npz)")
    ap.add_argument("--voxel-um", type=float, default=None, dest="voxel_um",
                    help="override um per L0 world voxel (default: from the npz)")
    ap.add_argument("--material-voxel-um", type=float, default=None, dest="material_voxel_um",
                    help="override the material volume's L0 um for z registration (default: its own metadata)")
    ap.add_argument("--mass-frac", type=float, default=0.99, dest="mass_frac", help="in-plane enclosure fraction")
    ap.add_argument("--bridge-um", type=float, default=400.0, dest="bridge_um", help="inter-wrap gap bridge (um)")
    ap.add_argument("--mask-every", type=int, default=8, dest="mask_every", help="recompute the in-plane mask every N slices")
    ap.add_argument("--no-axial-crop", dest="axial_crop", action="store_false", help="skip the axial body dip-crop")
    ap.add_argument("--dip-mm", type=float, default=1.5, dest="dip_mm", help="axial dip spatial scale (mm)")
    ap.add_argument("--erode-mm", type=float, default=1.1, dest="erode_mm", help="opening radius (mm); 0 = off")
    ap.add_argument("--vmax", type=float, default=None, help="material normalisation (default dtype max)")
    a = ap.parse_args(argv)
    out = mask_field_npz(a.npz, a.material, a.out, voxel_um=a.voxel_um, material_voxel_um=a.material_voxel_um,
                         mass_frac=a.mass_frac, bridge_um=a.bridge_um, mask_every=a.mask_every,
                         axial_crop=a.axial_crop, dip_mm=a.dip_mm, erode_mm=a.erode_mm, vmax=a.vmax)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
