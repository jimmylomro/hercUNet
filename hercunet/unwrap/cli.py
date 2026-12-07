"""The standalone ``hercunwrap`` CLI — spiral meshing / thermoforming of a scroll winding field.

Console script ``hercunet.unwrap.cli:main``. Takes a winding-field solve ``.npz`` and turns its integer
level-sets into inflation-ready meshes, balloon-inflates + moulds them, and reads the whole scroll off as a
VC3D ``tifxyz`` spiral. Subcommands: ``mesh`` / ``import-field`` / ``mask`` / ``vc3d-zarr`` / ``inflate`` /
``mould`` / ``thermoform``.

``import-field`` + ``mask`` bring in a field we did NOT solve (e.g. LimeGS's released Paris4 field): convert its
zarr to our npz, then confine it to the papyrus body with any material-density volume (sheet preds OR the raw CT
scan), so it feeds the same pipeline our own (solve-time-masked) fields do. ``vc3d-zarr`` encodes a field npz as a
VC3D volume overlay to eyeball it.

The winding-field *solver* that produces the input ``.npz`` is a separate, private component and is not part
of this CLI — ``hercunwrap`` consumes a field, it does not solve one. Any monotone-outward winding field
(including a third-party one passed through our support masking) can drive it.

argparse subparsers, kebab-case long flags, ``set_defaults(func=…)``. The ``--threads`` cap is applied first
in every dispatch (``caps.apply_caps``) before numpy/torch import heavily.
"""

from __future__ import annotations

import argparse


# ------------------------------------------------------------------------------------ dispatchers --
def _unwrap_mesh2(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.thermoform import mesh_step
    mesh_step(args.npz, args.level, args.out, target_faces=args.target_faces, carve_eps=args.carve_eps,
              decimate=not args.no_decimate, raw=args.raw)


def _unwrap_inflate(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.thermoform import inflate_step
    ov = {}
    if args.steps:
        ov["steps"] = args.steps
    if args.pressure is not None:
        ov["pressure"] = args.pressure
    inflate_step(args.mesh, args.out, capverts=args.capverts, anim=args.anim,
                 capture_every=args.capture_every, keep_traj=args.keep_traj, device=args.device, overrides=ov)


def _unwrap_mould(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.thermoform import mould_step
    ov = {}
    if args.steps:
        ov["steps"] = args.steps
    if args.mould_scale is not None:
        ov["mould_scale"] = args.mould_scale
    mould_step(args.inflated, args.out, capverts=args.capverts, anim=args.anim,
               capture_every=args.capture_every, device=args.device, overrides=ov)


def _unwrap_import(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.field_import import winding_zarr_to_npz
    winding_zarr_to_npz(args.zarr, args.out, phi_key=args.phi_key, valid_key=args.valid_key,
                        sheet_step=args.sheet_step, level=args.level, z0_l0=args.z0_l0,
                        voxel_um=args.voxel_um, l0_voxel_um=args.l0_voxel_um)


def _unwrap_import_chunks(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.field_import import winding_chunks_to_npz
    winding_chunks_to_npz(args.field_dir, args.out, downsample=args.downsample, src_level=args.src_level,
                          origin_l0=tuple(args.origin_l0), grid_shape=(tuple(args.grid_shape) if args.grid_shape else None),
                          ref_scan=args.ref_scan, l0_voxel_um=args.l0_voxel_um, sheet_step=args.sheet_step,
                          z0_l0=args.z0_l0)


def _unwrap_mask(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.field_mask import mask_field_npz
    out = mask_field_npz(args.npz, args.material, args.out, voxel_um=args.voxel_um,
                         material_voxel_um=args.material_voxel_um, mass_frac=args.mass_frac,
                         bridge_um=args.bridge_um, mask_every=args.mask_every, axial_crop=args.axial_crop,
                         dip_mm=args.dip_mm, erode_mm=args.erode_mm, vmax=args.vmax)
    print(f"wrote {out}")


def _unwrap_vc3d_zarr(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .viz.vc3d_zarr import winding_npz_to_vc3d_zarr
    winding_npz_to_vc3d_zarr(args.npz, args.out, ref_scan=args.ref_scan, fill_to=args.fill_to,
                             lo=args.lo, hi=args.hi, name=args.name, device=args.device)


def _unwrap_thermoform(args):
    from .caps import apply_caps
    apply_caps(args.threads)
    from .meshing.thermoform_multi import multi_pipeline, _parse_levels
    iov = {}                                                   # inflation overrides (settled recipe otherwise)
    if args.pressure is not None:
        iov["pressure"] = args.pressure
    if args.steps is not None:
        iov["steps"] = args.steps
    multi_pipeline(args.npz, _parse_levels(args.levels), args.work, args.out, spiral=args.spiral, cw=not args.ccw,
                   workers=args.workers, target_faces=args.target_faces, carve_eps=args.carve_eps,
                   skip_mesh=args.skip_mesh, anim=args.anim, coord_space=args.coord_space,
                   jump_factor=args.jump_factor, device=args.device, name=args.name, voxel_um=args.voxel_um,
                   inter_max_um=args.inter_max_um,
                   local_radius_pow=args.local_radius_pow, local_radius_cap=args.local_radius_cap,
                   cylinder_from_local_median=args.cylinder_from_local_median,
                   cylinder_blend=args.cylinder_blend, cylinder_blend_s0=args.cylinder_blend_s0,
                   cylinder_blend_s1=args.cylinder_blend_s1, cylinder_blend_g=args.cylinder_blend_g,
                   inflate_overrides=(iov or None))


# ------------------------------------------------------------------------------------ registrars --
def _add_threads(p: argparse.ArgumentParser) -> None:
    p.add_argument("--threads", type=int, default=16,
                   help="intra-op thread cap for numpy/BLAS/torch/blosc (set before heavy import; default 16)")


def _add_unwrap_mesh(sub):
    p = sub.add_parser("mesh", help="field .npz -> inflation-ready single-wrap mesh (marching cubes + preprocess)",
                       description="Marching-cubes the theta=LEVEL wrap of the (already masked: 99%% + dip-crop + "
                                   "opening) winding field, then preprocess it to an inflation-ready genus-~0 "
                                   "watertight mesh: largest component -> carve handles -> decimate -> cap. Writes "
                                   "the ready PLY and a sibling _capverts.npy. --raw writes the bare MC mesh "
                                   "(no preprocess).")
    p.add_argument("npz", metavar="NPZ", help="field solve .npz (theta_cart + level + z0_l0; masked)")
    p.add_argument("--level", type=int, required=True, help="integer winding level k to extract")
    p.add_argument("--out", required=True, metavar="PLY", help="output ready PLY (writes a sibling _capverts.npy)")
    p.add_argument("--target-faces", type=int, default=400000, dest="target_faces",
                   help="decimation target face count (default 400k)")
    p.add_argument("--carve-eps", type=float, default=30.0, dest="carve_eps",
                   help="carve self-contact radius in L0 voxels (default 30)")
    p.add_argument("--no-decimate", action="store_true", dest="no_decimate", help="keep full resolution")
    p.add_argument("--raw", action="store_true", help="write the bare marching-cubes mesh (skip preprocess)")
    _add_threads(p)
    p.set_defaults(func=_unwrap_mesh2)


def _add_unwrap_inflate(sub):
    p = sub.add_parser("inflate", help="balloon-inflate a ready mesh (settled recipe)",
                       description="XPBD balloon inflation of an inflation-ready PLY. The settled recipe is the "
                                   "default. Writes the inflated PLY (+ _nocaps / _capverts / _metrics).")
    p.add_argument("mesh", metavar="PLY", help="inflation-ready PLY (from `hercunwrap mesh`)")
    p.add_argument("--out", required=True, metavar="PLY", help="output inflated PLY")
    p.add_argument("--capverts", default=None, metavar="NPY", help="cap-vertex mask (sets n_orig; skip re-capping)")
    p.add_argument("--steps", type=int, default=0, help="override step count (0 = recipe default 5000)")
    p.add_argument("--pressure", type=float, default=None, help="override pressure (default 0.5)")
    p.add_argument("--anim", default=None, metavar="MP4", help="render an inflation video")
    p.add_argument("--capture-every", type=int, default=0, dest="capture_every", help="snapshot stride for --anim")
    p.add_argument("--keep-traj", default=None, dest="keep_traj", help="persist per-frame geometry to a dir")
    p.add_argument("--device", default="cuda", help="cuda | cpu")
    _add_threads(p)
    p.set_defaults(func=_unwrap_inflate)


def _add_unwrap_mould(sub):
    p = sub.add_parser("mould", help="mould an inflated mesh onto an ideal cylinder (settled recipe)",
                       description="Conform an inflated PLY onto an area-matched cylinder (balloon->plastic, "
                                   "friction-held). The settled mould recipe is the default. Writes the moulded PLY.")
    p.add_argument("inflated", metavar="PLY", help="inflated PLY (from `hercunwrap inflate`)")
    p.add_argument("--out", required=True, metavar="PLY", help="output moulded PLY")
    p.add_argument("--capverts", default=None, metavar="NPY", help="cap-vertex mask (sets n_orig)")
    p.add_argument("--steps", type=int, default=0, help="override step count (0 = recipe default 1500)")
    p.add_argument("--mould-scale", type=float, default=None, dest="mould_scale",
                   help="cylinder radius scale (default 1.0 = area-matched)")
    p.add_argument("--anim", default=None, metavar="MP4", help="render a moulding video")
    p.add_argument("--capture-every", type=int, default=0, dest="capture_every", help="snapshot stride for --anim")
    p.add_argument("--device", default="cuda", help="cuda | cpu")
    _add_threads(p)
    p.set_defaults(func=_unwrap_mould)


def _add_unwrap_import(sub):
    p = sub.add_parser("import-field",
                       help="third-party winding-field zarr (e.g. LimeGS) -> thermoform .npz",
                       description="Convert a winding-field OME-Zarr (a group with a float `phi` array + optional "
                                   "`valid` mask + sibling field.json) into the thermoform .npz (theta_cart/level/"
                                   "z0_l0[/voxel_um]). For consuming a field we did NOT solve, e.g. LimeGS's released "
                                   "Paris4 field. theta = phi / sheet_step (so --levels are integer wraps); level + "
                                   "scale come from field.json. Use --l0-voxel-um to land it on the target scan's true "
                                   "L0 grid.")
    p.add_argument("zarr", metavar="ZARR", help="winding-field zarr (group with a phi array; local or s3://|http(s)://)")
    p.add_argument("out", metavar="NPZ", help="output thermoform .npz")
    p.add_argument("--phi-key", default="phi", dest="phi_key", help="array holding the winding field (default 'phi')")
    p.add_argument("--valid-key", default="valid", dest="valid_key",
                   help="optional uint8 validity mask array (NaN where 0; default 'valid')")
    p.add_argument("--sheet-step", type=float, default=None, dest="sheet_step",
                   help="phi units per wrap (default: field.json calibration; 1.0 if absent)")
    p.add_argument("--level", type=int, default=None,
                   help="pyramid level (grid voxel = 2**level L0 voxels); default: inferred from spacing_xyz")
    p.add_argument("--z0-l0", type=int, default=0, dest="z0_l0", help="z origin in L0 voxels (default 0)")
    p.add_argument("--voxel-um", type=float, default=None, dest="voxel_um",
                   help="BASE (per-world-voxel) um of the frame `level` is in (default: field.json geometry.voxel_um)")
    p.add_argument("--l0-voxel-um", type=float, default=None, dest="l0_voxel_um",
                   help="target scan's TRUE L0 um: re-express the field on that L0 grid (e.g. LimeGS Paris4 -> 2.4)")
    _add_threads(p)
    p.set_defaults(func=_unwrap_import)


def _add_unwrap_import_chunks(sub):
    p = sub.add_parser("import-field-chunks",
                       help="chunked winding field (per-128³ delta+offset npz, e.g. LimeGS 175A) -> thermoform .npz",
                       description="Reassemble a CHUNKED winding field -- one .npz per 128³ block, each `delta` "
                                   "float32 + `offset` float64 scalar (e.g. LimeGS winding-field-PHerc.175A-34.56um) "
                                   "-- into the thermoform .npz (theta_cart/level/z0_l0[/voxel_um]), optionally "
                                   "block-mean downsampled by a power of 2 and embedded into the full scan grid so "
                                   "`vc3d-zarr --ref-scan` registers 1:1. Same output schema as `import-field`.")
    p.add_argument("field_dir", metavar="DIR", help="directory of ZC-YC-XC.*.npz winding chunks")
    p.add_argument("out", metavar="NPZ", help="output thermoform .npz")
    p.add_argument("--downsample", type=int, default=1, help="block-mean factor (power of 2; keeps integer level)")
    p.add_argument("--src-level", type=int, default=2, dest="src_level",
                   help="the field's own pyramid level (grid voxel = 2**src_level L0 voxels; 2 for a 34.56um=4x8.64 field)")
    p.add_argument("--origin-l0", type=int, nargs=3, default=[0, 0, 0], dest="origin_l0", metavar=("Z", "Y", "X"),
                   help="field node-0 position in L0 voxels, ZYX (LimeGS 175A: 1488 2144 992)")
    p.add_argument("--grid-shape", type=int, nargs=3, default=None, dest="grid_shape", metavar=("Z", "Y", "X"),
                   help="full scan L{level} shape to embed the crop into (else --ref-scan, else crop-only)")
    p.add_argument("--ref-scan", default=None, dest="ref_scan", metavar="VOL",
                   help="target scan volume (OME-Zarr URL/path) to read the embed grid shape + L0 um from")
    p.add_argument("--l0-voxel-um", type=float, default=8.64, dest="l0_voxel_um",
                   help="um per L0 world voxel (default 8.64 = PHerc1447/0175A); stamped pitch = this x 2**level")
    p.add_argument("--sheet-step", type=float, default=1.0, dest="sheet_step",
                   help="field units per wrap (default 1.0: LimeGS winding is already in turns)")
    p.add_argument("--z0-l0", type=int, default=None, dest="z0_l0",
                   help="z origin in L0 voxels (default: 0 when embedding, else origin_l0 z)")
    _add_threads(p)
    p.set_defaults(func=_unwrap_import_chunks)


def _add_unwrap_mask(sub):
    p = sub.add_parser("mask",
                       help="mask a field .npz to scroll material with ANY volume (sheet preds OR raw CT)",
                       description="Confine a winding-field npz's theta_cart to the papyrus body using a material-"
                                   "density volume -- our sheet predictions OR the raw CT scan (they correlate). "
                                   "Applies the 99%% in-plane enclosure + axial dip-crop + morphological opening and "
                                   "writes a masked npz the `thermoform` pipeline consumes. For masking fields we did "
                                   "NOT solve (ours are masked at solve time); scale is taken from the npz.")
    p.add_argument("npz", metavar="NPZ", help="field npz (theta_cart/level/z0_l0[/voxel_um])")
    p.add_argument("material", metavar="ZARR",
                   help="material-density volume: a multiscale OME-Zarr (preds OR CT); local/s3/http(s)")
    p.add_argument("--out", default=None, metavar="NPZ", help="output masked npz (default <npz>_masked.npz)")
    p.add_argument("--voxel-um", type=float, default=None, dest="voxel_um",
                   help="override um per L0 world voxel (default: read from the npz)")
    p.add_argument("--material-voxel-um", type=float, default=None, dest="material_voxel_um",
                   help="override the material volume's L0 um for z registration (default: its own metadata)")
    p.add_argument("--mass-frac", type=float, default=0.99, dest="mass_frac", help="in-plane enclosure fraction")
    p.add_argument("--bridge-um", type=float, default=400.0, dest="bridge_um", help="inter-wrap gap bridge (um)")
    p.add_argument("--mask-every", type=int, default=8, dest="mask_every",
                   help="recompute the in-plane mask every N slices (reused in between)")
    p.add_argument("--no-axial-crop", dest="axial_crop", action="store_false", help="skip the axial body dip-crop")
    p.add_argument("--dip-mm", type=float, default=1.5, dest="dip_mm", help="axial dip spatial scale (mm)")
    p.add_argument("--erode-mm", type=float, default=1.1, dest="erode_mm", help="opening radius (mm); 0 = off")
    p.add_argument("--vmax", type=float, default=None, help="material normalisation (default dtype max)")
    _add_threads(p)
    p.set_defaults(func=_unwrap_mask)


def _add_unwrap_vc3d_zarr(sub):
    p = sub.add_parser("vc3d-zarr",
                       help="winding npz -> VC3D-viewable OME-Zarr volume overlay (mirror a scan's pyramid)",
                       description="Encode a winding-field npz (theta_cart/level[/voxel_um]) into a VC3D overlay "
                                   "OME-Zarr: mirror the target scan's pyramid so it registers (sameGrid), write "
                                   "theta at the field's level, resample the other levels, uint8-encode (0=outside), "
                                   "mask-aware. For eyeballing a field -- e.g. a masked third-party one -- as a volume.")
    p.add_argument("npz", metavar="NPZ", help="winding-field npz (theta_cart + level [+ voxel_um])")
    p.add_argument("out", metavar="ZARR", help="output .zarr dir")
    p.add_argument("--ref-scan", default=None, dest="ref_scan", metavar="VOL",
                   help="target scan volume (OME-Zarr URL/path) whose pyramid + L0 um to mirror (needed for VC3D "
                        "sameGrid; e.g. the open-data Paris4 CT)")
    p.add_argument("--fill-to", type=int, default=3, dest="fill_to",
                   help="finest level to populate (default 3); attach in VC3D at this max display resolution")
    p.add_argument("--lo", type=float, default=None, help="encoding window low (default: field min)")
    p.add_argument("--hi", type=float, default=None, help="encoding window high (default: field max)")
    p.add_argument("--name", default="winding", help="volume name / uuid stem")
    p.add_argument("--device", default="cuda", help="cuda | cpu")
    _add_threads(p)
    p.set_defaults(func=_unwrap_vc3d_zarr)


def _add_unwrap_thermoform(sub):
    p = sub.add_parser("thermoform",
                       help="field .npz -> VC3D tifxyz: FULL multi-wrap pipeline (extract N levels -> co-inflate "
                            "+ co-mould -> whole-scroll spiral read-off)",
                       description="The full multi-balloon thermoforming pipeline: marching-cubes + preprocess each "
                                   "winding level, CO-inflate then CO-mould all wraps together onto concentric "
                                   "cylinders (one continuous run + video), then read off to a VC3D tifxyz. With "
                                   "--spiral it interpolates ONE whole-scroll spiral across the wraps; without it, one "
                                   "cylinder segment per wrap. Spurious tears + crossing/fold faces are set to no-data.")
    p.add_argument("npz", metavar="NPZ", help="field solve .npz (masked)")
    p.add_argument("--levels", nargs="+", required=True,
                   help="winding levels inner->outer: explicit list (7 8 9) OR a 'min:step:max' range (7:1:13)")
    p.add_argument("--work", required=True, help="dir for the per-level ready + moulded PLYs and the video")
    p.add_argument("--out", required=True, metavar="DIR", help="output dir for the tifxyz segment(s)")
    p.add_argument("--spiral", type=float, default=None,
                   help="windings per level-set (float, e.g. 2.0) -> ONE whole-scroll spiral; omit -> per-wrap cylinders")
    p.add_argument("--ccw", action="store_true",
                   help="read the spiral COUNTER-CLOCKWISE; default is clockwise (the real scroll winding sense)")
    p.add_argument("--name", default=None, help="segment name (spiral mode; default spiral_L<min>-<max>)")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel extraction carves (default #levels; CAP for many levels -- each carve is RAM-heavy)")
    p.add_argument("--skip-mesh", action="store_true", dest="skip_mesh", help="reuse existing ready PLYs in --work")
    p.add_argument("--anim", action="store_true", help="render the continuous inflate+mould video into --work")
    p.add_argument("--coord-space", default="PHerc1447/20250521151220@L0", dest="coord_space",
                   help="VC3D coordinate space stamped in the segment meta")
    p.add_argument("--target-faces", type=int, default=300000, dest="target_faces", help="decimation target per wrap")
    p.add_argument("--carve-eps", type=float, default=30.0, dest="carve_eps", help="carve self-contact radius, L0 voxels")
    p.add_argument("--jump-factor", type=float, default=8.0, dest="jump_factor",
                   help="tifxyz tear-mask: drop cells jumping > this x median spacing (0 = off)")
    p.add_argument("--voxel-um", type=float, default=None, dest="voxel_um",
                   help="L0 um per voxel of the source scan (default: the field npz's voxel_um key, else 8.64 = "
                        "PHerc1447/0175A). Sets every mm/um readout + the mould min-gap floor; only matters for a "
                        "field from a non-8.64 um scan.")
    p.add_argument("--inter-max-um", type=float, default=1000.0, dest="inter_max_um",
                   help="drop a co-inflation inter-mesh spring when the nearest neighbour molecule is farther than "
                        "this (um; default 1000 = 1mm) -- so a wrap with a LOCALLY ABSENT neighbour (incomplete/"
                        "patchy field) is not tethered to a distant molecule of it. 0 = off (old behaviour).")
    p.add_argument("--pressure", type=float, default=None,
                   help="override co-inflation pressure (default 0.5); raise for a harsher overall inflation")
    p.add_argument("--steps", type=int, default=None,
                   help="override co-inflation step count (default: settled recipe 5000). Lower for a small/tight "
                        "scroll where 5000 over-inflates; the mould phase is unchanged.")
    p.add_argument("--local-radius-pow", type=float, default=0.0, dest="local_radius_pow",
                   help="THIN-MEMBRANE RELAX: loosen each sheet edge by (r_ref/r_local)^pow, where r_local is the "
                        "LOCAL tube radius (per-slice centreline, robust to off-axis wraps) and r_ref the wrap's P90 "
                        "local radius. Fat parts stay at base; thin cross-sections get up to --local-radius-cap x "
                        "looser so they expand to the wall. Both phases. 0 = off (default); 1-2 typical.")
    p.add_argument("--local-radius-cap", type=float, default=8.0, dest="local_radius_cap",
                   help="max loosening factor for --local-radius-pow (default 8)")
    p.add_argument("--cylinder-local-median", action="store_true", dest="cylinder_from_local_median",
                   help="force PURE median-local cylinder sizing -- EVERY wrap on its median LOCAL tube radius "
                        "(per-slice centreline). Overrides the default blend. Rarely needed: the default blend "
                        "already gives thin wraps their median wall; use this only to put the fat wraps on theirs too.")
    p.add_argument("--no-cylinder-blend", action="store_false", dest="cylinder_blend",
                   help="DISABLE the default solidity blend and size every cylinder from the plain P90 shared-axis "
                        "envelope (the old default). Thin near-umbilicus wraps then under-fill (they can't reach "
                        "that fold-tip-inflated wall). The blend is ON by default.")
    p.add_argument("--cylinder-blend-s0", type=float, default=0.45, dest="cylinder_blend_s0",
                   help="blend: fold-solidity s=r_med/r_p90 below which the cylinder is the pure median tube wall (default 0.45)")
    p.add_argument("--cylinder-blend-s1", type=float, default=0.70, dest="cylinder_blend_s1",
                   help="blend: solidity above which the cylinder is g*P90 (default 0.70)")
    p.add_argument("--cylinder-blend-g", type=float, default=1.0, dest="cylinder_blend_g",
                   help="blend: fat round wraps sit at g*P90 (default 1.0 = exactly their P90 envelope; >1 adds an outer margin)")
    p.add_argument("--device", default="cuda", help="cuda | cpu")
    _add_threads(p)
    p.set_defaults(func=_unwrap_thermoform)


def main(argv=None) -> None:
    """The ``hercunwrap`` console script: spiral meshing / thermoforming of a scroll winding field."""
    p = argparse.ArgumentParser(
        prog="hercunwrap",
        description="Spiral meshing & thermoforming of a carbonised-scroll winding field: marching-cubes the "
                    "field's level-sets, balloon-inflate + mould each wrap, read the scroll off as a VC3D spiral. "
                    "Consumes a winding field (.npz); the field solver itself is not part of this release.")
    cmds = p.add_subparsers(dest="command", metavar="<command>", required=True)
    _add_unwrap_mesh(cmds)
    _add_unwrap_import(cmds)
    _add_unwrap_import_chunks(cmds)
    _add_unwrap_mask(cmds)
    _add_unwrap_vc3d_zarr(cmds)
    _add_unwrap_inflate(cmds)
    _add_unwrap_mould(cmds)
    _add_unwrap_thermoform(cmds)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
