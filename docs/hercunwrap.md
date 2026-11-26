# HercUnwrap — spiral meshing & thermoforming (`hercunwrap …`)

`hercunwrap` turns a scroll **winding field** into a **flattened `tifxyz` segment** you can open in VC3D, by
*thermoforming*: take one wrap (`θ = k`) out of the field as a mesh and flatten it by a physical relaxation —
inflate it like a balloon to de-fold it, mould it onto an ideal cylinder, then read the regular `(θ, z)` lattice
back through the preserved vertex correspondence to the original scroll `xyz`.

The **method / why** is the write-up [`../submission/writeup/hercunwrap.md`](../submission/writeup/hercunwrap.md).
This page is how to **run** it.

> **The winding field is the input, not part of this tool.** `hercunwrap` consumes a winding-field solve `.npz`
> (`theta_cart` = a float Cartesian winding volume, NaN outside the scroll, already masked to the scroll body;
> plus `level` and `z0_l0`). **The solver that produces that field is a separate, private component and is not
> included here** (see the write-up, Part I — [REDACTED]). Any monotone-outward, ≈1-per-wrap, body-masked field
> works, **including a third-party one** — bring it in with `import-field` + `mask` (see
> [Consuming a third-party winding field](#consuming-a-third-party-winding-field-eg-limegs) below).

> **Install** with `pip install -e ".[hercunwrap]"` (or `pipenv install ".[hercunwrap]"`); **needs a CUDA GPU**
> for the inflation/mould. `hercunwrap` is its own console script (`hercunet.unwrap.cli:main`); run it as
> `pipenv run hercunwrap …` (or `python -m hercunet.unwrap.cli …`).

---

## The pipeline, end to end

```
winding field .npz
   (theta_cart + level + z0_l0; masked to the scroll body)
        │
        ▼
   hercunwrap mesh ──▶ ready PLY ──inflate──▶ inflated PLY ──mould──▶ moulded PLY ──read-off──▶ tifxyz
        └────────────────────── hercunwrap thermoform (all stages, intermediates in --work) ──────────────────┘
                                                        ▼
                                    vc_object_ingest --surface  →  VC3D segment
```

---

## Consuming a third-party winding field (e.g. LimeGS)

Our own solver masks the field to the scroll body **at solve time**. A field we did *not* solve is typically
dense over its whole box, and may be published relative to a **coarse frame** rather than L0 — so two steps bring
it in: **`import-field`** (zarr → npz, registered to the target scan's L0), then **`mask`** (confine it to the
papyrus body with any material-density volume). After that it feeds `thermoform` exactly like one of ours.

This path was built for **LimeGS's** released winding fields — his CLI
([github.com/LimeGS/winding-field-cli](https://github.com/LimeGS/winding-field-cli)) and the coarse Paris 4 field
([HF `LimeGS/winding-field-PHerc.Paris.4-307.2um`](https://huggingface.co/datasets/LimeGS/winding-field-PHerc.Paris.4-307.2um)).
See his repo for how that field is produced; `hercunwrap` only *consumes* it.

### `hercunwrap import-field` — winding-field zarr → thermoform `.npz`

```bash
pipenv run hercunwrap import-field  field.zarr  limegs.npz  --l0-voxel-um 2.4
# → limegs.npz (theta_cart + level + z0_l0 + voxel_um).  theta = phi / sheet_step, so --levels are integer wraps.
```

The field is a group with a float `phi` array (+ an optional `valid` mask + a sibling `field.json`). `sheet_step`,
`level` and the voxel scale are read from `field.json`; `theta = phi / sheet_step`, so a wrap is an integer level.

- **`--l0-voxel-um F`** — re-express the field on the **target scan's true L0 grid** (recompute `level =
  log2(pitch / F)`, base `F`; the physical node pitch is unchanged). LimeGS's Paris 4 field declares a `9.6 µm`
  **L2** frame (spacing 32 → level 5, pitch 307.2 µm), but the open-data Paris 4 scan is **2.4 µm at L0** — pass
  `--l0-voxel-um 2.4` and it becomes level 7 / base 2.4 (pitch still 307.2 µm), so the mesh lands on the real
  Paris 4 L0 grid (`≈ 75904×32768`), the CT mask registers **1:1**, and physical readouts use the true 2.4 µm.
  Without it, the output sits on his coarse L2 frame instead.
- `--voxel-um` / `--level` / `--sheet-step` / `--z0-l0` — explicit overrides for a field with no `field.json`.

### `hercunwrap mask` — confine the field to the papyrus body

A third-party field carries no scroll-body mask, so marching-cubes would wrap the whole box. `mask` applies the
same three gates our solver bakes in — a **99% in-plane material enclosure**, an **axial body dip-crop**, and a
**morphological opening** — driven by **any material-density volume you hand it**: our sheet predictions **or the
raw CT scan** (bright papyrus vs dark air tracks the sheet mass almost exactly, so the CT works directly).

```bash
pipenv run hercunwrap mask  limegs.npz  <paris4-CT.zarr>  --out limegs_masked.npz
#   --material-voxel-um  the volume's L0 um for z registration (default: its own metadata)
#   --mass-frac 0.99  --bridge-um 400  --dip-mm 1.5  --erode-mm 1.1   (the gate parameters)
```

With the field imported at the scan's L0 (both `2.4 µm` for Paris 4), the CT registers automatically — XY is
resized to the field grid and z is scaled by the physical voxel ratio.

### End to end (LimeGS Paris 4)

```bash
pipenv run hercunwrap import-field  field.zarr  limegs.npz  --l0-voxel-um 2.4
pipenv run hercunwrap mask          limegs.npz  <paris4-CT.zarr>  --out limegs_masked.npz
pipenv run hercunwrap thermoform    limegs_masked.npz \
  --levels <band within theta>  --spiral 2.0  --work ./work --out ./seg \
  --coord-space "PHercParis4/20260411134726@L0"
```

The output `tifxyz` is then in Paris 4 **L0 (2.4 µm)** voxels — ready for `vc_object_ingest --surface` onto the
open-data Paris 4 scan (§C).

---

## A. Thermoforming

### `hercunwrap thermoform` — field → tifxyz, in one command (the whole pipeline)

```bash
pipenv run hercunwrap thermoform  WINDING_FIELD.npz \
  --levels 3:10 --spiral 2.2 --workers 4 --anim \
  --work ./work_L3-10  --out ./seg_out --name spiral_L3-10
# → ./seg_out/spiral_L3-10/{x,y,z}.tif + meta.json   (+ a sibling _inpaint; ready for vc_object_ingest --surface)
```

Runs all stages with the **settled recipes as defaults**, so a bare command reproduces our latest configuration:
marching-cubes + topology repair of each level, co-inflation of all wraps coupled by inter-mesh springs,
co-mould onto concentric cylinders, then the diffeomorphism read-off (cleanup + tear/crossing masks + in-paint).

- `--levels` (mandatory): inner→outer winding levels, an explicit list (`7 8 9`) OR a `min:step:max` range
  (`3:10` = inclusive 3..10 = 8 wraps).
- `--spiral F`: windings per level-set (float, e.g. `2.2`) → ONE whole-scroll spiral lattice; omit → one cylinder
  segment per wrap. `--cw` flips the winding sense (default CCW).
- `--work`: holds the per-level `ready_*`/moulded PLYs and (with `--anim`) the continuous inflate+mould video.
- `--anim`: render the continuous inflate→mould trajectory video into `--work`.
- `--workers`: parallel extraction carves (default = #levels; each carve is RAM-heavy → CAP for many levels).

The four stages are also separate commands, for iterating on one without re-running the rest:

### `hercunwrap mesh` — field `.npz` → inflation-ready mesh

```bash
pipenv run hercunwrap mesh  WINDING_FIELD.npz --level 8 --out ready.ply
# → ready.ply (+ ready_capverts.npy)
#   --raw          bare marching-cubes mesh (skip the topology repair)
#   --target-faces decimation target (default 400k)
#   --no-decimate  keep full resolution
```

Marching-cubes the `θ = level` wrap of the (already masked) field, then repairs it to a genus-~0 watertight
mesh: largest component → carve handles → decimate → cap holes. The `_capverts.npy` marks the fan caps appended
after the real sheet vertices (`n_orig`), which the later stages carry through.

### `hercunwrap inflate` — balloon-inflate the mesh

```bash
pipenv run hercunwrap inflate  ready.ply --capverts ready_capverts.npy --out inflated.ply \
  --anim inflated.mp4 --capture-every 25
# settled recipe is the default; --steps / --pressure override.  → inflated.ply (+ _nocaps / _capverts / _metrics)
```

XPBD membrane under per-face pressure with IPC self-contact, a distributed axial-stretch spring, and a
support-cylinder harness — the recipe that de-folds the wrap while staying a diffeomorphism (watched per step).

### `hercunwrap mould` — conform onto an ideal cylinder

```bash
pipenv run hercunwrap mould  inflated.ply --capverts inflated_capverts.npy --out moulded.ply --anim moulded.mp4
# settled recipe is the default; --mould-scale / --steps override.  → moulded.ply
```

Draws the inflated balloon onto an **area-matched** cylinder, flowing it on with plasticity and holding it by
Coulomb friction (no snap-to-wall). The moulded cylinder is the flattened sheet; its vertex `i` is still the same
molecule as `ready.ply`'s vertex `i`.

### The read-off (folded into `thermoform`) — moulded cylinder → tifxyz

The read-off inverts the diffeomorphism: isometrically **unroll** the moulded cylinder to a continuous `(u, v) =
(R·θ, z)` (branch cut in the wrap's φ-seam), then **rasterise the original scroll `xyz`** (from `ready.ply`, same
vertex identity) onto a regular `(u, v)` grid → `x/y/z.tif`, with a grid-space **tear-mask** (`--jump-factor`)
and a crossing/fold mask, then an interior-hole **in-paint** (written as a sibling `<name>_inpaint`). Standalone:

```bash
python -m hercunet.unwrap.meshing.flatten  moulded.ply ready.ply ready_capverts.npy ./seg_out spiral_L8
```

---

## B. The showcase video (optional)

`hercunet.unwrap.viz` renders the method-showcase video: a winding-field turntable reveal and/or the
inflate→mould→spiral thermoforming sequence (needs the `[hercunwrap]` extra; video is encoded in-process via
PyAV / `av`, no ffmpeg binary).

```bash
# field reveal only:
pipenv run python -m hercunet.unwrap.viz.showcase  WINDING_FIELD.npz  intro.mp4 --mode intro
# field reveal + the thermoforming sequence (reads a thermoform run's --work meshes):
pipenv run python -m hercunet.unwrap.viz.showcase  WINDING_FIELD.npz  showcase.mp4 \
  --mode full --mesh-dir ./work_L3-10
```

---

## C. Into VC3D

The segment is a standard `tifxyz` dir (`x/y/z.tif` + `meta.json`). Ingest it as a **surface** (not a mesh — the
cylinder mesh is only the intermediate; the meaningful object is the flattened segment in scroll coordinates):

```bash
vc_object_ingest --db SCROLL-sheets.vcobj --author me \
  --surface ./seg_out/spiral_L3-10 --coordinates <volume-uuid> 1 --tag thermoform
```

Pass `--coordinates <volume-uuid> 1` (L0 scale, **int** 1) or VC3D shows the surface as "not bound to current
volume". Then attach the `.vcobj` store in VC3D (detach + reattach if it is already open).

---

## Defaults

Everything is a CLI parameter — there are **no environment variables as the interface**. The inflation and mould
recipes are the validated defaults baked into the code (`thermoform.INFLATE_DEFAULTS` / `MOULD_DEFAULTS` and the
`MultiInflator` concentric-cylinder fit), so a bare `hercunwrap thermoform … --levels k` reproduces the settled
pipeline; pass the per-stage overrides only to experiment.
