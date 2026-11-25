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
> works, including a third-party one run through the same support masking.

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
inflate→mould→spiral thermoforming sequence (needs the `[hercunwrap]` extra, plus `trimesh` + `imageio-ffmpeg`).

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
