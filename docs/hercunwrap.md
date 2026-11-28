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

## Coordinates & resolution — get this right first (works for ANY field)

> **The single most important thing** when bringing in a winding field — ours, LimeGS's, or one extracted by any
> other method — is matching its **coordinate frame and resolution** to the scan you will mask, thermoform and
> view against. Get it wrong and the mesh lands in the wrong place or at the wrong physical scale (and the mould
> min-gap / mm readouts are wrong); get it right and meshing, masking and VC3D placement all "just work". This
> section is the mental model and a cheap debug recipe. **If a field looks misplaced in VC3D, the cause is almost
> always here.**

### The npz contract

`hercunwrap` consumes a tiny `.npz`. Four keys carry all the geometry:

- **`theta_cart`** — float32 `(Z, Y, X)` winding volume, one scalar per grid node, **`NaN` outside the scroll
  body** (that NaN *is* the mask). A wrap is an **integer** iso-level of `theta` (marching-cubes extracts `θ = k`),
  so whatever units a field ships in must be rescaled to **1.0 per wrap** before import (we do `theta = phi /
  sheet_step`).
- **`level`** — the pyramid level of the grid: **one grid node spans `2**level` of the scan's L0 voxels.**
  `grid_to_world` multiplies grid coordinates by `s = 2**level`, so **the mesh and the output `tifxyz` come out in
  the scan's L0 voxel coordinates** — this is what makes VC3D place them.
- **`z0_l0`** — the grid's z origin in L0 voxels (0 if it starts at the scan top; set it if the field is a z-band).
- **`voxel_um`** (optional) — the field node **pitch** in µm (`= L0_µm × 2**level`; the solve and `showcase` store
  it this way). The pipeline divides it back by `2**level` to get **µm per L0 voxel**, which scales every physical
  (mm/µm) readout and the mould inter-sheet min-gap. **Absent → it assumes 8.64 µm** (our PHerc1447 / 0175A L0).
  *This is the one value you must get right for a field from a non-8.64 µm scan.*

> **⚠️ `theta` must INCREASE outward from the umbilicus.** The whole pipeline assumes `θ` grows monotonically from
> the scroll core to the outside — the umbilicus is the field's **minimum**, and each successive wrap outward is a
> **higher** `θ`. This sign convention fixes two things: the sheet **orientation** (marching-cubes normals are
> flipped to point **up-field**, along `∇θ`, i.e. outward) and the **inner→outer nesting** of the concentric
> co-mould cylinders (`--levels` are read low→high = inner→outer, radii strictly increasing). A field that
> *decreases* outward, or whose sign is flipped, mis-orients every sheet and inverts the nesting — **negate it
> before import** (`theta = −phi / sheet_step`). `import-field` does **not** check this, so prove it on the
> [`vc3d-zarr` overlay](#inspecting-a-field-in-vc3d): θ should ramp **up** from the empty bore outward.

### Two numbers fully specify a field's coordinates

Everything the importer does reduces to two physical quantities:

1. **the field node pitch** — the physical distance (µm) between adjacent grid nodes (i.e. how coarse the field
   is), and
2. **the target scan's L0 voxel size** (µm) — the scan you will register against.

From these, **`level = log2(pitch / L0_µm)`**, and the grid lands exactly on the scan's L0 grid. Write those two
numbers down for any field before you import it.

### What resolution was the field extracted at?

- **Ours** are typically solved at **L4 of an 8.64 µm scan = 138.24 µm** node pitch (the `coarse_l4` fields the
  thermoform runs use); an L3 run is ~69 µm. L0 is 8.64 µm, so the `voxel_um` default is correct and **no flags
  are needed**.
- **LimeGS's released Paris 4 field** is **307.2 µm** node pitch (`= 2.4 µm × 128`), a **whole-scroll coarse**
  reference — about as coarse as is still thermoform-able. (His finer releases are either a different scan,
  PHerc0175A, or a sparse per-level checkpoint, not a dense whole-scroll field.)

### What a provider's metadata gives you — and what we take (LimeGS, worked)

LimeGS ships a sibling `field.json`; these are the fields that matter and how they map to our contract:

| `field.json` | value (Paris 4) | what it means | what we derive |
|---|---|---|---|
| `calibration.sheet_step` | 1.1925 | phi units per wrap | `theta = phi / sheet_step` → wraps are integers |
| `geometry.voxel_um` | 9.6 | the **frame base voxel** µm (his frame is **L2**) | the unit `level`/`spacing` are counted in |
| `geometry.spacing_xyz` | [32, 32, 32] | node spacing in **frame** voxels | `pitch = spacing × frame_voxel = 32 × 9.6 = 307.2 µm` |
| `geometry.frame` | `PHercParis4/…:L2` | the coordinate frame (L2, 9.6 µm/unit) | tells you it is **NOT** L0 |
| `geometry.origin_xyz` | [0, 0, 0] | grid origin | `z0_l0` |

**The trap (and it generalises to any provider):** his frame is **L2 (9.6 µm)**, so a naive import gives
`level = log2(32) = 5` and the field sits on a **9.6 µm (Paris 4 L2)** grid — internally self-consistent, but it
will **not** drop onto the open-data Paris 4 scan at L0 (2.4 µm) without a ×4. Any field may be published relative
to a coarse frame like this; you must re-express it on the scan's **true L0**.

### The flag that fixes it: `--l0-voxel-um`

Tell the importer the **target scan's true L0 µm** and it recomputes everything onto that grid (same physical
pitch, new level/base):

```bash
hercunwrap import-field  field.zarr  limegs.npz  --l0-voxel-um 2.4
#  level 5 (9.6µm L2 frame)  ->  level 7 (2.4µm L0);  pitch stays 307.2µm;  world grid 593×128 ≈ Paris4 L0
```

Decision rule for ANY field:

- field already on the scan's L0 (frame voxel == scan L0 µm, e.g. ours at 8.64 µm)? → **no flag**; the importer's
  inferred `level` is already right.
- field on a coarse frame (LimeGS's L2, or any `…:L{n}` frame)? → **`--l0-voxel-um <scan L0 µm>`**.
- no `field.json` at all? → set it by hand: **`--level <k>`** and **`--voxel-um <frame base µm>`** (the base /
  per-world-voxel µm; the importer stamps `pitch = base × 2**level`).

### Verify the match (one arithmetic check)

The imported field's **world extent = `grid shape × 2**level`** must ≈ the **scan's L0 dims**. LimeGS Paris 4:
`593×256×256 × 128 = 75904×32768×32768 ≈ 75784×32693×32693` (real Paris 4 L0) → registered. Ours: `coarse_l4
(1519×522×522) × 16 = 24304×8352×8352 ≈` the 1447 L0 (`24297×8343×8343`). **If your world extent is off by a
power of two, your `level` / `--l0-voxel-um` is wrong** — fix it before anything else.

### Debug FIRST: npz → VC3D zarr → look at it

**Before you thermoform, prove the coordinates by eye.** Build the npz, then encode it into a VC3D **volume
overlay** and attach it over the scan — if it lands on the scroll, your coordinates are right; if it's in a corner
or the wrong size, your `level`/`--l0-voxel-um` is wrong and you've caught it in seconds instead of after a full
run:

```bash
hercunwrap import-field  field.zarr  f.npz  --l0-voxel-um 2.4
hercunwrap mask          f.npz  <scan-CT.zarr>  --no-axial-crop  --out f_masked.npz   # see masking quirks below
hercunwrap vc3d-zarr     f_masked.npz  f.zarr  --ref-scan <scan-CT.zarr>  --fill-to 3
# attach f.zarr in VC3D (max display resolution 3) — it should sit exactly on the scroll body
```

`vc3d-zarr --ref-scan` mirrors the scan's real pyramid so VC3D's `sameGrid` passes; this is the cheapest possible
coordinate check and the first thing to do with any new field.

### Masking quirks

A field you did **not** solve is dense over its whole box (no body mask), so you must `mask` it before meshing.
Three things to know:

- **Any material-density volume works** — our sheet predictions **or the raw CT scan** (CT density tracks papyrus
  mass almost exactly). Pass whichever you have; add `--material-voxel-um` if the volume's own metadata L0 µm is
  wrong.
- **Registration is automatic** by physical voxel size: the material is read at the pyramid level nearest the
  field, then XY-resized to the field grid and z-scaled by the voxel ratio. You do **not** need the scan's L0 — a
  coarse level (even the scan's coarsest) is plenty, which avoids a huge download.
- **The axial dip-crop assumes RAW CT with dense holder end-blobs.** For a **pre-masked** scan (`…-masked.zarr`,
  holder already removed) there is no end-gap, so it over-crops on noise — pass **`--no-axial-crop`** (full detail
  in the `mask` warning below). The in-plane enclosure + opening alone then give the correct whole-scroll body.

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
#   --no-axial-crop     SKIP the axial dip-crop (see warning below)
```

With the field imported at the scan's L0 (both `2.4 µm` for Paris 4), the CT registers automatically — XY is
resized to the field grid and z is scaled by the physical voxel ratio.

> **⚠️ The axial dip-crop assumes an UNMASKED scan with dense holding material at the scroll ends — use
> `--no-axial-crop` if your scan already masks that out.** The axial gate was figured out to crop PHerc1447's
> *holding/support material* (the dense end-blobs our raw-CT solve sees, separated from the body by a near-empty
> z-gap). It detects that gap as the two most prominent dips in the per-z material-mass profile. **If the scan you
> mask against has already removed the support material** — e.g. the open-data **`…-masked.zarr`** volumes, where
> the holder is gone — there is no real gap, so the dip-crop finds none and will **over-crop on noise** (on the
> LimeGS Paris 4 field it cut the body to ~14 % of z). Pass **`--no-axial-crop`** in that case: the 99 % in-plane
> enclosure + morphological opening already give the correct whole-scroll body. (This is a 1-D heuristic for a
> specific scan condition, not a general holder detector — it only applies to raw, unmasked CT with inline
> support blobs.)

### End to end (LimeGS Paris 4)

```bash
pipenv run hercunwrap import-field  field.zarr  limegs.npz  --l0-voxel-um 2.4
pipenv run hercunwrap mask          limegs.npz  <paris4-CT.zarr>  --no-axial-crop  --out limegs_masked.npz
pipenv run hercunwrap thermoform    limegs_masked.npz \
  --levels 0:1:9  --spiral 1.0  --work ./work --out ./seg \
  --coord-space "PHercParis4/20260411134726@L0"
```

(`--spiral 1.0` because the imported θ is in winding units and the `--levels` step is 1 — see the ⚠️ `--levels` /
`--spiral` note under **`hercunwrap thermoform`** in §A. Pick the `0:1:9` band anywhere inside his θ range
`[−137, +34]`.)

(The cylinders are sized by the **default solidity blend** — thin near-umbilicus wraps get a reachable median-tube
wall, fat outer wraps sit on their P90 envelope — so a band spanning both inflates uniformly; add `--no-cylinder-blend`
for the plain-P90 old behaviour, see the cylinder-sizing bullet under **`hercunwrap thermoform`**. The spiral reads
**clockwise** by default, the real scroll sense; add `--ccw` to flip it.)

(`--no-axial-crop` because the open-data Paris 4 volume is a `…-masked.zarr` with the holder already removed — see
the warning above.) To eyeball the masked field as a volume overlay first, encode it with
[`vc3d-zarr`](#inspecting-a-field-in-vc3d).

The output `tifxyz` is then in Paris 4 **L0 (2.4 µm)** voxels — ready for `vc_object_ingest --surface` onto the
open-data Paris 4 scan (§C).

### Inspecting a field in VC3D

To look at a winding field (imported, masked, or ours) as a **volume overlay** in VC3D — not a surface — encode
its npz into an OME-Zarr with **`vc3d-zarr`**, mirroring the target scan's pyramid:

```bash
pipenv run hercunwrap vc3d-zarr  limegs_masked.npz  field_masked.zarr \
  --ref-scan <paris4-CT.zarr>  --fill-to 3  --name LimeGS-Paris4-masked
```

- **`--ref-scan`** (strongly recommended): the target scan volume whose pyramid + L0 µm to mirror, so VC3D's
  `sameGrid` places the overlay correctly. Without it the L0 dims are extrapolated from the field and will likely
  not register. The field's level may be coarser than the scan's deepest published level (a 307.2 µm field is L7
  vs a scan published to L5) — the extra levels are added by ceil-halving.
- θ is written at the field's own level; the other levels down to **`--fill-to`** (default 3) are resampled from
  it (the **float** winding is interpolated and then encoded per plane, which is what makes the render smooth —
  nearest-upsampling the encoded uint8 gives hard blocks); finer levels stay empty.
- Attach the `.zarr` in VC3D and set **max display resolution = `--fill-to`** (3). `0` = outside / masked.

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

**After the run — attach the `tifxyz` to a VC3D store.** A `--spiral` run writes ONE whole-scroll segment to
`--out/<name>/` (the cleaned lattice) plus a hole-filled sibling `--out/<name>_inpaint/` (the one to view). Ingest
the in-painted segment into your `.vcobj` store as a **surface**, bound to the scan's volume UUID at L0 scale
(the integer `1`, or VC3D shows it as "not bound to current volume"):

```bash
vc_object_ingest --db /path/to/Paris4.vcobj --author $USER \
  --surface ./seg/<name>_inpaint --coordinates 20260411134726 1 --tag thermoform-spiral
```

The volume UUID is the one in the segment's `meta.json` `vc_open_data_coordinate_space` (`PHercParis4/<uuid>@L0`),
i.e. the scan you thermoformed against. Then **attach the `.vcobj` in VC3D** (detach + reattach if it is already
open) with that same volume current, and the spiral appears over the scroll. Full ingest details + the binding
gotcha are in [§C, Into VC3D](#c-into-vc3d). (Each segment's `meta.json` `name`/`uuid` must be unique within a
store — pass a distinct `--name` per run, or re-ingesting a run with the same name collides.)

> **⚠️⚠️ READ THIS — `--levels` and `--spiral` are DIFFERENT axes; set them consistently or the spiral winds
> wrong. ⚠️⚠️**
>
> - **`--levels min:step:max`** selects which **field θ iso-levels (level-sets)** to marching-cubes into sheet
>   surfaces — one surface per `θ = k`. **The winding field is signed and continuous:** it runs from some negative
>   value to some positive one (LimeGS Paris 4: **θ ∈ [−137.3, +34.6]**), so a "level" is a **field value, not a
>   winding index.** Pick a band inside the field's **own** range, `step` apart. (Explicit list `7 8 9`, or a
>   `min:step:max` range: `3:10` = 3,4,…,10; `0:2:9` = 0,2,4,6,8,10.)
> - **`--spiral W`** is how many **windings — full 2π turns —** the read-off lays down **between each adjacent pair
>   of extracted level-sets**; the whole-scroll spiral then spans `(#levels − 1) × W` turns. **Omit `--spiral`** and
>   there is no spiral — you get one plain cylinder segment per level instead. The read-off spirals **clockwise by
>   default** (the real scroll winding sense); `--ccw` flips it to counter-clockwise.
> - **The two MUST agree:** `W` must be the **true number of windings between your adjacent `--levels`**, which
>   depends on **how the field maps θ → windings**:
>   - **A field brought in with `import-field`** has **`θ = φ / sheet_step`, so θ is already in winding units — one
>     winding per unit θ.** The `--levels` **step** is then exactly the number of windings between adjacent
>     extracted surfaces, so **`--spiral` must equal the step:**
>     - **`--levels 0:1:9 --spiral 1.0`** — extract **every** winding surface (θ = 0,1,…,9); the read-off lays **1**
>       full turn between each adjacent pair.
>     - **`--levels 0:2:9 --spiral 2.0`** — extract **every other** winding (θ = 0,2,4,6,8,10); adjacent surfaces
>       are now **2 windings apart**, so the read-off must lay **2** full turns between each → the spiral needs
>       `--spiral 2.0`. You get **half as many anchor meshes** (faster, lighter on RAM/GPU), but more of the spiral
>       is **interpolated** between them, so it relies more on the co-mould blend staying accurate across 2 turns —
>       a finer step (more surfaces) is more faithful but heavier.
>
>     **In general `--spiral = step` for a winding-unit field, and the whole spiral spans the same θ-range either
>     way (`(#levels−1) × step`).** The bug to avoid is a **mismatch**: `--levels 0:2:9 --spiral 1.0` draws only
>     **half** the real turns (under-wound — the sheets won't close up), and `--levels 0:1:9 --spiral 2.0` draws
>     **double** (over-wound — it winds past itself).
>
>     **The field's `sheet_step` (LimeGS ≈ 1.19) is ALREADY applied by the import** — do **not** pass it again as
>     `--spiral`, or the spiral over-winds by that factor (the common mistake). So LimeGS Paris 4 is `--levels
>     0:1:9 --spiral 1.0`, **not** `--spiral 1.19`.
>   - **A field whose θ is NOT 1-per-winding** (e.g. our own solver's native field, used in the example above)
>     needs `W = step × (windings per unit θ)` for that field — a field-specific number, which is why the settled
>     example uses `--spiral 2.2`.

- `--levels` (mandatory): the **field θ iso-levels** to extract, inner→outer — list (`7 8 9`) or `min:step:max`
  range (`3:10`). **Field values, not winding indices** — see the ⚠️ note above.
- `--spiral W`: windings per **adjacent level-set gap** → ONE whole-scroll spiral; omit → one cylinder per level.
  For an `import-field` npz this is just the **`--levels` step** (the example's `2.2` is for our own field). See
  the ⚠️ note. `--ccw` flips the winding sense (default is **clockwise**, the real scroll sense).
- **Cylinder sizing (how the per-wrap mould/support radii are chosen)** — all modes keep the strictly-increasing
  min-gap for the concentric diffeomorphism:
  - **default — the solidity blend:** each wrap is sized between its **median LOCAL tube radius** `r_med` (per-slice
    centreline — the real tube, robust to off-axis/bent wraps) and its **P90 shared-axis envelope** `r_p90`, keyed to
    the wrap's **fold-solidity** `s = r_med / r_p90` (what fraction of the P90 envelope is solid tube vs fold-tip
    air). With `w = smoothstep((s − s0)/(s1 − s0))`, the radius is `R = r_med + w·(g·r_p90 − r_med)`: a thin crumpled
    near-umbilicus wrap (small `s`) gets its **reachable median wall** (so it actually fills, instead of under-filling
    against an unreachable fold-tip wall), while a fat round wrap (`s → 1`) gets `g·r_p90` — at or above the inflated
    bulk, so it is **never compressed** (a wall inside the bulk buckles the plasticised membrane into wrinkles).
    Tunables `--cylinder-blend-s0 0.45 --cylinder-blend-s1 0.70 --cylinder-blend-g 1.0` (defaults): the sharp
    smoothstep keeps inner ≈ median while mid/outer sit **exactly on their P90 envelope** (`g = 1.0`; raise `g` for an
    outer margin). Each phase logs the per-wrap `r_med`, `r_p90`, `s`, `w` and final `R`.
  - `--no-cylinder-blend`: the **old default** — size every cylinder from the plain P90 envelope. Fine when all wraps
    are comparably fat, but a thin near-umbilicus wrap can't stretch its under-tensioned membrane to that
    fold-tip-inflated wall and under-fills (≈0.2 fill).
  - `--cylinder-local-median`: force **pure** median-local sizing on *every* wrap (overrides the blend). Rescues the
    thin wraps like the blend does, but puts fat wraps on their median too — inside their bulk — which can compress
    them into wrinkles. Rarely what you want; the blend already handles the thin wraps.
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
