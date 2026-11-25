# HercUnwrap: from a winding field to a flattened lattice by diffeomorphic inflation

This document describes, in full and self-contained form, how we take a **winding field** of a carbonised
Herculaneum scroll — a smooth scalar coordinate `θ` that increases by ≈1 per wrap of the wound papyrus — and
**flatten one wrap** of the spiral into a `tifxyz`: three arrays `X, Y, Z` indexed by a regular `(row, col)`
grid whose values are the coordinates of that wrap in the deformed scroll. From such a lattice the papyrus
surface can be sampled flat and read.

The work is in two parts:

- **Part I — the winding field** (the coordinate `θ`). **[REDACTED.]** The method that produces the winding
  field (the winding-field solver) is a **separate, private component and is withheld from this release.**
  This document treats the winding field purely as an **input**; everything Part II needs to know about it is
  stated in §I.0, and nothing about how it is solved is disclosed here.
- **Part II — from the field to a flattened lattice.** Extract one wrap as a surface mesh (a level set of `θ`),
  repair it to a clean topology, and flatten it by a **diffeomorphic physical relaxation** — inflating the wrap
  like a balloon, conforming it onto an ideal cylinder, and reading a regular lattice off through the preserved
  vertex correspondence. **This part is described below in full; it is the released `hercunwrap` code
  (`hercunet.unwrap`).**

The organising principle of Part II is the **diffeomorphism**. A flattening is only useful if it can be
inverted: a regular grid laid on the flattened surface must map back to a unique patch of the deformed wrap,
and a deformed voxel must map to a unique lattice cell. Every operation below is chosen to preserve that
bijection — vertex identity gives the correspondence, and injectivity (no folds, no self-crossings) keeps it
one-to-one.

Notation: the volume is indexed in `(z, y, x)`; a pyramid level `L` is a `2^L`-per-axis down-sampling; lengths
are in micrometres or in voxels of a stated level (a level-0 voxel is ≈8.64 µm for the scrolls we target).

---
---

# PART I — The winding field (the coordinate) — [REDACTED]

**The winding-field solver is withheld from this release.** This section states only what Part II *consumes*;
the method that produces the field (the winding-field solver) is **not disclosed** here.

## I.0 The quantity Part II consumes

A wound scroll is topologically a long sheet spiralled about an axis. The **winding field** `θ` is a scalar
that, along any radial line out from the axis, counts wraps: crossing one sheet-to-sheet gap increases `θ` by 1.
Level sets of `θ` are the individual wraps. `θ` is defined up to an additive constant and a global scale, which
are fixed so that one unit of `θ` corresponds to one wrap. The field is delivered on a regular Cartesian grid
(`θ` finite inside the scroll, no-data outside), already **masked to the scroll body** — the empty bore, the
dense axial end material and thin stray appendages removed — so that each level set `θ = k` is a clean single
wrap, and it is **globally consistent** (one `(θ, z)` coordinate system spans every wrap), which is what makes
the whole-scroll spiral read-off of §II.5 well-posed.

**How `θ` is produced is [REDACTED].** Part II is agnostic to it: any winding field with these properties
— monotone outward, ≈1 per wrap, masked to the body, globally consistent — drives the thermoforming below,
including a third-party field run through the same support masking.

---
---

# PART II — From the winding field to a flattened lattice

We now have the field. A level set `θ = k` is, by construction, one wrap of the spiral; the task of Part II is
to turn one such wrap into a regular 2-D lattice of 3-D samples (the `tifxyz`) whose values are the wrap's
coordinates in the deformed scroll. We do this by **extracting the wrap as a surface mesh, repairing it to a
genus-0 sheet, and flattening it by a diffeomorphic physical relaxation** — inflating it like a balloon — with
the eventual aim of conforming it to an ideal cylinder from which the lattice is read off by the preserved
vertex correspondence.

Throughout, the object we protect is the **correspondence**: the mesh is never re-triangulated during the
flattening, so each vertex keeps its index, and the flattening is a time-dependent map whose value at any vertex
is read off by identity. The flattening is useful only if that map is a **diffeomorphism** — bijective and
without folds or self-crossings — because the lattice read-off (§II.5) inverts it.

## II.1 Level-set extraction of a single wrap

A wrap is the iso-surface `θ = k` of the winding field, masked to the scroll body — the in-plane 99%-material
enclosure, the axial support-blob crop, and the morphological opening applied by the winding-field stage (Part I,
[REDACTED]) — so the bore, the dense end
material and the thin appendages are already excluded. We extract it with **marching cubes** on the masked field
at isovalue `k`: the standard algorithm returns a watertight,
deduplicated, oriented manifold triangle mesh by construction — the topology the surface-reconstruction
literature already solved — with sub-voxel vertex placement driven by the field's own values (no distance
transform, no gradient fitting). Marching cubes chamfers genuinely sharp creases to roughly one voxel wide
regardless of resolution; this is a known fidelity limitation (vertex-in-cell extractors such as dual
contouring do better) but is immaterial here, because the subsequent relaxation is governed by the mesh as a
whole, not by individual crease vertices.

The extracted wrap is a single long sheet wound ≈once about the axis. Geometrically it is a bent, squashed tube;
**topologically** it is a sheet (a disc) carrying a large number of **handles** — hundreds — wherever the wrap
folds back and touches itself (delaminations, squashes, tightly pinched turns). Those handles are the obstacle
to flattening, and removing them is the next step.

## II.2 Topology repair to a genus-0 sheet

For a surface to carry **one global `(row, col)` lattice** it must be a topological disc — genus 0. A handle is
a holonomy generator: a tunnel where the sheet bridges across to itself. Any lattice or field-aligned
parametrisation forced onto a surface with handles must either place singularities or suffer integer "jumps" as
it is carried around a handle. We therefore drive the extracted wrap to genus 0 before flattening.

We count genus from the Euler characteristic `χ = V − E + F = 2c − 2g − b` (components `c`, genus `g`, boundary
loops `b`), and remove handles in one of two ways:

- **Cut to a disc.** Find a set of edge cuts that carve the surface into a topological disc (every handle
  severed) without disconnecting it, and apply them by **vertex-splitting** — opening seams along existing edges
  so **no faces are lost**. This is exact (genus 0) and lossless, but it yields a single **enormous** boundary
  loop (the seam) that meanders across the whole surface.
- **Carve the necks.** Treat each handle as a thin **self-contact** (the one sheet folding back onto itself) and
  sever it geometrically: find opposing-normal, Euclidean-near vertex patches, and cut only those whose removal
  provably drops the genus, iterating. This is approximate (it leaves a few handles that have no tight
  self-contact neck) but it opens each handle into a **small, local hole**, leaving the wrap's two natural end
  mouths intact.

For flattening we prefer **carving**. The single giant seam produced by cutting-to-a-disc cannot be capped by
any sensible planar lid (it is a long, highly non-planar curve spanning the whole mesh), whereas carving's many
small local holes are each roughly planar and individually cappable — which is exactly what the inflation step
needs (§II.3). The carved wrap is genus ≈0 (a handful of residual handles remain) with many small boundary
loops plus the two end mouths.

**Decimation.** A full-resolution wrap is millions of triangles; the relaxation runs on a decimated copy. The
decimator must be **connectivity-respecting** (edge-collapse), never **proximity-welding**: because the sheet
is self-folded (and because cutting-to-a-disc introduced coincident split vertices), any decimator that merges
vertices by spatial proximity re-bridges the folds and re-introduces handles, exploding the genus. A
topology-preserving quadric edge-collapse that preserves boundaries and genus brings the wrap to a tractable
size cleanly. Residual **sliver** triangles (near-degenerate, thin) are inherent to the carved geometry and
survive any decimation setting; the relaxation is designed to tolerate them (§II.3.3).

## II.3 Diffeomorphic inflation ("ballooning")

Classical surface parametrisations (least-squares conformal maps, as-rigid-as-possible, harmonic) fail on a
wound wrap: the surface is very far from developable (Gauss–Bonnet forbids an isometric plane image) and is
heavily folded, so these methods either produce flipped triangles or do not unroll at all. Instead we **relax
the mesh physically**, treating it as an elastic membrane inflated like a balloon. This has three properties the
parametrisations lack: it preserves vertex identity (the correspondence), it can be constrained to remain
injective, and inflation naturally **pushes folded layers apart** rather than collapsing them.

### II.3.1 The membrane model

The mesh nodes are particles of an elastic material and the edges are springs whose rest length is the original
edge length. The surface is driven outward by a **pressure** acting on its faces and integrated by substepped
position-based dynamics (an XPBD-style solver: predict, then project the distance constraints), with damping.
The result is a time-dependent map from the deformed wrap to its inflating image; because vertex indices are
invariant, the map is read off at any time by identity.

Because pressure inflates (rather than merely translates) a surface only when it acts on an **enclosed volume**,
we first make the wrap watertight by **capping its holes** — the carved holes and the two end mouths. The caps
are scaffolding: they are appended after the real vertices, so the real sheet's vertex indices are untouched,
and they are discarded at read-off. With the surface closed, uniform internal pressure is simply a per-face
force `p·A·n` (the gradient of the enclosed volume); its net is zero, so the surface inflates in place.

### II.3.2 Area-weighted pressure and mass (uniform expansion)

The per-face pressure `p·A·n` is, conveniently, robust to the sliver triangles: a degenerate face has area
`A → 0`, so it contributes essentially no force and its ill-defined normal is multiplied away. Pairing it with
an **area-weighted mass** makes the acceleration `≈ p/ρ` **uniform across the surface regardless of triangle
density**. This matters because a bend is represented by *more, smaller* triangles than a flat region; a naïve
uniform or floored mass over-weights exactly those small bend-triangles, leaving the bends under-inflated while
the flat regions balloon — the surface develops "stiff" patches. Area-weighted mass removes that bias, so finely
tessellated bends inflate as strongly as coarse flats. (This was confirmed directly: switching to area-weighted
mass is what first made the finer bends open.)

### II.3.3 Keeping it a diffeomorphism

Three guards preserve injectivity:

- **Local non-inversion.** We monitor, per step, the consistency of each face normal with its previous
  orientation; a normal that flips by more than 90° in one step signals an inverted (folded-through) triangle.
  A healthy relaxation keeps every face consistent.
- **Strain limiting (a stability backstop).** Edge lengths are bounded to a wide window around their rest length
  by a few projection iterations. This is *not* a shaping force — it is a backstop that prevents the inherent
  sliver triangles (whose near-zero rest length makes them numerically explosive) from diverging. On a clean
  mesh it does essentially nothing; on the real, slivered mesh it bounds the pathological tail.
- **Global non-interpenetration** via self-contact (§II.3.6), which keeps folded layers from passing through
  each other — the condition for the final layering, and hence the lattice read-off, to be single-valued.

The quality of the final map is measured by the distribution of **edge-stretch ratios** (inflated length ÷
deformed length). A near-isometry keeps the bulk within ≈1.5–2×; on the real wrap ≈97–98% of edges fall in that
band, with a small tail localised at the inherent sliver defects (these show extreme *ratios* because their
rest length is near zero, not because the surface has diverged — the inflated extent stays finite).

### II.3.4 Hole caps (soft fan scaffolding)

A cap must hold its hole closed to make the surface watertight, without becoming a spurious feature. Each hole is
closed with a **centroid fan** — one appended apex vertex per hole, a triangle to each rim edge — oriented
consistently with the sheet. The caps are pure scaffolding: appended after the real vertices (so real indices are
untouched), given no pressure authority of their own (their ill-defined apex normals are area-weighted away, §II.3.2),
and discarded at read-off. Most holes are small and internal — on a real PHerc 1447 wrap ≈4.8 k caps, ≈72 % of them in
the mid-body, woven through the sheet — so the caps are **not** a throwaway rim; they are part of the surface and
must move with it (freezing them would drop whole regions from the lattice).

We tried, and rejected, fitting each cap as a **rigid body** (per-step best similarity of its rest shape): on the
real mesh the rigid fit includes the shared sheet-rim vertices, so each cap's rotation **drags the surrounding sheet
into torsion**. The soft fan does not do this. Its one genuine weakness is that cap faces, being near-degenerate cones
with unreliable normals, slip through the self-contact test (§II.3.6), so caps can still cross one another — a residual
defect addressed by the conformance step, not the inflation.

### II.3.5 Distributed axial stretch (straightening)

Pure pressure rounds cross-sections and partly straightens gentle bends (a pressurised hose stiffens), but it
**cannot open a hairpin**: where the wrap folds ≈180° onto itself, the two walls lie against one another, and
internal pressure presses them *together*, clamping the fold tighter. Opening a fold requires **axial tension**.

The natural way to apply it — equal and opposite forces on the two **end caps** — is harmful here: it yanks only the
two mouths, so the mass between them lags, and that differential motion flips faces; worse, the end caps are dragged
*through* the hole-dense scroll bottom and mangle it. Instead we apply the axial tension as a **distributed
self-limiting spring**. A small fraction of vertices (the support-string set, §II.3.8) are each pulled by a soft
spring toward their **own initial axial position**, projected onto the tube axis: a vertex that drifts up-axis is
pulled down, one that drifts down is pulled up, with force proportional to the offset. Because the restoring force
**vanishes at the target**, the stretch is bounded (a constant axial force, or one proportional to *current* axial
position, instead runs away — the tube flies apart). Spread over many vertices and mediated by the membrane, it holds
the tube extended and helps the free bends open **without** a concentrated yank on the caps, keeping the whole thing
moving coherently (no laggards, no flips). It is kept small, so it cannot overpower an S-bend and drag a fold the
wrong way in `z`.

### II.3.6 Self-contact (unclamping folds, guaranteeing injectivity)

A clamped hairpin opens only if its facing walls are allowed to **separate**. We add a self-contact repulsion of
the IPC (incremental-potential-contact) kind: periodically detect close vertex pairs whose surface normals
**oppose** — the signature of two facing walls, which automatically excludes mesh-local neighbours (whose normals
agree) — and apply a soft barrier that rises as they approach, pushing them apart and preventing
interpenetration, so facing walls settle at a non-zero gap rather than touching. This is the component that
**unclamps the hard folds** and keeps the final layering free of self-crossings — the precondition for the
`(θ, z)` read-off to be single-valued.

On a tightly wound wrap the self-contact set is large (the surface is in near-contact almost everywhere), so the
repulsion is engaged on a **warm-up schedule**: the wrap is first inflated under pressure and tension alone, and
contact is ramped in only once the structure has opened. Engaging it from the start instead jams the dense core
(every vertex repelled by many neighbours at once nets to a stalemate that resists inflation).

### II.3.7 Convergence

The relaxation is run toward equilibrium. We record two scalars over time: the **mean vertex speed** (kinetic
energy, which decays to ≈0 at rest) and the **axial extent** (which rises while the wrap unbends, peaks when
unbending is complete, then slowly *necks* as axial tension continues to thin the tube). We stop at the axial
peak — the maximally unbent state, before over-necking.

### II.3.8 Support-cylinder harness (a backstop against runaway)

A large virtual cylinder — radius ≈2× the wrap's, coaxial with the tube — encloses the whole surface, and a small
uniform sample of vertices (≈2 %) is each tied to a fixed point on its wall by a **leash**: a tensile spring, the
same stiffness as a mesh edge, **slack at rest** (its rest length is its own initial length), exerting zero force
until its vertex tries to move *further* from the fixed anchor than that. A leash is a backstop, not a pull. Its
value is that the anchor is **immovable**: a mesh edge to a neighbour cannot catch a fold that runs away as a block
(its internal edges do not stretch), but the block cannot run away from the fixed frame. The anchors **slide in `z`**
(they track each vertex's axial height) so the leash lies in the plane perpendicular to the axis and never resists
axial unbending — only a vertex bolting radially out, or around to the far side, is caught. This same set of vertices
carries the distributed axial stretch of §II.3.5. The harness is an **inflation** device only: during conformance
(§II.5) the strings are removed, because on the softened membrane they pull isolated points and pinch the surface.

## II.4 Current status

On a real wrap of PHerc 1447 (one winding level, ≈4 M faces carved to genus 0 and decimated to ≈0.4 M), the
inflation behaves as intended:

- the bulk of the surface remains a **near-isometric diffeomorphism** (≈97–98% of edges within 1.5× stretch),
  with the small residual tail concentrated at the inherent sliver defects;
- the **finer bends inflate** (area-weighted mass) and, with end-pull and warmed-up self-contact over a long
  relaxation, the **prominent hairpin folds unbend**, elongating the wrap along its axis by ≈25%.

![A real PHerc 1447 wrap at the start of inflation — the carved, decimated, capped genus-0 sheet, still bent and
folded (two viewpoints; colour = edge stretch, grey = throwaway caps).](../images/inflate-start.jpg)

![The same wrap late in the inflation — pressure has rounded the cross-sections, end-pull and self-contact have
opened the folds, and the wrap has unbent and elongated along its axis while remaining a diffeomorphism in the
bulk.](../images/inflate-end.jpg)

Known limitations at this stage: a handful of residual handles left by carving; the inherent sliver defects
(≈0.1–2% of edges) that would otherwise appear as a few bad lattice cells; and a late **necking** tendency from
axial tension, handled by stopping at the axial-extent peak. None of these are obstacles to the correspondence;
they are quality issues the conformance step is designed to absorb.

## II.5 Thermoforming to an ideal cylinder, and the lattice read-off

Inflation alone yields a **de-folded, injective tube**, but not yet a clean cylinder: the folds are opened and
the surface is injective, but the radius and straightness are not canonical, so a regular `(θ, z)` grid cannot
yet be laid on it uniformly. The fix is a **thermoforming** analogy in three phases — inflate, conform, read off —
now implemented end to end (the one remaining step is a hole in-fill, §II.5.2):

1. **Inflate (free).** Open the folds and reach an injective, de-folded tube while preserving the diffeomorphism
   — the method of §II.3. This phase need not produce a perfect cylinder; it need only reach a clean, injective
   state the mould can finish.
2. **Conform (thermoform onto a cylinder).** Re-fit a canonical straight cylinder to the de-folded tube at an
   **area-matched** radius (`R ≈ A_sheet / 2πL` — the radius the sheet's own area wraps with no net stretch; a
   larger cylinder cannot be filled by a fixed-area sheet and just tears it), capped into a capsule at the ends, then
   draw the tube onto it. The key is a **balloon → plastic** transition: during inflation the membrane is a stiff
   elastic balloon (it holds shape and de-folds), but at the mould boundary its edges are **loosened and allowed to
   creep plastically** (rest lengths flow toward current length), so the surface *flows* onto the wall instead of
   staying rigid and **pinching**. A one-sided containment force presses the sheet onto the wall and **Coulomb
   friction** on the wall — not a snap-to-wall pin, which teleports vertices and tears the surface — holds each
   vertex's tangential position so the parametrisation stays put. (The support strings and distributed axial stretch
   of §II.3 are turned **off** here: on the softened membrane they pull isolated points and re-introduce a pinch.) The
   bulk drapes onto the wall at low stretch while the diffeomorphism holds; it is the mould, not the pressure, that
   imposes the canonical geometry and makes the angular coordinate single-valued and uniform.
3. **Read off the lattice.** On the mould cylinder, cylindrical coordinates are uniform. We fit **one shared axis**
   for the whole stack (a single PCA frame — centre, axis, and a deterministic in-plane `(e₁, e₂)` — so `(θ, z)` is
   a *common* coordinate across all wraps, not a per-wrap one), assign each moulded vertex its `(θ, z)` and radial
   distance `r`, place the angular branch cut in the wrap's **largest angular gap** (its natural `φ`-seam), and lay
   a regular grid `u = R̄·θ`, `v = z` at the mesh's own edge length so the lattice cells match the sheet. For each
   grid node we find the moulded triangle it falls in and its barycentric weights, then apply those **same weights
   to the original deformed vertex positions** (via the preserved vertex identity) to obtain the deformed-space
   `X, Y, Z` at that node. The triangle lookup is **hole- and seam-respecting**: it is a Delaunay triangulation of
   the `(θ·R, z)` points with the hole/gap triangles (an edge ≫ the median) and the seam-spanning triangles
   dropped, so a node landing in a real hole or across the open seam returns no-data rather than a bridged value
   (a conformal/LSCM flatten was a dead end here — it crushes a long wrap's height into a sliver — so the read-off
   is this isometric cylinder unroll, not a parametrisation). The result is a `tifxyz` (plus a validity mask),
   invertible in both directions: grid → deformed (sampling) and deformed → grid (where a voxel lands on the sheet).

   Two read-off modes share this machinery. A **single wrap** unrolls onto its own cylinder → one `tifxyz` per
   winding level. A **whole-scroll spiral** reads all `N` concentric moulded cylinders at once: with `loops`
   windings per level-set, a continuous winding `Θ ∈ [0, (N−1)·loops]` sweeps the stack, and in the gap between
   cylinders `g` and `g+1` (fraction `t`) the surface is the **parametric blend**
   `(1−t)·M_g(θ, z) + t·M_{g+1}(θ, z)` of the two bracketing cylinders at matched `(θ, z)` — a blend between the
   ideal cylinders, never a nearest-face pick (which could grab the wrong sheet) — with the grid uniform in **arc
   length** along the winding × `z`. This yields ONE globally consistent lattice spanning every wrap, which the
   winding field's global `(θ, z)` consistency (Part I) is exactly what makes well-posed.

The diffeomorphism is precisely what makes step 3 well-posed. If the flattening folded or the layering
self-crossed, one grid cell would map to two patches of the deformed wrap and the back-map would be ambiguous;
injectivity guarantees one grid cell ↔ one sheet patch. The caps are dropped at read-off — only the real-sheet
vertices contribute — and because they were appended after the real vertices, nothing about the correspondence
is disturbed.

### II.5.1 Read-off cleanup (dropping the samples the diffeomorphism got wrong)

The mould is a diffeomorphism only in the bulk; a few regions solve badly — a patch the mould never seated on the
wall, or a fold the `(θ, z)` projection reconnects across — and these produce lattice cells whose value is
meaningless or spurious. Two geometric criteria, evaluated on the read-off triangulation, drop them before the
lattice is written. They **move no vertex** (the diffeomorphism is preserved); they only turn bad cells into
no-data:

- **Radial off-wall (per node).** Each moulded vertex has a radial distance `r` about the shared axis, and the
  fitted cylinder wall is `R̄`. A vertex whose `|r − R̄|` is a robust outlier (median + `radial_k`·MAD) never
  seated on the wall, so its read-off value is not trustworthy — drop it and its incident cells.
- **Spurious link / local diffeo-failure (per face).** A read-off triangle is spurious when it **bridges a fold**:
  two of its vertices are **close in the ideal `(θ, z)` space yet far apart in the deformed world**. Concretely, a
  grid-link whose deformed length exceeds its ideal length by more than a factor `stretch_ratio` is a spurious
  link, and any triangle that *uses* one is dropped — **surgically**, so only the fold-bridging faces go, not every
  node that merely touches one (dropping whole fold-boundary bands was tried and left the lattice full of holes).
  The deformed length is the worst over the read-off's own output frame **and** any further deformation frames
  supplied, so a link that only tears open once the surface is walked back through the diffeomorphism is caught
  too. This is precisely a local-isometry test: a good diffeomorphism keeps ideal-close neighbours close.

The cut is a deterministic robust threshold by default; an **isolation-forest** variant that scores the same
per-link feature (an unsupervised outlier split) is available. A final grid pass then removes any remaining
**torn** cells (adjacent nodes jumping far apart) and **orientation-flipped / self-crossing** cells, keeping the
largest valid region. On a PHerc 1447 wrap these take the lattice from visibly spurious to clean, dropping a few
percent of nodes (off-wall) plus the fold-bridging faces while keeping ≈ 90 % grid coverage.

### II.5.2 Filling the cleaned holes (in-paint — the remaining step)

The cleanup, the carved handles and the inherent sliver defects all leave **small interior holes** in the lattice
(no-data cells surrounded by valid sheet). The last read-off step fills them with an **in-paint** on the
`(row, col)` grid: take each interior no-data component — components touching the grid border are the real
boundary (the sheet's edge and end mouths) and are **left alone**, so we never invent geometry past the sheet —
hold its ring of valid neighbours fixed, and solve the hole's `X, Y, Z` from a smooth, metric-preserving fill (a
nearest-valid EDT seed relaxed toward unit grid-edge length and straight grid-lines — flatboi's hole in-paint, not
its SLIM/Dirichlet flatten). Because the read-off has already removed the *bad* interpolations, the in-paint
replaces them with *smooth, geometry-consistent* ones rather than papering over spurious values. The fill is
robust (interior-only; any cell that comes out non-finite or outside the data bbox is left no-data) and the
cleaned lattice is **always written first**, so the in-paint — a vanity polish — is a separate `<name>_inpaint`
output that can never lose the real result and can be re-run on its own if it ever fails. It belongs in the
read-off, after the cleanup and before the lattice is written, so every consumer gets a hole-free lattice from the
same code.

**Whole-scroll.** The same per-wrap machinery is applied to every winding level `k` and the concentric moulded
cylinders are read off together (§II.5 mode 2) into one spiral lattice; the winding field's global consistency
(Part I) is what guarantees that the per-wrap lattices share one coordinate system. **Remaining mould-side
defects** (orthogonal to the read-off): the **caps crossing** on the wall (soft fan caps have no friction/set hold
and slip through the self-contact test — §II.3.4), and a sliver-free remesh on the cylinder.

## II.6 Summary of the data flow (Part II)

winding field `θ` → **marching cubes** at `θ = k` → single-wrap surface mesh → **handle removal** to genus 0
(carve the self-contact necks) + **topology-preserving decimation** → **close holes** (per-hole caps) →
**diffeomorphic inflation** (area-weighted pressure and mass; soft fan caps; distributed axial stretch; warmed-up
self-contact; strain-limited; run to the axial-extent peak) → **conformance mould** onto the area-matched
cylinder(s) → **lattice read-off** (per-wrap cylinder unroll or whole-scroll spiral; hole/seam-respecting
barycentric back-map by vertex identity) → **read-off cleanup** (drop off-wall nodes + fold-bridging faces +
torn/flipped cells) → **in-paint** the interior holes → **`tifxyz`** (the flattened wrap in deformed-space
coordinates).

The whole of Part II is driven end to end by one command (`hercunwrap thermoform`): extract + repair + inflate +
mould + read off + clean + in-paint, `N` winding levels at once into one whole-scroll spiral lattice, built and
validated on real PHerc 1447 wraps (the bulk drapes onto the area-matched cylinder at low stretch, the
diffeomorphism preserved; the spurious samples dropped, the interior holes filled). The read-off writes the cleaned
lattice and a hole-filled `<name>_inpaint` beside it, so nothing downstream depends on the vanity fill succeeding.
The remaining mould-side polish (caps crossing on the wall; a sliver-free cylinder remesh) is orthogonal to the
read-off, which is complete.
