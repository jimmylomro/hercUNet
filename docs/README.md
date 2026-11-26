# HercUNet — installation & usage

The entry point for **running** HercUNet: requirements, install, the CLI, and pointers to the per-part
guides. Deep detail lives in the specific guides — e.g. [herculabels.md](herculabels.md) for stage-1 label
generation and the viewer; the research **methodology** is under
[`../submission/writeup/`](../submission/writeup/). Project overview: the [project README](../README.md).

> ⚠️ **Compute warning — stage-1 label generation is heavy.** Generating one window is **very RAM-hungry
> (often > 20 GB)** and slow: on a laptop (Intel i9, 32 GB RAM, 8 GB RTX 4060 GPU) **a single window takes
> ~4–5 minutes**. Because of this, the recommended workflow is to **build corpora non-interactively**
> (`create --count …`, or `--coords-file` for a known set — headless) and then **`edit` only the windows you
> want to correct**. The interactive viewer runs the *full* pipeline per window, so it is for spot-checking
> and correction, **not** bulk generation.

## Requirements

- **Linux**, **Python ≥ 3.9** — the package's real minimum (the code is 3.9-compatible). The shipped
  `Pipfile` pins **3.12** as the dev interpreter, so `pipenv install` wants a 3.12 Python; plain `pip install`
  works on any ≥ 3.9.
- **[pipenv](https://pipenv.pypa.io)** — the repo ships a `Pipfile`; run everything through it (`pipenv run …`).
- **An NVIDIA GPU + CUDA** for the heavy compute — stage-1 label generation, stage-2 refiner **training**, and
  inference. The data layer, the CLI, and reading/merging/exporting corpora work **CPU-only**; anything that
  actually looks at voxels wants the GPU — see [GPU / CUDA](#gpu--cuda).

## Install

The repo holds **three products** over a shared data layer, each installed as an opt-in extra. The **core** install
is deliberately lean — the streaming data layer only (numpy/zarr/fsspec/s3fs; no torch) — so the reader, or a
downstream that already has its own torch, pulls nothing heavy.

```bash
git clone https://github.com/jimmylomro/hercUNet.git
cd hercUNet
pip install .                      # core: the streaming data layer only
pip install ".[herculabels]"       # HercuLabels: stage-1 label generation + the Qt editor
pip install ".[hercuvit]"          # HercuViT: Dinovol sheet segmentation
pip install ".[train]" ".[infer]"  # HercUNet: the nnU-Net refiner (training + inference)
pip install ".[hercunwrap]"        # HercUnwrap: spiral meshing & thermoforming (consumes a winding field)
pip install ".[full]"              # everything
```

Add `-e` for an editable install when editing the code; `pipenv install` works too (the `Pipfile` pins Python
3.12). After install the console scripts are **`herculabels …`** (stage 1), **`hercunet …`** (train/infer, stages
2–3), **`hercuvit …`**, and **`hercunwrap …`** (spiral meshing & thermoforming). Stages 2–3, HercuViT training,
and the HercUnwrap inflation/mould need an **NVIDIA GPU**.

> **Note — reuse an existing CUDA `torch`.** The heavy extras pull a default `torch` wheel. If your machine already
> has a working CUDA `torch` you want to keep (common on GPU pods, or a curated local env), install into a venv
> created with `--system-site-packages` so it is inherited rather than re-downloaded — this also sidesteps a
> PEP-668 "externally managed" system `pip`:
> ```bash
> python3 -m venv --system-site-packages .venv && .venv/bin/pip install ".[train]"
> ```

See **[training.md](training.md)** for the stage-2 walk-through and **[herculabels.md](herculabels.md)** for stage 1.

### Extras

| Extra | Adds | For |
|---|---|---|
| _(none)_ | numpy, zarr, fsspec, aiohttp, requests, s3fs | the streaming **data layer** — just the reader |
| `herculabels` | torch, scipy, scikit-learn, hdbscan, matplotlib, numba, blosc2, tifffile, Pillow, cc3d, huggingface_hub, pyyaml, + PySide6/pyqtgraph/PyOpenGL | **HercuLabels** — stage-1 label generation + the Qt editor (`herculabels …`) |
| `hercuvit` | torch, timm, einops, scipy, matplotlib, tifffile, numba, blosc2, zarr, huggingface_hub, pyyaml | **HercuViT** — Dinovol sheet segmentation (`hercuvit …`) — CUDA GPU for training |
| `train` | nnunetv2==2.8.1 + torch, scipy, tifffile, huggingface_hub, acvl-utils, cc3d, numba, blosc2, pyyaml | **HercUNet** stage-2 refiner training (`hercunet train …`) — CUDA GPU |
| `infer` | nnunetv2==2.8.1 + torch, scipy, numba, huggingface_hub, s5cmd | **HercUNet** stage-3 full-volume inference (`hercunet infer …`) — CUDA GPU |
| `hercunwrap` | torch, scipy, scikit-image, tifffile, libigl, pymeshlab, pyvista, matplotlib, trimesh, imageio, av | **HercUnwrap** — spiral meshing & thermoforming of a winding field (`hercunwrap …`) — CUDA GPU for inflation/mould |
| `accel` | obstore | a faster native (non-boto) S3 reader |
| `full` | herculabels + hercuvit + train + infer + accel | everything |
| `dev` | pytest | the test suite |

## GPU / CUDA

The compute-heavy stages need a **CUDA GPU**: stage-1 label generation (refused on CPU by default — `--no-gpu`
exists only for slow CPU testing), stage-2 refiner **training**, and inference. Everything else — the data
layer, the CLI, reading/merging/exporting corpora — runs without a GPU. The `torch` guidance below applies to
all of them.

`torch>=2.0` is left **unpinned** in `pyproject.toml` on purpose, so it works with whatever PyTorch / CUDA
build you install — the CUDA version is chosen by *which wheel* you install, not by a version number:

- **Default.** `pipenv install` pulls the default PyPI `torch` wheel, which bundles a **CUDA 12.x** runtime.
  You only need a reasonably recent NVIDIA driver (CUDA-12-capable — Linux driver ≳ 525); the wheel ships
  its own CUDA runtime, so nothing CUDA-related has to be installed system-wide.

- **A different CUDA build** (older CUDA 11.8, a specific 12.x, a future CUDA 13, or CPU-only): install the
  matching `torch` wheel from the PyTorch index **first**, then install the package:

  ```bash
  # pick the tag that matches your driver from https://pytorch.org/get-started/locally/
  pipenv run pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA 12.4
  pipenv run pip install torch --index-url https://download.pytorch.org/whl/cu118   # CUDA 11.8
  pipenv run pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU only
  pipenv install
  ```

  The `cuNNN` tag is the CUDA version (`cu118`, `cu121`, `cu124`, `cu128`, …); when PyTorch publishes
  CUDA-13 wheels, use their `cu13x` tag. The live matrix is at <https://pytorch.org/get-started/locally/>.

- **Pinning a build in the repo (reproducible env).** Because CUDA is selected by the index and not by a
  version spec, you do **not** edit `torch>=2.0` in `pyproject.toml`. Instead add the PyTorch index as a
  source in the **`Pipfile`** and require `torch` from it:

  ```toml
  [[source]]
  name = "pytorch"
  url = "https://download.pytorch.org/whl/cu124"     # ← change the cuNNN tag here (e.g. cu118, cu128, cu130)
  verify_ssl = true

  [packages]
  torch = { version = ">=2.0", index = "pytorch" }
  hercunet = { editable = true, path = "." }
  ```

  then `pipenv lock && pipenv install`.

Verify the install:

```bash
pipenv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## CLI

Everything is one `hercunet` console script. Run `pipenv run hercunet --help`, or
`pipenv run hercunet <group> <command> --help` for any subcommand.

### Stage 1 — labels (`herculabels …`)

Build, edit, combine, and export `.herculabels` pseudo-label corpora:

| Command | Purpose |
|---|---|
| `create <corpus.herculabels> …` | generate a new corpus — `--interactive` (viewer grind) or headless (`--count N`, or `--coords-file FILE` for an exact set) |
| `edit <corpus.herculabels>` | re-open a corpus in the viewer to correct its windows in place |
| `merge <out.herculabels> <in…>` | union several corpora into a new one |
| `export <corpus.herculabels> <train_out>` | derive the training corpus (base + augmentations; `--no-augment` for base only) |
| `m7-mine <m7_corpus> …` | pre-extract an m7 pseudo-label corpus from compressed regions (the rehearsal signal; consumed by `train export-labels --m7-corpus`) |

The full flag list, the interactive grinding viewer (navigation, overlays, split/merge/delete, undo,
save + next), the outputs, and the `.herculabels` container format are in **[herculabels.md](herculabels.md)**.

### Stage 2 — training (`hercunet train …`)

Train the iterative refiner over a pinned, unmodified `nnunetv2==2.8.1` (no fork, no clone, no
trainer copy-paste; all in-process, no subprocess). The chain is separate, resumable steps:

| Command | Purpose |
|---|---|
| `export-labels … [--m7-corpus M7]` | our gate-passing corpus → nnU-Net cases (CT + K candidate/prev crests + owners, uncleaned); copies a pre-mined m7 corpus in |
| `preprocess --dataset NNN …` | fingerprint → transplant m7's ResEncUNetL plans → patch to 1+K channels → preprocess |
| `export-owner --dataset NNN` | write the per-sheet owner-id MALIS sidecars |
| `fit --dataset NNN …` | train the refiner by direct instantiation (single-GPU or DDP) |
| `chain …` | run all of the above in order — resumable with `--from` / `--until` / `--skip` |

Needs the `train` extra and the nnU-Net env roots. Full details, flags, and the design (why there is
no copy-paste) are in **[training.md](training.md)**.

### Stage 3 — inference (`hercunet infer …`)

Run the trained refiner over a whole scroll (or a sub-cube) as iterative Jacobi passes and write a per-pass
surface-probability OME-Zarr. The network is built stock from `plans.json` and loaded from `network_weights`, so
inference needs only the pinned `nnunetv2==2.8.1` (the `infer` extra), not the training code:

| Command | Purpose |
|---|---|
| `single-instance …` | one box — fans across its local GPUs automatically (one worker per GPU); you run one command |
| `multi-instance …` | many pods — run the same command per pod over a shared network volume, `--leader` on one |

The model is public on Hugging Face: `--model-hf jimmylomro/hercunet-v0` (no token), or `--model <folder>` for a
local run. Defaults reproduce HercUNet v0 (overlap 0.25, 4 passes, final pass = deliverable).

**Simplest run** — nothing local, no S3 (pulls the model from HF, streams a ~5 mm PHerc1447 window, writes the
result beside you):

```bash
hercunet infer single-instance --model-hf jimmylomro/hercunet-v0 PHerc1447 \
  --region 10889:11401,2848:3360,3915:4427 --out ./infer-demo --passes 3
# -> ./infer-demo_pass2.zarr  (open in VC3D). Uses every visible GPU; add --keep-buffers to compare passes.
# SOURCE is positional: a scroll id, or an s3://|https://|file:// .zarr URL (add --pre-sync-source to localise an s3 run).
```

Full walk-through, the smoke-test recipe, and all flags are in **[infer.md](infer.md)**.

### HercUnwrap — spiral meshing & thermoforming (`hercunwrap …`)

A separate downstream track: unroll a scroll **winding field** into a flattened `tifxyz` by *thermoforming*
(marching-cubes a wrap → balloon-inflate → cylinder-mould → read-off). The field is the **input** — the solver
that produces it is a separate, private component — so you either supply your own field or bring a third-party one
in with `import-field` + `mask`.

| Command | Purpose |
|---|---|
| `import-field … [--l0-voxel-um F]` | a third-party winding-field zarr → our thermoform npz, registered to the scan's L0 |
| `mask … [--no-axial-crop]` | confine a dense field to the papyrus body with any material volume (sheet preds **or** raw CT) |
| `thermoform … --levels … [--spiral W]` | the full pipeline: extract level-sets → co-inflate + co-mould → whole-scroll spiral `tifxyz` |
| `mesh` / `inflate` / `mould` | the stages as separate commands, to iterate on one without re-running the rest |
| `vc3d-zarr … --ref-scan …` | encode a field npz as a VC3D **volume overlay** to eyeball coordinates / masking first |

Needs the **`hercunwrap`** extra and a CUDA GPU (inflation/mould). Full usage — including a **coordinate /
resolution primer** for bringing in any field and the crucial **`--levels` / `--spiral`** relationship — is in
**[hercunwrap.md](hercunwrap.md)**.

## Library — the data layer

Voxels are read through a streaming multiscale OME-Zarr **data layer** (backends, chunk-aligned parallel
reads, an on-disk cache, prefetch, material tiling), configured via `HERCUNET_*` env vars / `Config`. See
**[data-layer.md](data-layer.md)** for the API.

## Guides

| Document | Covers | Status |
|---|---|---|
| **[data-layer.md](data-layer.md)** | The streaming data layer — backends, `ZarrSegment`, chunk-aligned parallel reads, the on-disk cache, prefetch (`iter_windows` / `VolumePrefetcher`), material tiling, configuration, performance notes. | ✅ available |
| **[herculabels.md](herculabels.md)** | **Stage 1 usage** — the `create` / `edit` / `merge` / `export` CLI over `.herculabels` corpora, the interactive grinding viewer, and the corpus + export outputs (incl. the `meta.json` manifest). | ✅ available |
| **[training.md](training.md)** | **Stage 2 training** — the `hercunet train` chain (export → build → preprocess → export-owner → fit) over pinned `nnunetv2==2.8.1`, direct-instantiation launch (no copy-paste), DDP, and the design. | ✅ available |
| **[infer.md](infer.md)** | **Stage 3 inference** — the `hercunet infer` single-instance (local multi-GPU) / multi-instance (pods) commands, iterative Jacobi refinement with the Gaussian blend, OME-Zarr output, and the small-cube smoke test. | ✅ available |
| **[hercuvit.md](hercuvit.md)** | **HercuViT** — the frozen-encoder sheet instance-segmenter: the `hercuvit infer` CLI, per-window sheet-mesh fit, and the compact `.asv` sheet store. | ✅ available |
| **[stitcher.md](stitcher.md)** | **Cross-window stitcher** — `hercuvit infer --store-embeddings`, `hercuvit labels create` (self-supervised samples), `hercuvit stitcher train`, and `hercuvit stitcher infer` (writes the signed `affinities` edge table into the `.asv`); consumed by VC3D's affinity colouring + auto-stitch. | ✅ available |
| **[hercunwrap.md](hercunwrap.md)** | **HercUnwrap** — spiral meshing & thermoforming: the `hercunwrap` CLI (`import-field` / `mask` / `mesh` / `inflate` / `mould` / `thermoform` / `vc3d-zarr`), a coordinate/resolution primer for bringing in any field, the `--levels`/`--spiral` relationship, the masking quirks, and VC3D ingest. The field **solver** is private and not included. | ✅ available |

The **methodology** for stage 1 (how the labels are derived — meshlets, slab, contrastive embedding,
probeom, medial fit, confidence, and the ablation validating it) is the research write-up
[`../submission/writeup/herculabels.md`](../submission/writeup/herculabels.md), with the published-corpus
provenance in [`../submission/writeup/corpus.md`](../submission/writeup/corpus.md).

## Reading order

1. **This page** — install, GPU/CUDA, and the CLI.
2. **[data-layer.md](data-layer.md)** — everything reads voxels through it.
3. **[herculabels.md](herculabels.md)** — running stage 1 and the viewer.
4. **[training.md](training.md)** — stage 2, training the refiner (`hercunet train`).
5. **[infer.md](infer.md)** — stage 3, full-volume inference (`hercunet infer`).

HercuViT is a parallel track (frozen-encoder sheet segmentation, not the `hercunet` refiner):

6. **[hercuvit.md](hercuvit.md)** — segment a volume into per-window sheet meshes (`hercuvit infer`) + the `.asv` store.
7. **[stitcher.md](stitcher.md)** — assemble those per-window sheets across windows (`hercuvit labels create` → `stitcher train` → `stitcher infer`), and the affinities `.asv` table.

HercUnwrap is a separate downstream track (unrolling a winding field into a flat sheet, not sheet detection):

8. **[hercunwrap.md](hercunwrap.md)** — thermoform a winding field into a flat `tifxyz` (`import-field` → `mask` → `thermoform`), and encode a field as a VC3D overlay (`vc3d-zarr`). The field solver is private and not included.
