"""Thread caps for the many-core cloud box — applied from ``--threads``, never from the environment.

On a big-core container three things each spawn ~ncores threads and turn a zarr-heavy GPU stage into a
futex/syscall storm that pins one core at 99 % kernel time and starves the GPU:

* ``blosc`` spawns ~ncores decode threads *per chunk*;
* OpenMP / OpenBLAS / MKL default their intra-op pools to ncores;
* ``torch`` defaults its intra-op pool to ncores.

The fix is to cap all of them to a small number. BLAS reads ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` /
``MKL_NUM_THREADS`` only at import, so :func:`apply_caps` must run *before* numpy/torch are imported heavily —
the ``unwrap`` CLI entry calls it first thing, with the ``--threads`` value. This is the one place the port
writes ``os.environ`` (see the porting plan §4/§11): the user passes ``--threads``, never exports anything;
the env writes are an internal implementation detail required because BLAS reads them at import.
"""

from __future__ import annotations

import os

# Set once; a second call with a different value warns rather than silently lying (BLAS already read the env).
_APPLIED: int | None = None


def apply_caps(threads: int) -> int:
    """Cap BLAS/OMP/MKL (via env, read at their import), blosc, and torch intra-op pools to ``threads``.

    Returns the applied value. Idempotent: calling it again with the same value is a no-op; a different value
    after numpy/torch/BLAS have imported cannot fully take effect (BLAS caps are import-time), so it warns.
    """
    global _APPLIED
    n = max(1, int(threads))
    if _APPLIED is not None:
        if _APPLIED != n:
            import sys
            print(f"hercunet unwrap: --threads already applied as {_APPLIED}; ignoring later {n} "
                  f"(BLAS thread caps are read at import and cannot change afterwards)",
                  file=sys.stderr, flush=True)
        return _APPLIED

    s = str(n)
    # setdefault, not overwrite: if the operator *did* export one of these (e.g. a cluster launcher), honour it.
    os.environ.setdefault("OMP_NUM_THREADS", s)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", s)
    os.environ.setdefault("MKL_NUM_THREADS", s)
    # expandable segments reduce fragmentation on the big z-slab GPU stages; harmless if torch is CPU-only.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    try:
        import numcodecs.blosc as _blosc
        _blosc.use_threads = False
        _blosc.set_nthreads(1)
    except Exception:
        pass

    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass

    _APPLIED = n
    return n
