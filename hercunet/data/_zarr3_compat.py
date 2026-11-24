"""zarr 3 store compatibility for the anon public OME-Zarr v2 read path.

The public scroll buckets (and the user's temp buckets) grant ``GetObject`` but **not** ``ListBucket``,
so S3 returns **403 Forbidden** — not 404 — for a key that does not exist. zarr 2's ``FSStore`` treated a
403/404 on a key as "absent" (``KeyError``), so opening a v2 array whose optional ``.zattrs`` (or the v3
``zarr.json`` / ``.zmetadata`` zarr probes for) is missing just worked. zarr 3's fsspec stores instead let
the underlying ``aiohttp``/``s3fs`` error propagate (``ClientResponseError(403)`` / ``PermissionError``),
so ``zarr.open(url, zarr_format=2)`` on such a store raises 403 on the missing ``.zattrs`` before it ever
reads a chunk.

Fix: register ``fsspec`` filesystem subclasses for ``http(s)`` and ``s3`` that map a 403/404 on a missing
object to :class:`FileNotFoundError`. zarr 3 treats ``FileNotFoundError`` as "key absent" (empty attrs, no
``zarr.json``), and — importantly — the data layer's own missing-chunk handling
(:func:`hercunet.data.zarr_reader._is_missing_chunk`) already counts ``FileNotFoundError`` as an air chunk,
so zero-fill behaviour for region-restricted pyramids is preserved. Idempotent; call
:func:`ensure_registered` before opening a remote store.
"""
from __future__ import annotations

import fsspec

_registered = False


def _is_missing(e: BaseException) -> bool:
    if isinstance(e, PermissionError):
        return True
    st = getattr(e, "status", None) or getattr(getattr(e, "response", None), "status", None)
    if st in (403, 404):
        return True
    s = str(e)
    return any(t in s for t in ("403", "404", "Forbidden", "Not Found", "NoSuchKey"))


def ensure_registered() -> None:
    """Register 403/404-tolerant http(s)/s3 fsspec filesystems (once per process)."""
    global _registered
    if _registered:
        return

    from fsspec.implementations.http import HTTPFileSystem

    class _TolHTTP(HTTPFileSystem):
        async def _cat_file(self, *a, **k):
            try:
                return await super()._cat_file(*a, **k)
            except FileNotFoundError:
                raise
            except Exception as e:  # noqa: BLE001 — map "missing key" 403/404 to absent
                if _is_missing(e):
                    raise FileNotFoundError(a[0] if a else "") from e
                raise

        async def _info(self, *a, **k):
            try:
                return await super()._info(*a, **k)
            except FileNotFoundError:
                raise
            except Exception as e:  # noqa: BLE001
                if _is_missing(e):
                    raise FileNotFoundError(a[0] if a else "") from e
                raise

    fsspec.register_implementation("http", _TolHTTP, clobber=True)
    fsspec.register_implementation("https", _TolHTTP, clobber=True)

    try:
        import s3fs

        class _TolS3(s3fs.S3FileSystem):
            async def _cat_file(self, *a, **k):
                try:
                    return await super()._cat_file(*a, **k)
                except FileNotFoundError:
                    raise
                except Exception as e:  # noqa: BLE001 — anon 403 on a missing key == absent
                    if _is_missing(e):
                        raise FileNotFoundError(a[0] if a else "") from e
                    raise

            async def _info(self, *a, **k):
                try:
                    return await super()._info(*a, **k)
                except FileNotFoundError:
                    raise
                except Exception as e:  # noqa: BLE001
                    if _is_missing(e):
                        raise FileNotFoundError(a[0] if a else "") from e
                    raise

        fsspec.register_implementation("s3", _TolS3, clobber=True)
        fsspec.register_implementation("s3a", _TolS3, clobber=True)
    except Exception:  # noqa: BLE001 — s3fs optional; http path still fixed
        pass

    _registered = True
