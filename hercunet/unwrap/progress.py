"""Continuous-but-not-spammy progress logging for the unwrap stages.

One stage banner, then a rate-limited progress line every ``--log-every`` seconds (never per-item), and a
start/done pair for transfers with a size/throughput summary. All output goes through the stdlib ``logging``
root with a single handler so it interleaves cleanly with the rest of hercunet.
"""

from __future__ import annotations

import logging
import os
import sys
import time

_LOGGER = "hercunet.unwrap"
_CONFIGURED = False


def configure_logging(verbose: bool = False, quiet: bool = False) -> logging.Logger:
    """Install one stdout handler on the unwrap logger (idempotent). Default level is INFO."""
    global _CONFIGURED
    log = logging.getLogger(_LOGGER)
    if not _CONFIGURED:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
        log.propagate = False
        _CONFIGURED = True
    log.setLevel(logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO))
    return log


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER)


def human_time(seconds: float) -> str:
    """Human-readable duration — the ONE formatter used for every elapsed and every ETA in the whole run,
    so the log reads consistently (e.g. ``45s``, ``6m``, ``1h12m``). Never raw seconds for an ETA."""
    seconds = int(max(0, round(seconds)))
    if seconds < 90:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


# Back-compat alias (internal).
_fmt_eta = human_time


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TB"


class Progress:
    """Rate-limited progress reporter for one stage.

    Usage::

        with Progress("inflate", total=Zr, log_every=20) as pr:
            for i in range(Zr):
                ...
                pr.update()           # advances the counter; prints at most every log_every seconds

    The banner is printed on enter; a final summary line on exit. ``update(n)`` advances by ``n`` (default 1)
    and prints ``done/total (elapsed, rate, ETA)`` only if ``log_every`` seconds have passed since the last line.
    """

    def __init__(self, stage: str, total: int | None = None, *, log_every: float = 20.0,
                 banner: str | None = None, unit: str = "it", log: logging.Logger | None = None):
        self.stage = stage
        self.total = int(total) if total else None
        self.log_every = float(log_every)
        self.unit = unit
        self.banner = banner
        self.log = log or get_logger()
        self.done = 0
        self._t0 = 0.0
        self._last = 0.0

    def __enter__(self) -> "Progress":
        self._t0 = self._last = time.time()
        msg = f"[{self.stage}]"
        if self.banner:
            msg += f" {self.banner}"
        elif self.total:
            msg += f" {self.total} {self.unit}"
        self.log.info(msg)
        return self

    def update(self, n: int = 1, *, force: bool = False) -> None:
        self.done += n
        now = time.time()
        if not force and (now - self._last) < self.log_every:
            return
        self._last = now
        el = now - self._t0
        rate = self.done / el if el > 0 else 0.0
        # ONE fixed field order across every stage: [stage] count · rate · elapsed · ETA
        count = f"{self.done}/{self.total}" if self.total else f"{self.done}"
        line = f"[{self.stage}] {count} · {rate:.2f} {self.unit}/s · elapsed {human_time(el)}"
        if self.total and rate > 0:
            line += f" · ETA {human_time((self.total - self.done) / rate)}"
        self.log.info(line)

    def message(self, text: str) -> None:
        """Emit an unthrottled sub-stage line (e.g. 'reverted 128/1592')."""
        self.log.info(f"  {text}")

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            return
        el = time.time() - self._t0
        self.log.info(f"[{self.stage}] done · elapsed {human_time(el)}")


def log_transfer_start(what: str, *, nbytes: float | None = None, nobj: int | None = None,
                       verb: str = "upload", log: logging.Logger | None = None) -> float:
    """One start line for an S3/file transfer; returns the start time for :func:`log_transfer_done`."""
    log = log or get_logger()
    detail = []
    if nbytes is not None:
        detail.append(f"~{human_bytes(nbytes)}")
    if nobj is not None:
        detail.append(f"{nobj} obj")
    tail = f" {' / '.join(detail)}" if detail else ""
    log.info(f"[{verb}] {what}{tail} …")
    return time.time()


def log_transfer_done(what: str, t0: float, *, nbytes: float | None = None, verb: str = "upload",
                      log: logging.Logger | None = None) -> None:
    """One done line with elapsed and throughput (never per-object)."""
    log = log or get_logger()
    el = max(1e-6, time.time() - t0)
    rate = f" · {human_bytes(nbytes / el)}/s" if nbytes else ""
    log.info(f"[{verb}] {what} done · elapsed {human_time(el)}{rate}")


class ByteProgress:
    """Rate-limited byte-transfer progress with a human ETA — used by large downloads.

    Thread-safe ``add(n)`` accumulates bytes transferred (several range workers call it concurrently); it prints
    at most every ``log_every`` seconds, in the same ``[stage] done/total · rate · elapsed · ETA`` field order.
    """

    def __init__(self, stage: str, total: int | None = None, *, log_every: float = 5.0,
                 log: logging.Logger | None = None):
        import threading
        self.stage = stage
        self.total = int(total) if total else None
        self.log_every = float(log_every)
        self.log = log or get_logger()
        self.done = 0
        self._t0 = self._last = 0.0
        self._lock = threading.Lock()

    def __enter__(self) -> "ByteProgress":
        self._t0 = self._last = time.time()
        tot = f" {human_bytes(self.total)}" if self.total else ""
        self.log.info(f"[{self.stage}]{tot} …")
        return self

    def add(self, n: int) -> None:
        with self._lock:
            self.done += n
            now = time.time()
            if (now - self._last) < self.log_every:
                return
            self._last = now
            el = now - self._t0
            rate = self.done / el if el > 0 else 0.0
            count = f"{human_bytes(self.done)}/{human_bytes(self.total)}" if self.total else human_bytes(self.done)
            line = f"[{self.stage}] {count} · {human_bytes(rate)}/s · elapsed {human_time(el)}"
            if self.total and rate > 0:
                line += f" · ETA {human_time((self.total - self.done) / rate)}"
            self.log.info(line)

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            return
        el = max(1e-6, time.time() - self._t0)
        rate = human_bytes(self.done / el)
        self.log.info(f"[{self.stage}] done · {human_bytes(self.done)} · elapsed {human_time(el)} · {rate}/s")


def encode_frames_mp4(frames_dir, out_path, *, fps=24, crf=18, pattern="f*.png", preset=None, log=print):
    """Encode a directory of PNG frames to an H.264 mp4 with **PyAV** — the native libav* bindings, encoding
    **in-process** (no ffmpeg binary, no subprocess, no PATH dependency). Frames are the ``pattern`` PNGs in
    ``frames_dir``, in sorted order.

    **Non-fatal by design.** The rendered video is a vanity artifact; the real deliverables are the meshes and
    the tifxyz. Missing frames, a missing/broken PyAV, or an encode error log a warning and return ``False``
    instead of raising, so a video failure can never abort the pipeline. Returns ``True`` on success."""
    import glob
    frames = sorted(glob.glob(os.path.join(frames_dir, pattern)))
    if not frames:
        log(f"[video] no frames in {frames_dir}; skipping the video")
        return False
    try:
        import numpy as np
        import av
        import imageio.v2 as imageio
        h, w = imageio.imread(frames[0]).shape[:2]
        w -= w % 2; h -= h % 2                                   # H.264 yuv420p requires even dimensions
        container = av.open(out_path, mode="w")
        try:
            stream = container.add_stream("libx264", rate=int(round(fps)))
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            stream.options = {"crf": str(crf), **({"preset": preset} if preset else {})}
            for fp in frames:
                arr = np.ascontiguousarray(imageio.imread(fp)[:h, :w, :3])
                for pkt in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                    container.mux(pkt)
            for pkt in stream.encode():                          # flush the encoder
                container.mux(pkt)
        finally:
            container.close()
        return True
    except Exception as e:                                       # never let the vanity video kill the run
        log(f"[video] PyAV encode failed ({type(e).__name__}: {e}); skipping the video (meshes/tifxyz unaffected)")
        return False
