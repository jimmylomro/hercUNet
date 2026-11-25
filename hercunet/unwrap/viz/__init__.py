"""Showcase rendering for the hercunwrap pipeline.

Reusable, GPU-free software rendering of the winding field and the thermoformed
meshes, for method-showcase videos. See `render.py` for the reusable renderer
(orthographic turntable camera + painter's/z-buffer point splatter) and
`showcase.py` for the composed scenes (e.g. the field turntable-reveal intro).
"""
from .render import (
    OrthoTurntable,
    PointCloud,
    SoftwareSplatRenderer,
    colorize,
)

__all__ = [
    "OrthoTurntable",
    "PointCloud",
    "SoftwareSplatRenderer",
    "colorize",
]
