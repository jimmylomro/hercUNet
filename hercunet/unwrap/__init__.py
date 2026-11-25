"""hercunwrap — spiral meshing & thermoforming of a scroll winding field.

Turns a **winding (phi) field** for a carbonised Herculaneum scroll into flattened VC3D ``tifxyz``
segments by *thermoforming*: marching-cubes the integer level-sets of the field into single-wrap
meshes, balloon-inflate and mould each wrap onto concentric cylinders, then read the whole scroll off
as one spiral. See ``docs/hercunwrap.md`` for usage.

INPUT: a winding-field solve ``.npz`` (``theta_cart`` = float Cartesian winding volume, NaN outside the
scroll; ``level`` = its pyramid level; ``z0_l0`` = z origin). The field is the *input* to this package —
any monotone-outward winding field works, including a third-party one run through our support masking.

NOT INCLUDED HERE: the winding-field *solver* (how the field itself is produced) is a separate, private
component and is deliberately not part of this release. This package consumes a field; it does not solve one.

The submodules avoid importing heavy packages (numpy/torch) at import time where practical, so the CLI can
apply the ``--threads`` caps (``caps.apply_caps``) BEFORE those imports take effect.
"""
