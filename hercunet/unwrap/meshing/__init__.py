"""Clean meshing restart for the winding (phi) field.

Rebuilt from first principles after the dual-contouring/QEF path proved broken (NaN-poisoned boundaries,
fragmented components, non-manifold pinches). Approach here: standard marching cubes on the scalar winding
field with an explicit support mask — the community-standard, watertight, deduplicated extractor — then
established remeshing / parametrisation tools, validated stage by stage.

Inputs to extract a sheet at level k (see contour step):
  - theta_cart : scalar winding field on a regular Cartesian grid (Z,Y,X)
  - valid      : boolean support mask (voxel inside the scroll)
  - level      : the isovalue k

The field is produced by the (separate, private) winding-field solver and handed to this package; nothing
here solves a field. A third-party field works too, once run through the same support masking.
"""
