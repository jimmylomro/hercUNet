"""Co-inflation helpers that need no GPU: the inter-mesh spring distance cap (incomplete-field fix) and the
memory-aware render-worker planner (the OOM fix)."""
import numpy as np


def test_inter_max_n_drops_cross_region_springs():
    """A sandwiched wrap whose neighbour is LOCALLY ABSENT must not tether to the neighbour's distant molecules.
    mesh0 is a patch over x in [0,1]; mesh1 (middle, sandwiched) spans [0,3]; mesh2 spans [0,3]. Without the cap the
    middle's x>1 samples spring to mesh0's far end (x~1); with the cap those are dropped."""
    from hercunet.unwrap.meshing.inflate_multi import build_inter_edges
    pts, mv = [], []
    for m, (a, b) in enumerate([(0, 1), (0, 3), (0, 3)]):
        xs = np.linspace(a, b, 60)
        pts.append(np.stack([xs, np.full_like(xs, 0.05 * m), np.zeros_like(xs)], 1)); mv.append(np.full(len(xs), m))
    Xn = np.vstack(pts); mesh_v = np.concatenate(mv); sheet_v = np.ones(len(Xn), bool)
    off = build_inter_edges(Xn, mesh_v, sheet_v, inter_frac=1.0, seed=0, inter_max_n=None, log=lambda *_: None)
    on = build_inter_edges(Xn, mesh_v, sheet_v, inter_frac=1.0, seed=0, inter_max_n=0.15, inter_max_um=1000,
                           log=lambda *_: None)

    def maxlen(E):
        return float(np.linalg.norm(Xn[E[:, 0]] - Xn[E[:, 1]], axis=1).max())
    assert maxlen(off) > 1.0                        # uncapped: long cross-region springs (mesh1 x~3 -> mesh0 x~1)
    assert maxlen(on) <= 0.15 + 1e-9                # capped: every kept spring within the threshold
    assert 0 < len(on) < len(off)                   # some dropped, but the genuine (mesh1<->mesh2) links survive


def test_plan_render_workers_caps_big_scenes():
    """The render worker count must shrink as the scene grows, so RAM stays bounded regardless of #level-sets."""
    from hercunet.unwrap.meshing.inflate_multi import _plan_render_workers, _total_faces, _avail_ram_bytes
    assert _avail_ram_bytes() > 0
    big = _plan_render_workers(8, 5_000_000, 3, 500, log=lambda *_: None)      # a tall stack
    small = _plan_render_workers(8, 1_000, 3, 500, log=lambda *_: None)        # a tiny scene
    assert 1 <= big <= small                        # more faces -> never more workers
    assert big == 1                                 # a huge scene serialises (no parallel fan-out)
    assert _plan_render_workers(8, 1000, 3, 2, log=lambda *_: None) <= 2       # never more workers than frames
    assert _total_faces([(np.zeros((7, 3), int), np.zeros((3, 3), int), "r"),
                         (np.zeros((5, 3), int), None, "b")]) == 15            # handles a None cap block
