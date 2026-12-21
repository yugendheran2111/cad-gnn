"""Stage 14 animation: timeline, easing, camera, graph mapping and data consistency."""

from __future__ import annotations

import numpy as np
import pytest

from cad_gnn.animation import timeline as tl
from cad_gnn.animation.camera import Key, Pose, interpolate, monotone_cubic
from cad_gnn.animation.query_scene import short_response, typed


# ------------------------------------------------------------------ timeline
def test_timeline_tiles_exactly_60_seconds() -> None:
    tl.validate_timeline()
    assert tl.FPS == 30 and tl.TOTAL_FRAMES == 1800
    assert tl.SCENES[0].start == 0 and tl.SCENES[-1].end == tl.TOTAL_FRAMES - 1
    for a, b in zip(tl.SCENES, tl.SCENES[1:], strict=False):
        assert b.start == a.end + 1
    assert sum(s.frames for s in tl.SCENES) == tl.TOTAL_FRAMES
    assert [s.index for s in tl.SCENES] == list(range(1, 10))


@pytest.mark.parametrize(("key", "start", "end"), [
    ("opening", 0, 149), ("brep", 150, 359), ("graph", 360, 599), ("features", 600, 809),
    ("message_passing", 810, 1109), ("classification", 1110, 1319), ("queries", 1320, 1529),
    ("results", 1530, 1709), ("closing", 1710, 1799)])
def test_scene_boundaries_match_storyboard(key: str, start: int, end: int) -> None:
    sc = tl.SCENE_BY_KEY[key]
    assert (sc.start, sc.end) == (start, end)
    assert tl.scene_at(start).key == key and tl.scene_at(end).key == key
    if start:
        assert tl.scene_at(start - 1).key != key


def test_scene_at_rejects_out_of_range() -> None:
    with pytest.raises((ValueError, IndexError)):
        tl.scene_at(tl.TOTAL_FRAMES)


def test_easing_is_bounded_and_monotone() -> None:
    xs = np.linspace(-0.5, 1.5, 201)
    for f in (tl.smooth, tl.smoother):
        ys = np.array([f(tl.clamp01(x)) for x in xs])
        assert ys.min() >= 0 and ys.max() <= 1
        assert np.all(np.diff(ys) >= -1e-12)
    assert tl.ease(0.0, 1.0, 2.0) == 0 and tl.ease(3.0, 1.0, 2.0) == 1
    assert tl.window(1.5, 1.0, 2.0, 0.2) == pytest.approx(1.0)
    assert tl.window(0.5, 1.0, 2.0, 0.2) == 0


def test_camera_spline_hits_keys_without_overshoot() -> None:
    keys = [Key(0, Pose(-80, 20, 1.0)), Key(5, Pose(-40, 30, 1.0)), Key(9, Pose(-40, 30, 0.6))]
    assert interpolate(keys, 0).azimuth == pytest.approx(-80)
    assert interpolate(keys, 5).azimuth == pytest.approx(-40)
    az = [interpolate(keys, t).azimuth for t in np.linspace(0, 9, 91)]
    assert max(az) <= -40 + 1e-9 and min(az) >= -80 - 1e-9          # monotone cubic
    assert monotone_cubic([0, 1, 2], [0, 1, 1], 1.5) == pytest.approx(1.0)


def test_query_typing_and_response() -> None:
    q = "Show fillets"
    assert typed(q, 0.0, 1.0, 1.0) == ""
    assert typed(q, 3.0, 1.0, 1.0) == q
    assert q.startswith(typed(q, 1.5, 1.0, 1.0))
    resp = short_response("Highlighted 13 faces; 48 other faces dimmed")
    assert resp.startswith("Highlighted 13 faces") and "dimmed" not in resp


# ------------------------------------------------------------------ data (needs the model)
@pytest.fixture(scope="module")
def anim_data():
    from cad_gnn.animation import data as adata

    d = adata.load()
    adata.verify(d)
    return d


def test_animation_data_matches_verified_facts(anim_data) -> None:
    from cad_gnn.animation import data as adata

    d = anim_data
    assert d.num_faces == 61 and len(d.shared_edges) == 145 and d.directed_edges == 290
    assert d.node_dim == 23 and d.edge_dim == 21 and d.hidden_dim == 64 and d.num_layers == 3
    assert d.num_parameters == 35787 and len(d.class_names) == 8
    counts = adata.class_counts(d)
    assert sum(counts.values()) == d.num_faces
    assert {q["query"]: q["count"] for q in d.queries} == {
        "Show cylindrical cut faces": 11, "Show fillets": 13}
    assert all(h.shape == (d.num_faces, d.hidden_dim) for h in d.hidden)


def test_animation_results_come_from_cached_evaluation(anim_data) -> None:
    r = anim_data.results
    f1 = r["macro_f1"]
    assert round(f1["Face-only MLP"], 3) == 0.511
    assert round(f1["Adjacency-only GIN"], 3) == 0.668
    assert round(f1["Edge-aware GINE"], 3) == 0.735
    gain = f1["Edge-aware GINE"] / f1["Face-only MLP"] - 1
    assert r["relative_improvement_vs_mlp"] == pytest.approx(gain)
    assert r["test_parts"] == 5327 and r["seeds"] == 3


def test_animation_graph_mapping(anim_data) -> None:
    from cad_gnn.animation.graph_scene import build_graph_geometry, control_points

    d = anim_data
    g = build_graph_geometry(d)
    assert g.pairs.shape == (len(d.shared_edges), 2)               # one curve per shared edge
    assert np.all(g.pairs[:, 0] != g.pairs[:, 1])
    assert set(np.unique(g.pairs)) <= set(range(d.num_faces))
    # Parallel shared edges between the same faces get distinct curves.
    ctrl = control_points(g, g.anchors, d.centre)
    for a, b in {tuple(p) for p in g.pairs.tolist()}:
        rows = np.flatnonzero((g.pairs[:, 0] == a) & (g.pairs[:, 1] == b))
        if len(rows) > 1:
            pts = ctrl[rows]
            assert np.min(np.linalg.norm(pts[:, None] - pts[None], axis=-1)
                          + np.eye(len(rows)) * 1e9) > 1e-6
    assert np.all((g.grow_order >= 0) & (g.grow_order < 1))


def test_animation_message_passing_uses_real_neighbourhoods(anim_data) -> None:
    from cad_gnn.animation import message_passing as mp

    d = anim_data
    nb = d.neighbours
    assert set(d.hops[0]) == set(nb[d.mp_centre])
    for k in (1, 2, 3):
        for m in mp.layer_messages(d, k):
            assert m.target in nb[m.source]                        # along a real edge
            assert {m.source, m.target} == set(d.shared_edges[m.edge_row].tolist())
    sizes = [int(mp.reached(d, k).sum()) for k in range(4)]
    assert sizes[0] == 1 and sizes == sorted(sizes) and len(set(sizes)) == 4
