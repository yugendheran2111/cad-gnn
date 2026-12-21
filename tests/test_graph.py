"""Stage 05: FeatureBundle -> PyG graph construction, presets, validation, batching."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Pnt
from OCP.TopoDS import TopoDS_Compound
from torch_geometric.loader import DataLoader

from cad_gnn.cad.topology import extract_topology
from cad_gnn.features.extract import extract_features
from cad_gnn.features.schema import SCHEMA
from cad_gnn.features.store import FeatureStore
from cad_gnn.graph.build import GraphBuildError, apply_preset, bundle_to_data
from cad_gnn.graph.dataset import CADGraphDataset
from cad_gnn.graph.presets import GRAPH_PRESETS, MATCHED_COMPARISON, get_preset
from cad_gnn.graph.smoke import gine_smoke_test
from cad_gnn.graph.validate import graph_stats, roundtrip_equal, validate_graph
from tests.test_features import block_with_hole, cylinder, split_cylinder_face


def two_boxes():  # noqa: ANN201
    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    b.Add(comp, BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape())
    b.Add(comp, BRepPrimAPI_MakeBox(gp_Pnt(3, 0, 0), 1.0, 1.0, 1.0).Shape())
    return comp


SHAPES = {
    "a_box": lambda: BRepPrimAPI_MakeBox(2.0, 2.0, 2.0).Shape(),
    "b_sphere": lambda: BRepPrimAPI_MakeSphere(1.0).Shape(),     # isolated node, 0 edges
    "c_split": split_cylinder_face,                                # parallel shared edges
    "d_two_boxes": two_boxes,                                      # 2 components
    "e_hole": block_with_hole,
    "f_cylinder": cylinder,
}


def bundle(name: str):  # noqa: ANN201
    return extract_features(extract_topology(SHAPES[name](), name))


@pytest.fixture(scope="module")
def bundles() -> dict:
    return {k: bundle(k) for k in SHAPES}


@pytest.fixture(scope="module")
def store_path(tmp_path_factory: pytest.TempPathFactory, bundles: dict) -> Path:
    path = tmp_path_factory.mktemp("graphs") / "features.sqlite"
    st = FeatureStore(path)
    for b in bundles.values():
        st.put({"part_id": b.part_id, "status": "ok"}, b.to_bytes())
    st.put({"part_id": "z_failed", "status": "exception"}, None)
    st.close()
    return path


# ----------------------------------------------------------------------------- build
def test_cube_graph(bundles: dict) -> None:
    b = bundles["a_box"]
    d = bundle_to_data(b)
    assert d.num_nodes == 6 and d.x.shape == (6, SCHEMA.node_dim)
    assert d.x.dtype == d.edge_attr.dtype == torch.float32
    assert d.edge_index.dtype == d.face_id.dtype == d.cad_edge_id.dtype == torch.int64
    assert d.edge_index.shape == (2, 24) and d.edge_attr.shape == (24, SCHEMA.edge_dim)
    assert d.part_id == "a_box" and d.schema_version == SCHEMA.version
    assert validate_graph(d, b) == []
    s = graph_stats(d)
    assert (s["cad_edges"], s["components"], s["isolated_nodes"], s["self_loops"]) == \
        (12, 1, 0, 0)
    assert s["unique_degree_hist"] == {4: 6} and s["multi_degree_hist"] == {4: 6}


def test_directed_edge_layout_and_reverse(bundles: dict) -> None:
    b = bundles["e_hole"]
    d = bundle_to_data(b)
    ei = d.edge_index
    for j, (a, c) in enumerate(b.edge_faces.tolist()):
        assert ei[:, 2 * j].tolist() == [a, c] and ei[:, 2 * j + 1].tolist() == [c, a]
        assert d.cad_edge_id[2 * j] == d.cad_edge_id[2 * j + 1] == int(b.edge_ids[j])
    k = torch.arange(ei.size(1))
    assert torch.equal(ei[:, k ^ 1], ei.flip(0))               # reverse of k is k ^ 1
    assert torch.equal(d.edge_attr[0::2], d.edge_attr[1::2])   # symmetric attributes


def test_parallel_edges_preserved(bundles: dict) -> None:
    d = bundle_to_data(bundles["c_split"])
    assert d.edge_index.tolist() == [[0, 1, 0, 1], [1, 0, 1, 0]]
    assert len(set(d.cad_edge_id.tolist())) == 2
    s = graph_stats(d)
    assert s["parallel_pairs"] == 1 and s["max_parallel_multiplicity"] == 2
    assert s["multi_degree_hist"] == {2: 2} and s["unique_degree_hist"] == {1: 2}


def test_zero_edge_graph_and_isolated_node(bundles: dict) -> None:
    b = bundles["b_sphere"]
    d = bundle_to_data(b)
    assert d.num_nodes == 1 and d.edge_index.shape == (2, 0)
    assert d.edge_attr.shape == (0, SCHEMA.edge_dim) and d.cad_edge_id.shape == (0,)
    assert validate_graph(d, b) == []
    s = graph_stats(d)
    assert s["isolated_nodes"] == 1 and s["components"] == 1 and s["directed_edges"] == 0


def test_disconnected_components_not_joined(bundles: dict) -> None:
    d = bundle_to_data(bundles["d_two_boxes"])
    s = graph_stats(d)
    assert s["components"] == 2 and s["nodes"] == 12 and s["cad_edges"] == 24
    src, dst = d.edge_index
    assert bool(((src < 6) == (dst < 6)).all())


def test_validator_detects_corruption(bundles: dict) -> None:
    b = bundles["e_hole"]
    base = bundle_to_data(b)

    def broken(mutate) -> list[str]:  # noqa: ANN001
        d = base.clone()
        mutate(d)
        return validate_graph(d, b)

    assert "self_loop" in broken(lambda d: d.edge_index.__setitem__((1, 0), d.edge_index[0, 0]))
    assert "edge_index_out_of_bounds" in broken(lambda d: d.edge_index.__setitem__((0, 2), 99))
    assert "reverse_edge_mismatch" in broken(  # swap the reverse edges of two CAD edges
        lambda d: setattr(d, "edge_index",
                          d.edge_index[:, [0, 3, 2, 1, *range(4, d.edge_index.size(1))]]))
    assert "edge_attr_not_symmetric" in broken(lambda d: d.edge_attr.__setitem__((1, 9), 0.5))
    assert "x_non_finite" in broken(lambda d: d.x.__setitem__((0, 0), float("nan")))
    def drop_last(d) -> None:  # noqa: ANN001
        for k in ("edge_attr", "edge_attr_valid", "cad_edge_id"):
            setattr(d, k, d[k][:-1])
        d.edge_index = d.edge_index[:, :-1]

    assert "odd_directed_edge_count" in broken(drop_last)
    assert "cad_edge_id_shape" in broken(lambda d: setattr(d, "cad_edge_id", d.cad_edge_id[:-1]))


def test_schema_mismatch_and_directional_columns(bundles: dict) -> None:
    b = bundles["a_box"]
    stale = dataclasses.replace(b, schema_fingerprint="0" * 16)
    with pytest.raises(GraphBuildError):
        bundle_to_data(stale)
    # a hypothetical directional column is negated on the reverse edge
    i = SCHEMA.edge_names.index("sin_angle")
    edge = list(SCHEMA.edge)
    edge[i] = dataclasses.replace(edge[i], directional=True)
    schema = dataclasses.replace(SCHEMA, edge=tuple(edge))
    d = bundle_to_data(dataclasses.replace(b, schema_fingerprint=schema.fingerprint()), schema)
    assert torch.equal(d.edge_attr[1::2, i], -d.edge_attr[0::2, i])
    assert validate_graph(d, schema=schema) == []


def test_roundtrip(bundles: dict) -> None:
    for b in bundles.values():
        assert roundtrip_equal(bundle_to_data(b))


# ----------------------------------------------------------------------------- presets
def test_preset_dimensions_and_selection(bundles: dict) -> None:
    dims = {k: p.dims() for k, p in GRAPH_PRESETS.items()}
    assert dims["full"] == (SCHEMA.node_dim, SCHEMA.edge_dim) == (28, 21)
    assert dims["face_only"] == (23, 0)
    assert dims["geometry_only"] == (16, 19)
    assert dims["without_coordinates"] == (21, 21)
    assert dims["without_edge_attributes"] == (28, 0)
    cols = {tuple(get_preset(p).node_columns()) for p in MATCHED_COMPARISON}
    assert len(cols) == 1                                     # identical node inputs
    d = bundle_to_data(bundles["e_hole"])
    for name, (nd, ed) in dims.items():
        s = apply_preset(d, name)
        assert s.x.shape[1] == nd and s.x_valid.shape[1] == nd and s.preset == name
        if ed:
            assert s.edge_attr.shape[1] == ed
        else:
            assert "edge_attr" not in s
        assert torch.equal(s.edge_index, d.edge_index)        # adjacency always kept
        assert validate_graph(s, full_width=False) == []
    assert d.x.shape[1] == 28 and d.edge_attr.shape[1] == 21  # original untouched
    no_pose = apply_preset(d, "without_coordinates")
    names = [SCHEMA.node_names[i] for i in get_preset("without_coordinates").node_columns()]
    assert not [n for n in names if n.startswith(("centroid", "normal"))]
    assert torch.equal(no_pose.x, d.x[:, [SCHEMA.node_names.index(n) for n in names]])


# ----------------------------------------------------------------------------- dataset
def test_dataset_indexing_and_lookup(store_path: Path, bundles: dict) -> None:
    ds = CADGraphDataset(store_path)
    assert len(ds) == len(SHAPES) and ds.part_ids == sorted(SHAPES)   # failed part skipped
    assert ds.index_of("c_split") == 2
    d = ds.get_by_part_id("e_hole")
    assert validate_graph(d, bundles["e_hole"]) == []
    sub = CADGraphDataset(store_path, part_ids=["f_cylinder", "a_box"], preset="face_only")
    assert [g.part_id for g in sub] == ["f_cylinder", "a_box"]
    assert sub[0].x.shape[1] == 23 and "edge_attr" not in sub[0]
    with pytest.raises(KeyError):
        CADGraphDataset(store_path, part_ids=["z_failed"])


@pytest.mark.parametrize("workers", [0, 2])
def test_batching(store_path: Path, workers: int) -> None:
    ds = CADGraphDataset(store_path)
    singles = [ds[i] for i in range(len(ds))]
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=workers)
    seen = 0
    for batch in loader:
        ptr = batch.ptr.tolist()
        assert batch.num_graphs == len(ptr) - 1
        src, dst = batch.edge_index
        assert torch.equal(batch.batch[src], batch.batch[dst])   # no cross-part edges
        e0 = 0
        for g in range(batch.num_graphs):
            ref = singles[seen + g]
            n = ref.num_nodes
            assert ptr[g + 1] - ptr[g] == n
            assert bool((batch.batch[ptr[g]:ptr[g + 1]] == g).all())
            m = ref.edge_index.size(1)
            assert torch.equal(batch.edge_index[:, e0:e0 + m] - ptr[g], ref.edge_index)
            assert torch.equal(batch.face_id[ptr[g]:ptr[g + 1]], ref.face_id)
            assert torch.equal(batch.cad_edge_id[e0:e0 + m], ref.cad_edge_id)
            e0 += m
            back = batch.get_example(g)
            assert back.part_id == ref.part_id
            for key in ("x", "edge_index", "edge_attr", "face_id", "cad_edge_id",
                        "x_valid", "edge_attr_valid", "brepcheck_valid"):
                assert torch.equal(back[key], ref[key]), key
        k = torch.arange(batch.edge_index.size(1))
        assert torch.equal(batch.edge_index[:, k ^ 1], batch.edge_index.flip(0))
        seen += batch.num_graphs
    assert seen == len(ds)
    # isolated sphere node is retained inside the batch
    first = next(iter(DataLoader(ds, batch_size=len(ds))))
    assert first.num_nodes == sum(g.num_nodes for g in singles)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gine_smoke(store_path: Path, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    batch = next(iter(DataLoader(CADGraphDataset(store_path), batch_size=6)))
    r = gine_smoke_test(batch, device=device)
    assert r["device"] == device and r["all_grads_present"] and r["all_grads_finite"]
    assert r["node_out_shape"] == [batch.num_nodes, 1] and r["graph_out_shape"] == [6, 1]
    assert np.isfinite(r["loss"])


def test_in_memory_cache_and_preset_switch(store_path: Path) -> None:
    ds = CADGraphDataset(store_path, in_memory=True)
    a = ds.get_by_part_id("e_hole")
    assert "e_hole" in ds._cache                       # built once, then served from RAM
    b = ds.get_by_part_id("e_hole")
    assert torch.equal(a.x, b.x) and a is not b        # presets return fresh objects
    face = ds.load("e_hole", preset="face_only")
    assert face.x.shape[1] == 23 and ds._cache["e_hole"].x.shape[1] == 28
    import pickle

    assert pickle.loads(pickle.dumps(ds))._cache == {}  # workers start with empty caches
