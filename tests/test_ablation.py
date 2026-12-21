"""Stage 10: ablation variants, evaluation-plan integrity, subsets, bootstrap and caches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

import cad_gnn.datasets.training_data as td
from cad_gnn.evaluation.plan import (
    PlanIntegrityError,
    define_subsets,
    freeze_plan,
    index_sha256,
    load_plan,
    load_predictions,
    save_predictions,
    verify_files,
)
from cad_gnn.evaluation.stats import (
    batched_metrics,
    full_metrics,
    group_confusions,
    paired_bootstrap,
    resample_counts,
)
from cad_gnn.features.schema import SCHEMA
from cad_gnn.graph.presets import get_preset
from cad_gnn.models.gin import FaceGIN, GINConfig
from cad_gnn.models.gine import FaceGINE, GINEConfig
from cad_gnn.models.mlp import count_parameters
from cad_gnn.training.ablation import (
    EXPERIMENTS,
    active_parameters,
    build_model,
    check_matched_nodes,
    config_from_meta,
    edge_view,
    file_sha256,
    model_config,
)
from cad_gnn.training.graph_data import GraphTensors
from cad_gnn.training.metrics import metrics_from_confusion

K = 8
DN, DE = get_preset("face_only_edge_aware").dims(SCHEMA)


def _graph(n: int, edges: list[tuple[int, int]], seed: int) -> Data:
    g = torch.Generator().manual_seed(seed)
    ei = torch.tensor([[v for a, b in edges for v in (a, b)],
                       [v for a, b in edges for v in (b, a)]], dtype=torch.long) \
        if edges else torch.zeros(2, 0, dtype=torch.long)
    return Data(x=torch.randn(n, DN, generator=g), edge_index=ei,
                edge_attr=torch.randn(ei.shape[1], DE, generator=g),
                y=torch.randint(0, K, (n,), generator=g), num_nodes=n)


def _stack(graphs: list[Data]) -> GraphTensors:
    n = torch.tensor([0] + [d.num_nodes for d in graphs]).cumsum(0)
    e = torch.tensor([0] + [d.edge_index.shape[1] for d in graphs]).cumsum(0)
    return GraphTensors(torch.cat([d.x for d in graphs]), torch.cat([d.y for d in graphs]),
                        torch.cat([torch.arange(d.num_nodes) for d in graphs]),
                        torch.cat([d.edge_index for d in graphs], 1),
                        torch.cat([d.edge_attr for d in graphs]), n, e,
                        [f"p{i}" for i in range(len(graphs))], "train",
                        "face_only_edge_aware")


def _gt() -> GraphTensors:
    # chain 0-1-2 (+ parallel edge 0-1), zero-edge graph, chain with isolated node 3
    return _stack([_graph(3, [(0, 1), (1, 2), (0, 1)], 0), _graph(2, [], 1),
                   _graph(4, [(0, 1), (1, 2)], 2)])


def _model(key: str, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    return build_model(model_config(EXPERIMENTS[key], K, 64, 3, 0.2)).eval()


def _out(model: torch.nn.Module, gt: GraphTensors, ids: list[int]) -> torch.Tensor:
    b = gt.batch(torch.tensor(ids))
    with torch.no_grad():
        return model(b.x, b.edge_index, b.edge_attr)


# --------------------------------------------------------------------------- variants
def test_disabled_message_passing() -> None:
    gt = _gt()
    v = edge_view(gt, "empty")
    assert v.edge_index.shape == (2, 0) and v.edge_attr.shape == (0, DE)
    assert int(v.edge_ptr.sum()) == 0 and torch.equal(v.x, gt.x) and torch.equal(v.y, gt.y)
    b = v.batch(torch.arange(3))
    assert b.num_nodes == gt.num_nodes and b.edge_index.shape[1] == 0
    m = _model("B")
    base = _out(m, v, [0])
    v2 = edge_view(_stack([_graph(3, [(0, 1), (1, 2), (0, 1)], 0)]), "empty")
    x = v2.x.clone()
    x[1:] += 5.0  # neighbours of node 0 change: node 0 must not notice
    v2.x = x
    assert torch.allclose(_out(m, v2, [0])[0], base[0], atol=1e-6)
    # every node equals its stand-alone prediction (only the central update is kept)
    alone = torch.cat([m(gt.x[i:i + 1], torch.zeros(2, 0, dtype=torch.long),
                         torch.zeros(0, DE)) for i in range(3)])
    assert torch.allclose(base, alone.detach(), atol=1e-6)


def test_gin_and_gine_input_handling() -> None:
    gt = _gt()
    gin = _model("C")
    a = edge_view(gt, "adjacency")
    assert a.edge_attr.shape == (gt.edge_index.shape[1], 0)
    out = _out(gin, a, [0, 1, 2])
    b = a.batch(torch.arange(3))
    with torch.no_grad():
        assert torch.allclose(out, gin(b.x, b.edge_index, None))
    with pytest.raises(ValueError, match="adjacency-only"):
        gin(b.x, b.edge_index, gt.batch(torch.arange(3)).edge_attr)
    gine = _model("D")
    with pytest.raises(ValueError):
        gine(b.x, b.edge_index, b.edge_attr)          # 0 edge columns refused
    with pytest.raises(ValueError):
        GINConfig.for_preset(K, "face_only_edge_aware")
    with pytest.raises(ValueError):
        GINEConfig.for_preset(K, "face_only_adjacency")
    # GIN uses the graph: neighbours change the prediction
    x = b.x.clone()
    x[2] += 5.0
    with torch.no_grad():
        assert not torch.allclose(gin(x, b.edge_index)[1], out[1])


def test_constant_edge_control() -> None:
    gt = _gt()
    z = edge_view(gt, "zeros")
    assert torch.equal(z.edge_index, gt.edge_index) and torch.equal(z.edge_ptr, gt.edge_ptr)
    assert z.edge_attr.shape == gt.edge_attr.shape and not z.edge_attr.any()
    assert gt.edge_attr.abs().sum() > 0                  # source left untouched
    b = z.batch(torch.arange(3))
    assert b.edge_index.shape[1] == gt.edge_index.shape[1]  # parallel edges kept
    m = _model("F")
    with torch.no_grad():
        ea = b.edge_attr.clone()
        ea[0] += 3.0   # attributes would matter, but the control never provides them
        assert not torch.allclose(m(b.x, b.edge_index, ea), m(b.x, b.edge_index, b.edge_attr))
    # gradients: zero for the edge-projection weights, non-zero for their biases
    m.train()
    loss = m(b.x, b.edge_index, b.edge_attr).sum()
    loss.backward()
    for blk in m.blocks:
        assert blk.conv.lin.weight.grad.abs().sum() == 0
        assert blk.conv.lin.bias.grad.abs().sum() > 0


def test_model_configuration_isolation() -> None:
    check_matched_nodes()
    cfgs = {k: model_config(s, K, 64, 3, 0.2, mlp_arch={
        "in_dim": DN, "num_classes": K, "hidden_dims": [128, 128, 64], "dropout": 0.2,
        "preset": "face_only", "name": "FaceMLP"}) for k, s in EXPERIMENTS.items()}
    assert cfgs["B"] == cfgs["D"] == cfgs["F"]             # identical parameterisation
    assert cfgs["E"].node_dim == get_preset("full").dims(SCHEMA)[0] != cfgs["D"].node_dim
    assert cfgs["E"].edge_dim == cfgs["D"].edge_dim == DE
    assert cfgs["C"].node_dim == cfgs["D"].node_dim == cfgs["A"].in_dim == DN
    # Stage 09 checkpoints stay loadable: the GINE config dict is unchanged
    assert set(cfgs["D"].to_dict()) == {"node_dim", "edge_dim", "num_classes", "hidden_dim",
                                        "num_layers", "dropout", "preset", "name"}
    models = {k: build_model(c) for k, c in cfgs.items()}
    lin = 3 * (DE * 64 + 64)
    assert count_parameters(models["D"]) == count_parameters(models["B"]) == \
        count_parameters(models["F"])
    assert count_parameters(models["C"]) == count_parameters(models["D"]) - lin
    assert active_parameters(models["B"], "empty") == count_parameters(models["D"]) - lin
    assert active_parameters(models["F"], "zeros") == count_parameters(models["D"]) - \
        3 * DE * 64
    assert active_parameters(models["D"], "attributes") == count_parameters(models["D"])
    for k, m in models.items():
        meta = {"model_name": type(m).__name__, "architecture": cfgs[k].to_dict()}
        assert config_from_meta(meta) == cfgs[k]
    assert isinstance(models["C"], FaceGIN) and isinstance(models["E"], FaceGINE)


def test_seed_reproducibility_and_shared_batch_order() -> None:
    td.seed_everything(123)
    a = _model("D", 123).state_dict()
    td.seed_everything(123)
    b = _model("D", 123).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = _model("D", 2026).state_dict()
    assert not all(torch.equal(a[k], c[k]) for k in a)
    gt = _gt()
    orders = {mode: [bt.graph_ids.tolist() for bt in edge_view(gt, mode).batches(
        2, True, seed=123, epoch=4)] for mode in ("attributes", "empty", "zeros",
                                                 "adjacency")}
    assert len({json.dumps(o) for o in orders.values()}) == 1
    # two short CPU trainings from the same seed are bit-identical
    def train() -> dict:
        m = _model("C", 7).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        v = edge_view(gt, "adjacency")
        torch.manual_seed(7)
        for ep in range(3):
            for bt in v.batches(2, True, 7, ep):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(
                    m(bt.x, bt.edge_index, bt.edge_attr), bt.y).backward()
                opt.step()
        return m.state_dict()
    s1, s2 = train(), train()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_test_access_protection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(td.TestSplitAccessError):
        td.split_part_ids("test", tmp_path)
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import evaluate_final

    monkeypatch.setattr(sys, "argv", ["evaluate_final.py"])
    with pytest.raises(td.TestSplitAccessError, match="--allow-test"):
        evaluate_final.main()


# --------------------------------------------------------------------------- plan
def test_evaluation_plan_integrity(tmp_path: Path) -> None:
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"weights")
    plan = {"selection": {"selected_experiment": "D"},
            "checkpoints": [{"path": "m.pt", "sha256": file_sha256(ck)}]}
    path = tmp_path / "plan.json"
    digest = freeze_plan(path, plan)
    loaded = load_plan(path)
    assert loaded["selection"] == plan["selection"] and len(digest) == 64
    verify_files(loaded["checkpoints"], tmp_path, file_sha256)
    with pytest.raises(FileExistsError):
        freeze_plan(path, plan)                           # immutable
    d = json.loads(path.read_text())
    d["plan"]["selection"]["selected_experiment"] = "E"   # tamper
    path.write_text(json.dumps(d))
    with pytest.raises(PlanIntegrityError):
        load_plan(path)
    ck.write_bytes(b"changed")
    with pytest.raises(PlanIntegrityError):
        verify_files(loaded["checkpoints"], tmp_path, file_sha256)


def test_subset_membership() -> None:
    design = {"a_0": "a", "a_1": "a", "b_0": "b", "c_0": "c", "d_0": "d", "e_0": "e"}
    exact = {"a_0": "x1", "a_1": "x2", "b_0": "x3", "c_0": "x3", "d_0": "x4", "e_0": "x5"}
    subsets, counts = define_subsets(["a_1", "c_0", "d_0", "e_0"], ["a_0", "b_0"], design,
                                     exact, strict_ids=["a_1", "d_0", "b_0"])
    assert subsets["official"] == ["a_1", "c_0", "d_0", "e_0"]
    assert subsets["unseen_design"] == ["d_0", "e_0"]    # c_0 duplicates b_0's geometry
    assert subsets["duplicate_free"] == ["a_1", "d_0", "e_0"]
    assert subsets["strict_quality"] == ["a_1", "d_0"]
    assert counts["unseen_design_candidates_by_design_id"] == 3
    assert counts["unseen_design_removed_for_exact_duplicates"] == 1
    for s in subsets.values():
        assert set(s) <= set(subsets["official"])
    with pytest.raises(ValueError):
        define_subsets(["a_0"], ["a_0"], design, exact, [])


# --------------------------------------------------------------------------- statistics
def test_metrics_and_paired_bootstrap() -> None:
    rng = np.random.default_rng(0)
    cm = rng.integers(0, 50, (K, K))
    b = batched_metrics(cm)
    ref = metrics_from_confusion(cm)
    assert np.isclose(b["accuracy"], ref["accuracy"])
    assert np.isclose(b["macro_f1"], ref["macro_f1"])      # all classes present
    assert np.isclose(b["weighted_f1"], ref["weighted_f1"])
    cm[K - 1] = 0                                           # class absent from the subset
    m = full_metrics(cm, [str(i) for i in range(K)])
    assert m["absent_classes"] == [str(K - 1)]
    assert np.isclose(m["macro_f1"] * K, m["macro_f1_supported"] * (K - 1))
    # paired bootstrap on groups
    n_groups, faces = 60, 2000
    grp = rng.integers(0, n_groups, faces)
    y = rng.integers(0, K, faces)
    good = np.where(rng.random(faces) < 0.8, y, rng.integers(0, K, faces))
    bad = np.where(rng.random(faces) < 0.4, y, rng.integers(0, K, faces))
    cg = np.stack([group_confusions(grp, y, good, n_groups, K)])
    cb = np.stack([group_confusions(grp, y, bad, n_groups, K)])
    counts = resample_counts(n_groups, 300, seed=1)
    assert counts.shape == (300, n_groups) and (counts.sum(1) == n_groups).all()
    same = paired_bootstrap(cg, cg, counts, [str(i) for i in range(K)])
    assert same["seed_fixed"]["macro_f1"]["ci95"] == [0.0, 0.0]
    diff = paired_bootstrap(cb, cg, counts, [str(i) for i in range(K)])
    lo, hi = diff["seed_fixed"]["macro_f1"]["ci95"]
    assert 0 < lo <= diff["seed_fixed"]["macro_f1"]["diff"] <= hi
    assert diff["seed_fixed"]["macro_f1"]["share_le_0"] == 0.0
    again = paired_bootstrap(cb, cg, resample_counts(n_groups, 300, seed=1),
                             [str(i) for i in range(K)])
    assert again == diff                                      # fixed seed -> reproducible


def test_cached_prediction_consistency(tmp_path: Path) -> None:
    pids = ["p0", "p1"]
    face_id = np.array([0, 1, 0])
    y = np.array([1, 2, 3])
    ih = index_sha256(pids, face_id, y)
    pred = np.array([1, 2, 0])
    path = tmp_path / "pred.npz"
    save_predictions(path, pred, ih, "ck")
    assert (load_predictions(path, ih, "ck") == pred).all()
    with pytest.raises(PlanIntegrityError):
        load_predictions(path, index_sha256(pids, face_id, np.array([1, 2, 4])), "ck")
    with pytest.raises(PlanIntegrityError):
        load_predictions(path, ih, "other-checkpoint")
    d = dict(np.load(path))
    d["pred"] = np.array([1, 1, 1], dtype=np.int8)           # tampered cache
    np.savez_compressed(path, **d)
    with pytest.raises(PlanIntegrityError):
        load_predictions(path, ih, "ck")
