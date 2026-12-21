"""Stage 09: FaceGINE architecture, message passing, fast graph batching and training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv

from cad_gnn.datasets import training_data as td
from cad_gnn.models.gine import FaceGINE, GINEConfig
from cad_gnn.models.mlp import count_parameters
from cad_gnn.training.checkpoint import CheckpointMismatchError, load_checkpoint
from cad_gnn.training.graph_data import GraphTensors
from cad_gnn.training.loop import Trainer, TrainerConfig, make_optimizer, make_scheduler
from cad_gnn.utils.config import PROJECT_ROOT, load_config

K, DN, DE = 8, 23, 21
TCFG = {"optimizer": "AdamW", "learning_rate": 5e-3, "weight_decay": 1e-4,
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "factor": 0.5,
                      "patience": 5, "min_lr": 1e-6}}


def cfg(**kw) -> GINEConfig:  # noqa: ANN003
    return GINEConfig(**{**GINEConfig.for_preset(K).to_dict(), **kw})


def graph(n: int, edges: list[tuple[int, int]], seed: int = 0, parallel: int = 0) -> Data:
    """Bidirectional interleaved edges like Stage 05; ``parallel`` duplicates edge 0."""
    g = torch.Generator().manual_seed(seed)
    pairs = list(edges) + [edges[0]] * parallel if edges else []
    ei = torch.tensor([[v for a, b in pairs for v in (a, b)],
                       [v for a, b in pairs for v in (b, a)]], dtype=torch.long) \
        if pairs else torch.zeros(2, 0, dtype=torch.long)
    return Data(x=torch.randn(n, DN, generator=g), edge_index=ei,
                edge_attr=torch.randn(ei.shape[1], DE, generator=g),
                y=torch.randint(0, K, (n,), generator=g), num_nodes=n)


def stack(graphs: list[Data]) -> GraphTensors:
    n = torch.tensor([0] + [d.num_nodes for d in graphs]).cumsum(0)
    e = torch.tensor([0] + [d.edge_index.shape[1] for d in graphs]).cumsum(0)
    return GraphTensors(torch.cat([d.x for d in graphs]), torch.cat([d.y for d in graphs]),
                        torch.cat([torch.arange(d.num_nodes) for d in graphs]),
                        torch.cat([d.edge_index for d in graphs], 1),
                        torch.cat([d.edge_attr for d in graphs]), n, e,
                        [f"p{i}" for i in range(len(graphs))], "train",
                        "face_only_edge_aware")


def run(m: FaceGINE, d: Data) -> torch.Tensor:
    with torch.no_grad():
        return m(d.x, d.edge_index, d.edge_attr)


# ----------------------------------------------------------------------- architecture
def test_dimensions_and_parameter_count() -> None:
    c = GINEConfig.for_preset(K)
    assert (c.node_dim, c.edge_dim, c.num_classes) == (23, 21, 8)
    m = FaceGINE(c)
    h = 64
    block = (DE * h + h) + 2 * (h * h + h) + 1 + 2 * h    # edge lin, MLP, eps, LayerNorm
    expected = (DN * h + h) + 3 * block + (h * h + h) + (h * K + K)
    assert count_parameters(m) == expected == 35_787
    assert len(m.blocks) == 3 and all(isinstance(b.conv, GINEConv) for b in m.blocks)
    assert all(b.conv.lin is not None and b.conv.lin.weight.shape == (h, DE)
               for b in m.blocks)                      # GINEConv's own edge projection
    ids = {id(p) for b in m.blocks for p in b.parameters()}
    assert len(ids) == sum(1 for b in m.blocks for _ in b.parameters())  # no sharing
    assert not any("pool" in type(mod).__name__.lower() for mod in m.modules())
    with pytest.raises(ValueError):
        GINEConfig.for_preset(K, "face_only")          # no edge attributes


def test_forward_backward_and_gradients() -> None:
    torch.manual_seed(0)
    m = FaceGINE(cfg())
    d = graph(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    out = m(d.x, d.edge_index, d.edge_attr)
    assert out.shape == (6, K) and torch.isfinite(out).all()
    torch.nn.functional.cross_entropy(out, d.y).backward()
    for b in m.blocks:
        assert b.conv.nn[0].weight.grad.abs().sum() > 0
        assert b.conv.lin.weight.grad.abs().sum() > 0
        assert b.conv.eps.grad.abs() > 0
    with pytest.raises(ValueError):
        m(d.x, d.edge_index, d.edge_attr[:, :5])


def test_isolated_nodes_zero_edge_graphs_and_parallel_edges() -> None:
    torch.manual_seed(0)
    m = FaceGINE(cfg()).eval()
    d = graph(4, [(0, 1), (1, 2)])                     # node 3 isolated
    alone = Data(x=d.x[3:4], edge_index=torch.zeros(2, 0, dtype=torch.long),
                 edge_attr=torch.zeros(0, DE))
    assert torch.allclose(run(m, d)[3], run(m, alone)[0], atol=1e-6)
    z = graph(3, [])
    assert torch.isfinite(run(m, z)).all() and run(m, z).shape == (3, K)
    p = graph(2, [(0, 1)], parallel=1)
    assert p.edge_index.shape[1] == 4
    single = Data(x=p.x, edge_index=p.edge_index[:, :2], edge_attr=p.edge_attr[:2])
    assert not torch.allclose(run(m, p), run(m, single))   # the parallel edge is a message


def test_permutation_equivariance() -> None:
    torch.manual_seed(0)
    m = FaceGINE(cfg()).eval()
    d = graph(7, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6)], parallel=1)
    perm = torch.randperm(7)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(7)
    pd = Data(x=d.x[perm], edge_index=inv[d.edge_index], edge_attr=d.edge_attr)
    assert torch.allclose(run(m, d)[perm], run(m, pd), atol=1e-5)


def test_locality_edges_neighbours_and_graph_independence() -> None:
    torch.manual_seed(0)
    m = FaceGINE(cfg()).eval()
    d = graph(3, [(0, 1), (1, 2)])
    base = run(m, d)
    ea = d.edge_attr.clone()
    ea[0] += 3
    assert not torch.allclose(base, run(m, Data(x=d.x, edge_index=d.edge_index,
                                                 edge_attr=ea)))
    x = d.x.clone()
    x[2] += 3
    assert not torch.allclose(base[1], run(m, Data(x=x, edge_index=d.edge_index,
                                                    edge_attr=d.edge_attr))[1])
    # 3 layers: node 0 is 2 hops from node 2 -> affected; a separate graph never is
    other, other2 = graph(4, [(0, 1), (2, 3)], seed=5), graph(4, [(0, 1), (2, 3)], seed=6)
    b1 = Batch.from_data_list([d, other])
    b2 = Batch.from_data_list([d, other2])
    assert torch.allclose(run(m, b1)[:3], run(m, b2)[:3], atol=1e-6)
    assert torch.allclose(run(m, b1)[:3], base, atol=1e-5)


# ----------------------------------------------------------------------- fast batching
def test_fast_batches_equal_pyg_collation() -> None:
    gs = [graph(5, [(0, 1), (1, 2), (3, 4)], 1, parallel=2), graph(3, [], 2),
          graph(1, [], 3), graph(6, [(0, 1), (2, 3), (4, 5), (0, 5)], 4),
          graph(4, [(0, 1)], 5)]
    gt = stack(gs)
    for ids in ([0, 1, 2, 3, 4], [3, 0], [2], [4, 1, 3]):
        ref = Batch.from_data_list([gs[i] for i in ids])
        b = gt.batch(torch.tensor(ids))
        for name in ("x", "edge_index", "edge_attr", "y", "batch"):
            assert torch.equal(getattr(b, name), getattr(ref, name)), (ids, name)
        assert b.edge_index.shape[1] == sum(gs[i].edge_index.shape[1] for i in ids)
    o1 = [b.graph_ids.tolist() for b in gt.batches(2, True, 42, 3)]
    assert o1 == [b.graph_ids.tolist() for b in gt.batches(2, True, 42, 3)]
    assert o1 != [b.graph_ids.tolist() for b in gt.batches(2, True, 42, 4)]
    assert sorted(i for b in o1 for i in b) == list(range(5))
    assert gt.part_index.tolist() == [0] * 5 + [1] * 3 + [2] + [3] * 6 + [4] * 4


# ----------------------------------------------------------------------- training
def _graphs() -> GraphTensors:
    gs = []
    for i in range(40):
        d = graph(4 + i % 5, [(j, j + 1) for j in range(3 + i % 5)], seed=i)
        d.y = (d.x[:, 0] > 0).long() + 2 * (d.edge_index.shape[1] > 8)
        d.y = d.y.clamp(max=K - 1)
        gs.append(d)
    return stack(gs)


META = {"model_name": "FaceGINE", "architecture": cfg().to_dict(),
        "class_names": [str(i) for i in range(K)], "preset": "face_only_edge_aware",
        "split_fingerprints": {"train": "a", "val": "b"}}


def _trainer(ckpt: Path, epochs: int) -> Trainer:
    torch.manual_seed(0)
    m = FaceGINE(cfg())
    opt = make_optimizer(m, TCFG)
    return Trainer(m, opt, make_scheduler(opt, TCFG),
                   lambda mm, b: (mm(b.x, b.edge_index, b.edge_attr), b.y), torch.ones(K),
                   K, [str(i) for i in range(K)],
                   TrainerConfig(max_epochs=epochs, patience=50, checkpoint_dir=ckpt,
                                 meta=META), torch.device("cpu"))


def _fit(t: Trainer, gt: GraphTensors) -> list[dict]:
    return t.fit(lambda ep: gt.batches(8, True, 42, ep), lambda: gt.batches(64, False),
                 lambda: gt.batches(64, False), log=lambda s: None)


def test_training_learns_and_resume_is_exact(tmp_path: Path) -> None:
    gt = _graphs()
    full = _trainer(tmp_path / "a", 6)
    hist = _fit(full, gt)
    assert hist[-1]["train_eval_loss"] < hist[0]["train_eval_loss"]
    part = _trainer(tmp_path / "b", 3)
    _fit(part, gt)
    res = _trainer(tmp_path / "b", 6)
    torch.manual_seed(99)
    res.resume(tmp_path / "b" / "last.pt")
    _fit(res, gt)
    for k, v in full.model.state_dict().items():           # CPU: bit-exact
        assert torch.equal(v, res.model.state_dict()[k]), k
    ck = load_checkpoint(tmp_path / "a" / "best.pt", META)
    m = FaceGINE(GINEConfig.from_dict(ck["meta"]["architecture"]))
    m.load_state_dict(ck["model_state"])
    with pytest.raises(CheckpointMismatchError):
        load_checkpoint(tmp_path / "a" / "best.pt", {**META, "model_name": "FaceMLP"})
    with pytest.raises(CheckpointMismatchError):
        load_checkpoint(tmp_path / "a" / "best.pt",
                        {**META, "architecture": cfg(hidden_dim=32).to_dict()})


# ----------------------------------------------------------------------- frozen data / test guard
HAVE = (PROJECT_ROOT / "data/splits/train.json").exists() and \
    (PROJECT_ROOT / "results/metrics/normalization_statistics.json").exists()


@pytest.mark.skipif(not HAVE, reason="Stage 07 outputs not generated")
def test_edge_aware_loaders_are_train_val_only_and_compatible() -> None:
    settings = td.DataSettings.from_config(load_config(), in_memory=False)
    loaders = td.build_loaders(settings, preset="face_only_edge_aware")
    assert set(loaders) == {"train", "val"}
    with pytest.raises(td.TestSplitAccessError):
        td.build_dataset("test", settings, preset="face_only_edge_aware")
    d = loaders["val"].dataset.get(0)
    assert d.x.shape[1] == DN and d.edge_attr.shape[1] == DE
    m = FaceGINE(GINEConfig.for_preset(K)).eval()
    assert run(m, d).shape == (d.num_nodes, K)
