"""GPU-resident graph store with index-arithmetic batching (no per-batch Python collation).

All graphs of a frozen split are concatenated once (nodes and directed edges in their
stored order, edge indices kept *local* to each graph). A batch of graph indices is built
on the device by gathering node/edge ranges and offsetting local indices, which gives
exactly the tensors ``torch_geometric.data.Batch.from_data_list`` would produce for the
same graphs in the same order (verified by :func:`check_against_pyg`): parallel edges,
isolated nodes, zero-edge graphs and disconnected components are preserved, and no edge
connects two graphs.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch_geometric.data import Batch


@dataclass
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    y: torch.Tensor
    batch: torch.Tensor       # graph index within the batch for every node
    graph_ids: torch.Tensor   # indices into GraphTensors.part_ids
    node_ids: torch.Tensor    # indices into the split's concatenated node arrays

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])


@dataclass
class GraphTensors:
    x: torch.Tensor           # float32 [N, Dn]
    y: torch.Tensor           # int64 [N]
    face_id: torch.Tensor     # int64 [N]
    edge_index: torch.Tensor  # int64 [2, E], local to each graph
    edge_attr: torch.Tensor   # float32 [E, De]
    node_ptr: torch.Tensor    # int64 [G + 1]
    edge_ptr: torch.Tensor    # int64 [G + 1]
    part_ids: list[str]
    split: str
    preset: str

    @property
    def num_graphs(self) -> int:
        return len(self.part_ids)

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def part_index(self) -> torch.Tensor:
        counts = self.node_ptr[1:] - self.node_ptr[:-1]
        return torch.repeat_interleave(torch.arange(self.num_graphs, device=counts.device),
                                       counts)

    def to(self, device: torch.device) -> GraphTensors:
        return GraphTensors(self.x.to(device), self.y.to(device), self.face_id.to(device),
                            self.edge_index.to(device), self.edge_attr.to(device),
                            self.node_ptr.to(device), self.edge_ptr.to(device),
                            self.part_ids, self.split, self.preset)

    # ------------------------------------------------------------------ batching
    def batch(self, graph_ids: torch.Tensor) -> GraphBatch:
        g = graph_ids.to(self.node_ptr.device)
        n_start, n_cnt = self.node_ptr[g], self.node_ptr[g + 1] - self.node_ptr[g]
        e_start, e_cnt = self.edge_ptr[g], self.edge_ptr[g + 1] - self.edge_ptr[g]
        n_off = torch.cumsum(n_cnt, 0) - n_cnt          # node offset of each graph in batch
        e_off = torch.cumsum(e_cnt, 0) - e_cnt
        total_n, total_e = int(n_cnt.sum()), int(e_cnt.sum())
        dev = self.x.device
        node_ids = (torch.arange(total_n, device=dev)
                    + torch.repeat_interleave(n_start - n_off, n_cnt, output_size=total_n))
        edge_ids = (torch.arange(total_e, device=dev)
                    + torch.repeat_interleave(e_start - e_off, e_cnt, output_size=total_e))
        shift = torch.repeat_interleave(n_off, e_cnt, output_size=total_e)
        local = torch.arange(len(g), device=dev)
        return GraphBatch(
            x=self.x[node_ids], edge_index=self.edge_index[:, edge_ids] + shift,
            edge_attr=self.edge_attr[edge_ids], y=self.y[node_ids],
            batch=torch.repeat_interleave(local, n_cnt, output_size=total_n),
            graph_ids=g, node_ids=node_ids)

    def batches(self, batch_size: int, shuffle: bool, seed: int = 0,
                epoch: int = 0) -> Iterator[GraphBatch]:
        """Graph-level mini-batches; the shuffle is a pure function of (seed, epoch)."""
        n = self.num_graphs
        if shuffle:
            gen = torch.Generator()
            gen.manual_seed(seed * 100_003 + epoch)
            order = torch.randperm(n, generator=gen)
        else:
            order = torch.arange(n)
        for s in range(0, n, batch_size):
            yield self.batch(order[s:s + batch_size])


def stack_dataset(ds, split: str) -> GraphTensors:  # noqa: ANN001
    """Concatenate every graph of a :class:`CADGraphDataset` (stored order)."""
    xs, ys, fids, eis, eas = [], [], [], [], []
    n_cnt, e_cnt = [], []
    for i, pid in enumerate(ds.part_ids):
        d = ds.get(i)
        if d.part_id != pid:
            raise RuntimeError(f"order mismatch at {i}: {d.part_id} != {pid}")
        xs.append(d.x)
        ys.append(d.y)
        fids.append(d.face_id)
        eis.append(d.edge_index)
        eas.append(d.edge_attr)
        n_cnt.append(d.num_nodes)
        e_cnt.append(d.edge_index.shape[1])
    node_ptr = torch.zeros(len(n_cnt) + 1, dtype=torch.long)
    node_ptr[1:] = torch.tensor(n_cnt).cumsum(0)
    edge_ptr = torch.zeros(len(e_cnt) + 1, dtype=torch.long)
    edge_ptr[1:] = torch.tensor(e_cnt).cumsum(0)
    return GraphTensors(torch.cat(xs).contiguous(), torch.cat(ys), torch.cat(fids),
                        torch.cat(eis, 1).contiguous(), torch.cat(eas).contiguous(),
                        node_ptr, edge_ptr, list(ds.part_ids), split, ds.preset.name)


def check_against_pyg(gt: GraphTensors, ds, graph_ids: list[int]) -> None:  # noqa: ANN001
    """Raise unless the fast batch equals PyG's collation of the same graphs."""
    ref = Batch.from_data_list([ds.get(i) for i in graph_ids])
    b = gt.batch(torch.tensor(graph_ids))
    for name in ("x", "edge_index", "edge_attr", "y", "batch"):
        got = getattr(b, name).cpu()
        exp = getattr(ref, name).cpu()
        if not torch.equal(got, exp):
            raise AssertionError(f"fast batching differs from PyG in {name!r}")


def save_graphs(gt: GraphTensors, path, key: str) -> None:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"key": key, "x": gt.x, "y": gt.y, "face_id": gt.face_id,
                "edge_index": gt.edge_index, "edge_attr": gt.edge_attr,
                "node_ptr": gt.node_ptr, "edge_ptr": gt.edge_ptr, "part_ids": gt.part_ids,
                "split": gt.split, "preset": gt.preset}, tmp)
    tmp.replace(path)


def load_graphs(path, key: str) -> GraphTensors | None:  # noqa: ANN001
    if not path.exists():
        return None
    d = torch.load(path, weights_only=True)
    if d.get("key") != key:
        return None
    return GraphTensors(d["x"], d["y"], d["face_id"], d["edge_index"], d["edge_attr"],
                        d["node_ptr"], d["edge_ptr"], list(d["part_ids"]), d["split"],
                        d["preset"])
