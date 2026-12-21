"""GINEConv compatibility smoke test (forward + backward on one batch; NOT training).

Node features are projected to the hidden width; ``GINEConv(edge_dim=...)`` projects edge
attributes internally, so node and edge dimensions may differ. No self-loops are added:
the GIN update ``nn((1 + eps) * x_i + sum_j ReLU(x_j + W e_ji))`` already includes the
centre node. The loss is a label-free dummy (mean squared output) used only to obtain
gradients; no labels are attached at this stage.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_mean_pool


class TinyGINE(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 64, layers: int = 2) -> None:
        super().__init__()
        self.inp = nn.Linear(node_dim, hidden)
        self.convs = nn.ModuleList(
            GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden)), edge_dim=edge_dim)
            for _ in range(layers))
        self.out = nn.Linear(hidden, 1)

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(batch.x)
        for conv in self.convs:
            h = torch.relu(conv(h, batch.edge_index, batch.edge_attr))
        node_out = self.out(h)
        return node_out, global_mean_pool(node_out, batch.batch)


def gine_smoke_test(batch: Batch, device: str | None = None, seed: int = 42) -> dict[str, Any]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = TinyGINE(batch.x.size(1), batch.edge_attr.size(1)).to(device)
    b = batch.to(device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    node_out, graph_out = model(b)
    loss = node_out.pow(2).mean() + graph_out.pow(2).mean()
    loss.backward()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    grads = [p.grad for p in model.parameters()]
    return {
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "graphs": int(b.num_graphs), "nodes": int(b.num_nodes),
        "directed_edges": int(b.edge_index.size(1)),
        "node_dim": int(b.x.size(1)), "edge_dim": int(b.edge_attr.size(1)),
        "node_out_shape": list(node_out.shape), "graph_out_shape": list(graph_out.shape),
        "loss": float(loss.detach()),
        "all_grads_present": all(g is not None for g in grads),
        "all_grads_finite": all(g is not None and bool(torch.isfinite(g).all()) for g in grads),
        "params": int(sum(p.numel() for p in model.parameters())),
        "forward_backward_s": round(elapsed, 4),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if device.startswith("cuda") else None,
    }
