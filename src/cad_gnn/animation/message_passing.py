"""Message-passing choreography over the real face-adjacency graph.

The animation shows the receptive field of one face growing by one hop per GINEConv layer.
At layer ``k`` messages travel along every real shared edge that connects hop ``j`` to hop
``j - 1`` for ``j <= k`` (hop 0 = the selected face). Pulse timing is illustrative; the
connectivity is exact. GINEConv sums neighbour messages; nothing here depicts attention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cad_gnn.animation.data import AnimationData

PHASES = ("Message", "Aggregate (Σ)", "Update")


@dataclass(frozen=True)
class Message:
    edge_row: int     # row in AnimationData.shared_edges
    source: int
    target: int
    hop: int          # hop of the source (1..3)


def hop_of(data: AnimationData) -> np.ndarray:
    h = np.full(data.num_faces, -1)
    h[data.mp_centre] = 0
    for k, nodes in enumerate(data.hops, start=1):
        h[nodes] = k
    return h


def layer_messages(data: AnimationData, layer: int) -> list[Message]:
    """Inward messages active at ``layer`` (1..3): hop j -> hop j-1 for all j <= layer."""
    h = hop_of(data)
    out = []
    for i, (a, b) in enumerate(data.shared_edges):
        a, b = int(a), int(b)
        for s, t in ((a, b), (b, a)):
            if 1 <= h[s] <= layer and h[t] == h[s] - 1:
                out.append(Message(i, s, t, int(h[s])))
    return out


def reached(data: AnimationData, layer: int) -> np.ndarray:
    """Boolean mask of faces inside the selected face's receptive field after ``layer``."""
    h = hop_of(data)
    return (h >= 0) & (h <= layer)


def phase(u: float, length: float) -> tuple[int, float]:
    """Phase index (0 message, 1 aggregate, 2 update) and progress within a layer slot."""
    x = u / length
    if x < 0.55:
        return 0, x / 0.55
    if x < 0.75:
        return 1, (x - 0.55) / 0.2
    return 2, min((x - 0.75) / 0.25, 1.0)
