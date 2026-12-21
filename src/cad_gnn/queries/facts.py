"""Per-face facts used by queries, taken from measured CAD attributes (not model inputs).

Surface types come from the exact B-Rep surface one-hot, areas from the raw measured
diagnostic ``area_mm2`` (not the normalised ``area_fraction`` model input), neighbours and
shared edges from the B-Rep adjacency. Masked measurements (unknown length units,
non-finite or non-positive area) are stored as NaN and excluded from area conditions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cad_gnn.inference.pipeline import PartResult
from cad_gnn.inference.predictor import face_details


@dataclass
class FaceFacts:
    num_faces: int
    surface: list[str]
    area_mm2: np.ndarray                  # NaN = masked / unavailable
    neighbours: list[list[int]]
    shared_edges: list[list[int]]         # CAD edge ids, parallel edges kept distinct
    boundary_edges: list[int | None]
    scale_known: bool
    class_names: list[str] | None = None
    predicted: np.ndarray | None = None
    score: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    ground_truth: np.ndarray | None = None

    @classmethod
    def from_result(cls, r: PartResult) -> FaceFacts:
        n = r.num_faces
        det = [face_details(r.bundle, f, r.scale_known) for f in range(n)]
        area = np.array([d["area_mm2"] if d["area_mm2"] is not None else np.nan for d in det],
                        dtype=float)
        area[~(area > 0)] = np.nan
        ef, eid = r.bundle.edge_faces, r.bundle.edge_ids
        shared: list[list[int]] = [[] for _ in range(n)]
        for (a, b), e in zip(ef.tolist(), eid.tolist(), strict=True):
            shared[a].append(int(e))
            if b != a:
                shared[b].append(int(e))
        p = r.predictions
        return cls(
            num_faces=n, surface=[d["surface_type"] for d in det], area_mm2=area,
            neighbours=[d["neighbours"] for d in det], shared_edges=shared,
            boundary_edges=[d["boundary_edges"] for d in det], scale_known=r.scale_known,
            class_names=list(p.class_names) if p is not None else None,
            predicted=p.predicted if p is not None else None,
            score=p.top_score if p is not None else None,
            probabilities=p.probabilities if p is not None else None,
            ground_truth=r.ground_truth.labels if r.ground_truth is not None else None)

    @property
    def has_predictions(self) -> bool:
        return self.predicted is not None

    def neighbour_count(self) -> np.ndarray:
        return np.array([len(n) for n in self.neighbours], dtype=float)

    def class_index(self, name: str) -> int:
        if self.class_names is None or name not in self.class_names:
            raise KeyError(name)
        return self.class_names.index(name)
