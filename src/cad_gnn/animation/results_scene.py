"""Experimental-results card: held-out test Macro-F1 on a true zero-based scale.

Values come from the cached Stage 10 evaluation (official eligible test split of the
Fusion 360 Gallery Segmentation Dataset, mean of 3 seeds). They are model-evaluation
results and are explicitly not bracket results.
"""

from __future__ import annotations

from typing import Any

from cad_gnn.animation import overlays as ov
from cad_gnn.animation.timeline import ease, window


def draw_results(c: ov.Canvas, res: dict[str, Any], u: float, fade_out: float = 1.0) -> None:
    x, y = ov.SAFE_X, 150
    op = window(u, 0.1, 99.0, 0.5) * fade_out
    if op <= 0.002:
        return
    with c.layer(op) as d:
        c.text(d, x, y, "Held-out test results  |  Macro-F1", 52, ov.WHITE, bold=True)
        c.text(d, x, y + 72, f"{res['test_parts']:,} CAD parts  ·  official Fusion 360 Gallery "
               f"test split  ·  mean across {res['seeds']} seeds", 30, ov.MUTED)
    names = ["Face-only MLP", "Adjacency-only GIN", "Edge-aware GINE"]
    items = [(n, res["macro_f1"][n], n == "Edge-aware GINE") for n in names]
    grow = [ease(u, 0.7 + 0.35 * i, 1.9 + 0.35 * i) for i in range(3)]
    ov.bar_chart(c, items, x, y + 170, 1100, grow, op)
    gain = res["relative_improvement_vs_mlp"] * 100
    acc = res["gine_accuracy"] * 100
    o1, o2, o3 = (ease(u, a, a + 0.5) * fade_out for a in (2.7, 3.1, 3.5))
    with c.layer(o1) as d:
        c.text(d, x, y + 560, f"+{gain:.1f} % relative Macro-F1 improvement over the "
               "face-only MLP", 38, ov.CYAN, bold=True)
    with c.layer(o2) as d:
        c.text(d, x, y + 620, f"{acc:.1f} % test accuracy (edge-aware GINE)", 38, ov.WHITE,
               bold=True)
    with c.layer(o3) as d:
        c.text(d, x, y + 690, f"Unseen designs ({res['unseen_design_parts']} parts): Macro-F1 "
               f"{res['unseen_design_macro_f1']:.3f}   ·   dataset evaluation, not the demo "
               "bracket", 27, ov.MUTED)
