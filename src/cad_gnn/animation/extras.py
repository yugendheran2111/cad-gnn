"""Secondary media: the looping GIF timeline, the thumbnail and the contact sheet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cad_gnn.animation import message_passing as mp
from cad_gnn.animation import overlays as ov
from cad_gnn.animation.camera import Pose
from cad_gnn.animation.director import ARC, CYAN, NODE, SILVER, Director, _mix
from cad_gnn.animation.graph_scene import control_points, pulse_point
from cad_gnn.animation.renderer import FrameState, Sphere
from cad_gnn.animation.timeline import SCENES, ease

LOOP_SECONDS = 14.0
LOOP_STAGES = [(0.0, 2.6, "STEP model  ·  B-Rep faces"),
               (2.6, 4.6, "Faces become nodes  ·  shared edges connect them"),
               (4.6, 8.7, "Edge-aware message passing  ·  3 layers"),
               (8.7, 12.6, "Predicted modelling operation per face"),
               (12.6, LOOP_SECONDS, "STEP model  ·  B-Rep faces")]


class LoopDirector:
    """A self-contained loop: original -> graph -> message passing -> predictions -> original.

    The camera turns exactly 360 degrees and every state returns to its start, so the last
    frame flows into the first.
    """

    def __init__(self, director: Director) -> None:
        self.dr = director

    def state(self, t: float) -> FrameState:
        dr, d = self.dr, self.dr.d
        s = dr._base(0.0)
        s.pose = Pose(-45 + 360 * t / LOOP_SECONDS, 27, 1.2, (0.0, 0.0, 0.0), (0.0, -0.05))
        g = ease(t, 2.6, 3.8) * (1 - ease(t, 8.6, 9.8))
        p = ease(t, 8.7, 10.1) * (1 - ease(t, 12.4, 13.8))
        s.face_alpha = np.full(dr.n, 1 - 0.8 * g)
        s.face_rgb = _mix(np.tile(SILVER, (dr.n, 1)), dr.class_rgb, p * np.ones(dr.n))
        s.edge_alpha = np.full(dr.E, 0.85 * (1 - g))
        grow = np.array([ease(t, 2.7 + 1.5 * o, 3.0 + 1.5 * o) for o in dr.r.graph.grow_order])
        node_a = np.full(dr.n, g)
        dr._graph(s, node_a, NODE, 0.75 * g * np.ones(dr.m), node_scale=np.ones(dr.n),
                  arc_grow=grow if t < 6 else None)
        # Three quick layers of real inward messages towards the selected face.
        sph = []
        slot = 1.3
        nodes = dr.r.graph.anchors
        ctrl = control_points(dr.r.graph, nodes, d.centre)
        for k in (1, 2, 3):
            a = 4.75 + (k - 1) * slot
            if a <= t < a + slot:
                x = ease(t, a, a + 0.85 * slot)
                for msg in mp.layer_messages(d, k):
                    s.arc_rgb[msg.edge_row] = _mix(ARC, CYAN, 0.6)
                    sph.append(Sphere(pulse_point(dr.r.graph, nodes, ctrl, msg.edge_row,
                                                  msg.source, x), 1.3, CYAN, g))
                reach = mp.reached(d, k)
                s.node_scale = np.where(reach, 1.25, 1.0)
        s.spheres = sph
        return s

    def frame(self, t: float) -> np.ndarray:
        img = self.dr.r.render(self.state(t))
        c = ov.Canvas(img)
        for a, b, text in LOOP_STAGES:
            fade = 0.35
            op = min(ease(t, a, a + fade) if a > 0 else 1.0,
                     1 - ease(t, b - fade, b) if b < LOOP_SECONDS else 1.0)
            if op > 0.002:
                with c.layer(op) as d:
                    c.text(d, ov.SAFE_X - 40, ov.H - ov.SAFE_Y - 20, text, 46, ov.WHITE,
                           bold=True, anchor="ls")
        with c.layer(1.0) as d:
            c.text(d, ov.SAFE_X - 40, ov.SAFE_Y - 10, "CAD-GNN", 54, ov.CYAN, bold=True)
        return c.result()


def thumbnail(director: Director, out: Path) -> None:
    """Original, graph and predicted views of the bracket, side by side (1920x1080)."""
    dr = director
    r = dr.r
    assert (r.width, r.height) == (1920, 1080), "thumbnail needs a 1920x1080 renderer"
    pose = Pose(-45, 27, 0.92)
    states = []
    s0 = dr._base(0.0)
    s0.pose = pose
    states.append(s0)
    s1 = dr._base(0.0)
    s1.pose = pose
    s1.face_alpha = np.full(dr.n, 0.16)
    s1.edge_alpha = np.zeros(dr.E)
    dr._graph(s1, np.ones(dr.n), NODE, np.full(dr.m, 0.85), node_scale=np.full(dr.n, 1.3))
    s1.arc_width = 3.0
    states.append(s1)
    s2 = dr._base(0.0)
    s2.pose = pose
    s2.face_rgb = dr.class_rgb.copy()
    s2.edge_alpha = np.full(dr.E, 0.6)
    states.append(s2)
    crops = []
    for st in states:
        img = Image.fromarray(r.render(st))
        crops.append(img.crop((390, 72, 1530, 984)).resize((540, 432), Image.LANCZOS))
    canvas = Image.fromarray(r.render(_empty(dr))).convert("RGBA")
    c = ov.Canvas(np.asarray(canvas.convert("RGB")))
    x0, y0, gap = 134, 330, 52
    for i, im in enumerate(crops):
        c.img.paste(im, (x0 + i * (540 + gap), y0))
    labels = ["STEP model", f"Face graph · {dr.n} nodes", "Predicted operations"]
    with c.layer(1.0) as d:
        c.text(d, ov.SAFE_X, 80, "CAD-GNN", 96, ov.WHITE, bold=True)
        c.text(d, ov.SAFE_X + 4, 215, "Feature recognition from STEP with a graph "
               "neural network", 38, ov.CYAN)
        for i, lab in enumerate(labels):
            cx = x0 + i * (540 + gap) + 270
            c.text(d, cx, y0 + 470, lab, 38, ov.WHITE, bold=True, anchor="ma")
            if i < 2:
                ax = x0 + (i + 1) * (540 + gap) - gap / 2
                ov.arrow(d, c, ax - 18, y0 + 216, ax + 18, y0 + 216, (*ov.CYAN, 255), 5)
        c.text(d, ov.SAFE_X, 960, f"{dr.n} B-Rep faces  ·  {dr.d.directed_edges} directed "
               "edges  ·  8 operation classes  ·  FaceGINE", 32, ov.MUTED)
    Image.fromarray(c.result()).save(out, optimize=True)


def _empty(dr: Director) -> FrameState:
    s = dr._base(0.0)
    s.face_alpha = np.zeros(dr.n)
    s.edge_alpha = np.zeros(dr.E)
    return s


def contact_sheet(frames: list[tuple[str, np.ndarray]], out: Path, cols: int = 3,
                  tile_w: int = 640) -> None:
    tile_h = tile_w * 9 // 16
    label_h = 40
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), ov.NAVY)
    d = ImageDraw.Draw(sheet)
    for i, (label, fr) in enumerate(frames):
        x, y = (i % cols) * tile_w, (i // cols) * (tile_h + label_h)
        sheet.paste(Image.fromarray(fr).resize((tile_w, tile_h), Image.LANCZOS),
                    (x, y + label_h))
        d.text((x + 12, y + 8), label, font=ov.font(22, True), fill=ov.WHITE)
    sheet.save(out, optimize=True)


def representative_frames() -> list[tuple[str, int]]:
    """One frame inside each scene, chosen where its key content is on screen."""
    picks = {"opening": 0.75, "brep": 0.80, "graph": 0.62, "features": 0.55,
             "message_passing": 0.40, "classification": 0.78, "queries": 0.33,
             "results": 0.55, "closing": 0.75}
    return [(f"{sc.index}. {sc.title}", sc.start + int(picks[sc.key] * sc.frames))
            for sc in SCENES]
