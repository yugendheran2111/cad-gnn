"""The storyboard: frame index -> 3-D frame state + 2-D overlays.

Every value is a pure function of the frame index. Scenes hand over continuously: each one
starts from the state the previous one ends in, and one camera spline spans the whole
video. Colours of predicted faces come only from the deployed model's predictions.
"""

from __future__ import annotations

import colorsys

import numpy as np

from cad_gnn.animation import message_passing as mp
from cad_gnn.animation import overlays as ov
from cad_gnn.animation import query_scene as qs
from cad_gnn.animation.camera import Key, Pose, interpolate
from cad_gnn.animation.data import AnimationData
from cad_gnn.animation.graph_scene import control_points, pulse_point
from cad_gnn.animation.renderer import FrameState, Renderer, Sphere, hex_rgb
from cad_gnn.animation.results_scene import draw_results
from cad_gnn.animation.timeline import FPS, SCENE_BY_KEY, ease, lerp, scene_at, window

SILVER = hex_rgb("#B9C3D0")
GHOST = hex_rgb("#8494AA")
EDGE_DARK = hex_rgb("#26354D")
CYAN = hex_rgb("#38BDF8")
NODE = hex_rgb("#7DD3FC")
NODE_DIM = hex_rgb("#5B6B82")
ARC = hex_rgb("#6E93B8")
AMBER = hex_rgb("#FBBF24")
WHITE = hex_rgb("#F1F5F9")
AUTHOR = "Yugendheran Kumaran Thirumurugan"


def _mix(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    t = np.asarray(t, float)
    if t.ndim == 1:
        t = t[:, None]
    return a + (b - a) * t


class Director:
    def __init__(self, data: AnimationData, renderer: Renderer) -> None:
        from cad_gnn.visualization.palette import class_colour

        self.d, self.r = data, renderer
        n = data.num_faces
        self.n, self.m = n, len(data.shared_edges)
        self.E = len(data.edge_polylines)
        self.class_rgb = np.array([hex_rgb(class_colour(int(k))) for k in data.predicted])
        self.class_hex = {name: tuple(int(v * 255 + 0.5) for v in hex_rgb(class_colour(i)))
                          for i, name in enumerate(data.class_names)}
        # Face segmentation palette: restrained steel/cyan tones, deliberately not the
        # operation-class palette (these are face identities, not predictions).
        seg = []
        for f in range(n):
            g = (f * 0.61803398875) % 1.0
            seg.append(colorsys.hsv_to_rgb(0.53 + 0.12 * g, 0.30 + 0.35 * ((f * 0.37) % 1),
                                           0.62 + 0.33 * ((f * 0.7548776662) % 1)))
        self.seg_rgb = np.array(seg)
        tri = data.points[data.triangles]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                                    axis=1)
        self.face_area = np.bincount(data.tri_face, weights=area, minlength=n)
        st = np.array(data.surface_types)
        self.rep_plane = int(np.argmax(np.where(st == "plane", self.face_area, -1) *
                                       (data.face_normals[:, 2] > 0.5)))
        self.rep_cyl = int(np.argmax(np.where(st == "cylinder", self.face_area, -1)))
        self.rep_fillet = data.focus_node     # R3 cylindrical fillet surface (kappa from data)
        self.hop = mp.hop_of(data)
        self.msgs = {k: mp.layer_messages(data, k) for k in (1, 2, 3)}
        # Classification wave order: graph distance from the message-passing centre.
        far = np.where(self.hop >= 0, self.hop, 4)
        self.wave = far + 0.15 * (np.arange(n) % 7) / 7
        self.wave = (self.wave - self.wave.min()) / (np.ptp(self.wave) + 1e-9)
        self.present = [(k, self.class_hex[k], c) for k, c in
                        zip(data.class_names, np.bincount(data.predicted,
                                                          minlength=len(data.class_names)),
                            strict=True) if c > 0]
        self.present.sort(key=lambda e: -e[2])
        q1, q2 = data.queries
        self.q1, self.q2 = q1, q2
        self.focus_edge_cad = int(data.shared_edge_ids[data.focus_edge])
        self.focus_poly = int(np.flatnonzero(data.edge_ids == self.focus_edge_cad)[0])
        f7 = data.anchors[data.focus_node] - data.centre
        self.keys = self._camera_keys(tuple(f7))

    # ------------------------------------------------------------------ camera
    @staticmethod
    def _camera_keys(f7: tuple[float, float, float]) -> list[Key]:
        z = (0.0, 0.0, 0.0)
        half = tuple(0.35 * v for v in f7)
        left = (-0.26, 0.0)
        return [
            Key(0.0, Pose(-80, 20, 1.08, z, left)),
            Key(5.0, Pose(-58, 26, 1.00, z, left)),
            Key(12.0, Pose(-32, 31, 1.00, z, left)),
            Key(19.6, Pose(-50, 37, 1.18, z, (-0.30, 0.0))),
            Key(21.8, Pose(-40, 27, 0.64, f7, (0.0, 0.04))),
            Key(26.2, Pose(-32, 29, 0.64, f7, (0.0, 0.04))),
            Key(28.2, Pose(-55, 33, 1.40, half, (-0.42, -0.36))),
            Key(36.6, Pose(-82, 30, 1.40, half, (-0.42, -0.36))),
            Key(39.2, Pose(-52, 27, 1.00, z, left)),
            Key(44.0, Pose(-30, 29, 1.00, z, left)),
            Key(45.0, Pose(-36, 30, 1.08, z, (-0.12, -0.06))),
            Key(51.0, Pose(-56, 29, 1.08, z, (-0.12, -0.06))),
            Key(52.4, Pose(-62, 24, 1.60, z, (-0.64, 0.0))),
            Key(57.0, Pose(-40, 24, 1.60, z, (-0.64, 0.0))),
            Key(58.2, Pose(-44, 26, 1.20, z, (-0.44, 0.0))),
            Key(60.0, Pose(-30, 27, 1.20, z, (-0.44, 0.0))),
        ]

    def pose(self, t: float) -> Pose:
        return interpolate(self.keys, t)

    # ------------------------------------------------------------------ base state
    def _base(self, t: float) -> FrameState:
        n, E = self.n, self.E
        return FrameState(
            pose=self.pose(t), face_rgb=np.tile(SILVER, (n, 1)), face_alpha=np.ones(n),
            explode=np.zeros(n), edge_reveal=1.0, edge_rgb=np.tile(EDGE_DARK, (E, 1)),
            edge_alpha=np.full(E, 0.85), edge_width=1.6)

    def _graph(self, s: FrameState, node_alpha, node_rgb, arc_alpha, arc_rgb=None,
               node_scale=None, arc_grow=None) -> None:
        n, m = self.n, self.m
        s.node_alpha = np.broadcast_to(np.asarray(node_alpha, float), (n,)).copy()
        s.node_rgb = np.broadcast_to(np.asarray(node_rgb, float), (n, 3)).copy()
        s.node_scale = (np.ones(n) if node_scale is None
                        else np.broadcast_to(np.asarray(node_scale, float), (n,)).copy())
        s.arc_alpha = np.broadcast_to(np.asarray(arc_alpha, float), (m,)).copy()
        s.arc_rgb = np.broadcast_to(np.asarray(ARC if arc_rgb is None else arc_rgb, float),
                                    (m, 3)).copy()
        s.arc_grow = np.ones(m) if arc_grow is None else np.asarray(arc_grow, float)

    # ------------------------------------------------------------------ frames
    def frame(self, f: int) -> np.ndarray:
        state, overlay = self.compose(f)
        img = self.r.render(state)
        c = ov.Canvas(img)
        overlay(c)
        return c.result()

    def compose(self, f: int):
        sc = scene_at(f)
        t = f / FPS
        return getattr(self, f"_s_{sc.key}")(t, t - sc.start / FPS)

    # 1 ---------------------------------------------------------------- opening
    def _s_opening(self, t: float, u: float):
        s = self._base(t)

        def ov_(c: ov.Canvas) -> None:
            c.scrim(window(u, 0.0, 5.2, 0.5) * 0.9)
            a = window(u, 0.25, 2.55, 0.45)
            ov.caption(c, "Can AI understand", "", a, y=360, size=78, rise=ease(u, 0.25, 0.9))
            ov.caption(c, "a CAD model?", "", a, y=455, size=78, rise=ease(u, 0.25, 0.9))
            b = window(u, 2.75, 5.35, 0.45)
            if b > 0.002:
                with c.layer(b) as d:
                    dy = 16 * (1 - ease(u, 2.75, 3.4))
                    c.text(d, ov.SAFE_X, 330 + dy, "CAD-GNN", 120, ov.WHITE, bold=True)
                    c.text(d, ov.SAFE_X + 4, 480 + dy, "Feature Recognition from STEP", 50,
                           ov.CYAN)
                ov.accent_rule(c, ov.SAFE_X + 4, 565, 160 * ease(u, 3.0, 3.8), b)
        return s, ov_

    # 2 ---------------------------------------------------------------- B-Rep
    def _s_brep(self, t: float, u: float):
        s = self._base(t)
        cad = self.r.cad
        sweep = ease(u, 0.3, 2.9) * 1.25 - 0.1
        lit = np.clip((sweep - cad.edge_rank) * 5, 0, 1)
        glow_end = ease(u, 6.2, 7.0)
        s.edge_rgb = _mix(EDGE_DARK, CYAN, lit)
        s.edge_alpha = 0.85 + 0.12 * lit - 0.35 * glow_end * lit
        s.edge_width = 1.6 + 1.2 * lit.mean()
        # Representative surfaces, one after another.
        reps = [(self.rep_plane, 2.9), (self.rep_cyl, 3.45), (self.rep_fillet, 4.0)]
        rgb = s.face_rgb.copy()
        hl = window(u, 2.9, 5.0, 0.4)
        for face, start in reps:
            w = ease(u, start, start + 0.4) * (1 - ease(u, 4.6, 5.0))
            rgb[face] = _mix(SILVER, CYAN, 0.6 * w)
        rgb = _mix(rgb, rgb * 0.82, hl * np.ones(self.n))
        for face, _ in reps:
            rgb[face] = _mix(SILVER, CYAN, 0.6 * (1 - ease(u, 4.6, 5.0)) * ease(u, 2.9, 3.3))
        # Segmentation: every B-Rep face gets its own tone and separates along its direction.
        seg = ease(u, 4.7, 5.5) * (1 - ease(u, 6.4, 7.0))
        s.face_rgb = _mix(rgb, self.seg_rgb, seg * np.ones(self.n))
        s.explode = np.full(self.n, 7.0 * ease(u, 4.8, 5.9) * (1 - ease(u, 6.2, 7.0)))
        tags_reps = [(self.rep_plane, "Planar face", 3.0), (self.rep_cyl, "Cylindrical face", 3.55),
                     (self.rep_fillet, "Fillet surface (R 3 mm)", 4.1)]
        id_faces = [self.rep_plane, self.rep_cyl, self.rep_fillet, 38, 25, 0]

        def ov_(c: ov.Canvas) -> None:
            c.scrim(0.75)
            ov.caption(c, "From STEP geometry", "to B-Rep topology", window(u, 0.3, 6.9, 0.5),
                       y=150, size=60, sub_size=60, rise=ease(u, 0.3, 1.0))
            with c.layer(window(u, 0.4, 6.9, 0.5)) as d:
                c.text(d, ov.SAFE_X, 310, "STEP file  →  OpenCascade  →  faces, edges, "
                       "adjacency", 30, ov.MUTED)
            pts = self.r.project(self.d.anchors[[f for f, _, _ in tags_reps]])
            for (_f, label, start), p in zip(tags_reps, pts, strict=True):
                ov.tag(c, p[0] / c.s, p[1] / c.s, label, window(u, start, 4.9, 0.3))
            ids = self.r.project(self.d.anchors[id_faces] +
                                 self.r.cad.explode_dir[id_faces] * s.explode[0])
            for face, p in zip(id_faces, ids, strict=True):
                ov.tag(c, p[0] / c.s, p[1] / c.s, f"Face {face}", window(u, 5.2, 6.5, 0.3))
            ov.stat_chips(c, [(f"{self.n}", "B-Rep faces"),
                              (f"{self.m}", "shared CAD edges")], ov.SAFE_X, 820,
                          [window(u, 5.0, 6.95, 0.4), window(u, 5.4, 6.95, 0.4)])
        return s, ov_

    # 3 ---------------------------------------------------------------- graph
    def _s_graph(self, t: float, u: float):
        s = self._base(t)
        g = self.r.graph
        s.face_alpha = np.full(self.n, lerp(1.0, 0.2, ease(u, 0.3, 2.0)) -
                               0.13 * ease(u, 5.6, 7.2))
        s.specular = 0.35
        s.edge_rgb = np.tile(CYAN, (self.E, 1))
        s.edge_alpha = np.full(self.E, 0.62 * (1 - ease(u, 0.2, 2.2)))
        s.edge_width = 2.2
        node_t = 0.6 + 1.1 * self._node_order()
        na = np.array([ease(u, a, a + 0.35) for a in node_t])
        scale = 1.0 + 0.5 * (1 - np.array([ease(u, a + 0.1, a + 0.6) for a in node_t]))
        grow = np.array([ease(u, 1.9 + 2.7 * o, 2.35 + 2.7 * o) for o in g.grow_order])
        self._graph(s, na, NODE, np.full(self.m, 0.78), node_scale=scale, arc_grow=grow)
        s.layout = ease(u, 5.6, 7.6)
        # Bidirectional messaging on three shared edges of the selected face.
        demo = [r for r in range(self.m) if self.d.mp_centre in self.d.shared_edges[r]][:3]
        bw = window(u, 4.9, 6.9, 0.35)
        nodes = self.r.node_positions(s)
        ctrl = control_points(g, nodes, self.d.centre)
        sph = []
        for r in demo:
            a, b = (int(v) for v in self.d.shared_edges[r])
            x = ease(u, 5.0, 6.2)
            s.arc_rgb[r] = _mix(ARC, WHITE, bw)
            for src, col in ((a, CYAN), (b, AMBER)):
                p = pulse_point(g, nodes, ctrl, r, src, x)
                sph.append(Sphere(p, 2.2, col, bw))
        s.spheres = sph
        s.arc_alpha[demo] = 0.78 + 0.2 * bw

        def ov_(c: ov.Canvas) -> None:
            c.scrim(0.75)
            ov.caption(c, "Every face becomes a node", "", window(u, 0.4, 3.5, 0.4), y=150,
                       size=58, rise=ease(u, 0.4, 1.0))
            ov.caption(c, "Shared edges define connectivity", "", window(u, 3.3, 6.5, 0.35),
                       y=150, size=58, rise=ease(u, 3.3, 3.9))
            with c.layer(window(u, 4.9, 6.5, 0.3)) as d:
                c.text(d, ov.SAFE_X, 245, "one shared CAD edge = two directed graph edges",
                       32, ov.MUTED)
                d.ellipse((*c.xy(ov.SAFE_X, 300), *c.xy(ov.SAFE_X + 22, 322)),
                          fill=(*ov.CYAN, 255))
                c.text(d, ov.SAFE_X + 34, 311, "message A → B", 28, ov.WHITE, anchor="lm")
                d.ellipse((*c.xy(ov.SAFE_X + 300, 300), *c.xy(ov.SAFE_X + 322, 322)),
                          fill=(*ov.AMBER, 255))
                c.text(d, ov.SAFE_X + 334, 311, "message B → A", 28, ov.WHITE, anchor="lm")
            ov.caption(c, f"{self.n} nodes  |  {self.d.directed_edges} directed edges",
                       "spatial face-adjacency graph of the real part",
                       window(u, 6.6, 8.1, 0.3), y=150, size=58, rise=ease(u, 6.6, 7.1))
        return s, ov_

    def _node_order(self) -> np.ndarray:
        if not hasattr(self, "_norder"):
            # Nodes appear in the same breadth-first wave as the arcs.
            g = self.r.graph
            first = np.full(self.n, 1.0)
            for o, (a, b) in zip(g.grow_order, g.pairs, strict=True):
                first[a] = min(first[a], o)
                first[b] = min(first[b], o)
            self._norder = first
        return self._norder

    # 4 ---------------------------------------------------------------- features
    def _s_features(self, t: float, u: float):
        s = self._base(t)
        d = self.d
        fn, fe = d.focus_node, d.focus_edge
        other = int(set(d.shared_edges[fe].tolist()).difference({fn}).pop())
        dim = ease(u, 0.2, 1.0) * (1 - ease(u, 6.3, 7.0))
        s.face_alpha = np.full(self.n, 0.07)
        s.face_alpha[[fn, other]] = 0.07 + 0.78 * dim
        s.face_rgb[fn] = _mix(SILVER, CYAN, 0.75)
        s.face_rgb[other] = _mix(SILVER, AMBER, 0.25)
        s.specular = 0.3
        s.edge_alpha = np.zeros(self.E)
        s.edge_alpha[self.focus_poly] = dim
        s.edge_rgb = np.tile(AMBER, (self.E, 1))
        s.edge_width = 5.0
        s.layout = 1.0 - ease(u, 0.0, 1.0)
        na = np.full(self.n, lerp(1.0, 0.22, dim))
        na[[fn, other]] = 1.0
        rgb = np.tile(NODE, (self.n, 1))
        rgb[other] = _mix(NODE, AMBER, dim)
        scale = np.ones(self.n)
        scale[fn] = 1 + 0.8 * dim
        aa = np.full(self.m, lerp(0.78, 0.1, dim))
        aa[fe] = 0.78 + 0.22 * dim
        self._graph(s, na, rgb, aa, node_scale=scale)
        s.arc_rgb[fe] = _mix(ARC, AMBER, dim)
        ne, ee = d.node_example, d.edge_example
        k = ne["k_max_per_mm"]
        node_rows = [("Surface type", ne["surface_type"]),
                     ("Normalized area", f"{ne['area_fraction']:.4f}  ({ne['area_mm2']:.1f} mm²)"),
                     ("Centroid", "({:.1f}, {:.1f}, {:.1f}) mm".format(*ne["centroid_mm"])),
                     ("Surface normal", "({:.2f}, {:.2f}, {:.2f})".format(*ne["normal"])),
                     ("Curvature", f"κ max {k:.3f} /mm  (R {1 / k:.1f} mm)" if k else "0 (flat)")]
        edge_rows = [("Curve type", ee["curve_type"]),
                     ("Normalized length", f"{ee['length_over_diag']:.3f}  "
                                           f"({ee['length_mm']:.1f} mm)"),
                     ("Dihedral angle", f"{ee['dihedral_deg']:.1f}°"),
                     ("Convexity", ee["convexity"]),
                     ("Tangency", "tangent" if ee["tangent"] else "not tangent")]
        out = 1 - ease(u, 6.3, 6.95)

        def panel(c, x, title, rows, colour, start, op):
            if op <= 0.002:
                return
            with c.layer(op) as dr:
                c.panel(dr, (x, 150, x + 560, 150 + 92 + 66 * len(rows)), radius=18)
                c.text(dr, x + 28, 178, title, 30, colour, bold=True)
            for i, (kk, vv) in enumerate(rows):
                a = ease(u, start + 0.22 * i, start + 0.22 * i + 0.35) * op
                with c.layer(a) as dr:
                    yy = 250 + 66 * i
                    c.text(dr, x + 28, yy, kk, 26, ov.MUTED)
                    c.text(dr, x + 28, yy + 30, vv, 28, ov.WHITE, bold=True)

        def ov_(c: ov.Canvas) -> None:
            panel(c, ov.SAFE_X, f"NODE FEATURES · face {fn}", node_rows, ov.CYAN, 0.9,
                  ease(u, 0.6, 1.1) * out)
            panel(c, ov.W - ov.SAFE_X - 560, f"EDGE FEATURES · faces {fn}–{other}", edge_rows,
                  ov.AMBER, 1.3, ease(u, 1.0, 1.5) * out)
            o = ease(u, 3.1, 3.6) * out
            with c.layer(o) as dr:
                c.text(dr, ov.SAFE_X, 790, f"X:  {d.num_faces} × {d.node_dim}", 40,
                       ov.CYAN, bold=True)
                c.text(dr, ov.W - ov.SAFE_X - 560, 790,
                       f"Edge attributes:  {d.directed_edges} × {d.edge_dim}", 40, ov.AMBER,
                       bold=True)
            ov.heat_strip(c, d.node_vector, ov.SAFE_X, 890, 560 / d.node_dim, 46, ov.CYAN,
                          o, ease(u, 3.5, 4.6), f"face {fn}: {d.node_dim} normalised inputs")
            ov.heat_strip(c, d.edge_vector, ov.W - ov.SAFE_X - 560, 890, 560 / d.edge_dim, 46,
                          ov.AMBER, o, ease(u, 3.8, 4.9),
                          f"edge {fn}→{other}: {d.edge_dim} normalised inputs")
            with c.layer(ease(u, 4.6, 5.1) * out) as dr:
                c.text(dr, ov.W / 2, ov.H - ov.SAFE_Y + 10, "Physical values shown for "
                       "reading; the model receives dimensionless, normalised features",
                       24, ov.DIM, anchor="ms")
        return s, ov_

    # 5 ---------------------------------------------------------------- message passing
    def _s_message_passing(self, t: float, u: float):
        s = self._base(t)
        d = self.d
        s.face_alpha = np.full(self.n, 0.06)
        s.specular = 0.2
        s.edge_alpha = np.zeros(self.E)
        s.layout = 0.0
        slot, t0 = 2.55, 0.7
        layer = int(np.clip((u - t0) // slot + 1, 0, 3)) if u >= t0 else 0
        reached = mp.reached(d, max(layer - 1, 0)) if layer else mp.reached(d, 0)
        lu = (u - t0) - (layer - 1) * slot if layer else 0.0
        ph, pp = mp.phase(lu, slot) if layer else (-1, 0.0)
        done = u >= t0 + 3 * slot
        if layer and ph == 2:
            reached = mp.reached(d, layer) if pp > 0.5 else reached
        if done:
            reached = mp.reached(d, 3)
        node_rgb = np.where(reached[:, None], NODE, NODE_DIM)
        na = np.where(reached, 1.0, 0.7)
        scale = np.where(reached, 1.1, 0.9)
        scale[d.mp_centre] = 1.9
        node_rgb[d.mp_centre] = WHITE
        arc_a = np.full(self.m, 0.22)
        arc_rgb = np.tile(ARC, (self.m, 1))
        sph = [Sphere(self.r.graph.anchors[d.mp_centre], 4.2 + 1.2 * (ph == 1) * pp, CYAN,
                      0.16 + 0.22 * (ph == 1))]
        if layer and not done:
            nodes = self.r.graph.anchors
            ctrl = control_points(self.r.graph, nodes, d.centre)
            for msg in self.msgs[layer]:
                arc_a[msg.edge_row] = 0.85
                arc_rgb[msg.edge_row] = _mix(ARC, CYAN, 0.6)
                if ph == 0:
                    x = ease(pp, 0.15, 1.0)
                    sph.append(Sphere(pulse_point(self.r.graph, nodes, ctrl, msg.edge_row,
                                                  msg.source, x), 1.25, CYAN, 0.95))
                elif ph == 1:
                    scale[msg.target] = max(scale[msg.target], 1.1 + 0.5 * (1 - abs(2 * pp - 1)))
        self._graph(s, na, node_rgb, arc_a, arc_rgb=arc_rgb, node_scale=scale)
        s.spheres = sph
        titles = ["Layer 1 — Local geometry", "Layer 2 — Neighbourhood context",
                  "Layer 3 — Extended context"]
        hidden_rows = ["Encoder", "Layer 1", "Layer 2", "Layer 3"]

        def ov_(c: ov.Canvas) -> None:
            c.scrim(0.6, extent=0.5)
            ov.caption(c, "Message passing", "three edge-aware GINEConv layers",
                       window(u, 0.1, 0.9, 0.3), y=140, size=58)
            for k in (1, 2, 3):
                a = window(u, t0 + (k - 1) * slot, t0 + k * slot + (0.6 if k == 3 else 0.05),
                           0.25)
                if k == 3:
                    a = max(a, ease(u, t0 + 2 * slot, t0 + 2 * slot + 0.25) *
                            (1 - ease(u, 9.6, 10.0)))
                ov.caption(c, titles[k - 1], f"receptive field of face {d.mp_centre}: "
                           f"{int(mp.reached(d, k).sum())} of {d.num_faces} faces", a, y=140,
                           size=54)
            if layer and not done:
                with c.layer(1.0) as dr:
                    x = ov.SAFE_X
                    for i, name in enumerate(mp.PHASES):
                        on = i == ph
                        c.text(dr, x, 300, f"{i + 1}  {name}", 30,
                               ov.CYAN if on else ov.DIM, bold=on)
                        x += c.text_width(f"{i + 1}  {name}", 30, on) + 44
            # Real hidden state of the selected face after each block (64 channels).
            hx, hy = ov.SAFE_X + 24, 380
            op = ease(u, 0.4, 0.9) * (1 - ease(u, 9.5, 10.0))
            with c.layer(op) as dr:
                c.panel(dr, (hx - 24, hy - 20, hx + 600, hy + 300), radius=18)
                c.text(dr, hx, hy, f"Hidden state of face {d.mp_centre}", 28, ov.WHITE,
                       bold=True)
                c.text(dr, hx, hy + 38, f"{d.hidden_dim} channels · real activations "
                       "(forward hooks)", 22, ov.MUTED)
            for i, name in enumerate(hidden_rows):
                vis = ease(u, 0.5 + (i > 0) * (t0 + (i - 1) * slot + 0.75 * slot - 0.5),
                           0.9 + (i > 0) * (t0 + (i - 1) * slot + 0.75 * slot - 0.5)) * op
                with c.layer(vis) as dr:
                    c.text(dr, hx, hy + 118 + 52 * i - 14, name, 22, ov.MUTED)
                ov.heat_strip(c, d.hidden[i][d.mp_centre], hx + 110, hy + 100 + 52 * i,
                              470 / d.hidden_dim, 30, ov.CYAN, vis)
            active = 0 if u < t0 else (4 if done else layer)
            ov.architecture(c, 230, 820, active, ease(u, 0.3, 0.8) * (1 - ease(u, 9.5, 10.0)),
                            {"node": d.node_dim, "hidden": d.hidden_dim, "edge": d.edge_dim,
                             "classes": len(d.class_names)}, d.num_parameters)
            with c.layer(ease(u, 1.0, 1.5) * (1 - ease(u, 9.5, 10.0))) as dr:
                c.text(dr, ov.W / 2, ov.H - 30, "Pulses follow real graph edges; timing is "
                       "illustrative. GINEConv sums neighbour messages (no attention).", 22,
                       ov.DIM, anchor="ms")
        return s, ov_

    # 6 ---------------------------------------------------------------- classification
    def _s_classification(self, t: float, u: float):
        s = self._base(t)
        cad_in = ease(u, 0.2, 1.8)
        s.face_alpha = np.full(self.n, lerp(0.06, 1.0, cad_in))
        s.edge_alpha = np.full(self.E, 0.6 * cad_in)
        s.specular = lerp(0.2, 0.45, cad_in)
        w = np.array([ease(u, 1.5 + 2.6 * o, 2.1 + 2.6 * o) for o in self.wave])
        flash = np.clip(1 - np.abs(w - 0.5) * 2, 0, 1) * 0.25
        s.face_rgb = _mix(_mix(SILVER, self.class_rgb, w), WHITE, flash)
        gout = 1 - ease(u, 0.0, 1.3)
        reached = mp.reached(self.d, 3)
        self._graph(s, np.full(self.n, gout), np.where(reached[:, None], NODE, NODE_DIM),
                    np.full(self.m, 0.22 * gout))

        def ov_(c: ov.Canvas) -> None:
            c.scrim(0.7)
            ov.caption(c, "Face-level modelling", "operation recognition",
                       window(u, 0.5, 9.9, 0.5), y=150, size=60, sub_size=60,
                       rise=ease(u, 0.5, 1.2))
            ov.legend(c, self.present, ov.SAFE_X, 360, ease(u, 3.3, 3.9),
                      title="PREDICTED FACES (61)")
            with c.layer(ease(u, 4.0, 4.6)) as dr:
                c.text(dr, ov.SAFE_X, 760, "Deployed FaceGINE predictions on the original "
                       "bracket", 26, ov.MUTED)
                c.text(dr, ov.SAFE_X, 796, "No verified face labels exist for this part, so "
                       "no accuracy is claimed", 26, ov.MUTED)
        return s, ov_

    # 7 ---------------------------------------------------------------- queries
    def _s_queries(self, t: float, u: float):
        s = self._base(t)
        s.face_rgb = self.class_rgb.copy()
        s.edge_alpha = np.full(self.E, 0.6)
        q1f, q2f = np.zeros(self.n, bool), np.zeros(self.n, bool)
        q1f[self.q1["faces"]] = True
        q2f[self.q2["faces"]] = True
        h1 = ease(u, 2.0, 2.5) * (1 - ease(u, 3.6, 4.0))
        h2 = ease(u, 4.9, 5.4) * (1 - ease(u, 6.2, 6.9))
        ghost = np.maximum(h1 * ~q1f, h2 * ~q2f)
        s.face_alpha = 1 - 0.86 * ghost
        s.face_rgb = _mix(s.face_rgb, GHOST, 0.8 * ghost)
        s.edge_alpha = 0.6 * (1 - 0.85 * np.maximum(h1, h2)) * np.ones(self.E)
        q1t, q2t = self.q1["query"], self.q2["query"]

        def ov_(c: ov.Canvas) -> None:
            c.scrim(0.55)
            ov.caption(c, "Explore CAD geometry", "using plain English",
                       window(u, 0.2, 6.95, 0.4), y=150, size=60, sub_size=60,
                       rise=ease(u, 0.2, 0.9))
            with c.layer(window(u, 0.4, 6.95, 0.4)) as dr:
                c.text(dr, ov.SAFE_X, 320, "Deterministic rule-based query parser · no "
                       "language model", 28, ov.MUTED)
            bar = window(u, 0.2, 6.95, 0.4)
            if u < 3.7:
                txt = qs.typed(q1t, u, 0.6, 1.2)
                caret = u < 2.0 and int(u * 2.5) % 2 == 0 or len(txt) < len(q1t)
                res = qs.short_response(self.q1["message"]) if u >= 2.0 else None
                cnt = self.q1["count"] if u >= 2.0 else None
            else:
                txt = qs.typed(q2t, u, 3.8, 0.8)
                caret = u < 4.9 and (int(u * 2.5) % 2 == 0 or len(txt) < len(q2t))
                res = qs.short_response(self.q2["message"]) if 4.9 <= u < 6.3 else None
                cnt = self.q2["count"] if 4.9 <= u < 6.3 else None
            ov.command_bar(c, txt, caret, res, cnt, bar, y=ov.H - ov.SAFE_Y - 150)
        return s, ov_

    # 8 ---------------------------------------------------------------- results
    def _s_results(self, t: float, u: float):
        s = self._base(t)
        s.face_rgb = self.class_rgb.copy()
        s.edge_alpha = np.full(self.E, 0.6)

        def ov_(c: ov.Canvas) -> None:
            c.scrim(ease(u, 0.0, 0.6) * (1 - 0.3 * ease(u, 5.4, 6.0)), extent=0.82)
            draw_results(c, self.d.results, u, 1 - ease(u, 5.45, 5.95))
        return s, ov_

    # 9 ---------------------------------------------------------------- closing
    def _s_closing(self, t: float, u: float):
        s = self._base(t)
        s.face_rgb = self.class_rgb.copy()
        s.edge_alpha = np.full(self.E, 0.6)

        def ov_(c: ov.Canvas) -> None:
            c.scrim(0.75)
            items = [("CAD-GNN", 112, ov.WHITE, True, 300, 0.1),
                     ("Machine Learning for CAD Understanding", 46, ov.CYAN, False, 440, 0.3),
                     (AUTHOR, 40, ov.WHITE, True, 600, 0.55),
                     ("Python  |  PyTorch Geometric  |  OpenCascade", 32, ov.MUTED, False, 668,
                      0.75)]
            for text, size, col, bold, y, a in items:
                with c.layer(ease(u, a, a + 0.5)) as dr:
                    c.text(dr, ov.SAFE_X, y + 14 * (1 - ease(u, a, a + 0.6)), text, size, col,
                           bold=bold)
            ov.accent_rule(c, ov.SAFE_X + 4, 560, 180 * ease(u, 0.5, 1.2), ease(u, 0.45, 0.9))
        return s, ov_


def scene_of(frame: int) -> str:
    return scene_at(frame).key


__all__ = ["Director", "SCENE_BY_KEY", "scene_of"]
