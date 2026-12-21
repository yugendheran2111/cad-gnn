"""Off-screen 3-D renderer for the animation: one persistent PyVista plotter.

A :class:`FrameState` fully describes what the 3-D viewport shows in one frame (camera,
per-face colour/opacity/offset, revealed CAD edges, graph nodes/arcs, message pulses).
:class:`Renderer` builds its actors once and only updates their geometry and colour arrays
per frame, so no CAD processing or inference happens while rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cad_gnn.animation.cad_scene import CadGeometry, build_cad_geometry, partial_polyline
from cad_gnn.animation.camera import Pose, apply_pose, framing_distance
from cad_gnn.animation.data import AnimationData
from cad_gnn.animation.graph_scene import (
    GraphGeometry,
    bezier,
    build_graph_geometry,
    control_points,
    node_positions,
)

BG_BOTTOM = "#070D1B"
BG_TOP = "#12203D"
VIEW_ANGLE = 30.0


def hex_rgb(colour: str) -> np.ndarray:
    c = colour.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


@dataclass
class Sphere:
    pos: np.ndarray
    radius: float
    rgb: np.ndarray
    alpha: float = 1.0


@dataclass
class FrameState:
    pose: Pose
    face_rgb: np.ndarray                  # (n, 3) in 0..1
    face_alpha: np.ndarray                # (n,)
    explode: np.ndarray                   # (n,) offset in mm along each face's direction
    specular: float = 0.55
    edge_reveal: float = 0.0              # fraction of CAD edges drawn (0 hides them)
    edge_rgb: np.ndarray | None = None    # (E, 3) per CAD edge polyline
    edge_alpha: np.ndarray | None = None  # (E,)
    edge_width: float = 1.5
    node_alpha: np.ndarray | None = None  # (n,); None hides the graph
    node_rgb: np.ndarray | None = None
    node_scale: np.ndarray | None = None
    layout: float = 0.0                   # 0 = nodes on faces, 1 = expanded layout
    arc_grow: np.ndarray | None = None    # (m,) 0..1
    arc_alpha: np.ndarray | None = None
    arc_rgb: np.ndarray | None = None
    arc_width: float = 2.2
    spheres: list[Sphere] = field(default_factory=list)


class Renderer:
    def __init__(self, data: AnimationData, width: int = 1920, height: int = 1080,
                 anti_alias: str = "ssaa") -> None:
        import pyvista as pv
        import vtk

        self.data = data
        self.width, self.height = width, height
        self.cad: CadGeometry = build_cad_geometry(data)
        self.graph: GraphGeometry = build_graph_geometry(data)
        self.base_distance = framing_distance(data.bounds, VIEW_ANGLE, width / height)
        pl = pv.Plotter(off_screen=True, window_size=(width, height), lighting="light kit")
        pl.set_background(BG_BOTTOM, top=BG_TOP)
        pl.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)
        if anti_alias:
            pl.enable_anti_aliasing(anti_alias)
        self.pl = pl
        self._vtk = vtk
        self._sphere = pv.Sphere(radius=1.0, theta_resolution=20, phi_resolution=14)
        # Faces: one polydata whose points/colours are updated per frame.
        self.faces = pv.PolyData(self.cad.points.copy(), self.cad.cells)
        self.faces.point_data["Normals"] = self.cad.normals
        self.faces.point_data.active_normals_name = "Normals"
        self.faces.cell_data["rgba"] = np.zeros((len(self.cad.cell_face), 4), np.uint8)
        self.face_actor = self._add(self.faces, ambient=0.2, diffuse=0.78)
        self.edge_actor = self._add(pv.PolyData(), lines=True)
        self.node_actor = self._add(pv.PolyData(), ambient=0.35, diffuse=0.7, specular=0.5)
        self.arc_actor = self._add(pv.PolyData(), lines=True)
        self.sphere_actor = self._add(pv.PolyData(), ambient=0.6, diffuse=0.5, specular=0.3)

    # ------------------------------------------------------------------ actors
    def _add(self, poly, *, lines: bool = False, ambient: float = 0.2, diffuse: float = 0.8,
             specular: float = 0.5):
        vtk = self._vtk
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray("rgba")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetInterpolationToPhong()
        if lines:
            prop.LightingOff()
            prop.SetRenderLinesAsTubes(True)
        else:
            prop.SetAmbient(ambient)
            prop.SetDiffuse(diffuse)
            prop.SetSpecular(specular)
            prop.SetSpecularPower(32)
        self.pl.add_actor(actor, reset_camera=False, render=False)
        return actor

    @staticmethod
    def _rgba(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        out = np.empty((len(rgb), 4), np.uint8)
        out[:, :3] = np.clip(np.asarray(rgb) * 255 + 0.5, 0, 255)
        out[:, 3] = np.clip(np.asarray(alpha) * 255 + 0.5, 0, 255)
        return out

    def _set(self, actor, poly) -> None:
        actor.GetMapper().SetInputData(poly)
        actor.SetVisibility(poly.n_cells > 0)

    # ------------------------------------------------------------------ frame
    def node_positions(self, state: FrameState) -> np.ndarray:
        return node_positions(self.graph, state.layout)

    def render(self, state: FrameState) -> np.ndarray:
        import pyvista as pv

        d, cad = self.data, self.cad
        # Faces.
        off = cad.explode_dir * state.explode[:, None]
        self.faces.points = cad.points + off[cad.point_face]
        alpha = state.face_alpha[cad.cell_face]
        self.faces.cell_data["rgba"] = self._rgba(state.face_rgb[cad.cell_face], alpha)
        self.face_actor.SetVisibility(bool((state.face_alpha > 0.003).any()))
        self.face_actor.GetProperty().SetSpecular(state.specular)
        self.faces.Modified()
        # CAD boundary edges (revealed progressively, travelling with their faces).
        if (state.edge_reveal > 0 and state.edge_alpha is not None
                and (state.edge_alpha > 0.003).any()):
            pts, lines, base, keep = [], [], 0, []
            eoff = 0.5 * (off[cad.edge_faces[:, 0]] + off[cad.edge_faces[:, 1]])
            for i, poly in enumerate(cad.edge_points):
                frac = np.clip((state.edge_reveal - cad.edge_rank[i]) * 6.0, 0, 1)
                if frac <= 0 or state.edge_alpha[i] <= 0.003:
                    continue
                p = partial_polyline(poly, frac) + eoff[i]
                if len(p) < 2:
                    continue
                pts.append(p)
                lines.append(np.r_[len(p), base + np.arange(len(p))])
                base += len(p)
                keep.append(i)
            if pts:
                e = pv.PolyData(np.concatenate(pts), lines=np.concatenate(lines))
                e.cell_data["rgba"] = self._rgba(state.edge_rgb[keep], state.edge_alpha[keep])
                self._set(self.edge_actor, e)
                self.edge_actor.GetProperty().SetLineWidth(state.edge_width)
            else:
                self.edge_actor.SetVisibility(False)
        else:
            self.edge_actor.SetVisibility(False)
        # Graph.
        nodes = self.node_positions(state)
        if state.node_alpha is not None and (state.node_alpha > 0.003).any():
            vis = np.flatnonzero(state.node_alpha > 0.003)
            r = 1.9 * (state.node_scale if state.node_scale is not None
                       else np.ones(d.num_faces))
            self._set(self.node_actor, self._spheres(
                nodes[vis], r[vis], state.node_rgb[vis], state.node_alpha[vis]))
        else:
            self.node_actor.SetVisibility(False)
        if state.arc_grow is not None and (state.arc_grow > 0).any():
            ctrl = control_points(self.graph, nodes, d.centre)
            pts, lines, base, cols, alps = [], [], 0, [], []
            for i in np.flatnonzero((state.arc_grow > 0) & (state.arc_alpha > 0.003)):
                a, b = self.graph.pairs[i]
                s = np.linspace(0.0, float(state.arc_grow[i]), 14)
                p = bezier(nodes[a], ctrl[i], nodes[b], s)
                pts.append(p)
                lines.append(np.r_[len(p), base + np.arange(len(p))])
                base += len(p)
                cols.append(state.arc_rgb[i])
                alps.append(state.arc_alpha[i])
            if pts:
                arcs = pv.PolyData(np.concatenate(pts), lines=np.concatenate(lines))
                arcs.cell_data["rgba"] = self._rgba(np.array(cols), np.array(alps))
                self._set(self.arc_actor, arcs)
                self.arc_actor.GetProperty().SetLineWidth(state.arc_width)
            else:
                self.arc_actor.SetVisibility(False)
        else:
            self.arc_actor.SetVisibility(False)
        if state.spheres:
            self._set(self.sphere_actor, self._spheres(
                np.array([s.pos for s in state.spheres]),
                np.array([s.radius for s in state.spheres]),
                np.array([s.rgb for s in state.spheres]),
                np.array([s.alpha for s in state.spheres])))
        else:
            self.sphere_actor.SetVisibility(False)
        apply_pose(self.pl.camera, state.pose, d.centre, self.base_distance, VIEW_ANGLE)
        self.pl.renderer.ResetCameraClippingRange()
        self.pl.render()
        return np.asarray(self.pl.screenshot(return_img=True))[:, :, :3]

    def _spheres(self, pos: np.ndarray, radius: np.ndarray, rgb: np.ndarray,
                 alpha: np.ndarray):
        import pyvista as pv

        sp = self._sphere
        k = sp.n_points
        tris = sp.faces.reshape(-1, 4)
        pts = (sp.points[None] * np.asarray(radius)[:, None, None] + pos[:, None]).reshape(-1, 3)
        cells = np.concatenate([np.c_[tris[:, :1], tris[:, 1:] + i * k]
                                for i in range(len(pos))]).ravel()
        poly = pv.PolyData(pts, cells)
        normals = np.tile(sp.point_normals, (len(pos), 1))
        poly.point_data["Normals"] = normals
        poly.point_data.active_normals_name = "Normals"
        poly.cell_data["rgba"] = self._rgba(np.repeat(rgb, len(tris), axis=0),
                                            np.repeat(alpha, len(tris)))
        return poly

    # ------------------------------------------------------------------ projection
    def project(self, points: np.ndarray) -> np.ndarray:
        """World points -> pixel coordinates (x right, y down) for the last rendered pose."""
        ren = self.pl.renderer
        out = np.empty((len(points), 2))
        for i, p in enumerate(np.asarray(points, float)):
            ren.SetWorldPoint(p[0], p[1], p[2], 1.0)
            ren.WorldToDisplay()
            x, y, _ = ren.GetDisplayPoint()
            out[i] = (x, self.height - y)
        return out

    def close(self) -> None:
        self.pl.close()
