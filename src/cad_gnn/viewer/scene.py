"""Qt-independent 3D scene for CAD feature recognition (PyVista / VTK).

One combined triangle mesh carries the canonical B-Rep face id on every cell
(``cad_face_id``); display modes only recolour cells, filters only change which triangles
are drawn, and nothing is re-tessellated. CAD boundary edges are a separate line actor
(the triangulation is never drawn). The public methods double as the Stage 12 command
interface: :meth:`set_display_mode`, :meth:`show_all_faces`, :meth:`filter_by_classes`,
:meth:`filter_by_confidence`, :meth:`highlight_faces`, :meth:`select_face`,
:meth:`reset_view` and :meth:`get_prediction_summary`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pyvista as pv
import vtk

from cad_gnn.inference.pipeline import SCORE_NOTE, PartResult
from cad_gnn.inference.predictor import FacePredictions, face_details
from cad_gnn.visualization.camera import (
    CameraState,
    apply_camera_state,
    fit_state,
    get_camera_state,
    preset_state,
)
from cad_gnn.visualization.operation_colours import (
    CAD_SILVER,
    CORRECT,
    GHOST,
    GRAPH_EDGE,
    INCORRECT,
    ISOLATED_NODE,
    LOW_CONFIDENCE,
    OPERATION_COLOURS,
    UNLABELLED,
    class_rgb_table,
    hex_to_rgb,
    sequential_rgb,
)

ACCENT = "#38BDF8"
NEIGHBOUR_EDGE = "#FBBF24"
CAD_EDGE = "#0B1120"
BACKGROUND = ("#0B1120", "#1A2438")


class DisplayMode(StrEnum):
    ORIGINAL = "original"
    PREDICTION = "prediction"
    GROUND_TRUTH = "ground_truth"
    ERROR = "error"
    CONFIDENCE = "confidence"
    GRAPH = "graph"
    ISOLATION = "isolation"


MODE_LABELS: dict[DisplayMode, str] = {
    DisplayMode.ORIGINAL: "Original CAD",
    DisplayMode.PREDICTION: "AI prediction",
    DisplayMode.GROUND_TRUTH: "Ground truth",
    DisplayMode.ERROR: "Error analysis",
    DisplayMode.CONFIDENCE: "Confidence map",
    DisplayMode.GRAPH: "Graph view",
    DisplayMode.ISOLATION: "Feature isolation",
}


@dataclass
class LegendEntry:
    colour: str
    label: str
    count: int | None = None
    key: str | None = None          # class name for interactive class filters


@dataclass
class Legend:
    title: str
    entries: list[LegendEntry] = field(default_factory=list)
    gradient: tuple[float, float] | None = None   # (lo, hi) for the confidence ramp
    note: str = ""


def _blend(rgb: np.ndarray, colour: str, t: float) -> np.ndarray:
    target = np.array(hex_to_rgb(colour), float)
    return (rgb.astype(float) * (1 - t) + target * t).round().astype(np.uint8)


def face_anchor_points(mesh: pv.PolyData, face_tris: list[np.ndarray],
                       num_faces: int) -> np.ndarray:
    """One graph-node position per CAD face, on the face itself.

    The triangle centre nearest the face's area-weighted centroid, so the point always lies
    on the (possibly curved or trimmed) surface. Faces without triangles get NaN.
    """
    centres = mesh.cell_centers().points
    area = mesh.compute_cell_sizes(length=False, volume=False)["Area"]
    out = np.full((num_faces, 3), np.nan)
    for f, idx in enumerate(face_tris):
        if len(idx):
            c = np.average(centres[idx], axis=0, weights=area[idx] + 1e-30)
            out[f] = centres[idx[np.argmin(np.linalg.norm(centres[idx] - c, axis=1))]]
    return out


class CadScene:
    """Scene state and rendering for one loaded part on a PyVista plotter."""

    def __init__(self, plotter: pv.Plotter) -> None:
        self.plotter = plotter
        self.result: PartResult | None = None
        self.mode = DisplayMode.ORIGINAL
        self.visible_classes: set[int] | None = None       # None = all classes
        self.score_range: tuple[float, float] = (0.0, 1.0)
        self.face_filter: np.ndarray | None = None          # explicit face visibility mask
        self.confidence_threshold = 0.5
        self.ghost_filtered = True
        self.opacity = 1.0
        self.show_edges = True
        self.graph_overlay = False
        self.graph_cad_opacity = 0.14
        self.node_scale = 1.0
        self.highlight_neighbours = False
        self.selected_face: int | None = None
        self.highlighted: set[int] = set()
        self.parallel = False
        self.on_change: Callable[[], None] | None = None
        self._actors: dict[str, vtk.vtkActor] = {}
        self._full: pv.PolyData | None = None
        self._edges: pv.PolyData | None = None
        self._anchor: np.ndarray | None = None
        self._class_rgb = class_rgb_table(list(OPERATION_COLOURS))
        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
        vtk.vtkMapper.SetResolveCoincidentTopologyPolygonOffsetParameters(1.5, 1.5)
        plotter.set_background(BACKGROUND[0], top=BACKGROUND[1])
        self._axes_visible = False
        self.last_pick_position: tuple[float, float, float] | None = None

    # ------------------------------------------------------------------ loading
    @property
    def loaded(self) -> bool:
        return self.result is not None

    @property
    def num_faces(self) -> int:
        return self.result.num_faces if self.result else 0

    @property
    def predictions(self) -> FacePredictions | None:
        return self.result.predictions if self.result else None

    def clear(self) -> None:
        for name in list(self._actors):
            self.plotter.remove_actor(self._actors.pop(name), render=False)
        self.result = None
        self._full = self._edges = self._anchor = None
        self.selected_face = None
        self.highlighted = set()
        self.plotter.render()

    def load(self, result: PartResult, keep_camera: bool = False) -> float:
        """Build the meshes for a part. Returns the render-preparation time in ms."""
        import time

        t0 = time.perf_counter()
        cam = get_camera_state(self.plotter.camera) if keep_camera and self.loaded else None
        self.clear()
        self.result = result
        p = result.payload
        if result.predictions is not None:
            class_rgb_table(result.predictions.class_names)  # verifies the class order
        tri = p.triangles.astype(np.int64)
        faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
        mesh = pv.PolyData(p.points.astype(np.float64), faces)
        mesh.cell_data["cad_face_id"] = p.tri_face
        mesh = mesh.compute_normals(cell_normals=False, point_normals=True,
                                    split_vertices=False, consistent_normals=False,
                                    auto_orient_normals=False)
        self._full = mesh
        self._face_tris = self._group(p.tri_face, self.num_faces)
        self._anchor = self._anchors(mesh, p.tri_face)
        lines = []
        for i in range(len(p.edge_ids)):
            a, b = int(p.edge_offsets[i]), int(p.edge_offsets[i + 1])
            lines.append(np.r_[b - a, np.arange(a, b)])
        if lines:
            e = pv.PolyData(p.edge_points.astype(np.float64), lines=np.concatenate(lines))
            e.cell_data["cad_edge_id"] = p.edge_ids
        else:
            e = pv.PolyData()
        self._edges = e
        self.mode = DisplayMode.ORIGINAL if result.predictions is None else self.mode
        if self.mode not in self.available_modes():
            self.mode = DisplayMode.PREDICTION if result.predictions is not None \
                else DisplayMode.ORIGINAL
        self.visible_classes = None
        self.score_range = (0.0, 1.0)
        self.face_filter = None
        self._refresh(full=True)
        if cam is not None:
            apply_camera_state(self.plotter.camera, cam)
        else:
            self.view("isometric")
        self.plotter.render()
        return 1000 * (time.perf_counter() - t0)

    def set_predictions(self, result: PartResult) -> None:
        """Attach predictions (and optional verified labels) to the loaded geometry."""
        if self.result is None or result.payload is not self.result.payload:
            self.load(result)
            return
        self.result = result
        self._refresh()

    @staticmethod
    def _group(owner: np.ndarray, n: int) -> list[np.ndarray]:
        order = np.argsort(owner, kind="stable")
        bounds = np.searchsorted(owner[order], np.arange(n + 1))
        return [order[bounds[i]:bounds[i + 1]] for i in range(n)]

    def _anchors(self, mesh: pv.PolyData, owner: np.ndarray) -> np.ndarray:
        """A point on each face: the triangle centre nearest the face's area centroid."""
        return face_anchor_points(mesh, self._face_tris, self.num_faces)

    # ------------------------------------------------------------------ modes
    def available_modes(self) -> list[DisplayMode]:
        modes = [DisplayMode.ORIGINAL, DisplayMode.GRAPH]
        if self.predictions is not None:
            modes[1:1] = [DisplayMode.PREDICTION]
            if self.result.ground_truth is not None:
                modes += [DisplayMode.GROUND_TRUTH, DisplayMode.ERROR]
            modes += [DisplayMode.CONFIDENCE, DisplayMode.ISOLATION]
        order = list(DisplayMode)
        return sorted(modes, key=order.index)

    def set_display_mode(self, mode: DisplayMode | str) -> None:
        mode = DisplayMode(mode)
        if mode not in self.available_modes():
            raise ValueError(f"{MODE_LABELS[mode]} is not available for this part")
        self.mode = mode
        self._refresh()

    def filter_class_of_face(self) -> np.ndarray | None:
        """The class used by class filters: verified label in ground-truth mode."""
        if self.mode == DisplayMode.GROUND_TRUTH and self.result.ground_truth is not None:
            return self.result.ground_truth.labels
        return self.predictions.predicted if self.predictions is not None else None

    def face_colours(self) -> np.ndarray:
        """(n_faces, 3) uint8 base colour of every face in the current mode."""
        n = self.num_faces
        silver = np.tile(np.array(hex_to_rgb(CAD_SILVER), np.uint8), (n, 1))
        pred = self.predictions
        if self.mode == DisplayMode.ORIGINAL or pred is None:
            return silver
        if self.mode in (DisplayMode.PREDICTION, DisplayMode.ISOLATION, DisplayMode.GRAPH):
            return self._class_rgb[pred.predicted]
        gt = self.result.ground_truth
        if self.mode == DisplayMode.GROUND_TRUTH:
            return self._class_rgb[gt.labels] if gt is not None else \
                np.tile(np.array(hex_to_rgb(UNLABELLED), np.uint8), (n, 1))
        if self.mode == DisplayMode.ERROR:
            ok = pred.predicted == gt.labels
            return np.where(ok[:, None], np.array(hex_to_rgb(CORRECT), np.uint8),
                            np.array(hex_to_rgb(INCORRECT), np.uint8)).astype(np.uint8)
        if self.mode == DisplayMode.CONFIDENCE:
            k = pred.probabilities.shape[1]
            rgb = sequential_rgb(pred.top_score, 1.0 / k, 1.0)
            low = pred.top_score < self.confidence_threshold
            rgb[low] = hex_to_rgb(LOW_CONFIDENCE)
            return rgb
        return silver

    # ------------------------------------------------------------------ filters
    def show_all_faces(self) -> None:
        self.visible_classes = None
        self.score_range = (0.0, 1.0)
        self.face_filter = None
        self.highlighted = set()
        self._refresh()

    def filter_faces(self, faces: Iterable[int] | None) -> None:
        """Show only these canonical faces (others ghosted); ``None`` removes the filter.

        Reversible: :meth:`show_all_faces` restores the complete component.
        """
        if faces is None:
            self.face_filter = None
        else:
            mask = np.zeros(self.num_faces, bool)
            ids = [int(f) for f in faces if 0 <= int(f) < self.num_faces]
            mask[ids] = True
            self.face_filter = mask
        self._refresh()

    def reset_all(self) -> None:
        """Back to the default state: all faces, no selection, default mode and camera."""
        self.visible_classes = None
        self.score_range = (0.0, 1.0)
        self.face_filter = None
        self.highlighted = set()
        self.selected_face = None
        self.highlight_neighbours = False
        if self.loaded:
            self.mode = DisplayMode.PREDICTION if self.predictions is not None \
                else DisplayMode.ORIGINAL
            self._refresh()
            self.reset_view()

    def filter_by_classes(self, classes: Iterable[int | str] | None,
                          ghost: bool | None = None) -> None:
        """Show only faces of these classes (names or ids); ``None`` shows all."""
        if classes is None:
            self.visible_classes = None
        else:
            names = list(OPERATION_COLOURS)
            self.visible_classes = {names.index(c) if isinstance(c, str) else int(c)
                                    for c in classes}
        if ghost is not None:
            self.ghost_filtered = ghost
        self._refresh()

    def filter_by_confidence(self, min_score: float = 0.0, max_score: float = 1.0) -> None:
        """Show only faces whose top softmax score lies in [min_score, max_score]."""
        self.score_range = (float(min_score), float(max_score))
        self._refresh()

    def set_confidence_threshold(self, value: float) -> None:
        self.confidence_threshold = float(value)
        if self.mode == DisplayMode.CONFIDENCE:
            self._refresh()

    def highlight_faces(self, faces: Iterable[int], render: bool = True) -> None:
        self.highlighted = {int(f) for f in faces if 0 <= int(f) < self.num_faces}
        if render:
            self._refresh()

    def visible_face_mask(self) -> np.ndarray:
        n = self.num_faces
        keep = np.ones(n, bool)
        cls = self.filter_class_of_face()
        if self.visible_classes is not None and cls is not None:
            keep &= np.isin(cls, sorted(self.visible_classes))
        if self.predictions is not None and self.score_range != (0.0, 1.0):
            s = self.predictions.top_score
            keep &= (s >= self.score_range[0]) & (s <= self.score_range[1])
        if self.face_filter is not None and len(self.face_filter) == n:
            keep &= self.face_filter
        return keep

    # ------------------------------------------------------------------ selection
    def select_face(self, face: int | None) -> dict[str, Any] | None:
        if face is not None and not 0 <= int(face) < self.num_faces:
            raise ValueError(f"face {face} out of range 0..{self.num_faces - 1}")
        self.selected_face = None if face is None else int(face)
        self._refresh()
        return self.face_info(self.selected_face) if face is not None else None

    def face_info(self, face: int) -> dict[str, Any]:
        r = self.result
        info = face_details(r.bundle, face, r.scale_known)
        pred = r.predictions
        if pred is not None:
            info["predicted"] = pred.class_names[int(pred.predicted[face])]
            info["score"] = float(pred.top_score[face])
            info["top3"] = pred.top_k(face, 3)
        if r.ground_truth is not None:
            info["ground_truth"] = pred.class_names[int(r.ground_truth.labels[face])] \
                if pred is not None else int(r.ground_truth.labels[face])
            if pred is not None:
                info["correct"] = info["ground_truth"] == info["predicted"]
        info["rendered"] = bool(len(self._face_tris[face]))
        return info

    def neighbours(self, face: int) -> tuple[list[int], list[int]]:
        """Neighbouring faces and the shared CAD edge ids (parallel edges kept)."""
        b = self.result.bundle
        m = (b.edge_faces[:, 0] == face) | (b.edge_faces[:, 1] == face)
        pairs = b.edge_faces[m]
        nb = sorted({int(x) for x in pairs.ravel() if x != face})
        return nb, [int(e) for e in b.edge_ids[m]]

    def pick(self, x: float, y: float) -> int | None:
        """Canonical face id under display pixel (x, y), or None."""
        if not self.loaded:
            return None
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        if not picker.Pick(x, y, 0, self.plotter.renderer):
            return None
        ds = picker.GetDataSet()
        cid = picker.GetCellId()
        self.last_pick_position = tuple(picker.GetPickPosition())
        if ds is None or cid < 0:
            return None
        arr = ds.GetCellData().GetArray("cad_face_id")
        if arr is not None:
            return int(arr.GetValue(cid))
        parr = ds.GetPointData().GetArray("cad_face_id")
        if parr is not None:
            return int(parr.GetValue(ds.GetCell(cid).GetPointId(0)))
        return None

    # ------------------------------------------------------------------ rendering
    def _poly(self, tri_index: np.ndarray, rgb: np.ndarray | None) -> pv.PolyData:
        full = self._full
        if len(tri_index) == 0:
            return pv.PolyData()
        tris = full.faces.reshape(-1, 4)[tri_index]
        poly = pv.PolyData(full.points, tris.ravel())
        poly.point_data["Normals"] = full.point_data["Normals"]
        poly.point_data.active_normals_name = "Normals"
        poly.cell_data["cad_face_id"] = full.cell_data["cad_face_id"][tri_index]
        if rgb is not None:
            poly.cell_data["rgb"] = rgb[poly.cell_data["cad_face_id"]]
        return poly

    def _actor(self, name: str, poly: pv.PolyData, *, rgb: bool = False,
               colour: str = CAD_SILVER, opacity: float = 1.0, pickable: bool = True,
               line_width: float = 0.0, specular: float = 0.35) -> None:
        act = self._actors.get(name)
        if act is None:
            mapper = vtk.vtkPolyDataMapper()
            act = vtk.vtkActor()
            act.SetMapper(mapper)
            self.plotter.add_actor(act, reset_camera=False, name=name, render=False)
            self._actors[name] = act
        mapper = act.GetMapper()
        mapper.SetInputData(poly)
        if rgb:
            mapper.ScalarVisibilityOn()
            mapper.SetScalarModeToUseCellFieldData()
            mapper.SelectColorArray("rgb")
            mapper.SetColorModeToDirectScalars()
        else:
            mapper.ScalarVisibilityOff()
        prop = act.GetProperty()
        prop.SetColor(*(np.array(hex_to_rgb(colour)) / 255.0))
        prop.SetOpacity(opacity)
        prop.SetInterpolationToPhong()
        if line_width:
            prop.SetLineWidth(line_width)
            prop.SetRenderLinesAsTubes(line_width >= 3)
            prop.LightingOff() if line_width < 3 else prop.LightingOn()
        else:
            prop.SetAmbient(0.22)
            prop.SetDiffuse(0.78)
            prop.SetSpecular(specular)
            prop.SetSpecularPower(28)
        act.SetPickable(pickable)
        act.SetVisibility(poly.n_cells > 0)

    def _hide(self, *names: str) -> None:
        for n in names:
            if n in self._actors:
                self._actors[n].SetVisibility(False)

    def _edge_subset(self, edge_ids: Iterable[int]) -> pv.PolyData:
        e = self._edges
        if e.n_cells == 0:
            return pv.PolyData()
        ids = np.flatnonzero(np.isin(e.cell_data["cad_edge_id"], list(edge_ids)))
        if not len(ids):
            return pv.PolyData()
        return e.extract_cells(ids).extract_surface(pass_cellid=False,
                                                    algorithm="dataset_surface")

    def _refresh(self, full: bool = False) -> None:
        if not self.loaded:
            return
        rgb = self.face_colours().copy()
        keep = self.visible_face_mask()
        graph = self.mode == DisplayMode.GRAPH
        sel = self.selected_face
        nb, shared = (self.neighbours(sel) if sel is not None and self.highlight_neighbours
                      else ([], []))
        for f in self.highlighted:
            rgb[f] = _blend(rgb[f:f + 1], ACCENT, 0.55)[0]
        for f in nb:
            rgb[f] = _blend(rgb[f:f + 1], "#FFFFFF", 0.25)[0]
        if sel is not None:
            rgb[sel] = _blend(rgb[sel:sel + 1], "#FFFFFF", 0.4)[0]
        owner = self._full.cell_data["cad_face_id"]
        tri_keep = keep[owner]
        solid_opacity = self.graph_cad_opacity if graph else self.opacity
        self._actor("faces", self._poly(np.flatnonzero(tri_keep), rgb), rgb=True,
                    opacity=solid_opacity, pickable=not graph,
                    specular=0.55 if self.mode == DisplayMode.ORIGINAL else 0.25)
        ghost = (self.ghost_filtered or self.mode == DisplayMode.ISOLATION) and not graph
        if ghost and (~tri_keep).any():
            self._actor("ghost", self._poly(np.flatnonzero(~tri_keep), None), colour=GHOST,
                        opacity=0.13, pickable=False, specular=0.0)
        else:
            self._hide("ghost")
        # CAD boundary edges (never the triangulation): seams are not boundaries.
        if self.show_edges and self._edges.n_cells:
            seam = self.result.payload.edge_is_seam
            ids = self._edges.cell_data["cad_edge_id"]
            vis_faces = np.flatnonzero(keep)
            ptr, fe = self.result.payload.face_edge_ptr, self.result.payload.face_edge_ids
            vis_edges = np.unique(np.concatenate(
                [fe[ptr[f]:ptr[f + 1]] for f in vis_faces] or [np.zeros(0, int)]))
            show = ids[np.isin(ids, vis_edges) & ~seam[ids]]
            self._actor("edges", self._edge_subset(show),
                        colour="#CBD5E1" if graph else CAD_EDGE, line_width=1.3,
                        pickable=False, opacity=0.5 if graph else 1.0)
        else:
            self._hide("edges")
        if sel is not None:
            ptr, fe = self.result.payload.face_edge_ptr, self.result.payload.face_edge_ids
            own = [e for e in fe[ptr[sel]:ptr[sel + 1]]]
            self._actor("sel_edges", self._edge_subset(own), colour=ACCENT, line_width=4.5,
                        pickable=False)
        else:
            self._hide("sel_edges")
        if shared:
            self._actor("nb_edges", self._edge_subset(shared), colour=NEIGHBOUR_EDGE,
                        line_width=5.5, pickable=False)
        else:
            self._hide("nb_edges")
        if graph or self.graph_overlay:
            self._draw_graph(rgb, keep)
        else:
            self._hide("graph_nodes", "graph_isolated", "graph_edges")
        self.plotter.render()
        if self.on_change is not None:
            self.on_change()

    # ------------------------------------------------------------------ graph
    def _draw_graph(self, rgb: np.ndarray, keep: np.ndarray) -> None:
        b = self.result.bundle
        anchor = self._anchor
        diag = self.result.payload.diag
        has = np.isfinite(anchor).all(1) & keep
        deg = np.zeros(self.num_faces, int)
        np.add.at(deg, b.edge_faces.ravel(), 1)
        radius = 0.009 * diag * self.node_scale
        sphere = pv.Sphere(radius=radius, theta_resolution=16, phi_resolution=12)
        for name, mask, colour in (("graph_nodes", has & (deg > 0), None),
                                   ("graph_isolated", has & (deg == 0), ISOLATED_NODE)):
            idx = np.flatnonzero(mask)
            if not len(idx):
                self._hide(name)
                continue
            pts = pv.PolyData(anchor[idx])
            pts.point_data["cad_face_id"] = idx.astype(np.int32)
            pts.point_data["rgb"] = rgb[idx] if colour is None else \
                np.tile(np.array(hex_to_rgb(colour), np.uint8), (len(idx), 1))
            glyph = pts.glyph(geom=sphere, scale=False, orient=False)
            glyph.cell_data["rgb"] = glyph.point_data["rgb"][
                glyph.faces.reshape(-1, 4)[:, 1]] if glyph.n_cells else glyph.point_data["rgb"]
            glyph.cell_data["cad_face_id"] = glyph.point_data["cad_face_id"][
                glyph.faces.reshape(-1, 4)[:, 1]]
            self._actor(name, glyph, rgb=True, specular=0.4,
                        pickable=self.mode == DisplayMode.GRAPH)
        # One arc per shared CAD edge: parallel edges between a face pair stay distinct.
        pairs = b.edge_faces
        valid = has[pairs[:, 0]] & has[pairs[:, 1]]
        pts: list[np.ndarray] = []
        lines: list[np.ndarray] = []
        seen: dict[tuple[int, int], int] = {}
        centre = np.nanmean(anchor, axis=0)
        for a, c in pairs[valid]:
            k = seen.get((a, c), 0)
            seen[(a, c)] = k + 1
            p0, p1 = anchor[a], anchor[c]
            mid = (p0 + p1) / 2
            if k:
                d = p1 - p0
                off = np.cross(d, mid - centre if np.linalg.norm(mid - centre) > 1e-9
                               else np.array([0, 0, 1.0]))
                if np.linalg.norm(off) < 1e-12:
                    off = np.cross(d, [1.0, 0, 0])
                off = off / (np.linalg.norm(off) + 1e-12)
                sign = 1 if k % 2 else -1
                mid = mid + sign * ((k + 1) // 2) * 0.12 * np.linalg.norm(d) * off
            t = np.linspace(0, 1, 9)[:, None]
            curve = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p1
            base = sum(len(q) for q in pts)
            pts.append(curve)
            lines.append(np.r_[len(curve), base + np.arange(len(curve))])
        if pts:
            poly = pv.PolyData(np.concatenate(pts), lines=np.concatenate(lines))
            self._actor("graph_edges", poly, colour=GRAPH_EDGE, line_width=2.0,
                        pickable=False, opacity=0.9)
        else:
            self._hide("graph_edges")

    # ------------------------------------------------------------------ options
    def set_opacity(self, value: float) -> None:
        self.opacity = float(np.clip(value, 0.05, 1.0))
        self._refresh()

    def set_edges_visible(self, on: bool) -> None:
        self.show_edges = bool(on)
        self._refresh()

    def set_ghost_filtered(self, on: bool) -> None:
        self.ghost_filtered = bool(on)
        self._refresh()

    def set_graph_overlay(self, on: bool) -> None:
        self.graph_overlay = bool(on)
        self._refresh()

    def set_node_scale(self, value: float) -> None:
        self.node_scale = float(value)
        if self.mode == DisplayMode.GRAPH or self.graph_overlay:
            self._refresh()

    def set_graph_cad_opacity(self, value: float) -> None:
        self.graph_cad_opacity = float(np.clip(value, 0.0, 1.0))
        if self.mode == DisplayMode.GRAPH:
            self._refresh()

    def set_neighbour_highlight(self, on: bool) -> None:
        self.highlight_neighbours = bool(on)
        self._refresh()

    # ------------------------------------------------------------------ camera
    def bounds(self) -> tuple[float, ...]:
        if self._full is None or self._full.n_points == 0:
            return (-1, 1, -1, 1, -1, 1)
        return tuple(self._full.bounds)

    def aspect(self) -> float:
        w, h = self.plotter.renderer.GetSize()
        return w / h if w > 0 and h > 0 else 1.5

    def view(self, name: str) -> None:
        apply_camera_state(self.plotter.camera,
                           preset_state(name, self.bounds(), self.parallel,
                                        aspect=self.aspect()))
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def reset_view(self) -> None:
        self.view("isometric")

    def fit(self) -> None:
        """Fit the model while keeping the current viewing direction."""
        cam = self.plotter.camera
        direction = np.subtract(cam.GetPosition(), cam.GetFocalPoint())
        direction = direction / (np.linalg.norm(direction) + 1e-12)
        up = np.asarray(cam.GetViewUp(), float)
        s = fit_state(direction, up, self.bounds(), self.parallel, aspect=self.aspect())
        apply_camera_state(cam, s)
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def set_parallel_projection(self, on: bool) -> None:
        self.parallel = bool(on)
        cam = self.plotter.camera
        cam.SetParallelProjection(self.parallel)
        s = preset_state("isometric", self.bounds(), self.parallel, aspect=self.aspect())
        cam.SetParallelScale(s.parallel_scale)
        self.plotter.render()

    def orbit(self, degrees: float) -> None:
        self.plotter.camera.Azimuth(degrees)
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def camera_state(self) -> CameraState:
        return get_camera_state(self.plotter.camera)

    def set_camera_state(self, state: CameraState) -> None:
        apply_camera_state(self.plotter.camera, state)
        self.plotter.render()

    def set_axes_visible(self, on: bool) -> None:
        self._axes_visible = bool(on)
        if on:
            self.plotter.add_axes(color="#CBD5E1", line_width=2, labels_off=False)
        else:
            self.plotter.hide_axes()

    # ------------------------------------------------------------------ summaries
    def legend(self) -> Legend:
        if not self.loaded:
            return Legend("No component loaded")
        pred = self.predictions
        if self.mode == DisplayMode.ORIGINAL or pred is None:
            return Legend("Original CAD", [LegendEntry(CAD_SILVER, "B-Rep faces",
                                                        self.num_faces)])
        if self.mode == DisplayMode.ERROR:
            ok = pred.predicted == self.result.ground_truth.labels
            return Legend("Error analysis", [LegendEntry(CORRECT, "Correct", int(ok.sum())),
                                             LegendEntry(INCORRECT, "Incorrect",
                                                         int((~ok).sum()))])
        if self.mode == DisplayMode.CONFIDENCE:
            low = int((pred.top_score < self.confidence_threshold).sum())
            k = pred.probabilities.shape[1]
            return Legend("Top-class softmax score",
                          [LegendEntry(LOW_CONFIDENCE,
                                       f"Below threshold {self.confidence_threshold:.2f}", low)],
                          gradient=(1.0 / k, 1.0), note=SCORE_NOTE)
        cls = self.filter_class_of_face()
        counts = np.bincount(cls, minlength=len(OPERATION_COLOURS))
        title = {DisplayMode.GROUND_TRUTH: "Verified labels"}.get(self.mode,
                                                                 "Predicted operations")
        entries = [LegendEntry(c, n, int(counts[i]), key=n)
                   for i, (n, c) in enumerate(OPERATION_COLOURS.items())]
        if self.mode == DisplayMode.GRAPH:
            entries.append(LegendEntry(ISOLATED_NODE, "Isolated face (no shared edge)",
                                       int(self.isolated_faces().size)))
        return Legend(title, entries)

    def isolated_faces(self) -> np.ndarray:
        deg = np.zeros(self.num_faces, int)
        np.add.at(deg, self.result.bundle.edge_faces.ravel(), 1)
        return np.flatnonzero(deg == 0)

    def get_prediction_summary(self) -> dict[str, Any]:
        if not self.loaded:
            return {"loaded": False}
        r = self.result
        out: dict[str, Any] = {
            "loaded": True, "name": r.payload.name, "faces": r.num_faces,
            "shared_cad_edges": int(r.bundle.num_edges), "mode": self.mode.value,
            "visible_faces": int(self.visible_face_mask().sum()),
            "selected_face": self.selected_face,
        }
        if r.predictions is not None:
            counts = r.predictions.class_counts()
            out["class_counts"] = counts
            out["predicted_classes"] = sum(1 for v in counts.values() if v)
            out["mean_top_score"] = float(r.predictions.top_score.mean())
            out["score_note"] = SCORE_NOTE
        if r.ground_truth is not None and r.predictions is not None:
            out["face_accuracy"] = float((r.predictions.predicted ==
                                          r.ground_truth.labels).mean())
        return out
