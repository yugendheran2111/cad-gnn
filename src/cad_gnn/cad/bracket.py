"""Original parametric L-shaped sensor mounting bracket built with OpenCascade (Stage 12).

The component is a demonstration part, not a certified automotive design. It is built only
from exact B-Rep solid operations (boxes, prisms, cylinders, Boolean fuse/cut, rolling-ball
fillets and chamfers). Fillet and chamfer edges are chosen by geometric predicates (edge
type, direction, radius and position), never by enumeration order, so the selection
survives changes to the parameters.

Coordinates: millimetres, Z up. The base plate lies on z = 0; the vertical plate stands at
the rear (+Y) edge, so the default isometric view (+X, -Y, +Z) sees the gussets, the pocket
and the front face of the vertical plate.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Torus,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

TOL = 1e-3


class BracketError(RuntimeError):
    """A modelling operation failed or the result is not a valid single solid."""


# ====================================================================== parameters
@dataclass
class BracketParams:
    """Every dimension of the bracket (mm). Positions are absolute model coordinates."""

    base_length: float = 120.0          # X
    base_width: float = 80.0            # Y
    base_thickness: float = 10.0        # Z
    plate_width: float = 80.0           # X, centred on the base
    plate_height: float = 70.0          # above the base top face
    plate_thickness: float = 10.0       # Y, flush with the rear edge of the base
    gusset_thickness: float = 8.0
    gusset_depth: float = 30.0          # along -Y from the plate front face
    gusset_height: float = 45.0         # above the base top face
    gusset_offset: float = 10.0         # gusset centre inside each plate side edge
    base_hole_diameter: float = 10.0
    base_hole_margin_x: float = 14.0
    base_hole_y: tuple[float, float] = (14.0, 54.0)
    plate_hole_diameter: float = 12.0
    plate_hole_x_offset: float = 20.0   # from the plate centre line
    plate_hole_z: float = 68.0          # absolute height of the hole axis
    opening_diameter: float = 30.0
    opening_z: float = 40.0             # absolute height of the opening axis
    pocket_x: tuple[float, float] = (42.0, 78.0)
    pocket_y: tuple[float, float] = (10.0, 34.0)
    pocket_depth: float = 4.0
    base_corner_fillet: float = 6.0
    plate_corner_fillet: float = 6.0
    bend_fillet: float = 5.0
    gusset_edge_fillet: float = 3.0
    pocket_corner_fillet: float = 4.0
    base_edge_chamfer: float = 1.5
    hole_chamfer: float = 1.0
    opening_chamfer: float = 2.0

    @property
    def base_top(self) -> float:
        return self.base_thickness

    @property
    def plate_x(self) -> tuple[float, float]:
        c = self.base_length / 2
        return c - self.plate_width / 2, c + self.plate_width / 2

    @property
    def plate_y(self) -> tuple[float, float]:
        return self.base_width - self.plate_thickness, self.base_width

    @property
    def plate_top(self) -> float:
        return self.base_top + self.plate_height

    @property
    def gusset_x(self) -> tuple[float, float]:
        x0, x1 = self.plate_x
        return x0 + self.gusset_offset, x1 - self.gusset_offset

    @property
    def base_holes(self) -> list[tuple[float, float]]:
        m = self.base_hole_margin_x
        return [(x, y) for y in self.base_hole_y for x in (m, self.base_length - m)]

    @property
    def plate_holes(self) -> list[float]:
        c = self.base_length / 2
        return [c - self.plate_hole_x_offset, c + self.plate_hole_x_offset]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(derived={"plate_x": self.plate_x, "plate_y": self.plate_y,
                          "plate_top": self.plate_top, "gusset_centres_x": self.gusset_x,
                          "base_hole_centres_xy": self.base_holes,
                          "plate_hole_centres_x": self.plate_holes,
                          "overall_size_mm": (self.base_length, self.base_width,
                                              self.plate_top)})
        return d

    def check(self) -> None:
        """Reject parameter sets that would make features interfere."""
        x0, x1 = self.plate_x
        gx = self.gusset_x
        r_b, r_p, r_o = (self.base_hole_diameter / 2, self.plate_hole_diameter / 2,
                         self.opening_diameter / 2)
        problems = []
        if not 0 < self.plate_width <= self.base_length:
            problems.append("plate wider than the base")
        for x, y in self.base_holes:
            if min(x, y, self.base_length - x) < r_b + 3:
                problems.append(f"base hole at ({x}, {y}) too close to an edge")
            if y + r_b > self.plate_y[0] - self.gusset_depth - 2 and \
                    any(abs(x - g) < r_b + self.gusset_thickness / 2 + 2 for g in gx):
                problems.append(f"base hole at ({x}, {y}) hits a gusset")
        gusset_top = self.base_top + self.gusset_height
        for x in self.plate_holes:
            if self.plate_hole_z - r_p < gusset_top + 2 and \
                    any(abs(x - g) < r_p + self.gusset_thickness / 2 + 2 for g in gx):
                problems.append("plate hole hits a gusset")
            if self.plate_hole_z + r_p > self.plate_top - 3 or not x0 + r_p + 3 < x < x1 - r_p - 3:
                problems.append("plate hole too close to the plate edge")
        if self.opening_z - r_o < self.base_top + self.bend_fillet + 2:
            problems.append("central opening hits the bend fillet")
        if any(abs(self.base_length / 2 - g) < r_o + self.gusset_thickness / 2 + 2 for g in gx):
            problems.append("central opening hits a gusset")
        px, py = self.pocket_x, self.pocket_y
        if self.pocket_corner_fillet >= min(px[1] - px[0], py[1] - py[0]) / 2:
            problems.append("pocket corner fillet too large for the pocket")
        if self.pocket_depth >= self.base_thickness - 2:
            problems.append("pocket too deep")
        for x, y in self.base_holes:
            if px[0] - r_b - 2 < x < px[1] + r_b + 2 and py[0] - r_b - 2 < y < py[1] + r_b + 2:
                problems.append("pocket hits a base hole")
        if problems:
            raise BracketError("Invalid bracket parameters: " + "; ".join(problems))


# ====================================================================== geometry helpers
def _map(shape: TopoDS_Shape, kind: Any) -> list[TopoDS_Shape]:
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return [m.FindKey(i) for i in range(1, m.Extent() + 1)]


def edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    return [TopoDS.Edge_s(e) for e in _map(shape, TopAbs_EDGE)]


def faces(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    return [TopoDS.Face_s(f) for f in _map(shape, TopAbs_FACE)]


@dataclass
class EdgeGeom:
    kind: str                       # line | circle | other
    mid: tuple[float, float, float]
    direction: tuple[float, float, float] | None = None   # unit, lines only
    radius: float | None = None                            # circles only
    centre: tuple[float, float, float] | None = None
    axis: tuple[float, float, float] | None = None
    length: float = 0.0


def edge_geom(e: TopoDS_Edge) -> EdgeGeom:
    c = BRepAdaptor_Curve(e)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    p = c.Value(0.5 * (t0 + t1))
    mid = (p.X(), p.Y(), p.Z())
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(e, props)
    length = props.Mass()
    t = c.GetType()
    if t == GeomAbs_Line:
        d = c.Line().Direction()
        return EdgeGeom("line", mid, (d.X(), d.Y(), d.Z()), length=length)
    if t == GeomAbs_Circle:
        ci = c.Circle()
        loc, ax = ci.Location(), ci.Axis().Direction()
        return EdgeGeom("circle", mid, radius=ci.Radius(), centre=(loc.X(), loc.Y(), loc.Z()),
                        axis=(ax.X(), ax.Y(), ax.Z()), length=length)
    return EdgeGeom("other", mid, length=length)


def parallel(d: tuple[float, float, float] | None, axis: tuple[float, float, float],
             tol: float = 1e-6) -> bool:
    if d is None:
        return False
    n = math.sqrt(sum(a * a for a in axis))
    return abs(abs(sum(a * b for a, b in zip(d, axis, strict=True)) / n) - 1.0) < tol


def near(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def select_edges(shape: TopoDS_Shape, pred: Callable[[EdgeGeom], bool]) -> list[TopoDS_Edge]:
    return [e for e in edges(shape) if pred(edge_geom(e))]


def bbox(shape: TopoDS_Shape) -> tuple[float, float, float, float, float, float]:
    b = Bnd_Box()
    b.SetGap(0.0)
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    return b.Get()


def volume(shape: TopoDS_Shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


def area(shape: TopoDS_Shape) -> float:
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return g.Mass()


def _box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def _cyl(centre: tuple[float, float, float], axis: tuple[float, float, float],
         radius: float, length: float) -> TopoDS_Shape:
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*centre), gp_Dir(*axis)), radius,
                                    length).Shape()


def _unify(shape: TopoDS_Shape) -> TopoDS_Shape:
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    u.Build()
    return u.Shape()


# ====================================================================== construction
@dataclass
class BracketBuild:
    shape: TopoDS_Shape
    params: BracketParams
    operations: list[dict[str, Any]] = field(default_factory=list)


class _Builder:
    def __init__(self, p: BracketParams) -> None:
        self.p = p
        self.ops: list[dict[str, Any]] = []
        self.shape: TopoDS_Shape | None = None

    def log(self, op: str, before: TopoDS_Shape | None, **detail: Any) -> None:
        nf0 = len(faces(before)) if before is not None else 0
        nf1 = len(faces(self.shape))
        self.ops.append({"step": len(self.ops) + 1, "operation": op, **detail,
                         "faces_before": nf0, "faces_after": nf1,
                         "volume_mm3": round(volume(self.shape), 3)})

    def boolean(self, op: str, tool: TopoDS_Shape, name: str, **detail: Any) -> None:
        before = self.shape
        algo = (BRepAlgoAPI_Fuse if op == "fuse" else BRepAlgoAPI_Cut)(before, tool)
        algo.Build()
        if not algo.IsDone():
            raise BracketError(f"Boolean {op} failed: {name}")
        self.shape = _unify(algo.Shape())
        self._single_solid(name)
        self.log(name, before, kind=f"boolean_{op}", **detail)

    def fillet(self, name: str, groups: list[tuple[float, list[TopoDS_Edge], str]],
               **detail: Any) -> None:
        before = self.shape
        mk = BRepFilletAPI_MakeFillet(before)
        sel = {}
        for r, es, what in groups:
            if not es:
                raise BracketError(f"{name}: no edges matched the selector for {what}")
            for e in es:
                mk.Add(r, e)
            sel[what] = {"radius_mm": r, "edges_selected": len(es)}
        mk.Build()
        if not mk.IsDone():
            raise BracketError(f"Fillet failed: {name} (status {mk.StripeStatus(1)})")
        self.shape = _unify(mk.Shape())
        self._single_solid(name)
        self.log(name, before, kind="fillet", selection=sel,
                 fillet_surfaces=mk.NbSurfaces(), **detail)

    def chamfer(self, name: str, groups: list[tuple[float, list[TopoDS_Edge], str]],
                **detail: Any) -> None:
        before = self.shape
        mk = BRepFilletAPI_MakeChamfer(before)
        sel = {}
        for d, es, what in groups:
            if not es:
                raise BracketError(f"{name}: no edges matched the selector for {what}")
            for e in es:
                mk.Add(d, e)
            sel[what] = {"distance_mm": d, "edges_selected": len(es)}
        mk.Build()
        if not mk.IsDone():
            raise BracketError(f"Chamfer failed: {name}")
        self.shape = _unify(mk.Shape())
        self._single_solid(name)
        self.log(name, before, kind="chamfer", selection=sel,
                 chamfer_contours=mk.NbContours(), **detail)

    def _single_solid(self, name: str) -> None:
        n = len(_map(self.shape, TopAbs_SOLID))
        if n != 1:
            raise BracketError(f"{name}: result has {n} solids, expected 1")
        if not BRepCheck_Analyzer(self.shape).IsValid():
            raise BracketError(f"{name}: BRepCheck reports an invalid shape")


def build_bracket(p: BracketParams | None = None) -> BracketBuild:
    """Construct the bracket. Every step is logged with its actual parameters."""
    p = p or BracketParams()
    p.check()
    b = _Builder(p)
    L, W, T = p.base_length, p.base_width, p.base_thickness  # noqa: N806
    x0, x1 = p.plate_x
    y0, y1 = p.plate_y
    top = p.plate_top

    # 1. base plate with rounded vertical corners and a chamfered top perimeter
    b.shape = _box(0, 0, 0, L, W, T)
    b.log("base plate", None, kind="box", size_mm=(L, W, T))
    b.fillet("base plate vertical corner fillets", [(
        p.base_corner_fillet,
        select_edges(b.shape, lambda g: g.kind == "line" and parallel(g.direction, (0, 0, 1))),
        "4 vertical corner edges")])
    b.chamfer("base plate top perimeter chamfer", [(
        p.base_edge_chamfer,
        select_edges(b.shape, lambda g: g.kind == "line" and near(g.mid[2], T)
                     and near(g.mid[1], 0) and parallel(g.direction, (1, 0, 0))),
        "front top edge (tangent chain propagates around the perimeter)")])

    # 2. vertical plate (extends to z = 0 so it also fills the rear chamfer under it)
    b.boolean("fuse", _box(x0, y0, 0, x1, y1, top), "vertical plate",
              size_mm=(p.plate_width, p.plate_thickness, p.plate_height),
              note="plate box spans z 0..top, flush with the rear face of the base")
    b.fillet("plate top corners and inner bend", [
        (p.plate_corner_fillet,
         select_edges(b.shape, lambda g: g.kind == "line" and parallel(g.direction, (0, 1, 0))
                      and near(g.mid[2], top)
                      and (near(g.mid[0], x0) or near(g.mid[0], x1))),
         "2 upper corner edges of the vertical plate"),
        (p.bend_fillet,
         select_edges(b.shape, lambda g: g.kind == "line" and parallel(g.direction, (1, 0, 0))
                      and near(g.mid[1], y0) and near(g.mid[2], T)),
         "internal bend edge between base top and plate front"),
    ])

    # 3. triangular gussets, prisms in YZ extruded along X, overlapping base and plate
    slope = p.gusset_height / p.gusset_depth
    ya = y0 - p.gusset_depth - 2.0 / slope
    yc = y0 + 2.0
    for i, gx in enumerate(p.gusset_x):
        xs = gx - p.gusset_thickness / 2
        poly = BRepBuilderAPI_MakePolygon(gp_Pnt(xs, ya, T - 2), gp_Pnt(xs, yc, T - 2),
                                          gp_Pnt(xs, yc, T + slope * (yc - y0 + p.gusset_depth)),
                                          True)
        face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
        prism = BRepPrimAPI_MakePrism(face, gp_Vec(p.gusset_thickness, 0, 0)).Shape()
        b.boolean("fuse", prism, f"reinforcement gusset {i + 1}",
                  centre_x=gx, thickness=p.gusset_thickness, depth=p.gusset_depth,
                  height=p.gusset_height)

    def gusset_slope(g: EdgeGeom) -> bool:
        if g.kind != "line" or g.direction is None or abs(g.direction[0]) > 1e-6:
            return False
        dy, dz = abs(g.direction[1]), abs(g.direction[2])
        return dz > 1e-6 and near(dz / max(dy, 1e-12), slope, 1e-4)

    b.fillet("gusset ridge fillets", [(p.gusset_edge_fillet,
                                       select_edges(b.shape, gusset_slope),
                                       "sloped ridge edges of both gussets")])

    # 4. rectangular recessed pocket in the base with rounded vertical corners
    (px0, px1), (py0, py1) = p.pocket_x, p.pocket_y
    zf = T - p.pocket_depth
    b.boolean("cut", _box(px0, py0, zf, px1, py1, T + 1), "rectangular pocket",
              size_mm=(px1 - px0, py1 - py0, p.pocket_depth))
    b.fillet("pocket corner fillets", [(
        p.pocket_corner_fillet,
        select_edges(b.shape, lambda g: g.kind == "line" and parallel(g.direction, (0, 0, 1))
                     and zf - TOL < g.mid[2] < T + TOL
                     and any(near(g.mid[0], x) for x in (px0, px1))
                     and any(near(g.mid[1], y) for y in (py0, py1))),
        "4 vertical pocket corner edges")])

    # 5. holes and the central sensor opening
    for x, y in p.base_holes:
        b.boolean("cut", _cyl((x, y, -1), (0, 0, 1), p.base_hole_diameter / 2, T + 2),
                  f"base mounting hole at ({x:g}, {y:g})", diameter=p.base_hole_diameter)
    for x in p.plate_holes:
        b.boolean("cut", _cyl((x, y0 - 1, p.plate_hole_z), (0, 1, 0),
                              p.plate_hole_diameter / 2, p.plate_thickness + 2),
                  f"plate mounting hole at x={x:g}", diameter=p.plate_hole_diameter,
                  axis_z=p.plate_hole_z)
    b.boolean("cut", _cyl((L / 2, y0 - 1, p.opening_z), (0, 1, 0), p.opening_diameter / 2,
                          p.plate_thickness + 2),
              "central sensor opening", diameter=p.opening_diameter, axis_z=p.opening_z)

    # 6. edge-break chamfers on the hole and opening entries
    rb, rp, ro = p.base_hole_diameter / 2, p.plate_hole_diameter / 2, p.opening_diameter / 2
    b.chamfer("hole entry chamfers", [
        (p.hole_chamfer,
         select_edges(b.shape, lambda g: g.kind == "circle" and near(g.radius, rb)
                      and near(g.centre[2], T) and parallel(g.axis, (0, 0, 1))
                      and any(near(g.centre[0], x) and near(g.centre[1], y)
                              for x, y in p.base_holes)),
         "top edges of the 4 base holes"),
        (p.hole_chamfer,
         select_edges(b.shape, lambda g: g.kind == "circle" and near(g.radius, rp)
                      and near(g.centre[1], y0) and parallel(g.axis, (0, 1, 0))
                      and near(g.centre[2], p.plate_hole_z)
                      and any(near(g.centre[0], x) for x in p.plate_holes)),
         "front edges of the 2 plate holes"),
        (p.opening_chamfer,
         select_edges(b.shape, lambda g: g.kind == "circle" and near(g.radius, ro)
                      and near(g.centre[1], y0) and parallel(g.axis, (0, 1, 0))
                      and near(g.centre[0], L / 2) and near(g.centre[2], p.opening_z)),
         "front edge of the central opening"),
    ])
    return BracketBuild(b.shape, p, b.ops)


# ====================================================================== validation
def surface_summary(shape: TopoDS_Shape) -> dict[str, Any]:
    """Count faces by surface type and cylinder radius (used for feature presence checks)."""
    kinds: dict[str, int] = {}
    cyl: dict[str, int] = {}
    for f in faces(shape):
        s = BRepAdaptor_Surface(f)
        t = s.GetType()
        name = {GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder", GeomAbs_Cone: "cone",
                GeomAbs_Torus: "torus"}.get(t, "other")
        kinds[name] = kinds.get(name, 0) + 1
        if t == GeomAbs_Cylinder:
            r = f"{s.Cylinder().Radius():.3f}"
            cyl[r] = cyl.get(r, 0) + 1
    return {"surface_types": kinds, "cylinders_by_radius": cyl}


def _planar_face_at(shape: TopoDS_Shape, z: float, normal_z: float) -> bool:
    for f in faces(shape):
        s = BRepAdaptor_Surface(f)
        if s.GetType() != GeomAbs_Plane:
            continue
        pl = s.Plane()
        n = pl.Axis().Direction()
        if near(abs(n.Z()), abs(normal_z), 1e-6) and near(pl.Location().Z(), z, 1e-3):
            return True
    return False


def validate_bracket(build: BracketBuild) -> dict[str, Any]:
    """Validity, dimensions and feature-presence checks on the built solid."""
    s, p = build.shape, build.params
    check = BRepAlgoAPI_Check(s, True, True)  # validity + self-interference
    xmin, ymin, zmin, xmax, ymax, zmax = bbox(s)
    size = (xmax - xmin, ymax - ymin, zmax - zmin)
    expected = (p.base_length, p.base_width, p.plate_top)
    summ = surface_summary(s)
    groups = intent_groups(faces(s), p)

    def count(name: str) -> int:
        return sum(1 for g in groups if g == name)

    ops = {o["operation"]: o for o in build.operations}
    out = {
        "solids": len(_map(s, TopAbs_SOLID)),
        "brepcheck_valid": bool(BRepCheck_Analyzer(s).IsValid()),
        "boolean_check_valid": bool(check.IsValid()),
        "volume_mm3": volume(s),
        "area_mm2": area(s),
        "bounding_box_mm": [round(v, 4) for v in size],
        "expected_size_mm": list(expected),
        "dimensions_ok": all(abs(a - b) < 1e-3 for a, b in zip(size, expected, strict=True)),
        "faces": len(faces(s)), "edges": len(edges(s)),
        **summ,
        "intent_group_counts": {g: groups.count(g) for g in sorted(set(groups))},
        "base_holes_found": count("base hole wall"),
        "plate_holes_found": count("plate hole wall"),
        "opening_found": count("central opening wall"),
        "pocket_floor_found": _planar_face_at(s, p.base_thickness - p.pocket_depth, 1.0),
        "fillet_operations_ok": all(o.get("fillet_surfaces", 0) > 0 for o in ops.values()
                                    if o["kind"] == "fillet"),
        "chamfer_operations_ok": all(o.get("chamfer_contours", 0) > 0
                                     and o["faces_after"] > o["faces_before"]
                                     for o in ops.values() if o["kind"] == "chamfer"),
    }
    out["holes_ok"] = (out["base_holes_found"] == len(p.base_holes)
                       and out["plate_holes_found"] == len(p.plate_holes)
                       and out["opening_found"] == 1)
    out["valid"] = bool(out["solids"] == 1 and out["brepcheck_valid"]
                        and out["boolean_check_valid"] and out["volume_mm3"] > 0
                        and out["dimensions_ok"] and out["holes_ok"]
                        and out["pocket_floor_found"] and out["fillet_operations_ok"]
                        and out["chamfer_operations_ok"])
    return out


def _axis_through(cyl: Any, axis: tuple[float, float, float],
                  point: tuple[float, float, float]) -> bool:
    """Cylinder axis parallel to ``axis`` and passing through ``point``."""
    d = cyl.Axis().Direction()
    if not parallel((d.X(), d.Y(), d.Z()), axis, 1e-6):
        return False
    o = cyl.Location()
    v = (point[0] - o.X(), point[1] - o.Y(), point[2] - o.Z())
    a = (d.X(), d.Y(), d.Z())
    dot = sum(x * y for x, y in zip(v, a, strict=True))
    perp = [x - dot * y for x, y in zip(v, a, strict=True)]
    return math.sqrt(sum(x * x for x in perp)) < 1e-3


def _cylinder_group(cyl: Any, p: BracketParams) -> str:
    """Which modelling step produced a cylindrical face (radius, axis and position)."""
    r = cyl.Radius()
    y0 = p.plate_y[0]
    if near(r, p.base_hole_diameter / 2) and any(
            _axis_through(cyl, (0, 0, 1), (x, y, 0)) for x, y in p.base_holes):
        return "base hole wall"
    if near(r, p.plate_hole_diameter / 2) and any(
            _axis_through(cyl, (0, 1, 0), (x, 0, p.plate_hole_z)) for x in p.plate_holes):
        return "plate hole wall"
    if near(r, p.opening_diameter / 2) and _axis_through(
            cyl, (0, 1, 0), (p.base_length / 2, 0, p.opening_z)):
        return "central opening wall"
    if near(r, p.bend_fillet) and _axis_through(
            cyl, (1, 0, 0), (0, y0 - p.bend_fillet, p.base_top + p.bend_fillet)):
        return "bend fillet"
    loc = cyl.Location()
    if near(r, p.pocket_corner_fillet) and parallel(_dir(cyl), (0, 0, 1)) and \
            p.pocket_x[0] < loc.X() < p.pocket_x[1] and p.pocket_y[0] < loc.Y() < p.pocket_y[1]:
        return "pocket corner fillet"
    if near(r, p.gusset_edge_fillet):
        return "gusset ridge fillet"
    if near(r, p.base_corner_fillet) and parallel(_dir(cyl), (0, 0, 1)):
        return "base corner fillet"
    if near(r, p.plate_corner_fillet) and parallel(_dir(cyl), (0, 1, 0)):
        return "plate corner fillet"
    return "other cylinder"


def _dir(cyl: Any) -> tuple[float, float, float]:
    d = cyl.Axis().Direction()
    return d.X(), d.Y(), d.Z()


# ====================================================================== intent groups
def intent_groups(face_list: list[TopoDS_Face], p: BracketParams) -> list[str]:
    """Heuristic construction-intent group of every face, from its geometry alone.

    Groups are derived from surface type, radius and position relative to the known
    parameters. They describe which *modelling step* most plausibly produced a face; they
    are not verified Fusion 360 labels (the label convention for primitives, Boolean fuses
    and propagated chamfers is not defined), so no accuracy is computed from them.
    """
    T = p.base_thickness  # noqa: N806
    y0 = p.plate_y[0]
    out = []
    for f in face_list:
        s = BRepAdaptor_Surface(f)
        t = s.GetType()
        g = "other"
        if t == GeomAbs_Cylinder:
            g = _cylinder_group(s.Cylinder(), p)
        elif t == GeomAbs_Cone:
            c = s.Cone()
            pts = [(x, y, 0) for x, y in p.base_holes]
            on_hole = any(_axis_through(c, (0, 0, 1), q) for q in pts) or any(
                _axis_through(c, (0, 1, 0), (x, 0, p.plate_hole_z)) for x in p.plate_holes)
            on_opening = _axis_through(c, (0, 1, 0), (p.base_length / 2, 0, p.opening_z))
            g = "hole chamfer" if on_hole else "opening chamfer" if on_opening \
                else "base edge chamfer"
        elif t == GeomAbs_Torus:
            g = "fillet blend (torus)"
        elif t == GeomAbs_Plane:
            pl = s.Plane()
            n = pl.Axis().Direction()
            loc = pl.Location()
            umin, umax, vmin, vmax = s.FirstUParameter(), s.LastUParameter(), \
                s.FirstVParameter(), s.LastVParameter()
            mid = s.Value(0.5 * (umin + umax), 0.5 * (vmin + vmax))
            nz, ny, nx = abs(n.Z()), abs(n.Y()), abs(n.X())
            if 0.2 < nz < 0.98 and ny < 1e-6 and nx < 0.98 or \
                    0.2 < nz < 0.98 and nx < 1e-6 and ny < 0.98:
                g = "base edge chamfer" if mid.Z() > T - p.base_edge_chamfer - 1e-3 and \
                    mid.Z() < T + 1e-3 else "gusset sloped face"
            elif near(nz, 1.0) and near(loc.Z(), T - p.pocket_depth):
                g = "pocket floor"
            elif nz < 1e-6 and T - p.pocket_depth - TOL < mid.Z() < T + TOL and \
                    p.pocket_x[0] - TOL < mid.X() < p.pocket_x[1] + TOL and \
                    p.pocket_y[0] - TOL < mid.Y() < p.pocket_y[1] + TOL:
                g = "pocket wall"
            elif nx > 0.999 and p.base_top + 1 < mid.Z() and \
                    any(abs(abs(mid.X() - gx) - p.gusset_thickness / 2) < 1e-3
                        for gx in p.gusset_x):
                g = "gusset side face"
            elif ny > 0.999 and near(mid.Y(), y0, 1e-3) and mid.Z() > T:
                g = "plate front face"
            else:
                g = "plate/base stock face"
        out.append(g)
    return out


def point_on_face(face: TopoDS_Face) -> tuple[float, float, float]:
    s = BRepAdaptor_Surface(face)
    p = s.Value(0.5 * (s.FirstUParameter() + s.LastUParameter()),
                0.5 * (s.FirstVParameter() + s.LastVParameter()))
    return p.X(), p.Y(), p.Z()


__all__ = ["BracketParams", "BracketBuild", "BracketError", "build_bracket",
           "validate_bracket", "intent_groups", "surface_summary", "volume", "area", "bbox"]


# ====================================================================== export
def export_bracket(build: BracketBuild, step_path: str | Path,
                   brep_path: str | Path | None = None) -> tuple[Path, Path | None]:
    """Write the solid as STEP AP214 (mm) and, optionally, as native BREP."""
    from OCP.BRepTools import BRepTools
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    step_path = Path(step_path)
    step_path.parent.mkdir(parents=True, exist_ok=True)
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.product.name", "cad_gnn_mounting_bracket")
    w = STEPControl_Writer()
    if w.Transfer(build.shape, STEPControl_AsIs) != IFSelect_RetDone or \
            w.Write(str(step_path)) != IFSelect_RetDone:
        raise BracketError(f"STEP export failed: {step_path}")
    brep = None
    if brep_path is not None:
        brep = Path(brep_path)
        if not BRepTools.Write_s(build.shape, str(brep)):
            raise BracketError(f"BREP export failed: {brep}")
    return step_path, brep


def roundtrip_check(build: BracketBuild, step_path: str | Path,
                    rel_tol: float = 1e-6) -> dict[str, Any]:
    """Re-import the STEP file and run the deployment topology and feature extraction."""
    from cad_gnn.cad.step_reader import read_step
    from cad_gnn.cad.topology import extract_topology
    from cad_gnn.features.extract import extract_features

    imp = read_step(step_path)
    s = imp.shape
    v0, a0 = volume(build.shape), area(build.shape)
    v1, a1 = volume(s), area(s)
    topo = extract_topology(s, Path(step_path).stem)
    bundle = extract_features(topo)
    b0, b1 = bbox(build.shape), bbox(s)
    out = {
        "read_status": imp.read_status,
        "length_units": imp.file_length_units,
        "length_scale_to_mm": imp.length_scale_to_mm,
        "solids_reimported": topo.num_solids,
        "faces_built": len(faces(build.shape)),
        "faces_reimported": topo.num_faces,
        "brepcheck_valid_reimported": bool(BRepCheck_Analyzer(s).IsValid()),
        "volume_built_mm3": v0, "volume_reimported_mm3": v1,
        "volume_rel_diff": abs(v1 - v0) / v0,
        "area_built_mm2": a0, "area_reimported_mm2": a1,
        "area_rel_diff": abs(a1 - a0) / a0,
        "bbox_max_abs_diff_mm": max(abs(x - y) for x, y in zip(b0, b1, strict=True)),
        "shared_edges": int(bundle.num_edges),
        "feature_shape": list(bundle.node_features.shape),
        "edge_feature_shape": list(bundle.edge_features.shape),
        "tolerance": rel_tol,
    }
    out["ok"] = bool(out["solids_reimported"] == 1 and out["faces_reimported"] ==
                     out["faces_built"] and out["brepcheck_valid_reimported"]
                     and out["volume_rel_diff"] < rel_tol and out["area_rel_diff"] < rel_tol
                     and out["bbox_max_abs_diff_mm"] < 1e-3
                     and imp.length_scale_to_mm is not None)
    return out
