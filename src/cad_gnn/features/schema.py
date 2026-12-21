"""Versioned, deterministic feature schema for B-Rep face (node) and shared-edge features.

The schema is the single source of truth for column names, order, dtypes, units,
transforms, missing-value handling and ablation groups. Model matrices are ``float32``;
column order is the order of :data:`NODE_FEATURES` / :data:`EDGE_FEATURES`. Changing any
column, transform or tolerance requires a new :data:`SCHEMA_VERSION`; the fingerprint
(SHA-256 of the canonical JSON) guards caches against silent schema drift.

Invariance classes (``FeatureGroup.invariance``)
-----------------------------------------------
* ``invariant``: unchanged by translation, rotation and uniform scaling of the part.
* ``bbox_normalised``: unchanged by translation and uniform scaling; uses the
  **axis-aligned** bounding-box diagonal ``L`` as length scale, so it varies with rotation.
* ``coordinate_dependent``: translation- and scale-invariant but expressed in the global
  frame (rotation-equivariant vectors); never rotation-invariant.
* ``topological``: counts from B-Rep incidence (independent of geometry and pose). These
  groups are optional so a strict face-only baseline can drop all adjacency information.

Forbidden inputs: labels, STEP colours, face/edge ids, file names and annotation data are
never features. Dataset-wide scaling is deliberately absent (fit on train in Stage 07).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

SCHEMA_VERSION = "1.1.0"
# 1.1.0: angle_variation uses the circular (shortest covering arc) spread; adds the
#        theta_spread_rad diagnostic and the per-column ``directional`` flag.

# Fixed categorical vocabularies; the last entry is the explicit catch-all.
SURFACE_TYPES: tuple[str, ...] = (
    "plane", "cylinder", "cone", "sphere", "torus", "bezier", "bspline",
    "revolution", "extrusion", "offset", "other",
)
CURVE_TYPES: tuple[str, ...] = (
    "line", "circle", "ellipse", "hyperbola", "parabola", "bezier", "bspline",
    "offset", "other",
)
CONVEXITY: tuple[str, ...] = ("convex", "concave", "smooth", "unknown")

# Numerical constants (part of the schema: changing them changes feature values).
ANGLE_TOL_DEG = 1.0                # |turning angle| at or below this is "smooth"/tangent
ANGLE_TOL_RAD = math.radians(ANGLE_TOL_DEG)
EDGE_SAMPLE_FRACTIONS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
FACE_GRID_SIZES: tuple[int, ...] = (7, 21)   # UV classification grids (coarse, fine)
MIN_AREA_MM2 = 1e-12
MIN_LENGTH_MM = 1e-9


@dataclass(frozen=True)
class FeatureSpec:
    """One model-input column."""

    name: str
    group: str
    unit: str          # physical meaning after the transform
    transform: str     # deterministic per-part transform (no dataset statistics)
    missing: str       # how an unmeasurable value is represented
    description: str
    dtype: str = "float32"
    # Edge columns only: True if the value changes sign when the edge direction is reversed.
    directional: bool = False


@dataclass(frozen=True)
class FeatureGroup:
    name: str
    entity: str        # "face" | "edge"
    invariance: str    # invariant | bbox_normalised | coordinate_dependent | topological
    optional: bool     # may be dropped by ablations / strict face-only baselines
    description: str


_NEVER = "never missing"


def _onehot(prefix: str, cats: Sequence[str], group: str, what: str) -> list[FeatureSpec]:
    return [FeatureSpec(f"{prefix}_{c}", group, "one-hot", "none", _NEVER,
                        f"{what} is '{c}'" + (" (any type outside the fixed list)"
                                              if c == "other" else ""))
            for c in cats]


GROUPS: tuple[FeatureGroup, ...] = (
    FeatureGroup("surface_type", "face", "invariant", False,
                 "One-hot OCCT surface type (BRepAdaptor_Surface.GetType)."),
    FeatureGroup("face_area", "face", "invariant", False,
                 "Face area as a fraction of the part's total surface area."),
    FeatureGroup("face_scale", "face", "bbox_normalised", False,
                 "Area and principal curvatures made dimensionless with the axis-aligned "
                 "bounding-box diagonal L."),
    FeatureGroup("face_pose", "face", "coordinate_dependent", True,
                 "Centroid and outward unit normal in the global frame (bbox-centred, "
                 "divided by L)."),
    FeatureGroup("face_topology", "face", "topological", True,
                 "Local B-Rep incidence counts (edges, neighbours, wires, loops, seams)."),
    FeatureGroup("curve_type", "edge", "invariant", False,
                 "One-hot OCCT curve type (BRepAdaptor_Curve.GetType)."),
    FeatureGroup("edge_dihedral", "edge", "invariant", False,
                 "Signed normal-turning angle across the edge and its convexity class."),
    FeatureGroup("edge_scale", "edge", "bbox_normalised", False,
                 "Edge length divided by the bounding-box diagonal L."),
    FeatureGroup("edge_topology", "edge", "topological", True,
                 "Closed-loop flag and number of parallel shared edges of the face pair."),
)

NODE_FEATURES: tuple[FeatureSpec, ...] = (
    *_onehot("surf", SURFACE_TYPES, "surface_type", "Surface type"),
    FeatureSpec("area_fraction", "face_area", "dimensionless", "area / total part area",
                "0 + column mask", "Fraction of the part's total face area."),
    FeatureSpec("area_over_diag2", "face_scale", "dimensionless", "area / L^2",
                "0 + column mask", "Face area over squared bounding-box diagonal."),
    FeatureSpec("curv_min_scaled", "face_scale", "dimensionless", "asinh(k_min * L)",
                "0 + curvature_valid=0", "Smaller principal curvature at the "
                "representative point; positive = convex w.r.t. the outward normal."),
    FeatureSpec("curv_max_scaled", "face_scale", "dimensionless", "asinh(k_max * L)",
                "0 + curvature_valid=0", "Larger principal curvature (same convention)."),
    FeatureSpec("curvature_valid", "face_scale", "flag", "none", _NEVER,
                "1 if principal curvatures are defined at the representative point."),
    FeatureSpec("centroid_x", "face_pose", "dimensionless", "(c_x - bbox_centre_x) / L",
                "0 + column mask", "Area centroid (may lie off the surface)."),
    FeatureSpec("centroid_y", "face_pose", "dimensionless", "(c_y - bbox_centre_y) / L",
                "0 + column mask", "Area centroid y."),
    FeatureSpec("centroid_z", "face_pose", "dimensionless", "(c_z - bbox_centre_z) / L",
                "0 + column mask", "Area centroid z."),
    FeatureSpec("normal_x", "face_pose", "unit vector", "none", "0 + normal_valid=0",
                "Outward unit normal at an interior surface point, x."),
    FeatureSpec("normal_y", "face_pose", "unit vector", "none", "0 + normal_valid=0",
                "Outward unit normal, y."),
    FeatureSpec("normal_z", "face_pose", "unit vector", "none", "0 + normal_valid=0",
                "Outward unit normal, z."),
    FeatureSpec("normal_valid", "face_pose", "flag", "none", _NEVER,
                "1 if a valid interior point with a defined normal was found."),
    FeatureSpec("log_num_edges", "face_topology", "count", "log1p(n)", _NEVER,
                "Distinct edges bounding the face (incl. seam/degenerate)."),
    FeatureSpec("log_num_neighbors", "face_topology", "count", "log1p(n)", _NEVER,
                "Distinct adjacent faces (through shared edges)."),
    FeatureSpec("log_num_wires", "face_topology", "count", "log1p(n)", _NEVER,
                "Boundary wires (loops) of the face."),
    FeatureSpec("log_num_inner_loops", "face_topology", "count", "log1p(n)", _NEVER,
                "Wires other than the outer wire (holes/islands)."),
    FeatureSpec("log_num_seam_edges", "face_topology", "count", "log1p(n)", _NEVER,
                "Distinct seam edges of the face (closed-surface parameter seams)."),
)

EDGE_FEATURES: tuple[FeatureSpec, ...] = (
    *_onehot("curve", CURVE_TYPES, "curve_type", "Curve type"),
    FeatureSpec("sin_angle", "edge_dihedral", "dimensionless", "sin(theta_mean)",
                "0 + dihedral_valid=0", "Sine of the signed normal-turning angle theta "
                "(theta > 0 convex, < 0 concave)."),
    FeatureSpec("cos_angle", "edge_dihedral", "dimensionless", "cos(theta_mean)",
                "0 + dihedral_valid=0", "Cosine of theta (1 = tangent faces)."),
    *[FeatureSpec(f"convexity_{c}", "edge_dihedral", "one-hot", "none", _NEVER,
                  f"Convexity class is '{c}'.") for c in CONVEXITY],
    FeatureSpec("tangent", "edge_dihedral", "flag", "none", "0 when dihedral_valid=0",
                f"1 if |theta| <= {ANGLE_TOL_DEG} deg at every valid sample (G1 join; "
                "equals convexity_smooth)."),
    FeatureSpec("angle_variation", "edge_dihedral", "dimensionless",
                "circular_spread(theta_i) / pi", "0 + dihedral_valid=0",
                "Shortest arc covering all sample angles (wrap-aware at +/-180 deg), "
                "over pi."),
    FeatureSpec("dihedral_valid", "edge_dihedral", "flag", "none", _NEVER,
                "1 if at least one interior sample gave normals on both faces."),
    FeatureSpec("length_over_diag", "edge_scale", "dimensionless", "length / L",
                "0 + column mask", "Edge arc length over bounding-box diagonal."),
    FeatureSpec("closed_loop", "edge_topology", "flag", "none", _NEVER,
                "1 if the edge starts and ends at the same vertex (e.g. full circle)."),
    FeatureSpec("log_parallel_edges", "edge_topology", "count", "log1p(n - 1)", _NEVER,
                "Other shared edges between the same face pair."),
)

# Raw measurements kept for diagnostics only (float64, physical units, never model inputs).
NODE_DIAGNOSTICS: tuple[str, ...] = (
    "area_mm2", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
    "point_x_mm", "point_y_mm", "point_z_mm", "point_u", "point_v",
    "k_min_per_mm", "k_max_per_mm", "sample_method", "orientation",
    "num_edges", "num_neighbors", "num_wires", "num_inner_loops", "num_seam_edges",
)
EDGE_DIAGNOSTICS: tuple[str, ...] = (
    "length_mm", "theta_mean_rad", "theta_min_rad", "theta_max_rad",
    "num_samples", "num_valid_samples", "orientation_opposite", "max_ref_discrepancy_rad",
    "same_parameter", "uv_projection_used", "mid_x_mm", "mid_y_mm", "mid_z_mm",
    "tolerance_mm", "theta_spread_rad",
)
SAMPLE_METHODS: dict[int, str] = {0: "coarse_uv_grid", 1: "fine_uv_grid",
                                  2: "triangulation", 3: "boundary_offset", -1: "failed"}

PRESETS: dict[str, tuple[str, ...]] = {
    "all": tuple(g.name for g in GROUPS),
    # Strict face-only MLP (Stage 08): no adjacency/topology information at all.
    "face_only": ("surface_type", "face_area", "face_scale", "face_pose"),
    # Pose-free: drops global-frame vectors.
    "pose_free": ("surface_type", "face_area", "face_scale", "face_topology",
                  "curve_type", "edge_dihedral", "edge_scale", "edge_topology"),
    # Fully similarity-invariant columns only.
    "invariant": ("surface_type", "face_area", "curve_type", "edge_dihedral"),
}


@dataclass(frozen=True)
class FeatureSchema:
    version: str
    groups: tuple[FeatureGroup, ...]
    node: tuple[FeatureSpec, ...]
    edge: tuple[FeatureSpec, ...]
    node_diagnostics: tuple[str, ...]
    edge_diagnostics: tuple[str, ...]

    @property
    def node_names(self) -> list[str]:
        return [f.name for f in self.node]

    @property
    def edge_names(self) -> list[str]:
        return [f.name for f in self.edge]

    @property
    def node_dim(self) -> int:
        return len(self.node)

    @property
    def edge_dim(self) -> int:
        return len(self.edge)

    def group(self, name: str) -> FeatureGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"Unknown feature group {name!r}")

    def columns(self, entity: str, groups: Iterable[str] | None = None) -> list[int]:
        """Column indices of ``entity`` ('face'/'edge') belonging to ``groups`` (in order)."""
        specs = self.node if entity == "face" else self.edge
        if groups is None:
            return list(range(len(specs)))
        wanted = set(groups)
        for g in wanted:
            self.group(g)  # validate names
        return [i for i, f in enumerate(specs) if f.group in wanted]

    def preset(self, name: str) -> tuple[list[int], list[int]]:
        """(node columns, edge columns) for a named preset."""
        groups = PRESETS[name]
        return self.columns("face", groups), self.columns("edge", groups)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "constants": {"angle_tol_deg": ANGLE_TOL_DEG,
                          "edge_sample_fractions": list(EDGE_SAMPLE_FRACTIONS),
                          "face_grid_sizes": list(FACE_GRID_SIZES),
                          "min_area_mm2": MIN_AREA_MM2, "min_length_mm": MIN_LENGTH_MM},
            "categories": {"surface": list(SURFACE_TYPES), "curve": list(CURVE_TYPES),
                           "convexity": list(CONVEXITY)},
            "groups": [asdict(g) for g in self.groups],
            "node": [asdict(f) for f in self.node],
            "edge": [asdict(f) for f in self.edge],
            "node_diagnostics": list(self.node_diagnostics),
            "edge_diagnostics": list(self.edge_diagnostics),
            "presets": {k: list(v) for k, v in PRESETS.items()},
        }

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


SCHEMA = FeatureSchema(SCHEMA_VERSION, GROUPS, NODE_FEATURES, EDGE_FEATURES,
                       NODE_DIAGNOSTICS, EDGE_DIAGNOSTICS)


def get_schema() -> FeatureSchema:
    return SCHEMA
