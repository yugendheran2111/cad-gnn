"""Vocabulary of the query engine: aliases for operations, surfaces, modes and views.

Operation aliases map to the class *names* of the verified eight-class mapping; indices
are resolved at execution time from the loaded predictions, so no class id is hardcoded.
Patterns are tried in order (most specific first) and matched spans are consumed, so
"extruded cuts" never also matches "extruded".
"""

from __future__ import annotations

CUTS = ("CutSide", "CutEnd")
EXTRUSIONS = ("ExtrudeSide", "ExtrudeEnd")
REVOLVES = ("RevolveSide", "RevolveEnd")

# (regex on normalized text, class names, human phrase)
OPERATION_ALIASES: list[tuple[str, tuple[str, ...], str]] = [
    (r"\b(?:extrude ?side|extru(?:sion|ded|de) side|side faces? of (?:the )?extrusions?)"
     r"(?: faces?)?\b", ("ExtrudeSide",), "ExtrudeSide"),
    (r"\b(?:extrude ?end|extru(?:sion|ded|de) end|end faces? of (?:the )?extrusions?)"
     r"(?: faces?| caps?)?\b", ("ExtrudeEnd",), "ExtrudeEnd"),
    (r"\b(?:cut ?side|cut side)(?: faces?)?\b", ("CutSide",), "CutSide"),
    (r"\b(?:cut ?end|cut end)(?: faces?)?\b", ("CutEnd",), "CutEnd"),
    (r"\b(?:revolve ?side|revol(?:ved|ution) side)(?: faces?)?\b", ("RevolveSide",),
     "RevolveSide"),
    (r"\b(?:revolve ?end|revol(?:ved|ution) end)(?: faces?)?\b", ("RevolveEnd",),
     "RevolveEnd"),
    (r"\b(?:extruded |extrusion )?cuts?\b(?: faces?)?|\bcut(?:ting)? faces?\b", CUTS,
     "cut (CutSide + CutEnd)"),
    (r"\b(?:additive )?(?:extrusions?|extrudes?|extruded)\b(?: faces?)?", EXTRUSIONS,
     "extrusion (ExtrudeSide + ExtrudeEnd)"),
    (r"\b(?:revolves?|revolved|revolutions?)\b(?: faces?)?", REVOLVES,
     "revolve (RevolveSide + RevolveEnd)"),
    (r"\b(?:rounded faces? predicted as fillets?|fillets?|filleted|rounds|blends?)"
     r"(?: faces?)?\b", ("Fillet",), "Fillet"),
    (r"\b(?:chamfer(?:s|ed)?|bevels?|bevelled|beveled)(?: faces?)?\b", ("Chamfer",),
     "Chamfer"),
]

# (regex, surface types from cad_gnn.inference.predictor.SURFACE_TYPES, phrase)
SURFACE_ALIASES: list[tuple[str, tuple[str, ...], str]] = [
    (r"\b(?:planar|plane|flat)\b", ("plane",), "planar"),
    (r"\b(?:cylindrical|cylinders?)\b", ("cylinder",), "cylindrical"),
    (r"\b(?:conical|cones?)\b", ("cone",), "conical"),
    (r"\b(?:spherical|spheres?)\b", ("sphere",), "spherical"),
    (r"\b(?:toroidal|torus|tori|toruses)\b", ("torus",), "toroidal"),
    (r"\b(?:b ?splines?|nurbs|free ?form|bezier)\b", ("bspline", "bezier"), "B-spline/Bezier"),
    (r"\b(?:curved|non ?planar)\b",
     ("cylinder", "cone", "sphere", "torus", "bezier", "bspline", "revolution", "extrusion",
      "offset"), "curved (non-planar)"),
]

MODE_ALIASES: list[tuple[str, str]] = [
    (r"(?:original(?: cad| model| geometry)?|plain|silver|raw geometry|no colou?rs?)",
     "original"),
    (r"(?:predictions?|predicted (?:operations|classes|labels)|prediction (?:mode|view)|"
     r"operations? colou?rs?|ai (?:result|prediction)s?)", "prediction"),
    (r"(?:ground ?truth|true labels|gt|verified labels|actual labels)", "ground_truth"),
    (r"(?:errors?|error analysis|mistakes|misclassifi\w*|wrong predictions|"
     r"incorrect (?:faces|predictions))", "error"),
    (r"(?:confidence(?: map| mode| view| heat ?map)?|heat ?map|score map)", "confidence"),
    (r"(?:(?:the )?graph(?: view| mode)?|face adjacency graph|adjacency graph|gnn graph)",
     "graph"),
    (r"(?:feature isolation|isolation(?: mode| view)?)", "isolation"),
]

VIEW_ALIASES: list[tuple[str, str]] = [
    (r"iso(?:metric)?", "isometric"), (r"front", "front"), (r"(?:rear|back)", "rear"),
    (r"top", "top"), (r"bottom", "bottom"), (r"left", "left"), (r"right", "right"),
]

LOW_WORDS = r"\b(?:uncertain|unsure|doubtful|low[ -]?(?:confidence|score)|not confident)\b"
HIGH_WORDS = r"\b(?:high[ -]?(?:confidence|score)|confident|certain)\b"
SCORE_WORDS = r"\b(?:confidence|confident|score|scores|probability|certainty|sure|predictions?)\b"

EXAMPLES: dict[str, list[str]] = {
    "Predicted operations": [
        "Show cut faces", "Show CutSide", "Show extrusion end faces", "Show fillets",
        "Show chamfers", "Show revolved faces", "Show fillets and chamfers",
        "Hide cut faces", "Show everything",
    ],
    "Geometry (measured B-Rep)": [
        "Show planar faces", "Show cylindrical faces", "Show curved faces",
        "Show faces larger than 100 mm²", "Show faces smaller than 50 mm²",
        "Show the largest face", "Show the smallest valid face",
        "Show faces with more than 4 neighbours", "Show cylindrical cut faces",
        "Show planar extrusion faces", "Show fillets below 80% confidence",
    ],
    "Faces and topology": [
        "Select face 12", "Highlight face 12", "Show details of face 12",
        "Show neighbours of face 12", "Show shared edges of face 12",
        "Show neighbours of the selected face", "How many neighbours does face 12 have?",
    ],
    "Scores and statistics": [
        "Show confidence map", "Show faces below 70% confidence",
        "Show predictions above 90%", "Show uncertain faces", "Show high confidence faces",
        "How many faces are there?", "How many cut faces are there?",
        "What is the average prediction score?", "Show the least confident face",
        "Show the most confident face", "What is the total surface area?",
    ],
    "Viewer": [
        "Show original CAD", "Show predictions", "Show ground truth", "Show errors",
        "Show graph", "Show edges", "Hide edges", "Reset view", "Reset everything",
        "Isometric view", "Front view", "Top view", "Fit model", "Start rotation",
        "Stop rotation", "Clear selection", "Show all faces", "Help",
    ],
}
