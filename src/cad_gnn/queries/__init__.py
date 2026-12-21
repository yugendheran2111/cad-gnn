"""Deterministic rule-based natural-language CAD queries (Stage 12).

No language model, network access or dynamic code execution is involved: text is
normalised and matched against fixed patterns, turned into a typed command, validated and
dispatched to the viewer API.
"""

from cad_gnn.queries.engine import QueryEngine, thresholds_from_config
from cad_gnn.queries.executor import QueryExecutor, ViewerController, match_faces
from cad_gnn.queries.facts import FaceFacts
from cad_gnn.queries.model import FaceFilter, Intent, QueryCommand, QueryResult, Range
from cad_gnn.queries.parser import QueryParser, normalize

__all__ = ["QueryEngine", "QueryExecutor", "ViewerController", "FaceFacts", "FaceFilter",
           "Intent", "QueryCommand", "QueryResult", "Range", "QueryParser", "normalize",
           "match_faces", "thresholds_from_config"]
