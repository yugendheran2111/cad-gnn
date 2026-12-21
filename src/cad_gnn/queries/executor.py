"""Validate a :class:`QueryCommand` and execute it through the viewer API.

The executor never runs user text; it only dispatches the fixed intents to existing viewer
methods through :class:`ViewerController`. Every number in a response is computed from the
loaded part (measured geometry or the model's outputs).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cad_gnn.inference.pipeline import SCORE_NOTE
from cad_gnn.queries.facts import FaceFacts
from cad_gnn.queries.model import FaceFilter, Intent, QueryCommand, QueryResult

FACE_COUNT_NOTE = ("This counts B-Rep faces, not physical features or CAD operations: one "
                   "fillet, hole or cut usually spans several faces.")
SCORE_SHORT = "Scores are uncalibrated softmax values."
MODE_NAMES = {"original": "Original CAD", "prediction": "Prediction",
              "ground_truth": "Ground truth", "error": "Error analysis",
              "confidence": "Confidence map", "graph": "Graph view",
              "isolation": "Feature isolation"}


class ViewerController:
    """Headless adapter from query intents to :class:`~cad_gnn.viewer.scene.CadScene`.

    The Qt window subclasses it to keep its widgets (mode buttons, edge checkbox,
    turntable) in sync; tests and the Stage 14 renderer use it directly.
    """

    def __init__(self, scene: Any) -> None:
        self.scene = scene
        self.rotating = False

    # state ----------------------------------------------------------------
    @property
    def result(self) -> Any:
        return self.scene.result

    def available_modes(self) -> list[str]:
        return [m.value for m in self.scene.available_modes()]

    @property
    def mode(self) -> str:
        return self.scene.mode.value

    # actions --------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        self.scene.set_display_mode(mode)

    def set_edges(self, on: bool) -> None:
        self.scene.set_edges_visible(on)

    def set_rotation(self, on: bool) -> None:
        self.rotating = bool(on)

    def view(self, name: str) -> None:
        self.scene.view(name)

    def fit(self) -> None:
        self.scene.fit()

    def reset_view(self) -> None:
        self.scene.reset_view()

    def select(self, face: int | None, neighbours: bool = False) -> None:
        self.scene.highlight_neighbours = bool(neighbours)
        self.scene.select_face(face)

    def show_faces(self, faces: list[int] | None) -> None:
        self.scene.filter_faces(faces)

    def show_all(self) -> None:
        self.scene.show_all_faces()

    def reset_all(self) -> None:
        self.set_rotation(False)
        self.scene.reset_all()

    def changed(self) -> None:
        """Hook: the GUI refreshes its panels here."""


# ====================================================================== helpers
def _fmt_area(v: float) -> str:
    return f"{v:,.1f} mm²" if v >= 0.1 else f"{v:.3g} mm²"


def _pct(v: float) -> str:
    return f"{100 * v:.1f} %"


def describe(flt: FaceFilter, n: int | None = None) -> str:
    """Noun phrase such as '7 cylindrical faces predicted as cut (CutSide + CutEnd)'."""
    head = f"{n} " if n is not None else ""
    adj = f"{flt.surface_phrase} " if flt.surface_phrase else ""
    if flt.score_phrase:
        adj = f"{flt.score_phrase} {adj}"
    noun = "face" if n == 1 else "faces"
    clauses = []
    if flt.classes:
        clauses.append(f"predicted as {flt.class_phrase}")
    if flt.area_mm2 is not None:
        clauses.append(f"with area {flt.area_mm2.describe(' mm²')}")
    if flt.score is not None:
        clauses.append(f"with top score {flt.score.describe(' %', 100, '{:.0f}')}")
    if flt.neighbours is not None:
        r = flt.neighbours
        clauses.append(f"with exactly {r.lo:g} neighbours" if r.lo is not None and
                       r.lo == r.hi else f"with {r.describe()} neighbours")
    return (head + adj + noun + (" " + ", ".join(clauses) if clauses else "")).strip()


def match_faces(facts: FaceFacts, flt: FaceFilter) -> tuple[np.ndarray, dict[str, int]]:
    """Boolean mask of faces satisfying the filter, plus counts of masked measurements."""
    n = facts.num_faces
    keep = np.ones(n, bool)
    excluded: dict[str, int] = {}
    if flt.classes:
        idx = [facts.class_index(c) for c in sorted(flt.classes)]
        keep &= np.isin(facts.predicted, idx)
    if flt.surfaces:
        keep &= np.array([s in flt.surfaces for s in facts.surface])
    if flt.area_mm2 is not None:
        valid = np.isfinite(facts.area_mm2)
        excluded["area_masked"] = int((~valid).sum())
        keep &= np.array([flt.area_mm2.contains(float(a)) if v else False
                          for a, v in zip(facts.area_mm2, valid, strict=True)])
    if flt.score is not None:
        keep &= np.array([flt.score.contains(float(s)) for s in facts.score])
    if flt.neighbours is not None:
        keep &= np.array([flt.neighbours.contains(float(c)) for c in facts.neighbour_count()])
    return keep, excluded


# ====================================================================== executor
class QueryExecutor:
    def __init__(self, controller: ViewerController) -> None:
        self.c = controller

    def execute(self, cmd: QueryCommand) -> QueryResult:
        if cmd.intent == Intent.HELP:
            return QueryResult(True, "Ask about operations (\"show fillets\"), geometry "
                                     "(\"show cylindrical faces\"), faces (\"neighbours of "
                                     "face 12\"), scores (\"show uncertain faces\") or the "
                                     "view (\"top view\"). Open the help list for all "
                                     "commands.", cmd)
        if cmd.intent == Intent.UNSUPPORTED:
            return QueryResult(False, f"Not supported: {cmd.reason} Try one of the "
                                      "suggestions or type 'help'.", cmd)
        if self.c.result is None:
            return QueryResult(False, "No CAD model is loaded. Open a STEP file or the "
                                      "Custom Mounting Bracket example first.", cmd)
        facts = FaceFacts.from_result(self.c.result)
        handler = getattr(self, f"_{cmd.intent.value}")
        res: QueryResult = handler(cmd, facts)
        res.command = cmd
        if cmd.notes:
            res.message = f"{res.message} {' '.join(cmd.notes)}"
        self.c.changed()
        return res

    # ------------------------------------------------------------------ guards
    @staticmethod
    def _need_predictions(cmd: QueryCommand, facts: FaceFacts) -> QueryResult | None:
        if not facts.has_predictions:
            return QueryResult(False, "Predictions are not available yet: run AI inference "
                                      "first. Geometry queries (e.g. 'show planar faces') "
                                      "work without the model.", cmd)
        return None

    def _face(self, cmd: QueryCommand, facts: FaceFacts) -> int | QueryResult:
        if cmd.use_selected:
            sel = self.c.scene.selected_face
            if sel is None:
                return QueryResult(False, "No face is selected. Click a face or say "
                                          "'select face 12'.", cmd)
            return int(sel)
        f = cmd.face
        if f is None or not 0 <= f < facts.num_faces:
            return QueryResult(False, f"Face {f} does not exist: valid face ids are 0 to "
                                      f"{facts.num_faces - 1} (zero-based).", cmd)
        return f

    def _drop_selection_outside(self, faces: list[int]) -> None:
        sel = self.c.scene.selected_face
        if sel is not None and sel not in set(faces):
            self.c.select(None)

    def _ensure_visible(self, faces: list[int]) -> bool:
        mask = self.c.scene.visible_face_mask()
        if all(mask[f] for f in faces):
            return False
        self.c.show_all()
        return True

    def _face_summary(self, f: int, facts: FaceFacts) -> str:
        parts = [facts.surface[f]]
        if np.isfinite(facts.area_mm2[f]):
            parts.append(_fmt_area(float(facts.area_mm2[f])))
        if facts.has_predictions:
            parts.append(f"predicted {facts.class_names[int(facts.predicted[f])]} "
                         f"(score {_pct(float(facts.score[f]))})")
        return ", ".join(parts)

    def _mode_for(self, flt: FaceFilter) -> str | None:
        cur = self.c.mode
        if flt.classes and cur not in ("prediction", "isolation", "graph"):
            return "prediction"
        if flt.score is not None and not flt.classes and cur not in ("confidence", "graph"):
            return "confidence"
        return None

    # ------------------------------------------------------------------ filters
    def _show_faces(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        flt = cmd.filter
        if flt.needs_predictions and (g := self._need_predictions(cmd, facts)):
            return g
        keep, excl = match_faces(facts, flt)
        ids = [int(i) for i in np.flatnonzero(keep)]
        notes = self._notes(flt, excl)
        if not ids:
            return QueryResult(True, f"No {describe(flt)} found; the view is unchanged."
                               + notes, faces=[], count=0,
                               suggestions=["Show everything", "Show predictions"])
        mode = self._mode_for(flt)
        if mode is not None:
            self.c.set_mode(mode)
        self._drop_selection_outside(ids)
        self.c.show_faces(ids)
        verb = "Highlighted" if flt.classes or flt.score is not None else "Found"
        msg = f"{verb} {describe(flt, len(ids))}"
        msg += f"; {facts.num_faces - len(ids)} other faces ghosted." \
            if len(ids) < facts.num_faces else " (all faces)."
        if mode is not None:
            msg += f" Switched to {MODE_NAMES[mode]}."
        return QueryResult(True, msg + notes, faces=ids, count=len(ids),
                           data=self._breakdown(ids, facts, flt))

    def _hide_faces(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        flt = cmd.filter
        if flt.needs_predictions and (g := self._need_predictions(cmd, facts)):
            return g
        keep, excl = match_faces(facts, flt)
        visible = self.c.scene.visible_face_mask()
        hidden = int((keep & visible).sum())
        remaining = [int(i) for i in np.flatnonzero(visible & ~keep)]
        if hidden == 0:
            return QueryResult(True, f"No visible {describe(flt)} to hide.", faces=remaining,
                               count=0)
        mode = self._mode_for(flt)
        if mode is not None:
            self.c.set_mode(mode)
        self._drop_selection_outside(remaining)
        self.c.show_faces(remaining)
        return QueryResult(True, f"Hid {describe(flt, hidden)}; {len(remaining)} faces remain "
                                 "visible. Say 'show everything' to restore."
                           + self._notes(flt, excl), faces=remaining, count=hidden)

    def _count_faces(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        flt = cmd.filter
        if flt.empty:
            return QueryResult(True, f"The part has {facts.num_faces} B-Rep faces.",
                               count=facts.num_faces)
        if flt.needs_predictions and (g := self._need_predictions(cmd, facts)):
            return g
        keep, excl = match_faces(facts, flt)
        ids = [int(i) for i in np.flatnonzero(keep)]
        bd = self._breakdown(ids, facts, flt)
        extra = ""
        if flt.classes and len(flt.classes) > 1 and ids:
            extra = " (" + ", ".join(f"{k} {v}" for k, v in bd["by_class"].items() if v) + ")"
        msg = f"There {'is' if len(ids) == 1 else 'are'} {describe(flt, len(ids))}{extra}."
        if flt.classes:
            msg += " " + FACE_COUNT_NOTE
        return QueryResult(True, msg + self._notes(flt, excl), faces=ids, count=len(ids),
                           data=bd)

    def _breakdown(self, ids: list[int], facts: FaceFacts, flt: FaceFilter) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if facts.has_predictions and flt.classes:
            names = facts.class_names
            out["by_class"] = {c: int(sum(1 for i in ids if names[int(facts.predicted[i])] == c))
                               for c in sorted(flt.classes, key=names.index)}
        return out

    @staticmethod
    def _notes(flt: FaceFilter, excl: dict[str, int]) -> str:
        notes = []
        if excl.get("area_masked"):
            notes.append(f"{excl['area_masked']} face(s) without a valid area measurement "
                         "were excluded.")
        if flt.score is not None:
            notes.append(SCORE_SHORT)
        return (" " + " ".join(notes)) if notes else ""

    # ------------------------------------------------------------------ statistics
    def _extreme_face(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        kind = cmd.target
        if (kind in ("least_confident", "most_confident") or cmd.filter.needs_predictions) \
                and (g := self._need_predictions(cmd, facts)):
            return g
        keep, _ = match_faces(facts, cmd.filter)
        if kind in ("largest", "smallest"):
            vals = facts.area_mm2
            cand = keep & np.isfinite(vals)
            if not facts.scale_known:
                return QueryResult(False, "Face areas are unavailable: the file's length "
                                          "units are unknown.", cmd)
        else:
            vals = facts.score
            cand = keep
        if not cand.any():
            return QueryResult(True, f"No {describe(cmd.filter)} with a valid value.", count=0)
        idx = np.flatnonzero(cand)
        f = int(idx[np.argmax(vals[idx])] if kind in ("largest", "most_confident")
                else idx[np.argmin(vals[idx])])
        self._ensure_visible([f])
        self.c.select(f)
        label = {"largest": "largest", "smallest": "smallest valid",
                 "least_confident": "least confident", "most_confident": "most confident"}[kind]
        scope = "" if cmd.filter.empty else f" among {describe(cmd.filter, int(cand.sum()))}"
        msg = f"Face {f} is the {label} face{scope}: {self._face_summary(f, facts)}."
        if kind in ("least_confident", "most_confident"):
            top = [(facts.class_names[i], float(facts.probabilities[f, i]))
                   for i in np.argsort(-facts.probabilities[f])[:3]]
            msg += " Top 3: " + ", ".join(f"{n} {_pct(s)}" for n, s in top) + ". " + \
                SCORE_SHORT
        return QueryResult(True, msg, faces=[f], count=1)

    def _average_score(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        if g := self._need_predictions(cmd, facts):
            return g
        s = facts.score
        return QueryResult(True, f"The mean top-class score over {facts.num_faces} faces is "
                                 f"{_pct(float(s.mean()))} (median {_pct(float(np.median(s)))}"
                                 f", minimum {_pct(float(s.min()))}). {SCORE_NOTE}",
                           data={"mean": float(s.mean()), "median": float(np.median(s)),
                                 "min": float(s.min())})

    def _total_area(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        if not facts.scale_known:
            return QueryResult(False, "The total area is unavailable: the file's length "
                                      "units are unknown.", cmd)
        a = facts.area_mm2
        valid = np.isfinite(a)
        msg = f"The total surface area is {_fmt_area(float(a[valid].sum()))} over " \
              f"{int(valid.sum())} faces."
        if (~valid).any():
            msg += f" {int((~valid).sum())} face(s) without a valid area are excluded."
        return QueryResult(True, msg, data={"total_area_mm2": float(a[valid].sum())})

    # ------------------------------------------------------------------ faces
    def _select_face(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        f = self._face(cmd, facts)
        if isinstance(f, QueryResult):
            return f
        shown = self._ensure_visible([f])
        self.c.select(f)
        msg = f"Selected face {f}: {self._face_summary(f, facts)}."
        if shown:
            msg += " Filters were cleared so the face is visible."
        return QueryResult(True, msg, faces=[f], count=1)

    def _highlight_face(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        res = self._select_face(cmd, facts)
        if res.ok:
            res.message = res.message.replace("Selected", "Highlighted", 1)
        return res

    def _face_details(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        f = self._face(cmd, facts)
        if isinstance(f, QueryResult):
            return f
        self._ensure_visible([f])
        self.c.select(f)
        info = self.c.scene.face_info(f)
        bits = [f"Face {f}: {facts.surface[f]} surface"]
        if info.get("area_mm2") is not None:
            bits.append(f"area {_fmt_area(info['area_mm2'])}")
        bits.append(f"{info['adjacent_faces']} neighbours")
        if info.get("boundary_edges") is not None:
            bits.append(f"{info['boundary_edges']} boundary edges")
        msg = ", ".join(bits) + "."
        if "top3" in info:
            msg += " Top 3: " + ", ".join(f"{n} {_pct(s)}" for n, s in info["top3"]) + "."
        if "ground_truth" in info:
            msg += f" Verified label: {info['ground_truth']} " \
                   f"({'correct' if info.get('correct') else 'incorrect'})."
        return QueryResult(True, msg, faces=[f], count=1, data={"face_info": {
            k: v for k, v in info.items() if k != "neighbours"}})

    def _neighbours(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        f = self._face(cmd, facts)
        if isinstance(f, QueryResult):
            return f
        nb = facts.neighbours[f]
        edges = facts.shared_edges[f]
        self.c.show_all()
        if nb:
            self.c.show_faces([f, *nb])
        self.c.select(f, neighbours=True)
        if not nb:
            return QueryResult(True, f"Face {f} has no neighbouring faces (isolated face: it "
                                     "shares no edge with another face).", faces=[f], count=0)
        par = len(edges) - len(nb)
        msg = (f"Face {f} has {len(nb)} neighbouring face{'s' if len(nb) != 1 else ''}: "
               f"{', '.join(map(str, nb))}. They share {len(edges)} CAD edge"
               f"{'s' if len(edges) != 1 else ''}")
        msg += f" ({par} extra parallel edge{'s' if par != 1 else ''} kept distinct)." \
            if par > 0 else "."
        return QueryResult(True, msg, faces=nb, count=len(nb),
                           data={"face": f, "shared_edges": edges})

    def _shared_edges(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        res = self._neighbours(cmd, facts)
        if not res.ok or res.count == 0:
            return res
        f = res.data["face"]
        edges = res.data["shared_edges"]
        res.message = (f"Face {f} shares {len(edges)} CAD edges with {res.count} faces "
                       f"(edge ids {', '.join(map(str, edges))}; drawn in amber). "
                       "Parallel edges between the same pair of faces are kept distinct.")
        return res

    def _count_neighbours(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        f = self._face(cmd, facts)
        if isinstance(f, QueryResult):
            return f
        nb = facts.neighbours[f]
        self._ensure_visible([f])
        self.c.select(f, neighbours=True)
        n = len(nb)
        return QueryResult(True, f"Face {f} has {n} neighbouring face{'s' if n != 1 else ''}"
                                 + (f" ({', '.join(map(str, nb))})." if nb else
                                    " (isolated face)."), faces=nb, count=n)

    # ------------------------------------------------------------------ viewer
    def _set_mode(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        mode = cmd.target
        avail = self.c.available_modes()
        if mode not in avail:
            if mode in ("ground_truth", "error"):
                note = getattr(self.c.result, "ground_truth_note", "")
                return QueryResult(False, f"{MODE_NAMES[mode]} is unavailable for this part: "
                                          f"{note} The display mode was not changed.", cmd)
            return QueryResult(False, f"{MODE_NAMES[mode]} needs predictions: run AI "
                                      "inference first.", cmd)
        self.c.set_mode(mode)
        msg = f"Showing {MODE_NAMES[mode]}."
        if mode == "confidence":
            msg += " " + SCORE_NOTE
        if mode == "error" and facts.ground_truth is not None:
            ok = int((facts.predicted == facts.ground_truth).sum())
            msg += f" {ok} of {facts.num_faces} faces are predicted correctly."
        return QueryResult(True, msg)

    def _edges(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        on = cmd.target == "on"
        self.c.set_edges(on)
        return QueryResult(True, f"CAD edges {'shown' if on else 'hidden'}.")

    def _view(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        self.c.view(cmd.target)
        return QueryResult(True, f"{cmd.target.capitalize()} view.")

    def _fit(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        self.c.fit()
        return QueryResult(True, "Fitted the model to the viewport.")

    def _reset_view(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        self.c.reset_view()
        return QueryResult(True, "View reset to the isometric camera.")

    def _reset_all(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        self.c.reset_all()
        return QueryResult(True, f"Reset everything: all {facts.num_faces} faces visible, "
                                 f"selection cleared, {MODE_NAMES[self.c.mode]}, isometric "
                                 "view.")

    def _rotation(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        on = cmd.target == "on"
        self.c.set_rotation(on)
        return QueryResult(True, "Turntable rotation started." if on else
                           "Turntable rotation stopped.")

    def _clear_selection(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        self.c.select(None)
        return QueryResult(True, "Selection cleared.")

    def _show_all(self, cmd: QueryCommand, facts: FaceFacts) -> QueryResult:
        self.c.show_all()
        return QueryResult(True, f"Showing all {facts.num_faces} faces.",
                           faces=list(range(facts.num_faces)), count=facts.num_faces)
