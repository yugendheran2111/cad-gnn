"""Deterministic natural-language parser: text -> :class:`QueryCommand`.

Pipeline: normalisation -> intent recognition (ordered rules) -> entity extraction
(operations, surface types, face ids, numeric thresholds with units) -> structured
command. Nothing is evaluated or executed here; the text is only matched against fixed
regular expressions.

Combination semantics (documented in docs/natural_language_queries.md):
* different attribute kinds are combined with AND ("cylindrical cut faces" = surface is
  cylindrical AND predicted class is a cut class);
* several values of one kind are combined with OR ("fillets and chamfers" = Fillet OR
  Chamfer; "planar and cylindrical faces" = plane OR cylinder);
* OR between different kinds, negation ("not", "except", "without") and multiple
  thresholds on one attribute are rejected with an explanation instead of guessed.
"""

from __future__ import annotations

import re
from dataclasses import replace

from cad_gnn.queries.model import FaceFilter, Intent, QueryCommand, Range
from cad_gnn.queries.vocabulary import (
    CUTS,
    HIGH_WORDS,
    LOW_WORDS,
    MODE_ALIASES,
    OPERATION_ALIASES,
    SCORE_WORDS,
    SURFACE_ALIASES,
    VIEW_ALIASES,
)

DEFAULT_LOW = 0.60
DEFAULT_HIGH = 0.90
MAX_QUERY_CHARS = 300

_NUM = r"(\d+(?:\.\d+)?)"
_GT = r"(?:larger|bigger|greater|more|higher|above|over|exceeding|>=|>|at least|minimum of)"
_LT = r"(?:smaller|less|fewer|lower|below|under|<=|<|at most|maximum of|no more)"
_FACE_ID = re.compile(r"\bface\s*(?:#|no\.?\s*|number\s*|id\s*)?(\d+)\b")
_SELECTED = re.compile(r"\b(?:the |this |current )?(?:selected|current|this) face\b|"
                       r"\bselection\b")
_SHOW = r"^(?:please |can you |could you |now )*(?:show|display|highlight|find|list|" \
        r"isolate|which are|which faces are|where are|give me|filter|color|colour|view)?" \
        r"\s*(?:me\s+)?(?:all\s+(?:the\s+)?|the\s+|only\s+(?:the\s+)?)?"


def normalize(text: str) -> str:
    """Lower-case, unify spelling, units and symbols, drop punctuation."""
    t = text.strip().lower()
    t = t.replace("neighbors", "neighbours").replace("neighbor", "neighbour")
    t = t.replace("colors", "colours").replace("color", "colour")
    t = re.sub(r"mm\s*(?:\^|\*\*)?\s*2|mm²|sq\.?\s*mm|square\s+mm|"
               r"square\s+millimet(?:er|re)s?", " mm2 ", t)
    t = re.sub(r"cm\s*(?:\^|\*\*)?\s*2|cm²|sq\.?\s*cm|square\s+centimet(?:er|re)s?", " cm2 ", t)
    t = re.sub(r"(?<=\d)\s*%", " % ", t)
    t = re.sub(r"\bper ?cent\b", " % ", t)
    t = t.replace("≥", " >= ").replace("≤", " <= ")
    t = re.sub(r"(?<![<>])>(?!=)", " > ", t)
    t = re.sub(r"(?<![<>])<(?!=)", " < ", t)
    t = re.sub(r"b-spline", "b spline", t)
    t = re.sub(r"[\"'`?!,;:()\[\]{}]", " ", t)
    t = re.sub(r"(?<!\d)\.(?!\d)", " ", t)
    t = t.replace("-", " ")
    return re.sub(r"\s+", " ", t).strip()


class QueryParser:
    def __init__(self, low: float = DEFAULT_LOW, high: float = DEFAULT_HIGH) -> None:
        self.low = low
        self.high = high

    # ================================================================== entry
    def parse(self, text: str) -> QueryCommand:
        raw = text or ""
        if len(raw) > MAX_QUERY_CHARS:
            return self._unsupported(raw[:MAX_QUERY_CHARS], "",
                                     f"The query is longer than {MAX_QUERY_CHARS} characters.")
        t = normalize(raw)
        if not t:
            return self._unsupported(raw, t, "The query is empty.")
        for rule in (self._help, self._reset, self._view, self._fit, self._rotation,
                     self._selection_clear, self._face_specific, self._edges, self._mode,
                     self._show_all, self._statistics, self._filter):
            cmd = rule(raw, t)
            if cmd is not None:
                return cmd
        return self._unsupported(raw, t, "I did not recognise this request.")

    @staticmethod
    def _cmd(intent: Intent, raw: str, t: str, **kw) -> QueryCommand:
        return QueryCommand(intent, raw, t, **kw)

    def _unsupported(self, raw: str, t: str, reason: str) -> QueryCommand:
        return QueryCommand(Intent.UNSUPPORTED, raw, t, reason=reason)

    # ================================================================== simple rules
    def _help(self, raw: str, t: str) -> QueryCommand | None:
        if re.fullmatch(r"(?:help|commands|\?|what can i (?:ask|say|do|type)|"
                        r"what can you do|show (?:the )?help|examples?)", t):
            return self._cmd(Intent.HELP, raw, t)
        return None

    def _reset(self, raw: str, t: str) -> QueryCommand | None:
        if re.fullmatch(r"(?:reset|restore|clear) (?:everything|all)|start over|"
                        r"reset (?:the )?(?:viewer|scene|app(?:lication)?)", t):
            return self._cmd(Intent.RESET_ALL, raw, t)
        if re.fullmatch(r"(?:reset|restore) (?:the )?(?:view|camera)|reset", t):
            return self._cmd(Intent.RESET_VIEW, raw, t)
        return None

    def _view(self, raw: str, t: str) -> QueryCommand | None:
        for pat, name in VIEW_ALIASES:
            if re.fullmatch(rf"(?:(?:show|go to|switch to|set|use)\s+(?:the\s+|an?\s+)?)?"
                            rf"(?:{pat})(?: view| camera| side)?|view (?:from )?(?:the )?"
                            rf"(?:{pat})(?: side)?|look from (?:the )?(?:{pat})", t):
                return self._cmd(Intent.VIEW, raw, t, target=name)
        return None

    def _fit(self, raw: str, t: str) -> QueryCommand | None:
        if re.fullmatch(r"(?:fit|zoom to fit|zoom (?:to )?(?:extents|all)|frame (?:the )?"
                        r"(?:model|part))|fit (?:the )?(?:model|part|component|view|"
                        r"screen|to (?:the )?(?:screen|window|view))", t):
            return self._cmd(Intent.FIT, raw, t)
        return None

    def _rotation(self, raw: str, t: str) -> QueryCommand | None:
        if re.fullmatch(r"(?:stop|end|pause|halt) (?:the )?(?:rotation|rotating|"
                        r"turntable|spinning|spin|turning)|stop", t):
            return self._cmd(Intent.ROTATION, raw, t, target="off")
        if re.fullmatch(r"(?:start|begin|enable|resume) (?:the )?(?:rotation|rotating|"
                        r"turntable|spinning|spin|turning)|rotate(?: the (?:model|part))?|"
                        r"spin(?: the (?:model|part))?|turntable", t):
            return self._cmd(Intent.ROTATION, raw, t, target="on")
        return None

    def _selection_clear(self, raw: str, t: str) -> QueryCommand | None:
        if re.fullmatch(r"(?:clear|remove|reset) (?:the )?selection|deselect(?: all)?|"
                        r"unselect(?: all)?|select nothing", t):
            return self._cmd(Intent.CLEAR_SELECTION, raw, t)
        return None

    def _edges(self, raw: str, t: str) -> QueryCommand | None:
        m = re.fullmatch(r"(show|display|turn on|enable|hide|turn off|disable|remove)"
                         r" (?:the )?(?:cad |boundary |model )?edges(?: on| off)?", t)
        if m:
            on = m.group(1) in ("show", "display", "turn on", "enable")
            return self._cmd(Intent.EDGES, raw, t, target="on" if on else "off")
        return None

    def _mode(self, raw: str, t: str) -> QueryCommand | None:
        for pat, mode in MODE_ALIASES:
            if re.fullmatch(rf"(?:(?:show|display|switch to|go to|open|use|enable|view)"
                            rf"\s+(?:me\s+)?(?:the\s+)?)?{pat}(?:\s+(?:mode|view))?", t):
                return self._cmd(Intent.SET_MODE, raw, t, target=mode)
        return None

    def _show_all(self, raw: str, t: str) -> QueryCommand | None:
        if re.fullmatch(r"(?:show|display|unhide|restore|reveal)(?: me)? (?:all|everything|"
                        r"all faces|every face|the (?:whole|complete|entire|full) "
                        r"(?:part|model|component|bracket))|show all the faces|unhide|"
                        r"clear (?:the )?filters?|remove (?:the )?filters?|"
                        r"restore (?:the )?(?:component|model|part)", t):
            return self._cmd(Intent.SHOW_ALL, raw, t)
        return None

    # ================================================================== face-specific
    def _face_specific(self, raw: str, t: str) -> QueryCommand | None:
        m = _FACE_ID.search(t)
        selected = m is None and _SELECTED.search(t) is not None
        if m is None and not selected:
            return None
        face = int(m.group(1)) if m else None
        kw = {"face": face, "use_selected": selected}
        if re.search(r"\bhow many\b.*\b(?:neighbours|adjacent|connected|neighbouring)\b|"
                     r"\b(?:number of|count) (?:the )?(?:neighbours|adjacent faces)\b", t):
            return self._cmd(Intent.COUNT_NEIGHBOURS, raw, t, **kw)
        if re.search(r"\bshared edges?\b|\bedges? (?:shared|of|around|bounding)\b", t):
            return self._cmd(Intent.SHARED_EDGES, raw, t, **kw)
        if re.search(r"\b(?:neighbours|neighbour|adjacent|neighbouring|connected|touching)\b",
                     t):
            return self._cmd(Intent.NEIGHBOURS, raw, t, **kw)
        if re.search(r"\b(?:details?|info|information|describe|properties|what is|"
                     r"tell me about|inspect|about)\b", t):
            return self._cmd(Intent.FACE_DETAILS, raw, t, **kw)
        if re.search(r"\bhighlight\b", t):
            return self._cmd(Intent.HIGHLIGHT_FACE, raw, t, **kw)
        if re.search(r"\b(?:select|pick|show|go to|focus|zoom to|find)\b", t) or \
                _FACE_ID.fullmatch(t):
            return self._cmd(Intent.SELECT_FACE, raw, t, **kw)
        return self._unsupported(raw, t, "I found a face reference but not what to do with "
                                         "it (select, details, neighbours or shared edges).")

    # ================================================================== statistics
    def _statistics(self, raw: str, t: str) -> QueryCommand | None:
        if re.search(r"\b(?:average|mean|overall)\b.*\b(?:score|confidence|probability)\b|"
                     r"\b(?:score|confidence)\b.*\b(?:average|mean)\b", t):
            return self._cmd(Intent.AVERAGE_SCORE, raw, t)
        if re.search(r"\b(?:total|overall|whole|sum of(?: the)?)\b.*\b(?:surface )?area\b|"
                     r"\bhow much (?:surface )?area\b|^(?:what is )?(?:the )?surface area\b", t):
            return self._cmd(Intent.TOTAL_AREA, raw, t)
        extreme = None
        if re.search(r"\b(?:least|lowest|minimum|min) (?:confident|confidence|scor\w*|"
                     r"certain)\b|\bmost (?:uncertain|doubtful)\b|\bweakest prediction\b", t):
            extreme = "least_confident"
        elif re.search(r"\b(?:most|highest|maximum|max) (?:confident|confidence|scor\w*|"
                       r"certain)\b|\bstrongest prediction\b", t):
            extreme = "most_confident"
        elif re.search(r"\b(?:largest|biggest|maximum area|max area)\b", t):
            extreme = "largest"
        elif re.search(r"\b(?:smallest|tiniest|minimum area|min area)\b", t):
            extreme = "smallest"
        if extreme is not None:
            rest = re.sub(r"\b(?:least|lowest|minimum|min|most|highest|maximum|max)\b "
                          r"(?:confident|confidence|scor\w*|certain|uncertain|doubtful)\b|"
                          r"\b(?:largest|biggest|smallest|tiniest)\b|\bvalid\b|"
                          r"\b(?:weakest|strongest) prediction\b", " ", t)
            flt = self._extract_filter(rest)
            if isinstance(flt, str):
                return self._unsupported(raw, t, flt)
            return self._cmd(Intent.EXTREME_FACE, raw, t, target=extreme, filter=flt)
        if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", t):
            note = None
            holes = re.search(r"\bholes?\b", t) is not None
            if re.search(r"\b(?:holes?|features?|operations?|pockets?|bosses|slots?)\b", t) \
                    and not re.search(r"\bfaces?\b", t):
                note = ("The model classifies individual faces; it cannot count holes, "
                        "features or CAD operations.")
            rest = re.sub(r"\b(?:how many|count(?: of)?|number of|are there|is there|"
                          r"does it have|do we have|in total|total|the part|the model|"
                          r"this part|this model|have|has|there)\b", " ", t)
            rest = re.sub(r"\b(?:holes?|features?|operations?)\b", " ", rest)
            flt = self._extract_filter(rest)
            if isinstance(flt, str):
                return self._unsupported(raw, t, flt)
            if holes and flt.classes is None:
                flt = replace(flt, classes=frozenset(CUTS), class_phrase="cut (CutSide + "
                              "CutEnd)")
                note = ("Holes are not a model class: hole walls are usually predicted as "
                        "cut faces, but this face count is not a hole count.")
            return self._cmd(Intent.COUNT_FACES, raw, t, filter=flt,
                             notes=(note,) if note else ())
        return None

    # ================================================================== filters
    def _filter(self, raw: str, t: str) -> QueryCommand | None:
        hide = re.match(r"^(?:please )?(?:hide|remove|ghost|turn off|exclude)\b", t)
        body = re.sub(r"^(?:please )?(?:hide|remove|ghost|turn off|exclude)\s+"
                      r"(?:all\s+)?(?:the\s+)?", "", t) if hide else re.sub(_SHOW, "", t)
        if re.search(r"\bholes?\b", body):
            return self._unsupported(raw, t, "Holes are not one of the model's classes. "
                                             "Hole walls are usually predicted as cut faces.")
        flt = self._extract_filter(body)
        if isinstance(flt, str):
            return self._unsupported(raw, t, flt)
        if flt.empty:
            return None
        return self._cmd(Intent.HIDE_FACES if hide else Intent.SHOW_FACES, raw, t, filter=flt)

    def _extract_filter(self, body: str) -> FaceFilter | str:
        """Entities of one filter; returns an explanation string when ambiguous."""
        s = f" {body} "
        if re.search(r"\b(?:not|except|without|excluding|other than|apart from|but not)\b",
                     re.sub(LOW_WORDS, " ", s)):
            return ("Negation is not supported. Use 'hide …' to remove faces from the view, "
                    "or name the classes you want to see.")
        classes: list[str] = []
        phrases: list[str] = []
        for pat, names, phrase in OPERATION_ALIASES:
            if re.search(pat, s):
                classes += [n for n in names if n not in classes]
                phrases.append(phrase)
                s = re.sub(pat, " ", s)
        surfaces: list[str] = []
        sphr: list[str] = []
        for pat, names, phrase in SURFACE_ALIASES:
            if re.search(pat, s):
                surfaces += [n for n in names if n not in surfaces]
                sphr.append(phrase)
                s = re.sub(pat, " ", s)
        score = None
        score_phrase = None
        area = None
        neighbours = None
        # thresholds: comparator + number [+ unit / context]
        for m in list(re.finditer(rf"({_GT}|{_LT})\s*(?:than\s*|or equal to\s*|"
                                  rf"equal to\s*)?(?:a\s+)?(?:score of\s+|confidence of\s+)?"
                                  rf"{_NUM}\s*(%|mm2|cm2)?\s*(\w+)?", s)):
            comp, num, unit, after = m.group(1), float(m.group(2)), m.group(3), m.group(4)
            is_gt = re.fullmatch(_GT, comp) is not None
            inclusive = comp in (">=", "<=", "at least", "at most", "minimum of", "maximum of",
                                 "no more")
            near_ctx = s[max(0, m.start() - 40):m.end() + 30]
            if after in ("neighbours", "neighbour", "adjacent", "neighbouring") or \
                    re.search(r"\bneighbours?\b", near_ctx) and unit is None and \
                    not re.search(SCORE_WORDS, near_ctx):
                if neighbours is not None:
                    return "Only one neighbour-count condition per query is supported."
                v = num
                neighbours = Range(lo=v, lo_inclusive=inclusive) if is_gt else \
                    Range(hi=v, hi_inclusive=inclusive)
                continue
            if unit in ("mm2", "cm2") or (unit is None and re.search(
                    r"\b(?:larger|bigger|smaller|area|big|small)\b", near_ctx)
                    and not re.search(SCORE_WORDS, near_ctx)):
                if unit is None:
                    return ("Please give the area unit, e.g. 'faces larger than 100 mm²'.")
                if area is not None:
                    return "Only one area condition per query is supported."
                v = num * (100.0 if unit == "cm2" else 1.0)
                area = Range(lo=v, lo_inclusive=inclusive) if is_gt else \
                    Range(hi=v, hi_inclusive=inclusive)
                continue
            if unit == "%" or re.search(SCORE_WORDS, near_ctx):
                v = num / 100.0 if (unit == "%" or num > 1.0) else num
                if not 0.0 <= v <= 1.0:
                    return "Scores lie between 0 % and 100 %."
                if score is not None:
                    return "Only one score condition per query is supported."
                score = Range(lo=v, lo_inclusive=inclusive) if is_gt else \
                    Range(hi=v, hi_inclusive=inclusive)
                continue
            return (f"I could not tell what '{m.group(0).strip()}' refers to. Add a unit "
                    "(mm²), '%' with 'confidence', or 'neighbours'.")
        s = re.sub(rf"({_GT}|{_LT})\s*(?:than\s*)?{_NUM}\s*(%|mm2|cm2)?", " ", s)
        if re.search(rf"\bwith (?:exactly )?{_NUM} neighbours?\b", s) and neighbours is None:
            n = float(re.search(rf"\bwith (?:exactly )?{_NUM} neighbours?\b", s).group(1))
            neighbours = Range(lo=n, hi=n, lo_inclusive=True, hi_inclusive=True)
        if score is None and re.search(LOW_WORDS, s):
            score = Range(hi=self.low, hi_inclusive=False)
            score_phrase = "uncertain"
        elif score is None and re.search(HIGH_WORDS, s):
            score = Range(lo=self.high, lo_inclusive=True)
            score_phrase = "high-confidence"
        s = re.sub(LOW_WORDS, " ", re.sub(HIGH_WORDS, " ", s))
        flt = FaceFilter(
            classes=frozenset(classes) if classes else None,
            class_phrase=" or ".join(phrases) if phrases else None,
            surfaces=frozenset(surfaces) if surfaces else None,
            surface_phrase=" or ".join(sphr) if sphr else None,
            area_mm2=area, score=score, score_phrase=score_phrase, neighbours=neighbours)
        if re.search(r"\bor\b", s) and len(flt.kinds) > 1:
            return ("OR between different kinds of condition is ambiguous. Combine "
                    "conditions with AND (e.g. 'show cylindrical cut faces') or run two "
                    "queries.")
        leftovers = re.sub(r"\b(?:faces?|surfaces?|the|all|only|and|or|with|that|are|is|of|"
                           r"in|a|an|predicted|as|ones?|regions?|parts?|show|me|please|"
                           r"which|where|than|have|has|there|model|component|bracket|"
                           r"operations?|classes|class|confidence|scores?|predictions?|"
                           r"geometry|geometric|type|types|each|every|now|also|just|"
                           r"them|it|those|these|to|for|by|on|area|neighbours?|visible|"
                           r"detected|recogni[sz]ed|labell?ed|classified|currently|"
                           r"what|faces?)\b", " ", s)
        word = re.search(r"[a-z]{3,}", leftovers)
        if flt.empty or word is None:
            return flt
        return (f"I did not understand '{word.group(0)}' in this query. Supported terms are "
                "operation classes, surface types and thresholds on area, score or "
                "neighbour count.")
