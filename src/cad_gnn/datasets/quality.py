"""Deterministic, configurable part inclusion policy (Stage 07).

Inputs are the Stage 04 feature-store records and the Stage 06 alignment records; nothing is
modified. Every part gets the full list of reasons that exclude it (reasons can overlap), a
single primary reason (first in :data:`REASON_ORDER`) for non-overlapping totals, and the
quality flags carried by retained parts.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cad_gnn.features.bundle import FeatureBundle
from cad_gnn.features.schema import MIN_AREA_MM2, SCHEMA

VERIFIED_PREFIX = "verified"

# Fixed precedence for the primary exclusion reason.
REASON_ORDER: tuple[str, ...] = (
    "missing_features", "missing_alignment", "quarantined", "brepcheck_invalid",
    "confirmed_zero_area_faces",
)


@dataclass(frozen=True)
class InclusionPolicy:
    """Primary experimental dataset policy (all switches default to the Stage 07 choice)."""

    require_verified: bool = True
    exclude_brepcheck_invalid: bool = True
    exclude_confirmed_zero_area: bool = True
    # Flags that remove a retained part from the secondary strict-quality subset only.
    strict_exclude_flags: tuple[str, ...] = ("geometry_deviation", "coarse_tessellation")
    version: str = "1.0"

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> InclusionPolicy:
        cfg = dict(cfg or {})
        if "strict_exclude_flags" in cfg:
            cfg["strict_exclude_flags"] = tuple(cfg["strict_exclude_flags"])
        return cls(**cfg)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["strict_exclude_flags"] = list(self.strict_exclude_flags)
        return d


@dataclass
class PartQuality:
    part_id: str
    official_split: str | None
    alignment_status: str | None
    num_faces: int
    brepcheck_valid: bool
    stage04_zero_area_faces: int
    confirmed_zero_area_faces: int
    negative_area_faces: int
    num_shells: int
    flags: list[str] = field(default_factory=list)
    candidate_reasons: list[str] = field(default_factory=list)  # before policy switches
    reasons: list[str] = field(default_factory=list)            # active under the policy

    @property
    def eligible(self) -> bool:
        return not self.reasons

    @property
    def primary_reason(self) -> str:
        return self.reasons[0] if self.reasons else ""


def _flags(record: dict[str, Any]) -> list[str]:
    return sorted({f.split(":")[0] for f in (record.get("flags") or "").split(";") if f})


def area_audit(bundle: FeatureBundle) -> tuple[int, int]:
    """(confirmed zero-area faces, negative-area faces) from the raw ``area_mm2`` diagnostic.

    Stage 04 counts faces with area <= MIN_AREA_MM2, which includes faces whose OCC
    surface integral is *negative* (orientation artefact). Only |area| <= MIN_AREA_MM2 is a
    confirmed zero-area face.
    """
    area = bundle.node_diagnostics[:, SCHEMA.node_diagnostics.index("area_mm2")]
    return int((np.abs(area) <= MIN_AREA_MM2).sum()), int((area < -MIN_AREA_MM2).sum())


def collect_quality(feature_store: Path, alignment_store: Path) -> dict[str, PartQuality]:
    """One :class:`PartQuality` per part in either store (no labels are read)."""
    fcon = sqlite3.connect(f"file:{Path(feature_store).as_posix()}?mode=ro", uri=True)
    acon = sqlite3.connect(f"file:{Path(alignment_store).as_posix()}?mode=ro", uri=True)
    try:
        frec = {p: (s, json.loads(r)) for p, s, r in
                fcon.execute("SELECT part_id, status, record FROM parts")}
        arec = {p: (s, sp, json.loads(r)) for p, s, sp, r in
                acon.execute("SELECT part_id, status, split, record FROM parts")}
        out: dict[str, PartQuality] = {}
        for pid in sorted(set(frec) | set(arec)):
            fs, fr = frec.get(pid, (None, {}))
            ast, sp, ar = arec.get(pid, (None, None, {}))
            z4 = int(fr.get("zero_area_faces", 0) or 0)
            conf = neg = 0
            if z4 > 0 and fs == "ok":
                row = fcon.execute("SELECT bundle FROM parts WHERE part_id = ?",
                                   (pid,)).fetchone()
                conf, neg = area_audit(FeatureBundle.from_bytes(row[0]))
            out[pid] = PartQuality(
                part_id=pid, official_split=sp or ar.get("split"), alignment_status=ast,
                num_faces=int(fr.get("num_faces", ar.get("ocp_faces", 0)) or 0),
                brepcheck_valid=bool(fr.get("brepcheck_valid", True)),
                stage04_zero_area_faces=z4, confirmed_zero_area_faces=conf,
                negative_area_faces=neg, num_shells=int(fr.get("num_shells", 1) or 1),
                flags=_flags(ar))
            out[pid].candidate_reasons = _reasons(fs, ast, out[pid])
            out[pid].reasons = list(out[pid].candidate_reasons)
        return out
    finally:
        fcon.close()
        acon.close()


def _reasons(feature_status: str | None, alignment_status: str | None,
             q: PartQuality) -> list[str]:
    r = []
    if feature_status != "ok":
        r.append("missing_features")
    if alignment_status is None:
        r.append("missing_alignment")
    elif not alignment_status.startswith(VERIFIED_PREFIX):
        r.append("quarantined")
    if not q.brepcheck_valid:
        r.append("brepcheck_invalid")
    if q.confirmed_zero_area_faces > 0:
        r.append("confirmed_zero_area_faces")
    return r


def apply_policy(parts: dict[str, PartQuality], policy: InclusionPolicy) -> None:
    """Filter each part's reasons by the policy switches (in place, deterministic)."""
    active = {"missing_features", "missing_alignment"}
    if policy.require_verified:
        active.add("quarantined")
    if policy.exclude_brepcheck_invalid:
        active.add("brepcheck_invalid")
    if policy.exclude_confirmed_zero_area:
        active.add("confirmed_zero_area_faces")
    for q in parts.values():
        q.reasons = [r for r in REASON_ORDER if r in q.candidate_reasons and r in active]


def is_strict(q: PartQuality, policy: InclusionPolicy) -> bool:
    return q.eligible and not set(q.flags) & set(policy.strict_exclude_flags)


def exclusion_summary(parts: dict[str, PartQuality]) -> dict[str, Any]:
    """Overlapping reason counts, primary-reason counts and unique totals, per split."""
    excl = [q for q in parts.values() if not q.eligible]
    out: dict[str, Any] = {
        "excluded_parts": len(excl),
        "excluded_faces": sum(q.num_faces for q in excl),
        "reason_counts_overlapping": dict(Counter(r for q in excl for r in q.reasons)),
        "primary_reason_counts": dict(Counter(q.primary_reason for q in excl)),
        "parts_with_multiple_reasons": sum(len(q.reasons) > 1 for q in excl),
        "by_official_split": {},
    }
    for sp in sorted({q.official_split or "none" for q in parts.values()}):
        e = [q for q in excl if (q.official_split or "none") == sp]
        out["by_official_split"][sp] = {
            "excluded_parts": len(e), "excluded_faces": sum(q.num_faces for q in e),
            "primary_reason_counts": dict(Counter(q.primary_reason for q in e))}
    return out
