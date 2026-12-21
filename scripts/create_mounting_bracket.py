"""Build, validate and export the original parametric mounting bracket (Stage 12).

    python scripts/create_mounting_bracket.py

Outputs (assets/cad_models/):
    mounting_bracket.step                STEP AP214 solid (millimetres)
    mounting_bracket.brep                OpenCascade native BREP of the same solid
    mounting_bracket_parameters.json     every dimension used
    mounting_bracket_operations.json     construction log + validation + round-trip check

The bracket is generated with OpenCascade solid modelling in this script; it was not drawn
in an interactive CAD application.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cad_gnn.cad.bracket import (  # noqa: E402
    BracketError,
    BracketParams,
    build_bracket,
    export_bracket,
    roundtrip_check,
    validate_bracket,
)
from cad_gnn.utils.config import resolve_path  # noqa: E402

OUT_DIR = "assets/cad_models"


def main() -> int:
    out = resolve_path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    params = BracketParams()
    try:
        build = build_bracket(params)
    except BracketError as exc:
        print(f"Bracket construction failed: {exc}")
        return 1
    build_ms = 1000 * (time.perf_counter() - t0)
    validation = validate_bracket(build)
    step, brep = export_bracket(build, out / "mounting_bracket.step",
                                out / "mounting_bracket.brep")
    rt = roundtrip_check(build, step)
    (out / "mounting_bracket_parameters.json").write_text(json.dumps({
        "component": "Original L-shaped sensor mounting bracket (demonstration part)",
        "generator": "scripts/create_mounting_bracket.py (OpenCascade via OCP)",
        "units": "mm", "coordinate_system": "Z up; base on z = 0; vertical plate at +Y",
        "parameters": params.to_dict(),
    }, indent=1), encoding="utf-8")
    (out / "mounting_bracket_operations.json").write_text(json.dumps({
        "note": ("Construction sequence actually executed, with the parameters and edge "
                 "selections used. Fillet and chamfer edges are chosen by geometric "
                 "predicates (type, direction, radius, position)."),
        "build_time_ms": round(build_ms, 1),
        "operations": build.operations,
        "validation": validation,
        "step_roundtrip": rt,
        "files": {"step": step.name, "brep": brep.name if brep else None},
    }, indent=1, default=float), encoding="utf-8")
    ok = validation["valid"] and rt["ok"]
    print(f"{len(build.operations)} operations, {validation['faces']} faces, "
          f"volume {validation['volume_mm3']:.1f} mm3, bbox {validation['bounding_box_mm']}")
    print(f"valid={validation['valid']}  round-trip ok={rt['ok']} "
          f"(volume rel diff {rt['volume_rel_diff']:.2e}, area rel diff {rt['area_rel_diff']:.2e}, "
          f"faces {rt['faces_reimported']}, features {rt['feature_shape']})")
    print(f"wrote {step.relative_to(ROOT)}")
    return 0 if ok else 2


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
