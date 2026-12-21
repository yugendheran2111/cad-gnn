"""Launch the CAD-GNN interactive feature-recognition viewer (Stage 11).

    python scripts/launch_viewer.py
    python scripts/launch_viewer.py --step path/to/model.step
    python scripts/launch_viewer.py --example            # first curated example
    python scripts/launch_viewer.py --example fillet     # by key (simple, holes, ...)
    python scripts/launch_viewer.py --device cpu         # or cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", help="STEP file to open on start")
    ap.add_argument("--example", nargs="?", const="0", default=None,
                    help="open a curated validation example (index or key)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="inference device (default cpu: lowest single-part latency)")
    ap.add_argument("--size", default=None, help="window size WxH, e.g. 1366x768")
    ap.add_argument("--no-isolation", action="store_true",
                    help="process CAD in-process (debugging only)")
    args = ap.parse_args()
    if sys.stdout is None or sys.stderr is None:  # pythonw: no console -> log file
        log = ROOT / "data" / "cache" / "viewer.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(log, "w", encoding="utf-8", buffering=1)  # noqa: SIM115
    size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    from cad_gnn.viewer.app import run

    return run(step=args.step, example=args.example, device=args.device, size=size,
               isolate=not args.no_isolation)


if __name__ == "__main__":
    sys.exit(main())
