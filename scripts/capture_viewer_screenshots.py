"""Drive the real viewer window and save documentation screenshots.

Opens curated validation examples in the application (desktop session required), switches
display modes and selects a face programmatically, and saves full-application screenshots
to ``assets/screenshots/viewer_*.png``. ``--check-dir`` additionally writes 1366x768 and
1920x1080 layout checks there.

    python scripts/capture_viewer_screenshots.py [--check-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)


def wait_for(app, cond, timeout: float = 120.0) -> None:
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.time() - t0 > timeout:
            raise TimeoutError("viewer did not reach the expected state")
    for _ in range(10):
        app.processEvents()
        time.sleep(0.02)


def load(app, win, key: str) -> None:
    win.open_example(key)
    wait_for(app, lambda: win.current is not None and win.current.predictions is not None
             and win.current.example is not None and win.current.example["key"] == key
             and not win.progress.isVisible())


def visible_face(win, cls: str) -> int:
    """Largest face of a class whose anchor pixel picks back to the same face (real pick)."""
    import numpy as np

    sc = win.scene
    pred = win.current.predictions
    from cad_gnn.features.schema import SCHEMA

    area = win.current.bundle.node_features[:, SCHEMA.node_names.index("area_fraction")]
    order = np.argsort(-area)
    ren = sc.plotter.renderer
    for f in order:
        if pred.class_names[pred.predicted[f]] != cls or not np.isfinite(sc._anchor[f]).all():
            continue
        ren.SetWorldPoint(*sc._anchor[f], 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        if sc.pick(x, y) == f:
            return int(f)
    return int(order[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "screenshots"))
    ap.add_argument("--check-dir", default=None)
    args = ap.parse_args()
    from cad_gnn.viewer.app import create_app
    from cad_gnn.viewer.main_window import MainWindow
    from cad_gnn.viewer.scene import DisplayMode

    app = create_app()
    win = MainWindow(device="cpu")
    win.resize(1920, 1080)
    win.show()
    wait_for(app, lambda: win.recognizer is not None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def shot(name: str) -> None:
        for _ in range(5):
            app.processEvents()
            time.sleep(0.03)
        win.grab_application().save(str(out / f"viewer_{name}.png"), "PNG")
        print("saved", name)

    load(app, win, "complex")
    win.set_mode(DisplayMode.ORIGINAL)
    shot("original")
    win.set_mode(DisplayMode.PREDICTION)
    shot("prediction")
    win.set_mode(DisplayMode.GROUND_TRUTH)
    shot("ground_truth")
    win.set_mode(DisplayMode.CONFIDENCE)
    win.sld_thr.setValue(60)
    shot("confidence")
    win.sld_thr.setValue(50)
    win.set_mode(DisplayMode.ERROR)
    shot("error_analysis")
    win.set_mode(DisplayMode.ISOLATION)
    win.legend._set_all(False)
    for name in ("Fillet", "Chamfer"):
        win.legend.checks[name].setChecked(True)
    shot("feature_isolation")
    win.legend._set_all(True)

    load(app, win, "chamfer")
    win.set_mode(DisplayMode.GRAPH)
    shot("graph")

    load(app, win, "fillet")
    win.set_mode(DisplayMode.PREDICTION)
    win.chk_nb.setChecked(True)
    face = visible_face(win, "Fillet")
    win.select_face(face)
    print("selected face", face, win.scene.face_info(face)["predicted"])
    shot("face_selection")

    if args.check_dir:
        chk = Path(args.check_dir)
        chk.mkdir(parents=True, exist_ok=True)
        for w, h in ((1366, 768), (1920, 1080)):
            win.resize(w, h)
            for _ in range(20):
                app.processEvents()
                time.sleep(0.02)
            win.grab_application().save(str(chk / f"layout_{w}x{h}.png"), "PNG")
            print("layout", w, h, "viewport", win.plotter.interactor.width(),
                  win.plotter.interactor.height())
    win.close()
    app.processEvents()


if __name__ == "__main__":
    main()
