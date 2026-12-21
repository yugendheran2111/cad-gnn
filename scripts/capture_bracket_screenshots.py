"""Drive the real viewer on the Custom Mounting Bracket and save demonstration screenshots.

Desktop session required. Every image is a full-application capture (1920x1080) of actual
viewer state: real predictions of the deployed model and real query-bar interactions
(queries are typed into the bar and executed by the rule-based engine).

    python scripts/capture_bracket_screenshots.py [--check-dir DIR]

Writes assets/screenshots/bracket_*.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from capture_viewer_screenshots import wait_for  # noqa: E402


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
    log: dict[str, str] = {}

    def settle() -> None:
        for _ in range(8):
            app.processEvents()
            time.sleep(0.03)

    def shot(name: str) -> None:
        settle()
        win.grab_application().save(str(out / f"bracket_{name}.png"), "PNG")
        log[name] = win.query_bar.response.text()
        print("saved", name, "|", log[name][:110])

    def ask(text: str) -> None:
        win.query_bar.edit.setText(text)
        win.query_bar.btn_run.click()
        settle()

    win.open_example("bracket")
    wait_for(app, lambda: win.current is not None and win.current.predictions is not None
             and not win.progress.isVisible())
    win.scene.reset_view()
    cam = win.scene.camera_state()

    def same_camera() -> None:
        win.scene.set_camera_state(cam)

    ask("Show original CAD")
    shot("original")
    ask("Show predictions")
    shot("prediction")
    ask("Show graph")
    shot("graph")
    ask("Show confidence map")
    win.sld_thr.setValue(60)
    shot("confidence")
    win.sld_thr.setValue(50)
    ask("Reset everything")
    ask("Show cut faces")
    same_camera()
    shot("cut_faces")
    ask("Show fillets")
    shot("fillets")
    ask("Show chamfers")
    shot("chamfers")
    ask("Show everything")
    ask("Show cylindrical cut faces")
    shot("query_demo")

    summary = json.loads((ROOT / "results/bracket/inference_summary.json").read_text(
        encoding="utf-8"))
    groups = summary["construction_intent_comparison"]["groups"]
    face = groups["pocket floor"]["faces"][0]
    ask("Show everything")
    win.set_mode(DisplayMode.PREDICTION)
    ask(f"Show neighbours of face {face}")
    same_camera()
    shot("face_inspection")

    if args.check_dir:
        chk = Path(args.check_dir)
        chk.mkdir(parents=True, exist_ok=True)
        for w, h in ((1366, 768), (1920, 1080)):
            win.resize(w, h)
            settle()
            win.scene.reset_view()
            settle()
            win.grab_application().save(str(chk / f"bracket_layout_{w}x{h}.png"), "PNG")
            print("layout", w, h, "viewport", win.plotter.interactor.width(),
                  win.plotter.interactor.height())
        win.resize(1920, 1080)
        win.toggle_presentation()
        settle()
        ask("Show fillets")
        win.grab_application().save(str(chk / "bracket_presentation.png"), "PNG")
        win.toggle_presentation()
    (out.parent.parent / "results" / "bracket").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/bracket/screenshot_responses.json").write_text(
        json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    win.close()
    app.processEvents()


if __name__ == "__main__":
    main()
