"""Render the CAD-GNN technical animation (Stage 14).

Examples:
    python scripts/render_animation.py --preview                 # 960x540 QC pass
    python scripts/render_animation.py --final                   # 1080p video + extras
    python scripts/render_animation.py --final --resume          # reuse finished segments
    python scripts/render_animation.py --scene message_passing --preview
    python scripts/render_animation.py --start-frame 900 --end-frame 960 --frames-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from cad_gnn.animation import data as adata  # noqa: E402
from cad_gnn.animation import extras  # noqa: E402
from cad_gnn.animation import video_encoder as ve  # noqa: E402
from cad_gnn.animation.director import Director  # noqa: E402
from cad_gnn.animation.renderer import Renderer  # noqa: E402
from cad_gnn.animation.timeline import (  # noqa: E402
    FPS,
    SCENE_BY_KEY,
    SCENES,
    TOTAL_FRAMES,
    timeline_dict,
    validate_timeline,
)
from cad_gnn.utils.config import resolve_path  # noqa: E402

OUT_DIR = "assets/animations"
CACHE_DIR = "data/cache/animation"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="reduced-resolution QC render")
    mode.add_argument("--final", action="store_true", help="full-resolution render + extras")
    p.add_argument("--scene", choices=[s.key for s in SCENES], help="render one scene only")
    p.add_argument("--start-frame", type=int, help="first timeline frame (inclusive)")
    p.add_argument("--end-frame", type=int, help="last timeline frame (exclusive)")
    p.add_argument("--resume", action="store_true", help="skip scene segments already complete")
    p.add_argument("--fps", type=int, default=FPS, help=f"output frame rate (timeline is {FPS})")
    p.add_argument("--resolution", default=None, help="WIDTHxHEIGHT (default 1920x1080; "
                   "preview 960x540)")
    p.add_argument("--output", default=None, help="output MP4 path")
    p.add_argument("--frames-only", action="store_true", help="write PNG frames, no video")
    p.add_argument("--skip-extras", action="store_true", help="final: video only")
    p.add_argument("--extras-only", action="store_true", help="final: rebuild extras from "
                   "the existing video")
    p.add_argument("--rebuild-data", action="store_true", help="re-run inference for the cache")
    return p.parse_args()


def frames_for(args: argparse.Namespace, scene_key: str | None) -> range:
    if scene_key:
        sc = SCENE_BY_KEY[scene_key]
        a, b = sc.start, sc.end + 1
    else:
        a, b = 0, TOTAL_FRAMES
    if args.start_frame is not None:
        a = max(a, args.start_frame)
    if args.end_frame is not None:
        b = min(b, args.end_frame)
    return range(a, b)


def output_frames(timeline: range, fps: int) -> list[int]:
    """Timeline frames sampled at the output rate (identity at 30 fps)."""
    n = round(len(timeline) * fps / FPS)
    return [timeline.start + min(int(i * FPS / fps + 1e-9), len(timeline) - 1) for i in range(n)]


def render_range(director: Director, frames: list[int], writer=None, png_dir: Path | None = None
                 ) -> float:
    t0 = time.perf_counter()
    for k, f in enumerate(frames):
        img = director.frame(f)
        if writer is not None:
            writer.write(img)
        if png_dir is not None:
            Image.fromarray(img).save(png_dir / f"frame_{f:04d}.png")
        if k % 60 == 0:
            el = time.perf_counter() - t0
            print(f"  frame {f} ({k + 1}/{len(frames)})  {el:6.1f}s", flush=True)
    return time.perf_counter() - t0


def segment_ok(path: Path, expected: int, size: tuple[int, int]) -> bool:
    if not path.exists():
        return False
    try:
        info = ve.probe(path)
    except Exception:
        return False
    return info["frames"] == expected and (info["width"], info["height"]) == size


def main() -> None:
    args = parse_args()
    validate_timeline()
    final = args.final or not args.preview
    if args.resolution:
        w, h = (int(v) for v in args.resolution.lower().split("x"))
    else:
        w, h = (1920, 1080) if final else (960, 540)
    data = adata.load(rebuild=args.rebuild_data)
    adata.verify(data)
    out_dir = resolve_path(OUT_DIR)
    cache = resolve_path(CACHE_DIR)
    report: dict = {"resolution": [w, h], "fps": args.fps}

    renderer = Renderer(data, w, h)
    director = Director(data, renderer)

    if args.frames_only:
        png_dir = cache / ("preview_frames" if not final else "frames")
        png_dir.mkdir(parents=True, exist_ok=True)
        el = render_range(director, list(frames_for(args, args.scene)), png_dir=png_dir)
        print(f"PNG frames -> {png_dir} in {el:.1f}s")
        return

    if args.preview:
        prev = cache / "preview"
        prev.mkdir(parents=True, exist_ok=True)
        keys = [args.scene] if args.scene else [s.key for s in SCENES]
        t0 = time.perf_counter()
        out = Path(args.output) if args.output else prev / "preview.mp4"
        if args.scene:
            out = prev / f"preview_{args.scene}.mp4"
        frames = [f for k in keys for f in output_frames(frames_for(args, k), args.fps)]
        with ve.FrameWriter(out, w, h, args.fps, crf=22, preset="veryfast") as wr:
            render_range(director, frames, writer=wr)
        print(f"preview video -> {out} ({time.perf_counter() - t0:.1f}s)")
        tiles = []
        for label, f in extras.representative_frames():
            if args.scene and SCENE_BY_KEY[args.scene].start > f:
                continue
            if args.scene and f > SCENE_BY_KEY[args.scene].end:
                continue
            img = director.frame(f)
            Image.fromarray(img).save(prev / f"rep_{f:04d}.png")
            tiles.append((f"{label}  (frame {f})", img))
        if tiles:
            extras.contact_sheet(tiles, prev / "preview_contact_sheet.png", tile_w=640)
        print(f"preview stills + contact sheet -> {prev}")
        return

    # ---------------------------------------------------------------- final
    out = Path(args.output) if args.output else out_dir / "CAD-GNN-LinkedIn.mp4"
    seg_dir = cache / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    keys = [args.scene] if args.scene else [s.key for s in SCENES]
    timings = {}
    t_all = time.perf_counter()
    if not args.extras_only:
        segments = []
        for k in keys:
            frames = output_frames(frames_for(args, k), args.fps)
            seg = seg_dir / f"{SCENE_BY_KEY[k].index:02d}_{k}.mp4"
            segments.append(seg)
            if args.resume and segment_ok(seg, len(frames), (w, h)):
                print(f"[{k}] complete, skipped")
                continue
            print(f"[{k}] {len(frames)} frames -> {seg.name}")
            with ve.FrameWriter(seg, w, h, args.fps) as wr:
                timings[k] = render_range(director, frames, writer=wr)
        partial = args.scene or args.start_frame is not None or args.end_frame is not None
        if partial:
            print("partial render finished; run --final --resume to assemble the full video")
            return
        ve.concat(segments, out)
        report["render_seconds_per_scene"] = timings
        report["render_seconds_video"] = time.perf_counter() - t_all
    report["video"] = ve.probe(out)
    report["video"]["faststart"] = ve.faststart(out)
    report["video_decode"] = ve.decode_check(out)
    print(json.dumps(report["video"], indent=1))
    if args.skip_extras:
        _write_report(cache, report)
        return

    # GIF: separate 960x540 / 15 fps loop timeline rendered directly.
    t0 = time.perf_counter()
    gif_r = Renderer(data, 960, 540)
    loop = extras.LoopDirector(Director(data, gif_r))
    gdir = cache / "gif_frames"
    gdir.mkdir(parents=True, exist_ok=True)
    for old in gdir.glob("*.png"):
        old.unlink()
    gfps = 15
    n = int(extras.LOOP_SECONDS * gfps)
    for i in range(n):
        Image.fromarray(loop.frame(i / gfps)).save(gdir / f"g_{i:04d}.png")
    gif_r.close()
    gif = out_dir / "CAD-GNN-demo.gif"
    ve.gif_from_frames(str(gdir / "g_%04d.png"), gif, gfps, 960)
    report["gif"] = ve.gif_info(gif)
    report["gif"]["render_seconds"] = time.perf_counter() - t0

    # Teaser: graph transformation, predictions, one query - cut from the final video.
    tz = out_dir / "CAD-GNN-teaser.mp4"
    ranges = [(375, 525), (1140, 1290), (1335, 1485)]
    ve.teaser(out, tz, ranges, args.fps)
    report["teaser"] = ve.probe(tz)
    report["teaser"]["ranges"] = ranges

    # Thumbnail (needs a 1080p renderer).
    if (w, h) == (1920, 1080):
        extras.thumbnail(director, out_dir / "CAD-GNN-thumbnail.png")
    else:
        extras.thumbnail(Director(data, Renderer(data, 1920, 1080)),
                         out_dir / "CAD-GNN-thumbnail.png")

    # Contact sheet from the encoded video itself.
    vw, vh = report["video"]["width"], report["video"]["height"]
    tiles = [(f"{label}  ·  frame {f}", ve.read_frame(out, f, vw, vh))
             for label, f in extras.representative_frames()]
    extras.contact_sheet(tiles, out_dir / "CAD-GNN-contact-sheet.png")
    check = cache / "final_check"
    check.mkdir(exist_ok=True)
    for i, (_label, img) in enumerate(tiles):
        Image.fromarray(img).save(check / f"final_{i + 1:02d}.png")

    tl = timeline_dict()
    tl.update({"output": str(out.relative_to(resolve_path("."))).replace("\\", "/"),
               "resolution": [w, h], "fps": args.fps,
               "facts": {"faces": data.num_faces, "shared_edges": len(data.shared_edges),
                         "directed_edges": data.directed_edges,
                         "class_counts": adata.class_counts(data),
                         "queries": {q["query"]: q["count"] for q in data.queries},
                         "parameters": data.num_parameters,
                         "message_passing_centre": data.mp_centre,
                         "feature_example_face": data.focus_node,
                         "feature_example_edge_row": data.focus_edge},
               "results": data.results, "provenance": data.provenance,
               "teaser_ranges": ranges,
               "gif": {"seconds": extras.LOOP_SECONDS, "fps": gfps, "width": 960,
                       "stages": [list(s) for s in extras.LOOP_STAGES]}})
    (out_dir / "final_timeline.json").write_text(json.dumps(tl, indent=2), encoding="utf-8")
    report["total_seconds"] = time.perf_counter() - t_all
    _write_report(cache, report)


def _write_report(cache: Path, report: dict) -> None:
    path = cache / "render_report.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"report -> {path}")


if __name__ == "__main__":
    main()
