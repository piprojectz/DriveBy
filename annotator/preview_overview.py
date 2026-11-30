"""Preview the whole-drive overview map (as it looks at the end) without rendering video.

    python preview_overview.py DRIVE_FOLDER [--render D:\\Code\\DriveBy\\annotator\\render.py] [--scale 2]

Writes DRIVE_FOLDER\\overview_preview.png and prints drive totals from the GPS.
"""
import argparse
import importlib.util
import json
import types
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--render", default=str(Path(__file__).with_name("render.py")))
    ap.add_argument("--scale", type=float, default=2.0, help="preview size vs in-video size")
    ap.add_argument("--offline-map", action="store_true")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("render", a.render)
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    if not hasattr(r, "Overview"):
        raise SystemExit("this render.py has no overview map - apply patch_render_hud.py first")

    folder = Path(a.folder)
    args = types.SimpleNamespace(tile_url=r.TILE_URL, offline_map=a.offline_map)

    # same box the render uses on a 1920x1080 video (map-size 0.15), times --scale
    S = int(1920 * 0.15) * 2
    pad = int(S * 0.06)
    mw, mh = (S + 2 * pad) // 2, (S + pad + int(S * 0.30)) // 2
    map_y, ov_y = 1080 - mh - r.LB_MARGIN * 2, int(1080 * 0.17)
    bw, bh = (mw - r.LB_MARGIN) * a.scale, (map_y - ov_y - r.LB_MARGIN) * a.scale

    gps = sorted(folder.glob("drive_*.gps.jsonl"))
    if not gps:
        raise SystemExit(f"no drive_*.gps.jsonl files in {folder}")
    last = gps[-1].name[: -len(".gps.jsonl")]
    ov = r.Overview(folder / (last + ".mp4"), args, bw, bh)
    if not ov.ok:
        raise SystemExit("overview could not be built (no moving GPS?)")

    from PIL import Image
    img = Image.new("RGB", (int(bw) + 20, int(bh) + 20), (30, 30, 34))
    ov.draw(img, 10, 10, last, 10 ** 9)          # index past the end = whole route done
    out = folder / "overview_preview.png"
    img.save(out)

    # drive totals straight from the GPS
    dist = 0.0
    alts, spds, secs = [], [], 0.0
    for g in gps:
        stem = g.name[: -len(".gps.jsonl")]
        try:
            tr = r.Track(g, r.chunk_t0(g.with_name(stem + ".mp4")))
        except Exception:
            continue
        if tr.moved_m < 20 and tr.duration > 120:
            continue
        seg = np.hypot(np.diff(tr.x), np.diff(tr.y))
        moving = np.array(tr.spd[1:]) > 1.0
        dist += float(np.sum(seg[moving]))
        spds += [s for s in tr.spd if s > 1.0]
        alts += [x for x in getattr(tr, "alt", []) if x is not None]
        secs += tr.duration
    print(f"saved {out}")
    print(f"chunks with GPS: {len(ov.offset)} of {len(gps)}")
    print(f"distance: {dist / 1609.344:.1f} mi   time: {secs / 3600:.1f} h")
    if spds:
        print(f"speed: avg {np.mean(spds) * 2.236936:.0f} mph, max {max(spds) * 2.236936:.0f} mph")
    if alts:
        print(f"altitude: min {min(alts) * 3.28084:,.0f} ft, max {max(alts) * 3.28084:,.0f} ft")


if __name__ == "__main__":
    main()
