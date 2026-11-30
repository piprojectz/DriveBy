"""Render a whole drive with several chunks at once; counts, distance and
speed/altitude stats still carry across the drive exactly like --drive.

    python render_parallel.py DRIVE_FOLDER [--workers 6] [--force] [any render.py options]

Pass 1 (seconds): walk the chunks in order and work out what every chunk starts
with - leaderboard counts, distance driven, stats totals.
Pass 2: render chunks in parallel, each handed its starting state.
Chunks that already have .annotated.mp4 are skipped unless --force.
"""
import argparse
import re
import importlib.util
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def load_render(path):
    spec = importlib.util.spec_from_file_location("render", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def chunk_counts(r, video, conf, min_frames, classes):
    """Classes counted on screen in this chunk - same rule as render.py."""
    j = r.find_jsonl(video)
    header, by_frame, track_len = r.load(j)
    names = {int(k): v for k, v in header.get("classes", {}).items()}
    keep = r.parse_classes(classes, names)
    good = {k for k, n in track_len.items()
            if n >= min_frames and (keep is None or k[0] in keep)}
    shown = set()
    for dets in by_frame.values():
        for d in dets:
            k = (d["c"], d["id"])
            if k in good and d["conf"] >= conf:
                shown.add(k)
    out = defaultdict(int)
    for c, _ in shown:
        out[c] += 1
    return out


def gps_effects(r, video, no_map, dist_m, st):
    """Advance distance + stats through this chunk, frame by frame, like render.py."""
    g = video.with_name(video.stem + ".gps.jsonl")
    if no_map or not g.exists():
        return dist_m
    try:
        tr = r.Track(g, r.chunk_t0(video))
    except Exception:
        return dist_m
    if tr.moved_m < 20 and tr.duration > 120:
        return dist_m
    seg = np.hypot(np.diff(tr.x), np.diff(tr.y))
    moving = np.array(tr.spd[1:]) > 1.0
    dist_m += float(np.sum(np.where(moving, seg, 0.0)))

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    secs = np.arange(n) / fps
    spd = np.interp(secs, tr.t, tr.spd)
    mv = spd > 1.0
    if not st["spd_n"] and len(mv) and not mv[0]:
        st["spd_n"], st["spd_sum"] = 1, 0.0
    st["spd_sum"] += float(spd[mv].sum())
    st["spd_n"] += int(mv.sum())
    if mv.any():
        st["spd_max"] = max(st["spd_max"], float(spd[mv].max()))
    if getattr(tr, "alt_a", None) is not None:
        ok = np.isfinite(tr.alt_a)
        alt = np.interp(secs, np.array(tr.t)[ok], tr.alt_a[ok])
        st["alt_sum"] += float(alt.sum())
        st["alt_n"] += len(alt)
        st["alt_max"] = max(st["alt_max"], float(alt.max()))
    return dist_m


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("folder")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="re-render chunks already done")
    ap.add_argument("--render", default=str(HERE / "render.py"))
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-frames", type=int, default=30)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--no-map", action="store_true")
    a, extra = ap.parse_known_args()

    src = Path(a.render).read_text(encoding="utf-8")
    if "--start-state" not in src:
        sys.exit("render.py needs patch_render_parallel.py applied first")
    r = load_render(a.render)

    folder = Path(a.folder)
    chunks = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in r.VIDEO_EXTS
                    and ".annotated" not in p.name and ".final" not in p.name
                    and r.find_jsonl(p) is not None)
    if not chunks:
        sys.exit("no chunks with sidecars found - run detect.py first")

    # ---- pass 1: starting state of every chunk
    t0 = time.time()
    carry = defaultdict(int)
    dist = 0.0
    st = dict(spd_now=0.0, spd_sum=0.0, spd_n=0, spd_max=0.0,
              alt_now=0.0, alt_sum=0.0, alt_n=0, alt_max=-1e9)
    state_dir = folder / "_render_state"
    state_dir.mkdir(exist_ok=True)
    jobs = []
    for c in chunks:
        cf = state_dir / f"{c.stem}.carry.json"
        sf = state_dir / f"{c.stem}.start.json"
        cf.write_text(json.dumps({str(k): v for k, v in carry.items()}))
        sf.write_text(json.dumps({"dist_m": dist, "stats": st}))
        jobs.append((c, cf, sf))
        for cls, n in chunk_counts(r, c, a.conf, a.min_frames, a.classes).items():
            carry[cls] += n
        dist = gps_effects(r, c, a.no_map, dist, st)
    nframes = {}
    for c in chunks:
        cap = cv2.VideoCapture(str(c))
        nframes[c.stem] = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
    print(f"pass 1: {len(chunks)} chunks in {time.time() - t0:.1f}s, "
          f"{dist / 1609.344:.1f} mi total")

    todo = [j for j in jobs
            if a.force or not j[0].with_name(j[0].stem + ".annotated.mp4").exists()]
    print(f"pass 2: rendering {len(todo)} chunk(s), {a.workers} at a time"
          + (f" ({len(jobs) - len(todo)} already done)" if len(todo) < len(jobs) else ""))

    def run(job):
        c, cf, sf = job
        log = state_dir / f"{c.stem}.log"
        cmd = [sys.executable, a.render, str(c), "--carry-in", str(cf), "--start-state", str(sf),
               "--conf", str(a.conf), "--min-frames", str(a.min_frames)]
        if a.classes:
            cmd += ["--classes", a.classes]
        if a.no_map:
            cmd += ["--no-map"]
        cmd += extra
        t = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        return c.stem, rc, time.time() - t, log

    t1 = time.time()
    failed = []
    total = sum(nframes[j[0].stem] for j in todo) or 1
    finished = {}
    frame_re = re.compile(r"^\s+(\d+) frames\s*$", re.M)

    def frames_done(stem):
        if stem in finished:
            return nframes[stem]
        log = state_dir / f"{stem}.log"
        try:
            hits = frame_re.findall(log.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            return 0
        return int(hits[-1]) if hits else 0

    def bar_line():
        done = sum(frames_done(j[0].stem) for j in todo)
        frac = min(1.0, done / total)
        el = time.time() - t1
        eta = el / frac - el if frac > 0.01 else None
        width = 30
        fill = int(frac * width)
        b = "#" * fill + "-" * (width - fill)
        eta_s = f"{int(eta // 3600)}h{int(eta % 3600 // 60):02d}m left" if eta is not None else "estimating..."
        return (f"\r  [{b}] {frac * 100:5.1f}%  {len(finished)}/{len(todo)} chunks  "
                f"{int(el // 60)} min elapsed, {eta_s}   ")

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        pending = {ex.submit(run, j) for j in todo}
        while pending:
            done_set, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            for f in done_set:
                stem, rc, secs, log = f.result()
                finished[stem] = rc
                mark = "ok" if rc == 0 else f"FAILED (see {log.name})"
                print(f"\r  {stem}: {mark} in {secs / 60:.1f} min" + " " * 40, flush=True)
                if rc != 0:
                    failed.append(stem)
            print(bar_line(), end="", flush=True)
    print()

    # ---- drive totals, same file --drive writes
    names = {}
    hdr, _, _ = r.load(r.find_jsonl(chunks[-1]))
    names = {int(k): v for k, v in hdr.get("classes", {}).items()}
    lang = "ru" if "--lang" not in extra or extra[extra.index("--lang") + 1] == "ru" else "en"

    def label(c):
        return r.RU[c] if lang == "ru" and c in r.RU else names.get(c, str(c))

    with open(folder / "drive_totals.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{len(chunks)} chunks\nconf>={a.conf} min_frames>={a.min_frames}\n\n")
        for c, n in sorted(carry.items(), key=lambda kv: -kv[1]):
            fh.write(f"{label(c)}: {n}\n")
    print(f"\ndone in {(time.time() - t1) / 60:.1f} min; wrote drive_totals.txt")
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
