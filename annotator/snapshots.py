"""Save one snapshot per tracked object at its highest-confidence frame.

    python snapshots.py FOLDER [--conf 0.4] [--min-frames 30] [--exclude 2 3 5 7]

Reads each chunk's .bytetrack.jsonl, applies the same filters as render.py
(confidence floor + minimum track length), skips road vehicles by default,
and writes FOLDER/snapshots/<class>/<conf>_<clock>_<chunk>_<MMmSSs>_id<N>.jpg
with the object's box drawn. <clock> is local time of day (HHMMSS).
"""
import argparse, glob, json, os
from collections import defaultdict
from datetime import datetime, timedelta

import cv2

ROAD_VEHICLES = [2, 3, 5, 7]   # car, motorcycle, bus, truck


def load(sidecar):
    header, dets = None, []
    with open(sidecar, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("type") == "header":
                header = d
            else:
                dets.append(d)
    return header, dets


def best_per_track(dets, conf, min_frames, exclude):
    count, best = defaultdict(int), {}
    for d in dets:
        if d["c"] in exclude or d["conf"] < conf:
            continue
        k = (d["c"], d["id"])
        count[k] += 1
        if k not in best or d["conf"] > best[k]["conf"]:
            best[k] = d
    return [b for k, b in best.items() if count[k] >= min_frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-frames", type=int, default=30)
    ap.add_argument("--exclude", type=int, nargs="*", default=ROAD_VEHICLES,
                    help="class IDs to skip (default: car, motorcycle, bus, truck)")
    args = ap.parse_args()

    out = os.path.join(args.folder, "snapshots")
    totals = defaultdict(int)

    for sc in sorted(glob.glob(os.path.join(args.folder, "*.bytetrack.jsonl"))):
        header, dets = load(sc)
        if header is None:
            print(f"{os.path.basename(sc)}: no header, skipped")
            continue
        names = {int(k): v for k, v in header["classes"].items()}
        fps = header.get("framerate", 30)
        chunk = os.path.splitext(header["source"])[0]
        rec = header.get("recording") or {}
        start = datetime.fromisoformat(rec["started_local"]) if rec.get("started_local") else None

        picks = best_per_track(dets, args.conf, args.min_frames, set(args.exclude))
        if not picks:
            print(f"{chunk}: 0 snapshots")
            continue

        video = os.path.join(args.folder, header["source"])
        if not os.path.exists(video):
            print(f"{chunk}: {header['source']} not found, skipped")
            continue

        want = defaultdict(list)
        for p in picks:
            want[p["f"]].append(p)
        last = max(want)

        cap = cv2.VideoCapture(video)
        f = 0
        while f <= last:
            if f in want:
                ok, frame = cap.read()
                if not ok:
                    break
                for p in want[f]:
                    name = names.get(p["c"], str(p["c"]))
                    img = frame.copy()
                    x1, y1, x2, y2 = map(int, p["box"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 3)
                    label = f"{name} #{p['id']} {p['conf']:.2f}"
                    ty = y1 - 12 if y1 > 40 else y2 + 35
                    cv2.putText(img, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
                    cv2.putText(img, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)

                    t = p.get("t", f / fps)
                    clock = (start + timedelta(seconds=t)).strftime("%H%M%S") if start else "000000"
                    folder = os.path.join(out, name.replace(" ", "_"))
                    os.makedirs(folder, exist_ok=True)
                    fn = f"{p['conf']:.2f}_{clock}_{chunk}_{int(t // 60):02d}m{int(t % 60):02d}s_id{p['id']}.jpg"
                    cv2.imwrite(os.path.join(folder, fn), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    totals[name] += 1
            elif not cap.grab():
                break
            f += 1
        cap.release()
        print(f"{chunk}: {len(picks)} snapshots")

    print("\nTotals:")
    for name, n in sorted(totals.items(), key=lambda x: -x[1]):
        print(f"  {name:<15} {n}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
