"""Pop phone clips up on the right side of a finished DriveBy video.

    python pip_clips.py DRIVE_VIDEO CLIPS.txt [--out OUT.mp4] [--height 0.52]

CLIPS.txt, one clip per line (# comments allowed):

    1:02:30  D:\\DriveBy\\_updates\\snap_vids\\Snapchat-540179735.mp4
    1:41:05  D:\\DriveBy\\_updates\\snap_vids\\Snapchat-606128318.mp4  Летом

The time is where the clip starts in DRIVE_VIDEO (h:mm:ss, m:ss or seconds).
An optional label after the path replaces the automatic date label, which
comes from the clip's recording date ("4 октября 2025").

Each clip plays once in a rounded, purple-edged portrait box on the right,
between the leaderboard and the now-playing card, fading in and out. Clip
audio is dropped; the drive's own audio and music are kept untouched.
Writes <video>_pip.mp4 by default. Uses NVENC if available.
"""
import argparse, os, shutil, subprocess, sys, tempfile
from datetime import datetime
from PIL import Image, ImageDraw

FONT = r"C:\Windows\Fonts\arialbd.ttf"
FONT_FALLBACK = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BORDER = (111, 66, 193)
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля",
          "августа", "сентября", "октября", "ноября", "декабря"]
FADE = 0.6


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path, entries):
    r = run(["ffprobe", "-v", "error", "-show_entries", entries, "-of", "default=nw=1", path])
    out = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out.setdefault(k.replace("TAG:", ""), v)
    return out


def secs(t):
    parts = [float(p) for p in t.split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def ru_date(clip):
    ct = probe(clip, "format_tags=creation_time").get("creation_time")
    if not ct:
        return ""
    d = datetime.fromisoformat(ct.replace("Z", "+00:00")).astimezone()
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def has_nvenc():
    return "h264_nvenc" in run(["ffmpeg", "-hide_banner", "-encoders"]).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("clips")
    ap.add_argument("--out")
    ap.add_argument("--height", type=float, default=0.52, help="box height as a fraction of the video")
    ap.add_argument("--top", type=float, default=None,
                    help="box top edge as a fraction of the video (default: centred between "
                         "the 8-row leaderboard and the now-playing card)")
    args = ap.parse_args()
    args.video = os.path.abspath(args.video)

    info = probe(args.video, "stream=width,height:format=duration")
    W, H, D = int(info["width"]), int(info["height"]), float(info["duration"])
    bh = int(H * args.height) // 2 * 2
    bw = int(bh * 9 / 16) // 2 * 2
    x = W - bw - int(W * 0.012)
    if args.top is None:
        lb_bottom = 12 + 8 * 30 - 6            # render.py: LB_MARGIN + lb_rows * LB_ROW_H
        np_top = H - (120 + 2 * 14)            # finalize.py: now-playing card height
        y = (lb_bottom + np_top - bh) // 2
    else:
        y = int(H * args.top)
    rad, edge = max(8, bw // 18), max(3, bw // 80)

    items = []
    with open(args.clips, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            t, rest = line.split(None, 1)
            path, label = rest, None
            for ext in (".mp4", ".mov", ".MP4", ".MOV"):
                if ext in rest:
                    i = rest.index(ext) + len(ext)
                    path, label = rest[:i].strip(), rest[i:].strip() or None
                    break
            if not os.path.exists(path):
                sys.exit(f"clip not found: {path}")
            dur = float(probe(path, "format=duration")["duration"])
            path = os.path.abspath(path)
            items.append((secs(t), path, label or ru_date(path), dur))
    items.sort()
    for a, b in zip(items, items[1:]):
        if b[0] < a[0] + a[3]:
            print(f"[warn] clips at {a[0]:.0f}s and {b[0]:.0f}s overlap")

    tmp = tempfile.mkdtemp(prefix="driveby_pip_")
    try:
        font = FONT if os.path.exists(FONT) else FONT_FALLBACK
        shutil.copy(font, os.path.join(tmp, "font.ttf"))
        mask = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw - 1, bh - 1), rad, fill=255)
        mask.save(os.path.join(tmp, "mask.png"))
        frame = Image.new("RGBA", (bw + 24, bh + 24), (0, 0, 0, 0))
        fd = ImageDraw.Draw(frame)
        fd.rounded_rectangle((16, 18, bw + 20, bh + 22), rad, fill=(0, 0, 0, 110))   # shadow
        fd.rounded_rectangle((12, 12, bw + 11, bh + 11), rad, outline=(*BORDER, 255), width=edge)
        frame.save(os.path.join(tmp, "frame.png"))

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", "-i", args.video,
               "-loop", "1", "-i", "mask.png", "-loop", "1", "-i", "frame.png"]
        fc = [f"[1:v]format=gray,split={len(items)}" + "".join(f"[m{i}]" for i in range(len(items))),
              f"[2:v]format=rgba,split={len(items)}" + "".join(f"[f{i}]" for i in range(len(items)))]
        v = "[0:v]"
        for i, (t0, path, label, dur) in enumerate(items):
            cmd += ["-i", path]
            n = 3 + i
            lab = os.path.join(tmp, f"l{i}.txt")
            with open(lab, "w", encoding="utf-8") as fh:
                fh.write(label)
            fs = max(16, bw // 13)
            fo = max(0.0, dur - FADE)
            fc.append(
                f"[{n}:v]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},setsar=1,"
                f"drawtext=fontfile=font.ttf:textfile=l{i}.txt:fontsize={fs}:fontcolor=white"
                f":box=1:boxcolor=black@0.55:boxborderw={fs // 3}:x=(w-text_w)/2:y=h-text_h-{fs},"
                f"format=rgba[c{i}];"
                f"[m{i}]trim=duration={dur:.3f}[mm{i}];"
                f"[c{i}][mm{i}]alphamerge[a{i}];"
                f"[f{i}]trim=duration={dur:.3f}[ff{i}];"
                f"[ff{i}][a{i}]overlay=12:12:shortest=1,"
                f"fade=in:st=0:d={FADE}:alpha=1,fade=out:st={fo:.3f}:d={FADE}:alpha=1,"
                f"setpts=PTS-STARTPTS+{t0:.3f}/TB[p{i}]")
            out = f"[v{i}]"
            fc.append(f"{v}[p{i}]overlay={x - 12}:{y - 12}:eof_action=pass"
                      f":enable='between(t,{t0:.3f},{t0 + dur:.3f})'{out}")
            v = out
            print(f"  {t0 / 60:6.1f} min  {dur:4.1f}s  {label}  ({os.path.basename(path)})")

        nv = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21"]
        cpu = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
        out_path = os.path.abspath(args.out or os.path.splitext(args.video)[0] + "_pip.mp4")
        base = cmd + ["-filter_complex", ";".join(fc), "-map", v, "-map", "0:a?"]
        tail = ["-c:a", "copy", "-t", f"{D:.3f}", "-movflags", "+faststart", out_path]
        print(f"rendering {len(items)} clip(s) onto {os.path.basename(args.video)} ({D / 60:.0f} min)...")
        r = subprocess.run(base + (nv if has_nvenc() else cpu) + tail, cwd=tmp)
        if r.returncode and has_nvenc():
            print("NVENC failed, retrying on the CPU (slower)...")
            r = subprocess.run(base + cpu + tail, cwd=tmp)
        if r.returncode:
            sys.exit("ffmpeg failed")
        print(f"done -> {out_path}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
