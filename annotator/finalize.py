"""Add mic audio and a Spotify now-playing box to annotated chunks.

    python finalize.py FOLDER [--chunk drive_20261101_112118] [--mic-gain 1.0] [--highpass 80] [--denoise 10] [--force]

For each <chunk>.annotated.mp4 writes <chunk>.final.mp4:
  - audio: the matching window cut from audio/audio_*.wav (synced by timestamps,
    ~1 s accuracy), high-passed to cut road rumble, lightly denoised (afftdn),
    gain adjustable, peaks limited
  - bottom-right box with album art, title and artist while each song plays
    (from spotify_tracks.json, made by spotify_recent.py)
Uses NVENC if available, otherwise libx264. Skips chunks already finalized.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile
from datetime import datetime, timedelta
from PIL import ImageFont

SR, BYTES_PER_SEC = 48000, 48000 * 2   # arecord: 48 kHz mono S16_LE
FONT = r"C:\Windows\Fonts\arial.ttf"
FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
ART, PAD = 120, 14          # album art size and padding (px)
TEXT_W = 360                # room for title/artist text
TITLE_PX, ARTIST_PX = 26, 20


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def duration(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path])
    return float(r.stdout.strip())


def has_nvenc():
    return "h264_nvenc" in run(["ffmpeg", "-hide_banner", "-encoders"]).stdout


def audio_files(folder):
    out = []
    for p in glob.glob(os.path.join(folder, "audio", "audio_*.wav")):
        stamp = os.path.basename(p)[6:21]                      # YYYYmmdd_HHMMSS
        start = datetime.strptime(stamp, "%Y%m%d_%H%M%S")
        dur = max(0, os.path.getsize(p) - 44) / BYTES_PER_SEC
        out.append((start, dur, p))
    return sorted(out)


def load_songs(folder):
    path = os.path.join(folder, "spotify_tracks.json")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        tracks = json.load(fh)
    songs = []
    for t in tracks:
        s = datetime.fromisoformat(t["est_start"].replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
        e = datetime.fromisoformat(t["played_at"].replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
        songs.append((s, e, t))
    return songs


_FONTS = {}


def fit(text, font_path, px, max_w=TEXT_W - 2 * PAD):
    """Trim text with an ellipsis until it fits max_w pixels in the real font.
    Measures rendered width, so wide Cyrillic letters can't spill out of the box."""
    key = (font_path, px)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(font_path, px)
    f = _FONTS[key]
    text = " ".join(text.split())
    if f.getlength(text) <= max_w:
        return text
    while text and f.getlength(text.rstrip(" ,.-") + "…") > max_w:
        text = text[:-1]
    return text.rstrip(" ,.-") + "…"


def clock_base(folder):
    """(local start, monotonic start) of the drive's first chunk, or None.
    Only used when every chunk came from one recording session (monotonic
    always increasing); a Pi reboot mid-drive falls back to started_local."""
    metas = []
    for p in sorted(glob.glob(os.path.join(folder, "drive_*_*.json"))):
        if p.endswith((".carry.json", "_spotify.json")):
            continue
        try:
            with open(p) as fh:
                m = json.load(fh)
            metas.append((datetime.fromisoformat(m["started_local"]), m["started_monotonic"]))
        except (KeyError, ValueError, json.JSONDecodeError):
            return None
    if not metas:
        return None
    metas.sort()
    monos = [m for _, m in metas]
    if any(b <= a for a, b in zip(monos, monos[1:])):
        return None
    return metas[0]


def build(folder, chunk, args, nvenc, audios, songs, base=None):
    src = os.path.join(folder, chunk + ".annotated.mp4")
    out = os.path.join(folder, chunk + ".final.mp4")
    meta_path = os.path.join(folder, chunk + ".json")
    if os.path.exists(out) and not args.force:
        print(f"{chunk}: already finalized, skipped")
        return
    if not os.path.exists(meta_path):
        print(f"{chunk}: no {chunk}.json, skipped")
        return
    with open(meta_path) as fh:
        meta = json.load(fh)
    # started_local is whole seconds; place chunks on the Pi's monotonic clock
    # instead so neighbouring chunks never overlap (audio repeat) at the seam
    if base and "started_monotonic" in meta:
        start = base[0] + timedelta(seconds=meta["started_monotonic"] - base[1])
    else:
        start = datetime.fromisoformat(meta["started_local"])
    D = duration(src)
    end = start + timedelta(seconds=D)

    tmp = tempfile.mkdtemp(prefix="driveby_")
    try:
        shutil.copy(FONT, os.path.join(tmp, "font.ttf"))
        shutil.copy(FONT_BOLD, os.path.join(tmp, "fontb.ttf"))
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src]
        fc, n_in = [], 1

        # ---- audio: place each overlapping wav piece at its offset, then mix
        pieces = []
        for a_start, a_dur, p in audios:
            a_end = a_start + timedelta(seconds=a_dur)
            ov_s, ov_e = max(start, a_start), min(end, a_end)
            if (ov_e - ov_s).total_seconds() < 0.5:
                continue
            cmd += ["-ss", f"{(ov_s - a_start).total_seconds():.3f}",
                    "-t", f"{(ov_e - ov_s).total_seconds():.3f}", "-i", p]
            delay = int((ov_s - start).total_seconds() * 1000)
            fc.append(f"[{n_in}:a]adelay={delay}|{delay}[p{len(pieces)}]")
            pieces.append(f"[p{len(pieces)}]")
            n_in += 1
        if pieces:
            mix = "".join(pieces) + (f"amix=inputs={len(pieces)}:normalize=0," if len(pieces) > 1 else "anull,")
            # gentle cleanup: cut rumble, light FFT denoise, then limit peaks
            denoise = f"afftdn=nr={args.denoise}:nf=-30," if args.denoise > 0 else ""
            fc.append(f"{mix}highpass=f={args.highpass},{denoise}volume={args.mic_gain},"
                      f"alimiter=limit=0.89,apad,atrim=0:{D:.3f},aresample={SR}[aout]")
        else:
            fc.append(f"anullsrc=r={SR}:cl=mono,atrim=0:{D:.3f}[aout]")

        # ---- now playing box
        v = "[0:v]"
        shown = 0
        for i, (s, e, t) in enumerate(songs):
            t0 = max(0.0, (s - start).total_seconds())
            t1 = min(D, (e - start).total_seconds())
            if t1 - t0 < 1 or not t.get("art_file"):
                continue
            art = os.path.join(folder, t["art_file"])
            if not os.path.exists(art):
                continue
            with open(os.path.join(tmp, f"t{i}.txt"), "w", encoding="utf-8") as fh:
                fh.write(fit(t["title"], FONT_BOLD, TITLE_PX))
            with open(os.path.join(tmp, f"a{i}.txt"), "w", encoding="utf-8") as fh:
                fh.write(fit(", ".join(t["artists"]), FONT, ARTIST_PX))
            cmd += ["-loop", "1", "-t", f"{D:.3f}", "-i", art]
            en = f"enable='between(t,{t0:.2f},{t1:.2f})'"
            fc.append(f"[{n_in}:v]scale={ART}:{ART}[art{i}]")
            fc.append(
                f"{v}drawbox=x=iw-{ART + 2 * PAD + TEXT_W}:y=ih-{ART + 2 * PAD}:w={ART + PAD + TEXT_W}:h={ART + PAD}"
                f":color=black@0.55:t=fill:{en}[b{i}];"
                f"[b{i}][art{i}]overlay=x=W-{ART + 2 * PAD}:y=H-{ART + PAD + PAD // 2}:{en},"
                f"drawtext=fontfile=fontb.ttf:textfile=t{i}.txt:fontsize={TITLE_PX}:fontcolor=white"
                f":x=W-{ART + 3 * PAD}-text_w:y=H-{ART + PAD // 2}:{en},"
                f"drawtext=fontfile=font.ttf:textfile=a{i}.txt:fontsize={ARTIST_PX}:fontcolor=white@0.85"
                f":x=W-{ART + 3 * PAD}-text_w:y=H-{ART // 2 + PAD}:{en}[v{i}]")
            v = f"[v{i}]"
            n_in += 1
            shown += 1

        vcodec = (["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23"] if nvenc
                  else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
        # always re-encode so every chunk is H.264 and the chunks join losslessly
        vmap = v if shown else "0:v"
        cmd += ["-filter_complex", ";".join(fc), "-map", vmap, "-map", "[aout]"] + vcodec
        cmd += ["-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out]

        r = run(cmd, cwd=tmp)
        if r.returncode != 0:
            print(f"{chunk}: ffmpeg failed\n{r.stderr[-1500:]}")
            if os.path.exists(out):
                os.remove(out)
            return
        print(f"{chunk}: done ({len(pieces)} audio piece(s), {shown} song(s))")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--chunk", help="only this chunk, e.g. drive_20261101_112118")
    ap.add_argument("--mic-gain", type=float, default=1.0)
    ap.add_argument("--highpass", type=int, default=80)
    ap.add_argument("--denoise", type=float, default=10,
                    help="afftdn noise reduction in dB (0 = off)")
    ap.add_argument("--force", action="store_true", help="redo chunks already finalized")
    args = ap.parse_args()
    args.folder = os.path.abspath(args.folder)

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    nvenc = has_nvenc()
    print("encoder:", "h264_nvenc" if nvenc else "libx264")
    audios, songs = audio_files(args.folder), load_songs(args.folder)
    print(f"{len(audios)} audio files, {len(songs)} songs")

    chunks = sorted(os.path.basename(p)[: -len(".annotated.mp4")]
                    for p in glob.glob(os.path.join(args.folder, "*.annotated.mp4")))
    if args.chunk:
        chunks = [c for c in chunks if c == args.chunk]
    base = clock_base(args.folder)
    print("chunk timing:", "Pi monotonic clock" if base else "started_local (whole seconds)")
    for c in chunks:
        build(args.folder, c, args, nvenc, audios, songs, base)


if __name__ == "__main__":
    main()
