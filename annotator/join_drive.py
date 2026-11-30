import subprocess, sys, tempfile
from pathlib import Path

def codec(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return r.stdout.strip()

folder = Path(sys.argv[1]).resolve()
finals = sorted(folder.glob("drive_*.final.mp4"))
if not finals:
    sys.exit("no .final.mp4 files - run finalize.py first")
out = folder / f"{folder.name}_DriveBy.mp4"
tmp = Path(tempfile.mkdtemp(prefix="driveby_join_"))
parts = []
for f in finals:
    if codec(f) == "h264":
        parts.append(f)
        continue
    print(f"  converting {f.name} to H.264 first")
    fixed = tmp / f.name
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(f),
                    "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23", "-c:a", "copy", str(fixed)], check=True)
    parts.append(fixed)
lst = tmp / "list.txt"
lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
print(f"joining {len(parts)} chunks -> {out.name}")
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
print(f"done: {out} ({out.stat().st_size / 1e9:.1f} GB)")
