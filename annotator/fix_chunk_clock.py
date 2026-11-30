"""Fix chunks recorded while the Pi's clock was wrong, using the GPS time.

    python fix_chunk_clock.py DRIVE_FOLDER            # report only
    python fix_chunk_clock.py DRIVE_FOLDER --apply    # fix

For each chunk, compares the GPS UTC time with what the Pi's clock said.
If they differ by more than 5 s it corrects started_local / started_utc in the
chunk's .json, and renames audio files recorded on the same wrong clock so they
still line up with the video. Video/GPS file names are left alone.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path


def gps_offset(meta, gps_path):
    """Seconds to ADD to the Pi's clock to get true time (median over the fixes)."""
    start_utc = datetime.fromisoformat(meta["started_utc"])
    t0 = meta["started_monotonic"]
    diffs = []
    with open(gps_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not r.get("utc") or "t_mono" not in r:
                continue
            true = datetime.fromisoformat(r["utc"].replace("Z", "+00:00"))
            pi = start_utc + timedelta(seconds=r["t_mono"] - t0)
            diffs.append((true - pi).total_seconds())
    if not diffs:
        return None
    diffs.sort()
    return diffs[len(diffs) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    folder = Path(a.folder)
    audio_dir = folder / "audio"
    audio = sorted(audio_dir.glob("audio_*.wav")) if audio_dir.exists() else []

    changed = 0
    for mp in sorted(folder.glob("drive_*.json")):
        stem = mp.stem
        gps = folder / f"{stem}.gps.jsonl"
        if not gps.exists():
            continue
        meta = json.loads(mp.read_text())
        off = gps_offset(meta, gps)
        if off is None:
            print(f"{stem}: no GPS time, skipped")
            continue
        if abs(off) <= 5:
            continue
        old_local = datetime.fromisoformat(meta["started_local"])
        new_local = old_local + timedelta(seconds=off)
        print(f"{stem}: clock was off by {off / 60:+.1f} min -> real start {new_local:%H:%M:%S}")

        # audio files that started on the same wrong clock, during this chunk
        moves = []
        for w in audio:
            ws = datetime.strptime(w.stem[6:21], "%Y%m%d_%H%M%S")
            if old_local - timedelta(seconds=10) <= ws <= old_local + timedelta(minutes=10):
                nw = w.with_name(f"audio_{(ws + timedelta(seconds=off)):%Y%m%d_%H%M%S}.wav")
                moves.append((w, nw))
                print(f"    audio {w.name} -> {nw.name}")

        if a.apply:
            meta.setdefault("clock_fix_s", round(off, 1))
            meta["started_local"] = new_local.isoformat(timespec="seconds")
            meta["started_utc"] = (datetime.fromisoformat(meta["started_utc"])
                                   + timedelta(seconds=off)).isoformat(timespec="seconds")
            mp.write_text(json.dumps(meta, indent=2))
            for w, nw in moves:
                w.rename(nw)
            changed += 1

    if not a.apply:
        print("\nreport only - run again with --apply to fix")
    else:
        print(f"\nfixed {changed} chunk(s)")


if __name__ == "__main__":
    main()

