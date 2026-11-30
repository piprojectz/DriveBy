"""Merge debo's Spotify log into a drive's spotify_tracks.json.

    python merge_spotify.py D:\\DriveBy\\2026-11-28

Spotify's recently-played list only holds 50 songs, so on long drives the PC
pull (spotify_recent.py) misses the start. debo's logger keeps every play in
drive_YYYYMMDD_spotify.jsonl. This adds any of those plays that fall inside the
drive window (same rule as spotify_recent.py), downloads missing album art to
spotify_art\\, and rewrites spotify_tracks.json (old copy kept as .bak).
Safe to run more than once.
"""
import glob, json, os, shutil, sys, urllib.request
from datetime import datetime, timedelta, timezone

try:   # Windows certificate store, as in spotify_recent.py
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def drive_window(folder):
    starts = []
    for p in glob.glob(os.path.join(folder, "drive_*_*.json")):
        if p.endswith((".carry.json", "_spotify.json")):
            continue
        try:
            with open(p) as fh:
                starts.append(utc(json.load(fh)["started_utc"]))
        except (KeyError, ValueError, OSError):
            pass
    if not starts:
        sys.exit("no chunk .json files with started_utc found")
    return min(starts), max(starts) + timedelta(minutes=10)


def fetch_art(folder, url):
    name = url.rstrip("/").split("/")[-1] + ".jpg"
    rel = os.path.join("spotify_art", name)
    path = os.path.join(folder, rel)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                data = r.read()
            with open(path, "wb") as fh:
                fh.write(data)
        except Exception as e:
            print(f"  [warn] art download failed ({e})")
            return None
    return rel


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = os.path.abspath(sys.argv[1])
    start, end = drive_window(folder)

    out = os.path.join(folder, "spotify_tracks.json")
    tracks = []
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            tracks = json.load(fh)
    have = {t["played_at"] for t in tracks}

    logged = []
    for p in glob.glob(os.path.join(folder, "drive_*_spotify.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                try:
                    logged.append(json.loads(line))
                except ValueError:
                    pass

    added = []
    for r in logged:
        if r.get("played_at") in have:
            continue
        played = utc(r["played_at"])
        if not (start <= played <= end + timedelta(minutes=5)):
            continue
        t = dict(r)
        t["est_start"] = iso(played - timedelta(seconds=r.get("duration_s", 0)))
        if r.get("art_url"):
            t["art_file"] = fetch_art(folder, r["art_url"])
        tracks.append(t)
        have.add(r["played_at"])
        added.append(t)

    if not added:
        print(f"nothing to add ({len(tracks)} tracks already, {len(logged)} in debo's log)")
        return
    tracks.sort(key=lambda x: x["played_at"])
    if os.path.exists(out):
        shutil.copy(out, out + ".bak")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(tracks, fh, indent=2, ensure_ascii=False)
    for t in sorted(added, key=lambda x: x["est_start"]):
        local = utc(t["est_start"]).astimezone().strftime("%H:%M:%S")
        print(f"+ {local}  {', '.join(t.get('artists', []))} - {t.get('title')}")
    print(f"\nadded {len(added)} from debo's log -> {len(tracks)} tracks in {out}")


if __name__ == "__main__":
    main()
