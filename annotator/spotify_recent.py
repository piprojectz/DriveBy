"""Pull recently played Spotify tracks for a drive folder.

    python spotify_recent.py FOLDER

First run asks for your Client ID and opens a browser to log in (PKCE, no
client secret). The login is saved to ~/.driveby_spotify.json, outside the repo.
Writes FOLDER/spotify_tracks.json with the songs played during the drive.

Spotify's played_at is approximately when the track finished playing;
est_start = played_at - duration, so it's off for skipped tracks.
Only the last 50 tracks are available, so run this the same day.
"""
import base64, glob, hashlib, json, os, secrets, sys, time, webbrowser
import urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

try:   # use the Windows certificate store (fixes CERTIFICATE_VERIFY_FAILED)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

REDIRECT = "http://127.0.0.1:8888/callback"
SCOPE = "user-read-recently-played"
TOKEN_URL = "https://accounts.spotify.com/api/token"
TOKEN_FILE = os.path.join(os.path.expanduser("~"), ".driveby_spotify.json")


def post_form(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def login(cid):
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)
    url = "https://accounts.spotify.com/authorize?" + urllib.parse.urlencode({
        "client_id": cid, "response_type": "code", "redirect_uri": REDIRECT, "scope": SCOPE,
        "code_challenge_method": "S256", "code_challenge": challenge, "state": state})
    got = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            got.update({k: v[0] for k, v in q.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"DriveBy: Spotify login done. You can close this tab.")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 8888), Handler)
    print("Opening browser for Spotify login. If it doesn't open, visit:\n" + url)
    webbrowser.open(url)
    while "code" not in got and "error" not in got:
        srv.handle_request()
    srv.server_close()
    if "error" in got or got.get("state") != state:
        sys.exit(f"Login failed: {got.get('error', 'state mismatch')}")
    return post_form(TOKEN_URL, {"grant_type": "authorization_code", "code": got["code"],
                                 "redirect_uri": REDIRECT, "client_id": cid, "code_verifier": verifier})


def get_token():
    saved = {}
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE) as fh:
            saved = json.load(fh)
    cid = saved.get("client_id") or os.environ.get("SPOTIFY_CLIENT_ID") or input("Spotify Client ID: ").strip()

    if saved.get("access_token") and saved.get("expires_at", 0) > time.time() + 60:
        return saved["access_token"]
    if saved.get("refresh_token"):
        try:
            tok = post_form(TOKEN_URL, {"grant_type": "refresh_token",
                                        "refresh_token": saved["refresh_token"], "client_id": cid})
        except urllib.error.HTTPError:
            tok = login(cid)
    else:
        tok = login(cid)

    saved = {"client_id": cid,
             "access_token": tok["access_token"],
             "refresh_token": tok.get("refresh_token", saved.get("refresh_token")),
             "expires_at": time.time() + tok.get("expires_in", 3600)}
    with open(TOKEN_FILE, "w") as fh:
        json.dump(saved, fh)
    return saved["access_token"]


def parse_utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def drive_window(folder):
    starts = []
    for meta in glob.glob(os.path.join(folder, "drive_*.json")):
        with open(meta) as fh:
            m = json.load(fh)
        if m.get("started_utc"):
            starts.append(datetime.fromisoformat(m["started_utc"]))
    if not starts:
        sys.exit(f"No drive_*.json files found in {folder}")
    return min(starts), max(starts) + timedelta(minutes=10)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    start, end = drive_window(folder)

    req = urllib.request.Request("https://api.spotify.com/v1/me/player/recently-played?limit=50",
                                 headers={"Authorization": f"Bearer {get_token()}"})
    with urllib.request.urlopen(req) as r:
        items = json.load(r).get("items", [])
    if not items:
        sys.exit("Spotify returned no recently played tracks.")

    tracks = []
    for it in items:
        played = parse_utc(it["played_at"])
        if not (start <= played <= end + timedelta(minutes=5)):
            continue
        t = it["track"]
        dur = t["duration_ms"] / 1000
        tracks.append({
            "played_at": it["played_at"],
            "est_start": (played - timedelta(seconds=dur)).isoformat().replace("+00:00", "Z"),
            "title": t["name"],
            "artists": [a["name"] for a in t["artists"]],
            "album": t["album"]["name"],
            "art_url": next((i["url"] for i in t["album"].get("images", []) if i.get("width") == 300),
                            (t["album"].get("images") or [{}])[0].get("url")),
            "duration_s": round(dur, 1),
            "uri": t["uri"],
        })
    tracks.sort(key=lambda x: x["played_at"])

    art_dir = os.path.join(folder, "spotify_art")
    os.makedirs(art_dir, exist_ok=True)
    for t in tracks:
        if not t.get("art_url"):
            continue
        name = t["art_url"].rstrip("/").split("/")[-1] + ".jpg"
        path = os.path.join(art_dir, name)
        if not os.path.exists(path):
            try:
                urllib.request.urlretrieve(t["art_url"], path)
            except OSError as e:
                print(f"  art download failed for {t['title']}: {e}")
                continue
        t["art_file"] = os.path.join("spotify_art", name)

    out = os.path.join(folder, "spotify_tracks.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(tracks, fh, indent=2, ensure_ascii=False)

    for t in tracks:
        local = parse_utc(t["est_start"]).astimezone().strftime("%H:%M:%S")
        print(f"{local}  {', '.join(t['artists'])} - {t['title']}")
    print(f"\n{len(tracks)} tracks during the drive -> {out}")

    oldest = min(parse_utc(it["played_at"]) for it in items)
    if oldest > start:
        print("Note: the 50-track limit was hit, so songs from the start of the drive may be missing.")


if __name__ == "__main__":
    main()
