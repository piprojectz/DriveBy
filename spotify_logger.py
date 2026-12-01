#!/usr/bin/env python3
"""DriveBy Spotify logger (runs on the Pi).

    python3 spotify_logger.py login    # one-time login, then a test pull
    python3 spotify_logger.py          # run forever (started with the desktop)

While record.py is recording, pulls Spotify's recently-played list every
POLL_MIN minutes (and once more when recording stops) and appends any new plays
to ~/Videos/DriveRaw/drive_YYYYMMDD_spotify.jsonl. Needs internet (phone
hotspot); with no connection it just tries again later.
"""
import base64, hashlib, json, os, secrets, subprocess, sys, time
import urllib.error, urllib.parse, urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

REDIRECT = "http://127.0.0.1:8888/callback"
SCOPE = "user-read-recently-played"
TOKEN_URL = "https://accounts.spotify.com/api/token"
TOKEN_FILE = os.path.expanduser("~/.driveby_spotify.json")
OUT_DIR = os.path.expanduser("~/Videos/DriveRaw")
POLL_MIN = 10


def post_form(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def load_saved():
    try:
        with open(TOKEN_FILE) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save(saved, tok):
    saved.update(access_token=tok["access_token"],
                 refresh_token=tok.get("refresh_token", saved.get("refresh_token")),
                 expires_at=time.time() + tok.get("expires_in", 3600))
    with open(TOKEN_FILE, "w") as fh:
        json.dump(saved, fh)
    os.chmod(TOKEN_FILE, 0o600)


def login():
    saved = load_saved()
    cid = saved.get("client_id") or input("Spotify Client ID: ").strip()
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
    print("Open this link in the browser on your PC:\n\n" + url + "\n")
    while "code" not in got and "error" not in got:
        srv.handle_request()
    srv.server_close()
    if "error" in got or got.get("state") != state:
        sys.exit(f"Login failed: {got.get('error', 'state mismatch')}")
    tok = post_form(TOKEN_URL, {"grant_type": "authorization_code", "code": got["code"],
                                "redirect_uri": REDIRECT, "client_id": cid, "code_verifier": verifier})
    saved["client_id"] = cid
    save(saved, tok)
    print("login saved")


def access_token(force=False):
    saved = load_saved()
    if not saved.get("refresh_token"):
        return None
    if not force and saved.get("expires_at", 0) > time.time() + 60:
        return saved["access_token"]
    tok = post_form(TOKEN_URL, {"grant_type": "refresh_token",
                                "refresh_token": saved["refresh_token"],
                                "client_id": saved["client_id"]})
    save(saved, tok)
    return tok["access_token"]


def fetch_recent():
    for attempt in (0, 1):
        tok = access_token(force=bool(attempt))
        if tok is None:
            raise RuntimeError("not logged in - run: python3 spotify_logger.py login")
        req = urllib.request.Request("https://api.spotify.com/v1/me/player/recently-played?limit=50",
                                     headers={"Authorization": f"Bearer {tok}"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r).get("items", [])
        except urllib.error.HTTPError as e:
            if e.code == 401 and attempt == 0:
                continue        # stale token (e.g. the clock jumped): refresh and retry
            raise


def poll():
    """Append plays not logged yet. Returns how many were new."""
    items = fetch_recent()
    os.makedirs(OUT_DIR, exist_ok=True)
    seen = set()
    for name in os.listdir(OUT_DIR):
        if name.endswith("_spotify.jsonl"):
            with open(os.path.join(OUT_DIR, name), encoding="utf-8") as fh:
                for line in fh:
                    try:
                        seen.add(json.loads(line)["played_at"])
                    except (ValueError, KeyError):
                        pass
    new = [it for it in items if it["played_at"] not in seen]
    new.sort(key=lambda it: it["played_at"])
    path = os.path.join(OUT_DIR, f"drive_{datetime.now():%Y%m%d}_spotify.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
        for it in new:
            t = it["track"]
            imgs = t["album"].get("images") or []
            art = next((i["url"] for i in imgs if i.get("width") == 300), imgs[0]["url"] if imgs else None)
            fh.write(json.dumps({"played_at": it["played_at"], "title": t["name"],
                                 "artists": [a["name"] for a in t["artists"]],
                                 "album": t["album"]["name"], "art_url": art,
                                 "duration_s": round(t["duration_ms"] / 1000, 1),
                                 "uri": t["uri"]}, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return len(new)


def recording():
    r = subprocess.run(["pgrep", "-f", "python3 -u /home/debo/record.py"], capture_output=True)
    return r.returncode == 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "login":
        login()
        print(f"test pull: {poll()} new play(s) logged")
        return
    last, was = None, False
    while True:
        now_rec = recording()
        due = now_rec and (last is None or time.monotonic() - last >= POLL_MIN * 60)
        if due or (was and not now_rec):
            try:
                n = poll()
                last = time.monotonic()
                print(f"{datetime.now():%H:%M:%S} logged {n} new play(s)", flush=True)
            except Exception as e:
                print(f"{datetime.now():%H:%M:%S} pull failed: {e}", flush=True)
                if now_rec:
                    last = time.monotonic() - (POLL_MIN - 1) * 60     # try again in a minute
        if not now_rec:
            last = None
        was = now_rec
        time.sleep(20)


if __name__ == "__main__":
    main()
