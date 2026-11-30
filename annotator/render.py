#!/usr/bin/env python3
"""
DriveBy render — video + detection sidecar (+ optional GPS sidecar) -> annotated MP4.

All filtering happens HERE, not at detect time, so you can change your mind
without re-running the GPU pass.

Single chunk:
    python render.py VIDEO [--conf 0.4] [--min-frames 30] [--classes vehicles]

Whole drive, leaderboard carries across chunks:
    python render.py --drive D:\\DriveRaw

GPS overlays turn on automatically if VIDEO.gps.jsonl exists beside the video:
    bottom left    GTA-style circular minimap on real OpenStreetMap streets:
                   heading-up, glowing route, north badge, speed + distance
    (skipped automatically if the GPS fix never moved)

    --no-map            turn the minimap off
    --map-size 0.15     minimap diameter as a fraction of video width
    --map-zoom 300      metres from car to map edge (bigger = zoomed out)
    --car-icon X.png    your own top-down marker art (nose up); placeholder otherwise
    --offline-map       use only cached map tiles (cache: ~/.driveby_tiles)
    --map-car-y 0.62    car position top-to-bottom; higher value = more
                        road ahead visible
    --map-tilt 0.45     GTA-style tilt: 0 = flat top-down, up to 0.8; higher
                        squeezes more road ahead into the top of the map
    --drift 1.0         drift exaggeration, 0 = none
    --drift-lag 0.06    how fast the car catches up, smaller = floatier
    --units mph         mph or kmh

Note: a vehicle in frame across a chunk boundary is counted twice — track IDs
do not survive between files. At 10-minute chunks this is a handful per drive.
"""

import argparse
import json
import math
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timedelta

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- appearance
BOX_COLOR      = (184, 162, 23)
BAR_COLOR      = (111, 66, 193)
LABEL_COLOR    = (232, 62, 140)
LB_TEXT_COLOR  = (255, 255, 255)
LB_WIDTH       = 260
LB_ROW_H       = 30
LB_MARGIN      = 12

MAP_BG         = (18, 18, 22)
MAP_EDGE       = (90, 90, 100)
TRACK_PAST     = (111, 66, 193)
TRACK_AHEAD    = (120, 120, 135)
CAR_BODY       = (232, 62, 140)
CAR_TRIM       = (255, 255, 255)
OVER_BG        = (18, 18, 22)
OVER_TRACK     = (90, 90, 105)
OVER_DONE      = (111, 66, 193)
OVER_DOT       = (232, 62, 140)
SPEED_COLOR    = (255, 255, 255)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

RU = {
    0: "человек", 1: "велосипед", 2: "машина", 3: "мотоцикл", 4: "самолет",
    5: "автобус", 6: "поезд", 7: "грузовик", 8: "лодка", 9: "светофор",
    10: "гидрант", 11: "знак стоп", 12: "паркомат", 13: "скамейка",
    14: "птица", 15: "кот", 16: "собака", 17: "лошадь", 18: "овца",
    19: "корова", 20: "слон", 21: "медведь", 22: "зебра", 23: "жираф",
    24: "рюкзак", 25: "зонт", 26: "сумка", 28: "чемодан", 32: "мяч",
    56: "стул", 57: "диван", 58: "растение", 60: "стол", 62: "телевизор",
    63: "ноутбук", 67: "телефон", 73: "книга", 74: "часы",
}

CLASS_GROUPS = {
    "vehicles": [1, 2, 3, 5, 6, 7],
    "road":     [0, 1, 2, 3, 5, 6, 7, 9, 11],
    "animals":  [14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
}

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v"}


# ------------------------------------------------------------------ helpers

def find_font(size):
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def find_jsonl(video: Path, explicit=None):
    if explicit:
        p = Path(explicit)
        if not p.exists():
            sys.exit(f"jsonl not found: {p}")
        return p
    for suffix in (".bytetrack.jsonl", ".botsort.jsonl", ".jsonl"):
        p = video.with_name(video.stem + suffix)
        if p.exists():
            return p
    return None


def load(jsonl: Path):
    header = {}
    by_frame = defaultdict(list)
    track_len = defaultdict(int)
    with open(jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") == "header":
                header = rec
                continue
            by_frame[rec["f"]].append(rec)
            track_len[(rec["c"], rec["id"])] += 1
    return header, by_frame, track_len


def parse_classes(arg, names):
    if not arg:
        return None
    if arg in CLASS_GROUPS:
        return set(CLASS_GROUPS[arg])
    out = set()
    for tok in arg.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.isdigit():
            out.add(int(tok))
        else:
            hit = [int(k) for k, v in names.items() if v.lower() == tok.lower()]
            if not hit:
                sys.exit(f"unknown class: {tok}")
            out.update(hit)
    return out


# ---------------------------------------------------------------------- GPS

class Track:
    """GPS fixes with per-frame interpolation and local metre projection.

    Reads record.py's .gps.jsonl (t_mono / lat / lon / speed_mps / track_deg).
    Times are made relative to the chunk start using started_monotonic from the
    chunk's .json metadata, so t=0 is the first video frame.
    Also accepts the older t / speed / heading keys.
    """

    def __init__(self, path: Path, t0=None):
        self.t, self.lat, self.lon, self.spd, self.hdg = [], [], [], [], []
        self.alt = []
        last_hdg = 0.0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue            # partial last line from a power cut
                if r.get("type") == "header" or r.get("lat") is None:
                    continue
                if "t_mono" in r:
                    if t0 is None:
                        t0 = r["t_mono"]
                    t = r["t_mono"] - t0
                else:
                    t = r["t"]
                if self.t and t <= self.t[-1]:
                    continue
                spd = r.get("speed_mps", r.get("speed")) or 0.0
                hdg = r.get("track_deg", r.get("heading"))
                # receivers report no/garbage heading when parked: hold the last one
                if hdg is None or spd < 1.0:
                    hdg = last_hdg
                last_hdg = hdg
                self.t.append(t)
                self.lat.append(r["lat"])
                self.lon.append(r["lon"])
                self.spd.append(spd)
                self.hdg.append(hdg)
                self.alt.append(r.get("alt_m", r.get("alt")))

        if len(self.t) < 2:
            raise ValueError("need at least 2 GPS fixes")

        self.lat_a = np.array(self.lat)
        self.lon_a = np.array(self.lon)
        self.lat0 = float(np.mean(self.lat_a))
        self.m_lat = 111_320.0
        self.m_lon = 111_320.0 * math.cos(math.radians(self.lat0))
        self.x = (self.lon_a - self.lon_a[0]) * self.m_lon     # east, metres
        self.y = (self.lat_a - self.lat_a[0]) * self.m_lat     # north, metres
        alt = np.array([np.nan if a is None else a for a in self.alt], dtype=float)
        self.alt_a = alt if np.isfinite(alt).any() else None

    @property
    def duration(self):
        return self.t[-1]

    @property
    def moved_m(self):
        return float(np.hypot(self.x.max() - self.x.min(), self.y.max() - self.y.min()))

    def alt_at(self, sec):
        """Interpolated altitude in metres, or None."""
        if self.alt_a is None:
            return None
        ok = np.isfinite(self.alt_a)
        return float(np.interp(sec, np.array(self.t)[ok], self.alt_a[ok]))

    def at(self, sec):
        """Interpolated (x, y, speed, heading, index) at time `sec`."""
        i = bisect_left(self.t, sec)
        if i <= 0:
            return self.x[0], self.y[0], self.spd[0], self.hdg[0], 0
        if i >= len(self.t):
            n = len(self.t) - 1
            return self.x[n], self.y[n], self.spd[n], self.hdg[n], n
        t0, t1 = self.t[i - 1], self.t[i]
        f = 0.0 if t1 == t0 else (sec - t0) / (t1 - t0)
        x = self.x[i - 1] + (self.x[i] - self.x[i - 1]) * f
        y = self.y[i - 1] + (self.y[i] - self.y[i - 1]) * f
        s = self.spd[i - 1] + (self.spd[i] - self.spd[i - 1]) * f
        h0, h1 = self.hdg[i - 1], self.hdg[i]
        d = ((h1 - h0 + 180) % 360) - 180
        h = (h0 + d * f) % 360
        return x, y, s, h, i


def _read_fixes(path: Path):
    """(lat, lon) list from a .gps.jsonl, skipping headers and broken lines."""
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("lat") is not None and r.get("lon") is not None:
                    out.append((r["lat"], r["lon"]))
    except OSError:
        pass
    return out


def neighbour_fixes(video: Path, track, n=180):
    """Last n fixes of the previous chunk and first n of the next one (~3 min
    each at 1 Hz), kept only if they join up with this chunk (< 1 km apart)."""
    gps = sorted(video.parent.glob("drive_*.gps.jsonl"))
    names = [g.name[: -len(".gps.jsonl")] for g in gps]
    if video.stem not in names:
        return [], []
    i = names.index(video.stem)

    def near(p, lat, lon):
        dy = (p[0] - lat) * 111_320.0
        dx = (p[1] - lon) * 111_320.0 * math.cos(math.radians(lat))
        return math.hypot(dx, dy) < 1000.0

    before = _read_fixes(gps[i - 1])[-n:] if i > 0 else []
    after = _read_fixes(gps[i + 1])[:n] if i + 1 < len(gps) else []
    if before and not near(before[-1], track.lat[0], track.lon[0]):
        before = []
    if after and not near(after[0], track.lat[-1], track.lon[-1]):
        after = []
    return before, after


def chunk_t0(video: Path):
    """started_monotonic from the chunk's .json, or None."""
    meta = video.with_name(video.stem + ".json")
    if meta.exists():
        try:
            return json.loads(meta.read_text()).get("started_monotonic")
        except ValueError:
            pass
    return None


# ------------------------------------------------------------------ minimap
#
# GTA-style HUD: real OpenStreetMap streets (downloaded once, cached on disk,
# darkened), heading-up, glowing dotted route, orbiting north badge, and a
# speed + distance plate. The car marker is a placeholder until you supply
# your own art with --car-icon.

import os
import time
import urllib.request
from PIL import ImageEnhance, ImageFilter

try:   # Windows certificate store (same fix as spotify_recent.py)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

TILE = 256
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
TILE_UA = "DriveBy-dashcam/1.0 (personal hobby project; low volume, cached)"
TILE_DIR = Path(os.path.expanduser("~")) / ".driveby_tiles"

ROUTE_GLOW  = (170, 70, 255)
ROUTE_CORE  = (150, 60, 235)
ROUTE_DONE  = (60, 230, 120)
DOT_COLOR   = (255, 255, 255)
BEZEL_DARK  = (12, 12, 14)
BEZEL_LIGHT = (70, 70, 78)
PLATE_BG    = (10, 10, 12)

ITALIC_FONTS = [
    r"C:\Windows\Fonts\arialbi.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
]


def find_italic(size):
    for p in ITALIC_FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return find_font(size)


def merc(lat, lon, z):
    """lat/lon -> global Web Mercator pixel coords at zoom z."""
    n = TILE * (2 ** z)
    x = (lon + 180.0) / 360.0 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


class Tiles:
    """Disk + memory cache of darkened OSM tiles."""

    def __init__(self, z, url, offline):
        self.z, self.url, self.offline = z, url, offline
        self.mem = {}
        self.failed = 0
        self.fetched = 0

    def _path(self, x, y):
        return TILE_DIR / str(self.z) / str(x) / f"{y}.png"

    def ensure(self, x, y):
        """Download a tile to disk if missing. Returns True if available."""
        p = self._path(x, y)
        if p.exists():
            return True
        if self.offline or self.failed > 5:
            return False
        try:
            req = urllib.request.Request(self.url.format(z=self.z, x=x, y=y),
                                         headers={"User-Agent": TILE_UA})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = r.read()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            self.fetched += 1
            time.sleep(0.05)
            return True
        except Exception as e:
            self.failed += 1
            if self.failed == 1:
                print(f"  [warn] map tile download failed ({e}); using plain background")
            return False

    def get(self, x, y):
        key = (x, y)
        if key not in self.mem:
            p = self._path(x, y)
            im = None
            if p.exists():
                try:
                    im = Image.open(p).convert("RGB")
                    im = ImageEnhance.Color(im).enhance(0.55)
                    im = ImageEnhance.Brightness(im).enhance(0.42)
                    im = ImageEnhance.Contrast(im).enhance(1.25)
                except Exception:
                    im = None
            if im is None:
                im = Image.new("RGB", (TILE, TILE), MAP_BG)
            self.mem[key] = im
            if len(self.mem) > 400:
                self.mem.pop(next(iter(self.mem)))
        return self.mem[key]

    def crop(self, gx, gy, half):
        """Square region of the stitched map centred on global pixel (gx, gy)."""
        side = 2 * half
        out = Image.new("RGB", (side, side), MAP_BG)
        x0, y0 = int(gx) - half, int(gy) - half
        for ty in range(y0 // TILE, (y0 + side) // TILE + 1):
            for tx in range(x0 // TILE, (x0 + side) // TILE + 1):
                out.paste(self.get(tx, ty), (tx * TILE - x0, ty * TILE - y0))
        return out, x0, y0


class MiniMap:
    """Everything that is fixed for one chunk, plus the per-frame draw."""

    def __init__(self, track, size, args, dist_offset_m=0.0, before=(), after=()):
        self.track, self.args, self.size = track, args, size
        # (lat, lon) fixes from the neighbouring chunks: drawn as route only,
        # so the line runs on across seams instead of stopping at the chunk edge
        self.nb = len(before)
        self.ss = 2
        self.S = size * self.ss                       # circle diameter, supersampled
        self.dist_offset = dist_offset_m
        lat0 = track.lat0
        S2 = self.S / 2
        # pick the tile zoom so ~1 tile pixel per output pixel at the requested range
        mpp_want = max(40.0, args.map_zoom) / S2
        z = math.log2(156543.03 * math.cos(math.radians(lat0)) / mpp_want)
        self.z = int(min(18, max(12, round(z))))
        self.mpp = 156543.03 * math.cos(math.radians(lat0)) / (2 ** self.z)
        self.zoom_px = max(40.0, args.map_zoom) / self.mpp   # tile px from car to edge
        self.k = S2 / self.zoom_px                            # tile px -> output px

        # tilt: projective squeeze of the map ahead of the car. gain = how much
        # more road fits between the car and the top edge than when flat.
        self.tilt = min(max(getattr(args, "map_tilt", 0.0), 0.0), 0.8)
        self.gain = 1.0 / (1.0 - self.tilt)
        cy = min(max(args.map_car_y, 0.15), 0.85)
        reach = max(self.gain * math.hypot(1.0, 2 * cy), math.hypot(1.0, 2 * (1 - cy)))
        self.half = int(self.zoom_px * reach * 1.05) + 4      # tile px the warp can see
        self.margin = int(self.zoom_px * 0.6) + 8             # slack before re-cropping
        self._crop = None

        lats = [a for a, _ in before] + list(track.lat) + [a for a, _ in after]
        lons = [b for _, b in before] + list(track.lon) + [b for _, b in after]
        self.gx, self.gy = zip(*(merc(a, b, self.z) for a, b in zip(lats, lons)))
        self.gx, self.gy = np.array(self.gx), np.array(self.gy)

        # cumulative distance, ignoring parked GPS jitter
        seg = np.hypot(np.diff(track.x), np.diff(track.y))
        moving = np.array(track.spd[1:]) > 1.0
        self.cum = np.concatenate([[0.0], np.cumsum(np.where(moving, seg, 0.0))])

        self.tiles = Tiles(self.z, args.tile_url, args.offline_map)
        self._prefetch()

        self.f_speed = find_italic(int(S2 * 0.36))
        self.f_unit = find_italic(int(S2 * 0.16))
        self.f_dist = find_italic(int(S2 * 0.15))
        self.f_n = find_font(int(S2 * 0.13))
        self.f_attr = find_font(max(9, int(S2 * 0.055)))

    @property
    def end_distance(self):
        return self.dist_offset + float(self.cum[-1])

    def _prefetch(self):
        half = self.half + self.margin
        need = set()
        for gx, gy in zip(self.gx[::3], self.gy[::3]):
            for ty in range(int(gy - half) // TILE, int(gy + half) // TILE + 1):
                for tx in range(int(gx - half) // TILE, int(gx + half) // TILE + 1):
                    need.add((tx, ty))
        have = sum(self.tiles.ensure(x, y) for x, y in sorted(need))
        self.have = have
        print(f"  map: zoom {self.z}, {have}/{len(need)} tiles "
              f"({self.tiles.fetched} downloaded)")

    def _dist_at(self, sec):
        return self.dist_offset + float(np.interp(sec, self.track.t, self.cum))

    def draw(self, img, pos, sec, visual_hdg, true_hdg):
        a, S, ss = self.args, self.S, self.ss
        S2 = S / 2
        pad = int(S * 0.06)                     # room for the north badge
        plate_h = int(S * 0.30)
        W, H = S + 2 * pad, S + pad + plate_h
        ccx, ccy = W / 2, pad + S2               # circle centre
        car_x, car_y = ccx, pad + S * min(max(a.map_car_y, 0.15), 0.85)

        t = self.track
        x0m, y0m, speed, _, idx = t.at(sec)
        i0 = max(0, min(len(t.t) - 2, idx - 1))
        f = 0.0
        if 0 < idx < len(t.t):
            span = t.t[idx] - t.t[idx - 1]
            f = 0.0 if span == 0 else (sec - t.t[idx - 1]) / span
            i0 = idx - 1
        g0 = i0 + self.nb                      # index into gx/gy (neighbours included)
        gx = self.gx[g0] + (self.gx[g0 + 1] - self.gx[g0]) * f
        gy = self.gy[g0] + (self.gy[g0 + 1] - self.gy[g0]) * f

        # ---- map: crop around the car (reused until the car nears its edge),
        # rotate heading-up, scale, tilt - all in one perspective warp
        cr = self._crop
        if cr is None or abs(gx - cr[3]) > self.margin or abs(gy - cr[4]) > self.margin:
            base, bx0, by0 = self.tiles.crop(gx, gy, self.half + self.margin)
            cr = self._crop = (np.asarray(base), bx0, by0, gx, gy)
        base, bx0, by0 = cr[0], cr[1], cr[2]
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dcx, dcy = car_x - pad, car_y - pad
        src_c = (float(gx - bx0), float(gy - by0))
        M = cv2.getRotationMatrix2D(src_c, visual_hdg, self.k)
        M[0, 2] += dcx - src_c[0]
        M[1, 2] += dcy - src_c[1]
        # flat -> tilted: x' = dcx + u/w, y' = dcy - v/w, w = 1 + c*v (v = metres ahead)
        c = (self.gain - 1.0) / (self.gain * max(dcy, 1.0))
        Hp = np.array([[1.0, -dcx * c, dcx * c * dcy],
                       [0.0, 1.0 - dcy * c, c * dcy * dcy],
                       [0.0, -c, 1.0 + c * dcy]])
        T = Hp @ np.vstack([M, [0.0, 0.0, 1.0]])
        warped = cv2.warpPerspective(base, T, (S, S), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=MAP_BG)
        disc = Image.fromarray(warped).convert("RGBA")

        # ---- route
        ang = math.radians(visual_hdg)
        ca, sa = math.cos(ang), math.sin(ang)

        def P(i):
            dx = (self.gx[i] - gx) * self.k
            dy = (self.gy[i] - gy) * self.k
            fx, fy = dcx + dx * ca + dy * sa, dcy - dx * sa + dy * ca
            v = dcy - fy
            w = 1.0 + c * v
            if w < 0.15:                      # far behind the tilted view
                return None
            return (dcx + (fx - dcx) / w, dcy - v / w)

        near = np.nonzero(np.hypot(self.gx - gx, self.gy - gy) < self.half * 1.1)[0]
        past = [q for q in (P(i) for i in near if i <= g0) if q] + [(dcx, dcy)]
        ahead = [(dcx, dcy)] + [q for q in (P(i) for i in near if i > g0) if q]
        glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        if len(ahead) > 1:
            gd.line(ahead, fill=(*ROUTE_GLOW, 200), width=int(S * 0.075), joint="curve")
        glow = glow.resize((S // 2, S // 2), Image.BILINEAR)
        glow = glow.filter(ImageFilter.GaussianBlur(S * 0.01)).resize((S, S), Image.BILINEAR)
        disc.alpha_composite(glow)
        dd = ImageDraw.Draw(disc)
        if len(past) > 1:
            dd.line(past, fill=(10, 40, 20, 200), width=int(S * 0.055), joint="curve")
            dd.line(past, fill=(*ROUTE_DONE, 240), width=int(S * 0.038), joint="curve")
        if len(ahead) > 1:
            dd.line(ahead, fill=(*ROUTE_CORE, 255), width=int(S * 0.045), joint="curve")
            # white dots every few output px along the route ahead
            step, carry_d, r = S * 0.07, S * 0.035, S * 0.009
            for (xa, ya), (xb, yb) in zip(ahead, ahead[1:]):
                seg = math.hypot(xb - xa, yb - ya)
                d = step - carry_d
                while d <= seg:
                    q = d / seg
                    px, py = xa + (xb - xa) * q, ya + (yb - ya) * q
                    dd.ellipse((px - r, py - r, px + r, py + r), fill=(*DOT_COLOR, 235))
                    d += step
                carry_d = (carry_d + seg) % step

        # ---- marker (placeholder until --car-icon)
        drift = getattr(self, "slide", None)
        if drift is None:
            drift = ((true_hdg - visual_hdg + 180) % 360) - 180
            drift = max(-60.0, min(60.0, drift * a.drift))
        msize = int(S * a.marker_size)
        sprite = get_marker(
            a, msize, sec=sec, braking=(self.track.at(max(0.0, sec - 0.7))[2] - speed) > 1.2
        ).rotate(round(-drift), resample=Image.BILINEAR, expand=True)
        disc.alpha_composite(sprite, (int(dcx - sprite.width / 2), int(dcy - sprite.height / 2)))

        # ---- clip to circle, inner shadow, bezel (static layers cached once)
        if not hasattr(self, "_mask"):
            self._mask = Image.new("L", (S, S), 0)
            ImageDraw.Draw(self._mask).ellipse((0, 0, S - 1, S - 1), fill=255)
            shade = Image.new("L", (S, S), 0)
            ImageDraw.Draw(shade).ellipse((0, 0, S - 1, S - 1), outline=170, width=int(S * 0.05))
            shade = shade.filter(ImageFilter.GaussianBlur(S * 0.03))
            self._shade = Image.merge("RGBA", [Image.new("L", (S, S), 0)] * 3 + [shade])
            sh = Image.new("L", (W, H), 0)
            ImageDraw.Draw(sh).ellipse((pad, pad + S * 0.03, pad + S, pad + S * 1.03), fill=150)
            sh = sh.filter(ImageFilter.GaussianBlur(S * 0.03))
            self._drop = Image.merge("RGBA", [Image.new("L", (W, H), 0)] * 3 + [sh])
        disc.alpha_composite(self._shade)
        disc.putalpha(Image.composite(disc.getchannel("A"), self._mask, self._mask))
        canvas.alpha_composite(self._drop)
        canvas.alpha_composite(disc, (pad, pad))
        cd = ImageDraw.Draw(canvas)
        bw = int(S * 0.045)
        cd.ellipse((pad, pad, pad + S, pad + S), outline=(*BEZEL_DARK, 255), width=bw)
        cd.ellipse((pad + bw * 0.45, pad + bw * 0.45, pad + S - bw * 0.45, pad + S - bw * 0.45),
                   outline=(*BEZEL_LIGHT, 255), width=max(2, bw // 5))

        # ---- north badge orbiting the bezel
        na = math.radians(-visual_hdg)
        nr = S2 - bw * 0.5
        nx, ny = ccx + nr * math.sin(na), ccy - nr * math.cos(na)
        br = S * 0.07
        cd.ellipse((nx - br, ny - br, nx + br, ny + br), fill=(*BEZEL_DARK, 255),
                   outline=(*BEZEL_LIGHT, 255), width=max(2, bw // 5))
        bb = cd.textbbox((0, 0), "N", font=self.f_n)
        cd.text((nx - (bb[0] + bb[2]) / 2, ny - (bb[1] + bb[3]) / 2), "N",
                font=self.f_n, fill=(255, 255, 255, 255))

        # ---- speed + distance plate, overlapping the bottom of the bezel
        if a.units == "mph":
            spd_txt, unit_txt = f"{speed * 2.236936:.0f}", "mph"
            dist_txt = f"{self._dist_at(sec) / 1609.344:.1f} mi"
        else:
            spd_txt, unit_txt = f"{speed * 3.6:.0f}", "km/h"
            dist_txt = f"{self._dist_at(sec) / 1000:.1f} km"
        b1 = cd.textbbox((0, 0), spd_txt, font=self.f_speed)
        b2 = cd.textbbox((0, 0), unit_txt, font=self.f_unit)
        b3 = cd.textbbox((0, 0), dist_txt, font=self.f_dist)
        gap = S * 0.025
        row1 = (b1[2] - b1[0]) + gap + (b2[2] - b2[0])
        pw = max(row1, b3[2] - b3[0]) + S * 0.16
        top = pad + S * 0.86
        ph = (b1[3] - b1[1]) + (b3[3] - b3[1]) + S * 0.09
        c = S * 0.05                                  # cut corner size
        l, r_ = ccx - pw / 2, ccx + pw / 2
        cd.polygon([(l + c, top), (r_ - c, top), (r_, top + c), (r_, top + ph - c),
                    (r_ - c, top + ph), (l + c, top + ph), (l, top + ph - c), (l, top + c)],
                   fill=(*PLATE_BG, 235), outline=(*BEZEL_LIGHT, 255), width=max(2, bw // 5))
        x = ccx - row1 / 2
        y1 = top + S * 0.03
        cd.text((x - b1[0], y1 - b1[1]), spd_txt, font=self.f_speed, fill=(255, 255, 255, 255))
        cd.text((x + (b1[2] - b1[0]) + gap - b2[0], y1 + (b1[3] - b1[1]) - (b2[3] - b2[1]) - b2[1]),
                unit_txt, font=self.f_unit, fill=(255, 255, 255, 255))
        y2 = y1 + (b1[3] - b1[1]) + S * 0.025
        cd.text((ccx - (b3[2] - b3[0]) / 2 - b3[0], y2 - b3[1]), dist_txt,
                font=self.f_dist, fill=(225, 225, 230, 255))

        # OSM attribution (required by the tile licence)
        if self.have:
            at = "© OpenStreetMap"
            ab = cd.textbbox((0, 0), at, font=self.f_attr)
            cd.text((ccx - (ab[2] - ab[0]) / 2, H - (ab[3] - ab[1]) - 4), at,
                    font=self.f_attr, fill=(200, 200, 205, 200))

        hud = canvas.resize((W // ss, H // ss), Image.LANCZOS)
        img.paste(hud, (pos[0], pos[1]), hud)

    @property
    def out_size(self):
        pad = int(self.S * 0.06)
        return ((self.S + 2 * pad) // self.ss, (self.S + pad + int(self.S * 0.30)) // self.ss)


_MARKER_CACHE = {}


def build_placeholder(px):
    """Draw a top-down triangular stealth UFO at 4x resolution (static hull)."""
    scale = 4
    n = max(1, px) * scale
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def p(x, y):
        return (round(x * n), round(y * n))

    def line(points, color, width=1):
        d.line([p(*xy) for xy in points], fill=color,
               width=max(1, round(width * n)), joint="curve")

    # Broad triangular silhouette, nose facing the top of the map.
    hull = [(0.50, 0.055), (0.96, 0.81), (0.91, 0.90),
            (0.09, 0.90), (0.04, 0.81)]
    d.polygon([p(*q) for q in hull], fill=(19, 26, 39, 255))
    line(hull + [hull[0]], (105, 120, 146, 255), 0.025)
    d.polygon([p(*q) for q in [
        (0.50, 0.14), (0.82, 0.76), (0.67, 0.80),
        (0.50, 0.59), (0.33, 0.80), (0.18, 0.76)
    ]], fill=(34, 44, 62, 255))
    d.polygon([p(*q) for q in [
        (0.50, 0.24), (0.66, 0.62), (0.50, 0.55), (0.34, 0.62)
    ]], fill=(15, 20, 30, 255))

    # Hull plating, vents and gunmetal centerline.
    line([(0.50, 0.13), (0.50, 0.57)], (80, 102, 131, 255), 0.012)
    line([(0.24, 0.71), (0.42, 0.63), (0.50, 0.58),
          (0.58, 0.63), (0.76, 0.71)], (82, 103, 126, 255), 0.013)
    line([(0.15, 0.82), (0.85, 0.82)], (63, 82, 104, 255), 0.016)
    for x in (0.29, 0.36, 0.64, 0.71):
        line([(x - 0.035, 0.75), (x + 0.035, 0.75)],
             (7, 12, 21, 255), 0.025)
    # Fixed cyan traces; traveling highlights are added in get_marker.
    line([(0.50, 0.10), (0.10, 0.81)], (18, 83, 106, 255), 0.012)
    line([(0.50, 0.10), (0.90, 0.81)], (18, 83, 106, 255), 0.012)
    line([(0.10, 0.86), (0.90, 0.86)], (18, 83, 106, 255), 0.012)
    return im


def build_minion_marker(px):
    """Twisted Metal Minion-inspired clown marker; transparent RGBA, nose up."""
    k = 4
    n = max(4, int(px)) * k
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = n / 2
    u = n / 100.0

    def pt(x, y):
        return (c + x * u, c + y * u)

    def ellipse(x1, y1, x2, y2, **kwargs):
        d.ellipse((*pt(x1, y1), *pt(x2, y2)), **kwargs)

    # A compact flame silhouette, deliberately within the square canvas.
    flames = [
        pt(-29, -12), pt(-36, -30), pt(-25, -26), pt(-24, -44),
        pt(-12, -31), pt(-4, -48), pt(5, -31), pt(17, -43),
        pt(19, -27), pt(32, -36), pt(28, -13), pt(23, 0),
        pt(-24, 0),
    ]
    d.polygon(flames, fill=(234, 67, 8, 255))
    d.polygon([
        pt(-23, -13), pt(-23, -30), pt(-13, -21), pt(-3, -39),
        pt(5, -21), pt(16, -34), pt(17, -19), pt(24, -24),
        pt(18, -7), pt(-20, -7),
    ], fill=(255, 176, 24, 255))

    # Face and pointed chin, with dark edge for visibility over roads.
    face = [
        pt(-26, -18), pt(-17, -26), pt(17, -26), pt(27, -17),
        pt(26, 14), pt(15, 30), pt(0, 38), pt(-15, 30), pt(-26, 14),
    ]
    d.polygon(face, fill=(235, 222, 196, 255))
    d.line(face + [face[0]], fill=(20, 16, 19, 255), width=max(2, round(3*u)))

    # Heavy brow, eyes, nose and a broad toothy grin.
    ellipse(-23, -15, -3, 4, fill=(34, 25, 29, 255))
    ellipse(3, -15, 23, 4, fill=(34, 25, 29, 255))
    ellipse(-16, -10, -7, -1, fill=(245, 240, 225, 255))
    ellipse(7, -10, 16, -1, fill=(245, 240, 225, 255))
    ellipse(-12, -8, -8, -3, fill=(220, 39, 23, 255))
    ellipse(8, -8, 12, -3, fill=(220, 39, 23, 255))
    ellipse(-9, -2, 9, 13, fill=(191, 26, 30, 255),
            outline=(65, 15, 18, 255), width=max(1, round(2*u)))
    d.arc((*pt(-20, 3), *pt(20, 30)), 0, 180,
          fill=(37, 14, 19, 255), width=max(2, round(5*u)))
    d.polygon([pt(-16, 17), pt(16, 17), pt(10, 25), pt(-10, 25)],
              fill=(250, 244, 220, 255))
    for x in (-9, -3, 3, 9):
        d.line([pt(x, 17), pt(x, 24)], fill=(53, 32, 28, 255),
               width=max(1, round(u)))

    return im.resize((px, px), Image.LANCZOS)


def get_marker(args, px, sec=0.0, braking=False):
    """Animated UFO by default; retain original --car-icon behavior unchanged."""
    key = (args.marker, args.car_icon, px)
    if key not in _MARKER_CACHE:
        if args.marker == "custom" and args.car_icon:
            icon = Image.open(args.car_icon).convert("RGBA")
            icon.thumbnail((px, px), Image.LANCZOS)
            sq = Image.new("RGBA", (px, px), (0, 0, 0, 0))
            sq.alpha_composite(icon, ((px - icon.width) // 2, (px - icon.height) // 2))
            _MARKER_CACHE[key] = sq
        elif args.marker == "minion":
            _MARKER_CACHE[key] = build_minion_marker(px)
        else:
            _MARKER_CACHE[key] = build_placeholder(px)

    if args.marker in ("minion", "custom"):
        return _MARKER_CACHE[key]

    # Reuse the static hull; animate only a few small lights each frame.
    hull = _MARKER_CACHE[key]
    sprite = hull.copy()
    d = ImageDraw.Draw(sprite, "RGBA")
    n = sprite.width

    def p(x, y):
        return (round(x * n), round(y * n))

    # A soft cyan pulse circulates around all three edges (~3 second loop).
    edges = [(0.50, 0.10), (0.90, 0.82), (0.10, 0.82), (0.50, 0.10)]
    lengths = [math.dist(edges[i], edges[i + 1]) for i in range(3)]
    perimeter = sum(lengths)
    phase = ((sec / 3.0) % 1.0) * perimeter

    def edge_point(distance):
        distance %= perimeter
        for i, length in enumerate(lengths):
            if distance <= length:
                f = distance / length
                a, b = edges[i], edges[i + 1]
                return (a[0] + (b[0] - a[0]) * f,
                        a[1] + (b[1] - a[1]) * f)
            distance -= length
        return edges[0]

    for j in range(9):
        x, y = edge_point(phase - j * 0.024)
        r = max(1, round(n * (0.017 - j * 0.0008)))
        alpha = max(35, 245 - j * 24)
        cx, cy = p(x, y)
        d.ellipse((cx - r * 2, cy - r * 2, cx + r * 2, cy + r * 2),
                  fill=(16, 160, 230, alpha // 4))
        d.ellipse((cx - r, cy - r, cx + r, cy + r),
                  fill=(75, 225, 255, alpha))

    # Small purple panel accents gently pulse, without flashing.
    pulse = (math.sin(sec * 3.0) + 1.0) / 2.0
    purple = (140, 65, 235, int(105 + 90 * pulse))
    for x, y in [(0.31, 0.61), (0.69, 0.61), (0.50, 0.39)]:
        r = max(1, round(n * 0.013))
        cx, cy = p(x, y)
        d.ellipse((cx-r, cy-r, cx+r, cy+r), fill=purple)

    # Rear warning strips brighten while decelerating.
    rear = (255, 64, 44, 255) if braking else (112, 27, 31, 210)
    width = max(1, round(n * 0.024))
    for a, b in [((0.34, 0.79), (0.45, 0.79)),
                 ((0.55, 0.79), (0.66, 0.79))]:
        d.line([p(*a), p(*b)], fill=rear, width=width)

    return sprite.resize((px, px), Image.LANCZOS)



# ------------------------------------------------- weather + town + stats HUD
#
# Town: offline reverse geocoding (pip install reverse_geocoder, GeoNames data).
# Weather: Open-Meteo hourly (free, no key), fetched once per area/day and
# cached in the drive folder as weather_cache.json.

_RG = None
_WX_ICONS = {}

WMO_KIND = {0: "clear", 1: "clear", 2: "partly", 3: "cloudy", 45: "fog", 48: "fog",
            51: "drizzle", 53: "drizzle", 55: "drizzle", 56: "drizzle", 57: "drizzle",
            61: "rain", 63: "rain", 65: "rain", 66: "rain", 67: "rain",
            71: "snow", 73: "snow", 75: "snow", 77: "snow",
            80: "rain", 81: "rain", 82: "rain", 85: "snow", 86: "snow",
            95: "thunder", 96: "thunder", 99: "thunder"}
COND_TEXT = {
    "en": {"clear": "Clear", "partly": "Partly cloudy", "cloudy": "Cloudy", "fog": "Fog",
           "drizzle": "Drizzle", "rain": "Rain", "snow": "Snow", "thunder": "Thunderstorm"},
    "ru": {"clear": "Ясно", "partly": "Малооблачно", "cloudy": "Облачно", "fog": "Туман",
           "drizzle": "Морось", "rain": "Дождь", "snow": "Снег", "thunder": "Гроза"},
}
STAT_TEXT = {
    "en": {"now": "now", "avg": "avg", "max": "max", "speed": "speed", "alt": "altitude"},
    "ru": {"now": "сейчас", "avg": "средн.", "max": "макс.", "speed": "скорость", "alt": "высота"},
}


class Context:
    """Town names along the chunk and the hourly weather for its area."""

    def __init__(self, video, track, args):
        self.args = args
        self.towns = []          # (t, name)
        self.hours = {}          # "YYYY-MM-DDTHH" -> (temp_f, code, is_day)
        self.start = None
        meta = video.with_name(video.stem + ".json")
        try:
            self.start = datetime.fromisoformat(json.loads(meta.read_text())["started_local"])
        except Exception:
            pass
        self._load_towns(track)
        self._load_weather(video.parent, track)

    def _load_towns(self, track):
        global _RG
        try:
            import reverse_geocoder as rg
        except ImportError:
            print("  [warn] no town names: pip install reverse_geocoder")
            return
        if _RG is None:
            _RG = rg.RGeocoder(mode=1, verbose=False)
        idx = list(range(0, len(track.t), 15))
        res = _RG.query([(track.lat[i], track.lon[i]) for i in idx])
        self.towns = [(track.t[i], r.get("name", "")) for i, r in zip(idx, res)]

    def _load_weather(self, folder, track):
        if self.start is None:
            return
        lat = round(float(np.mean(track.lat)), 2)
        lon = round(float(np.mean(track.lon)), 2)
        day = self.start.date().isoformat()
        key = f"{lat:.2f},{lon:.2f},{day}"
        cache = folder / "weather_cache.json"
        data = {}
        if cache.exists():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
            except ValueError:
                data = {}
        if key not in data and not self.args.offline_map:
            url = ("https://api.open-meteo.com/v1/forecast"
                   f"?latitude={lat}&longitude={lon}"
                   "&hourly=temperature_2m,weather_code,is_day"
                   "&temperature_unit=fahrenheit&timezone=auto"
                   f"&start_date={day}&end_date={day}")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": TILE_UA})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data[key] = json.load(r)
                cache.write_text(json.dumps(data), encoding="utf-8")
            except Exception as e:
                print(f"  [warn] weather lookup failed ({e})")
        h = data.get(key, {}).get("hourly")
        if h:
            for t, tf, c, d in zip(h["time"], h["temperature_2m"], h["weather_code"], h["is_day"]):
                if tf is not None and c is not None:
                    self.hours[t[:13]] = (tf, int(c), int(d or 0))
        print(f"  context: {len(set(n for _, n in self.towns))} town(s), "
              f"weather {'ok' if self.hours else 'none'}")

    def town_at(self, sec):
        if not self.towns:
            return None
        i = max(0, min(len(self.towns) - 1, bisect_left([t for t, _ in self.towns], sec) - 1))
        name = self.towns[i][1]
        # only switch when the next sample agrees, so borders don't flicker
        if i + 1 < len(self.towns) and i > 0 and self.towns[i - 1][1] != name \
                and self.towns[i + 1][1] != name:
            name = self.towns[i - 1][1]
        return name

    def weather_at(self, sec):
        if self.start is None or not self.hours:
            return None
        return self.hours.get((self.start + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H"))


def weather_icon(kind, is_day, px):
    """Small original weather glyphs, drawn once and cached."""
    key = (kind, is_day, px)
    if key in _WX_ICONS:
        return _WX_ICONS[key]
    k = 4
    n = px * k
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    u = n / 100.0

    def B(x1, y1, x2, y2):
        return (x1 * u, y1 * u, x2 * u, y2 * u)

    def sun(cx, cy, r):
        for a in range(0, 360, 45):
            ra = math.radians(a)
            d.line([((cx + math.cos(ra) * r * 1.35) * u, (cy + math.sin(ra) * r * 1.35) * u),
                    ((cx + math.cos(ra) * r * 1.8) * u, (cy + math.sin(ra) * r * 1.8) * u)],
                   fill=(255, 200, 40, 255), width=int(5 * u))
        d.ellipse(B(cx - r, cy - r, cx + r, cy + r), fill=(255, 205, 50, 255))

    def moon(cx, cy, r):
        d.ellipse(B(cx - r, cy - r, cx + r, cy + r), fill=(235, 235, 200, 255))
        d.ellipse(B(cx - r + r * 0.6, cy - r - r * 0.25, cx + r + r * 0.6, cy + r - r * 0.25),
                  fill=(0, 0, 0, 0))

    def cloud(ox, oy, s, col):
        for x1, y1, x2, y2 in ((10, 40, 50, 80), (30, 22, 74, 66), (52, 38, 90, 78)):
            d.ellipse(B(ox + x1 * s, oy + y1 * s, ox + x2 * s, oy + y2 * s), fill=col)
        d.rectangle(B(ox + 30 * s, oy + 55 * s, ox + 72 * s, oy + 80 * s), fill=col)

    grey, light = (150, 156, 168, 255), (225, 228, 235, 255)
    if kind == "clear":
        (sun if is_day else moon)(50, 50, 22)
    elif kind == "partly":
        (sun if is_day else moon)(36, 36, 17)
        cloud(18, 22, 0.8, light)
    elif kind == "cloudy":
        cloud(4, 4, 0.95, grey)
        cloud(14, 18, 0.85, light)
    elif kind == "fog":
        cloud(10, 0, 0.85, grey)
        for y in (70, 80, 90):
            d.line([(14 * u, y * u), (86 * u, y * u)], fill=light, width=int(5 * u))
    elif kind in ("rain", "drizzle", "thunder"):
        cloud(6, 0, 0.9, grey if kind != "drizzle" else light)
        drops = [(30, 78), (50, 84), (70, 78)] if kind != "drizzle" else [(36, 80), (62, 80)]
        for x, y in drops:
            d.line([(x * u, y * u), ((x - 5) * u, (y + 12) * u)], fill=(80, 170, 255, 255),
                   width=int(5 * u))
        if kind == "thunder":
            d.polygon([(52 * u, 60 * u), (40 * u, 82 * u), (50 * u, 82 * u), (44 * u, 99 * u),
                       (64 * u, 74 * u), (54 * u, 74 * u), (60 * u, 60 * u)], fill=(255, 220, 40, 255))
    elif kind == "snow":
        cloud(6, 0, 0.9, light)
        for x, y in ((30, 82), (50, 90), (70, 82)):
            for a in (0, 60, 120):
                ra = math.radians(a)
                d.line([((x - 6 * math.cos(ra)) * u, (y - 6 * math.sin(ra)) * u),
                        ((x + 6 * math.cos(ra)) * u, (y + 6 * math.sin(ra)) * u)],
                       fill=(255, 255, 255, 255), width=int(3 * u))
    out = im.resize((px, px), Image.LANCZOS)
    _WX_ICONS[key] = out
    return out


def _card(layer, w, h):
    d = ImageDraw.Draw(layer)
    pad = 10
    d.rounded_rectangle((0, 0, w, h), radius=pad, fill=(10, 10, 14, 170))
    d.rectangle((0, pad, 4, h - pad), fill=BAR_COLOR)
    return d


def draw_stats(img, x, y, font, stats, args):
    """Top-left table: altitude, then speed - now / avg / max for the drive."""
    if stats is None:
        return
    lang = "ru" if args.lang == "ru" else "en"
    T = STAT_TEXT[lang]
    if args.units == "mph":
        sk, su, ak, au = 2.236936, "mph", 3.28084, "ft"
    else:
        sk, su, ak, au = 3.6, "km/h", 1.0, "m"
    s = stats
    rows = []
    if s["alt_n"]:
        rows.append((f"{T['alt']}, {au}", s["alt_now"] * ak,
                     s["alt_sum"] / s["alt_n"] * ak, s["alt_max"] * ak))
    if s["spd_n"]:
        rows.append((f"{T['speed']}, {su}", s["spd_now"] * sk,
                     s["spd_sum"] / s["spd_n"] * sk, s["spd_max"] * sk))
    if not rows:
        return
    pad = int(font.size * 0.5)
    row_h = int(font.size * 1.45)
    probe = ImageDraw.Draw(img)
    lab_w = max(probe.textlength(r[0], font=font) for r in rows) + 2 * pad + 4
    col_w = max(probe.textlength("88,888", font=font), probe.textlength(T["avg"], font=font)) + 2 * pad
    tw, th = int(lab_w + 3 * col_w), int(row_h * (len(rows) + 1) + pad)
    layer = Image.new("RGBA", (tw + 2, th + 2), (0, 0, 0, 0))
    d = _card(layer, tw, th)
    stroke = dict(stroke_width=2, stroke_fill=(0, 0, 0))
    for j, hd in enumerate((T["now"], T["avg"], T["max"])):
        cx = lab_w + col_w * j + col_w / 2
        d.text((cx - d.textlength(hd, font=font) / 2, pad * 0.5), hd, font=font, fill=(190, 170, 235))
    for i, (lab, now, avg, mx) in enumerate(rows):
        ry = row_h * (i + 1)
        d.text((pad + 4, ry), lab, font=font, fill=(255, 255, 255), **stroke)
        for j, v in enumerate((now, avg, mx)):
            t = f"{v:,.0f}"
            cx = lab_w + col_w * j + col_w / 2
            d.text((cx - d.textlength(t, font=font) / 2, ry), t, font=font,
                   fill=(255, 255, 255), **stroke)
    img.paste(layer, (x, y), layer)


_WX_CARD = {}


def draw_weather(img, font, big, ctx, sec, args):
    """Bottom-centre card on the hood: icon, town, temperature + conditions."""
    if ctx is None:
        return
    town, wx = ctx.town_at(sec), ctx.weather_at(sec)
    if not (town or wx):
        return
    key = (town, wx, font.size, args.units, args.lang)
    if key not in _WX_CARD:
        lang = "ru" if args.lang == "ru" else "en"
        lines = []
        if town:
            lines.append((town, big))
        kind = is_day = None
        if wx:
            tf, code, is_day = wx
            kind = WMO_KIND.get(code, "cloudy")
            temp = f"{tf:.0f}°F" if args.units == "mph" else f"{(tf - 32) / 1.8:.0f}°C"
            lines.append((f"{temp}  {COND_TEXT[lang][kind]}", font))
        pad = int(font.size * 0.5)
        icon_px = int(big.size * 2.4)
        probe = ImageDraw.Draw(img)
        tw = max(probe.textlength(t, font=f) for t, f in lines)
        text_h = sum(f.size * 1.25 for _, f in lines)
        cw = int((icon_px + pad if wx else 0) + tw + 2 * pad + 4)
        ch = int(max(icon_px, text_h) + 2 * pad)
        layer = Image.new("RGBA", (cw + 2, ch + 2), (0, 0, 0, 0))
        d = _card(layer, cw, ch)
        tx = pad + 4
        if wx:
            layer.alpha_composite(weather_icon(kind, is_day, icon_px), (int(tx), int((ch - icon_px) / 2)))
            tx += icon_px + pad
        ty = (ch - text_h) / 2
        for t, f in lines:
            d.text((tx, ty), t, font=f, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            ty += f.size * 1.25
        _WX_CARD.clear()
        _WX_CARD[key] = layer
    layer = _WX_CARD[key]
    W, H = img.size
    img.paste(layer, ((W - layer.width) // 2, H - layer.height - int(H * 0.035)), layer)


class Overview:
    """Whole-drive map on the left: fitted to every chunk's GPS, rotated so the
    route runs up the box (start at the bottom), path drawn in as you go."""

    def __init__(self, video, args, box_w, box_h):
        self.ok = False
        self.W, self.H = int(box_w), int(box_h)
        if self.W < 80 or self.H < 120:
            return
        self.offset = {}
        lats, lons = [], []
        for g in sorted(video.parent.glob("*.gps.jsonl")):
            stem = g.name[: -len(".gps.jsonl")]
            try:
                tr = Track(g, chunk_t0(g.with_name(stem + ".mp4")))
            except Exception:
                continue
            if tr.moved_m < 20 and tr.duration > 120:
                continue
            self.offset[stem] = len(lats)
            lats += tr.lat
            lons += tr.lon
        if len(lats) < 10 or video.stem not in self.offset:
            return

        # principal direction of the route at a reference zoom
        z0 = 12
        p0 = np.array([merc(a, b, z0) for a, b in zip(lats, lons)])
        m = p0.mean(axis=0)
        cov = np.cov((p0 - m).T)
        vals, vecs = np.linalg.eigh(cov)
        dx, dy = vecs[:, int(np.argmax(vals))]
        ang = math.degrees(math.atan2(dy, dx)) - 90.0

        def rot_pts(p, a_deg, c):
            M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), a_deg, 1.0)
            return p @ M[:, :2].T + M[:, 2]

        r = rot_pts(p0, ang, m)
        if r[0, 1] < r[-1, 1]:              # start should be at the bottom
            ang += 180.0
            r = rot_pts(p0, ang, m)
        span = np.maximum(r.max(axis=0) - r.min(axis=0), 1.0)
        pad = 14
        s0 = min((self.W - 2 * pad) / span[0], (self.H - 2 * pad) / span[1])
        z = int(min(16, max(4, z0 + round(math.log2(s0)))))
        k = s0 / (2 ** (z - z0))           # tile px at zoom z -> box px

        P = np.array([merc(a, b, z) for a, b in zip(lats, lons)])
        mz = P.mean(axis=0)
        rc = (r.min(axis=0) + r.max(axis=0)) / 2          # rotated-bbox centre (z0, about m)
        Minv = cv2.invertAffineTransform(cv2.getRotationMatrix2D((float(m[0]), float(m[1])), ang, 1.0))
        c0 = Minv[:, :2] @ rc + Minv[:, 2]                 # back to unrotated z0 coords
        c = c0 * (2 ** (z - z0))

        half = int(math.hypot(self.W, self.H) / (2 * k)) + 4
        tiles = Tiles(z, args.tile_url, args.offline_map)
        x0, y0 = int(c[0]) - half, int(c[1]) - half
        need = [(tx, ty) for ty in range(y0 // TILE, (y0 + 2 * half) // TILE + 1)
                for tx in range(x0 // TILE, (x0 + 2 * half) // TILE + 1)]
        have = sum(tiles.ensure(tx, ty) for tx, ty in need)
        base, bx0, by0 = tiles.crop(c[0], c[1], half)

        M = cv2.getRotationMatrix2D((float(c[0] - bx0), float(c[1] - by0)), ang, k)
        M[0, 2] += self.W / 2 - (c[0] - bx0)
        M[1, 2] += self.H / 2 - (c[1] - by0)
        warped = cv2.warpAffine(np.asarray(base), M, (self.W, self.H), flags=cv2.INTER_AREA,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=MAP_BG)
        self.pts = (P - [bx0, by0]) @ M[:, :2].T + M[:, 2]
        step = max(1, len(self.pts) // 1500)
        self.step = step

        bg = Image.fromarray(warped).convert("RGBA")
        d = ImageDraw.Draw(bg)
        full = [tuple(p) for p in self.pts[::step]]
        d.line(full, fill=(170, 175, 190, 150), width=3, joint="curve")
        # north badge
        north = M[:, :2] @ np.array([0.0, -1.0])
        north /= np.linalg.norm(north) + 1e-9
        bx, by, br = 22, 22, 15
        d.ellipse((bx - br, by - br, bx + br, by + br), fill=(12, 12, 14, 235), outline=(90, 90, 100, 255), width=2)
        tip = (bx + north[0] * br * 0.8, by + north[1] * br * 0.8)
        side = np.array([-north[1], north[0]]) * br * 0.35
        tail = (bx - north[0] * br * 0.3, by - north[1] * br * 0.3)
        d.polygon([tip, (tail[0] + side[0], tail[1] + side[1]), (tail[0] - side[0], tail[1] - side[1])],
                  fill=(232, 62, 140, 255))
        f = find_font(11)
        d.text((bx + br + 4, by - 7), "N", font=f, fill=(255, 255, 255, 230))
        if have:
            d.text((6, self.H - 16), "© OpenStreetMap", font=f, fill=(200, 200, 205, 190))
        mask = Image.new("L", (self.W, self.H), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, self.W - 1, self.H - 1), radius=14, fill=255)
        bg.putalpha(mask)
        ImageDraw.Draw(bg).rounded_rectangle((0, 0, self.W - 1, self.H - 1), radius=14,
                                             outline=(12, 12, 14, 255), width=4)
        self.base = bg
        self.ok = True
        print(f"  overview: zoom {z}, {len(lats)} fixes across {len(self.offset)} chunk(s), "
              f"{have}/{len(need)} tiles")

    def draw(self, img, x, y, stem, local_idx):
        gi = self.offset[stem] + max(0, local_idx)
        gi = min(gi, len(self.pts) - 1)
        frame = self.base.copy()
        d = ImageDraw.Draw(frame)
        done = [tuple(p) for p in self.pts[: gi + 1: self.step]] + [tuple(self.pts[gi])]
        if len(done) > 1:
            d.line(done, fill=(10, 40, 20, 220), width=7, joint="curve")
            d.line(done, fill=(*ROUTE_DONE, 255), width=4, joint="curve")
        px, py = self.pts[gi]
        d.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(232, 62, 140, 255),
                  outline=(255, 255, 255, 255), width=2)
        img.paste(frame, (x, y), frame)


# -------------------------------------------------------------------- render

def render_one(video: Path, args, carry: dict, jsonl_override=None):
    jsonl = find_jsonl(video, jsonl_override)
    if jsonl is None:
        print(f"[skip] {video.name} — no sidecar, run detect.py first")
        return carry

    header, by_frame, track_len = load(jsonl)
    names = {int(k): v for k, v in header.get("classes", {}).items()}
    keep_classes = parse_classes(args.classes, names)

    def label_for(cls):
        if args.lang == "ru" and cls in RU:
            return RU[cls]
        return names.get(cls, str(cls))

    good = {
        key for key, n in track_len.items()
        if n >= args.min_frames
        and (keep_classes is None or key[0] in keep_classes)
    }

    chunk_counts = defaultdict(int)
    for cls, _tid in good:
        chunk_counts[cls] += 1

    # ---- GPS
    track = None
    gps_path = video.with_name(video.stem + ".gps.jsonl")
    if gps_path.exists() and not args.no_map:
        try:
            track = Track(gps_path, chunk_t0(video))
            print(f"  gps: {len(track.t)} fixes, {track.duration:.0f}s, "
                  f"moved {track.moved_m:.0f} m ({gps_path.name})")
            if track.moved_m < 20 and track.duration > 120:
                print("  [warn] GPS never moved (frozen fix?) - minimap off for this chunk")
                track = None
        except Exception as e:
            print(f"  [warn] gps load failed: {e}")

    print(f"\n[{video.name}]")
    print(f"  sidecar {jsonl.name} | {header.get('model','?')} / "
          f"{header.get('tracker','?')}")
    print(f"  conf>={args.conf} min_frames>={args.min_frames} "
          f"classes={args.classes or 'all'}")
    print(f"  {len(good)} tracks kept of {len(track_len)}")
    for cls, n in sorted(chunk_counts.items(), key=lambda kv: -kv[1])[:6]:
        print(f"    {label_for(cls)}: {n}  (drive total {carry.get(cls, 0) + n})")

    summary_path = video.with_name(video.stem + ".counts.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(f"{video.name}\n")
        fh.write(f"model {header.get('model','?')} "
                 f"tracker {header.get('tracker','?')}\n")
        fh.write(f"conf>={args.conf} min_frames>={args.min_frames}\n\n")
        fh.write("this chunk:\n")
        for cls, n in sorted(chunk_counts.items(), key=lambda kv: -kv[1]):
            fh.write(f"  {label_for(cls)}: {n}\n")
        if carry:
            tot = defaultdict(int, carry)
            for cls, n in chunk_counts.items():
                tot[cls] += n
            fh.write("\ndrive total through this chunk:\n")
            for cls, n in sorted(tot.items(), key=lambda kv: -kv[1]):
                fh.write(f"  {label_for(cls)}: {n}\n")

    if args.summary_only:
        out = defaultdict(int, carry)
        for cls, n in chunk_counts.items():
            out[cls] += n
        return dict(out)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  [ERROR] could not open {video.name}")
        return carry
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or header.get("framerate", 30)

    out_path = (Path(args.out) if args.out
                else video.with_name(video.stem + ".annotated.mp4"))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))

    label_font = find_font(max(16, w // 70))
    lb_font = find_font(max(15, w // 80))
    speed_font = find_font(max(18, w // 55))

    # map geometry
    # bottom-left like GTA; finalize.py's now-playing box sits bottom-right
    mini = None
    if track is not None:
        before, after = neighbour_fixes(video, track)
        print(f"  map: route joined to neighbours ({len(before)} fixes before, {len(after)} after)")
        mini = MiniMap(track, int(w * args.map_size), args, args._dist_m, before, after)
        mw, mh = mini.out_size
        map_x, map_y = LB_MARGIN * 3, h - mh - LB_MARGIN * 2

    seen = set()
    running = defaultdict(int, carry)
    frame_idx = 0
    visual_hdg = None
    slide = slide_v = 0.0
    ctx = Context(video, track, args) if (track is not None and not args.no_weather) else None
    hud_font = find_font(max(15, w // 80))
    hud_big = find_font(max(18, w // 62))
    ov = None
    if track is not None and not args.no_overview:
        ov_y = int(h * 0.17)
        ov = Overview(video, args, mw - LB_MARGIN, map_y - ov_y - LB_MARGIN)
        if not ov.ok:
            ov = None

    print(f"  rendering -> {out_path.name}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        dets = [d for d in by_frame.get(frame_idx, [])
                if d["conf"] >= args.conf and (d["c"], d["id"]) in good]
        for d in dets:
            key = (d["c"], d["id"])
            if key not in seen:
                seen.add(key)
                running[d["c"]] += 1

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)

        if not args.no_boxes:
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=3)
                txt = f"{label_for(d['c'])} #{d['id']} {d['conf']:.2f}"
                ty = max(0, y1 - label_font.size - 4)
                draw.text((x1, ty), txt, font=label_font, fill=LABEL_COLOR,
                          stroke_width=2, stroke_fill=(0, 0, 0))

        if not args.no_leaderboard and running:
            x0 = w - LB_WIDTH - LB_MARGIN
            top = max(running.values())
            rows = sorted(running.items(), key=lambda kv: -kv[1])[:args.lb_rows]
            for i, (cls, n) in enumerate(rows):
                y = LB_MARGIN + i * LB_ROW_H
                bar_w = LB_WIDTH - 10
                draw.rectangle([x0, y, x0 + bar_w, y + LB_ROW_H - 6],
                               outline=(0, 0, 0), width=2)
                fill_w = int((n / max(top, 1)) * bar_w)
                if fill_w > 2:
                    draw.rectangle([x0, y, x0 + fill_w, y + LB_ROW_H - 6],
                                   fill=BAR_COLOR)
                draw.text((x0 + 6, y + 2), f"{label_for(cls)}: {n}",
                          font=lb_font, fill=LB_TEXT_COLOR,
                          stroke_width=2, stroke_fill=(0, 0, 0))

        if track is not None:
            sec = frame_idx / fps
            _, _, _, true_hdg, _ = track.at(sec)
            if visual_hdg is None:
                visual_hdg = true_hdg
            else:
                d = ((true_hdg - visual_hdg + 180) % 360) - 180
                visual_hdg = (visual_hdg + d * args.drift_lag) % 360

            # comical drift: lean = turn rate, on an under-damped spring so it
            # swings out, overshoots and wobbles back
            dt = 1.0 / fps
            spd_now = track.at(sec)[2]
            h_prev = track.at(max(0.0, sec - 0.5))[3]
            yaw = (((true_hdg - h_prev + 180) % 360) - 180) / 0.5
            target = max(-80.0, min(80.0, yaw * 2.2 * args.drift)) if spd_now > 3 else 0.0
            slide_v += (45.0 * (target - slide) - 5.5 * slide_v) * dt
            slide += slide_v * dt
            mini.slide = max(-85.0, min(85.0, slide))
            mini.draw(img, (map_x, map_y), sec, visual_hdg, true_hdg)
            st = None
            if not args.no_stats:
                st = args._stats
                st["spd_now"] = spd_now
                if spd_now > 1.0:
                    st["spd_sum"] += spd_now
                    st["spd_n"] += 1
                    st["spd_max"] = max(st["spd_max"], spd_now)
                elif not st["spd_n"]:
                    st["spd_n"], st["spd_sum"] = 1, 0.0
                alt_now = track.alt_at(sec)
                if alt_now is not None:
                    st["alt_now"] = alt_now
                    st["alt_sum"] += alt_now
                    st["alt_n"] += 1
                    st["alt_max"] = max(st["alt_max"], alt_now)
            draw_stats(img, LB_MARGIN * 2, LB_MARGIN * 2, hud_font, st, args)
            if not args.no_weather:
                draw_weather(img, hud_font, hud_big, ctx, sec, args)
            if ov is not None:
                ov.draw(img, map_x, ov_y, video.stem, track.at(sec)[4])
            draw = ImageDraw.Draw(img)

        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        frame_idx += 1
        if frame_idx % 600 == 0:
            print(f"    {frame_idx} frames", flush=True)

    cap.release()
    writer.release()
    if mini is not None:
        args._dist_m = mini.end_distance
    print(f"  done: {frame_idx} frames -> {out_path.name}")
    return dict(running)


def main():
    ap = argparse.ArgumentParser(description="DriveBy render pass")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--drive", default=None,
                    help="folder of chunks; renders all in order with a "
                         "leaderboard that carries across them")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-frames", type=int, default=30)
    ap.add_argument("--classes", default=None,
                    help="ids/names, or a group: " + ", ".join(CLASS_GROUPS))
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    ap.add_argument("--lb-rows", type=int, default=8)
    ap.add_argument("--no-leaderboard", action="store_true")
    ap.add_argument("--no-boxes", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--carry-in", default=None)
    # --- map
    ap.add_argument("--no-map", action="store_true",
                    help="disable GPS overlays entirely")
    ap.add_argument("--no-overview", action="store_true",
                    help="(no effect; kept for old command lines)")
    ap.add_argument("--map-zoom", type=float, default=300,
                    help="metres from car to map edge (default 300)")
    ap.add_argument("--map-car-y", type=float, default=0.62,
                    help="car position in the circle, 0=top 1=bottom; higher "
                         "shows more road ahead (default 0.62)")
    ap.add_argument("--map-tilt", type=float, default=0.45,
                    help="GTA-style tilt, 0 = flat top-down, max 0.8 (default 0.45)")
    ap.add_argument("--map-size", type=float, default=0.15,
                    help="minimap diameter as a fraction of video width (default 0.15)")
    ap.add_argument("--tile-url", default=TILE_URL,
                    help="map tile URL template with {z} {x} {y}")
    ap.add_argument("--offline-map", action="store_true",
                    help="never download tiles; use only what is cached")
    ap.add_argument("--marker", choices=("ufo", "minion", "custom"), default="ufo",
                    help="minimap marker: animated UFO (default), flaming Minion, or custom PNG")
    ap.add_argument("--car-icon", default=None,
                    help="use your own top-down PNG as the marker (nose pointing up)")
    ap.add_argument("--marker-size", type=float, default=0.22,
                    help="marker size as a fraction of the minimap (default 0.2)")
    ap.add_argument("--drift", type=float, default=1.0,
                    help="drift exaggeration, 0 disables (default 1.0)")
    ap.add_argument("--drift-lag", type=float, default=0.06,
                    help="how fast the car catches up, smaller = floatier "
                         "(default 0.06)")
    ap.add_argument("--units", default="mph", choices=["mph", "kmh"])
    ap.add_argument("--no-stats", action="store_true",
                    help="hide the speed/altitude table")
    ap.add_argument("--start-state", default=None,
                    help="JSON with starting distance/stats (used by render_parallel.py)")
    ap.add_argument("--no-weather", action="store_true",
                    help="hide the town + weather card")
    args = ap.parse_args()
    if args.marker == "custom" and not args.car_icon:
        ap.error("--marker custom requires --car-icon PATH")
    args._dist_m = 0.0          # distance carried across chunks in --drive mode
    args._stats = dict(spd_now=0.0, spd_sum=0.0, spd_n=0, spd_max=0.0,
                       alt_now=0.0, alt_sum=0.0, alt_n=0, alt_max=-1e9)
    if args.start_state:
        _ss = json.loads(Path(args.start_state).read_text())
        args._dist_m = float(_ss.get("dist_m", 0.0))
        args._stats.update(_ss.get("stats", {}))

    if not args.drive and not args.video:
        sys.exit("give a video file, or --drive FOLDER")

    if args.drive:
        folder = Path(args.drive)
        if not folder.is_dir():
            sys.exit(f"not a folder: {folder}")
        chunks = sorted(p for p in folder.iterdir()
                        if p.suffix.lower() in VIDEO_EXTS
                        and ".annotated" not in p.name
                        and ".final" not in p.name
                        and find_jsonl(p) is not None)
        if not chunks:
            sys.exit("no chunks with sidecars found — run detect.py first")

        print(f"drive mode: {len(chunks)} chunk(s) in {folder}")
        carry = {}
        for c in chunks:
            args.out = None
            carry = render_one(c, args, carry)

        names = {}
        j = find_jsonl(chunks[-1])
        if j:
            hdr, _, _ = load(j)
            names = {int(k): v for k, v in hdr.get("classes", {}).items()}

        def label_for(cls):
            if args.lang == "ru" and cls in RU:
                return RU[cls]
            return names.get(cls, str(cls))

        total_path = folder / "drive_totals.txt"
        print("\n=== DRIVE TOTAL ===")
        with open(total_path, "w", encoding="utf-8") as fh:
            fh.write(f"{len(chunks)} chunks\n")
            fh.write(f"conf>={args.conf} min_frames>={args.min_frames}\n\n")
            for cls, n in sorted(carry.items(), key=lambda kv: -kv[1]):
                line = f"{label_for(cls)}: {n}"
                print(f"  {line}")
                fh.write(line + "\n")
        print(f"\nwrote {total_path.name}")
        return

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"not found: {video}")

    carry = {}
    if args.carry_in:
        p = Path(args.carry_in)
        if p.exists():
            carry = {int(k): v for k, v in json.loads(p.read_text()).items()}

    final = render_one(video, args, carry, args.jsonl)
    video.with_name(video.stem + ".carry.json").write_text(
        json.dumps({str(k): v for k, v in final.items()}, indent=2))


if __name__ == "__main__":
    main()
