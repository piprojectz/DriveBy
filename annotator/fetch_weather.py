import importlib.util, json, sys, time, urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("render", Path(__file__).with_name("render.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

cache = folder / "weather_cache.json"
data = {}
if cache.exists():
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except ValueError:
        data = {}

want = {}
for g in sorted(folder.glob("drive_*.gps.jsonl")):
    stem = g.name[:-len(".gps.jsonl")]
    try:
        tr = r.Track(g, r.chunk_t0(folder / (stem + ".mp4")))
        meta = json.loads((folder / (stem + ".json")).read_text())
        day = datetime.fromisoformat(meta["started_local"]).date().isoformat()
    except Exception as e:
        print(f"{stem}: skipped ({e})")
        continue
    lat = round(float(np.mean(tr.lat)), 2)
    lon = round(float(np.mean(tr.lon)), 2)
    want[f"{lat:.2f},{lon:.2f},{day}"] = (lat, lon, day)

got = 0
for key, (lat, lon, day) in want.items():
    if key in data:
        got += 1
        continue
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lat}&longitude={lon}"
           "&hourly=temperature_2m,weather_code,is_day"
           "&temperature_unit=fahrenheit&timezone=auto"
           f"&start_date={day}&end_date={day}")
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": r.TILE_UA})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data[key] = json.load(resp)
            got += 1
            break
        except Exception as e:
            print(f"  {key}: try {attempt + 1} failed ({e})")
            time.sleep(15)
    time.sleep(0.5)

cache.write_text(json.dumps(data), encoding="utf-8")
print(f"weather: {got} of {len(want)} areas saved to {cache.name}")

