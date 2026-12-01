
# DriveBy

A Raspberry Pi 5 dashcam that records drives with synced GPS and cabin audio, plus an on-device object-detection mode with a live Russian-language leaderboard overlay.

![DriveBy annotated frame](screenshot.png)

## Scripts

### `record.py` — record-only mode (current)

Lean capture for the car, with no detection on the Pi.

- 1080p30 H.264 in 10-minute chunks (~90 MB/min at 12 Mbps)
- Per-chunk `.json` metadata (start time in local/UTC/monotonic clocks, resolution, bitrate)
- Per-chunk `.gps.jsonl` sidecar read straight from the USB GPS dongle's NMEA output: lat/lon, altitude, speed, heading, satellites, HDOP
- NMEA checksums are validated, and the reader reconnects if the dongle drops or goes quiet for 10 s
- GPS timestamps share the same monotonic clock as the video, so a later processing step can line up position with frames
- Sets the Pi's clock from the first GPS fix if it's off by more than 2 s (the Pi has no battery-backed clock, so it's often wrong after booting in the car with no internet)
- Flushes video and GPS to the SD card every 5 s, so a power cut loses about 5 s at most
- Closes the current chunk cleanly on Ctrl+C / SIGINT / SIGTERM

Output goes to `~/Videos/DriveRaw/`.

### `driveby_button.py` — on-screen start/stop

A large always-on-top button on the HyperPixel, launched with the desktop.

- Green **DriveBy** when idle; tap to start `record.py` and the audio logger
- Red **STOP** with an elapsed timer while recording; tap to stop both cleanly
- Shows **Saving…** while the last chunk is written, then **Saved ✓** once everything is on the card, so it's clear when it's safe to cut power
- Detects whether `record.py` is already running, so it stays correct if recording is started or stopped over SSH
- Keeps the screen awake only while recording; normal screen blanking applies when idle

### `spotify_logger.py` — song log for the now-playing card

Spotify's recently-played list only holds the last 50 songs, so long drives lose their start if it's pulled afterward. While `record.py` is recording, this script pulls the list every 10 minutes (and once more when recording stops) and appends new plays to `~/Videos/DriveRaw/drive_YYYYMMDD_spotify.jsonl`. It needs internet (a phone hotspot) and just tries again later with no connection. `annotator/merge_spotify.py` merges this log into the drive afterward.

Log in once with `python3 spotify_logger.py login`. After that it starts with the desktop (`pi/driveby-spotify.desktop`) and logs to `~/spotify_logger.log`. It uses Spotify's PKCE sign-in (no client secret), and the login is saved to `~/.driveby_spotify.json` with owner-only permissions, outside the repo.

### Audio (`pi/audio-log.service`)

A systemd service that records the USB mic with `arecord` (48 kHz mono WAV, 10-minute chunks) to `~/audio_logs/`. It isn't enabled at boot; the button starts and stops it. File names are timestamped for syncing with video.

### `DriveBy.py` — on-device detection mode

The original all-in-one version that runs detection live on the Pi.

- YOLOv8n (or a custom model if one is found) runs every 3rd frame at 640x480
- Deduplicates objects across frames using color histograms + bounding-box overlap, so the same car isn't counted twice
- Draws boxes and a live leaderboard (count + confidence bars) with Russian labels for all 80 COCO classes
- Writes MP4 chunks and a per-chunk count summary to `~/Videos/DriveCounts/`

## Hardware

- Raspberry Pi 5
- Raspberry Pi Camera Module
- USB GPS receiver (u-blox 7), read directly over serial
- USB microphone
- HyperPixel touchscreen

## Pi setup

```
sudo apt install python3-picamera2 python3-serial fonts-dejavu-core
```

gpsd is not used. With the u-blox 7 it switched the receiver to binary mode and froze positions, so `record.py` reads the dongle itself. If gpsd is installed, disable it so it doesn't grab the port:

```
sudo systemctl disable --now gpsd.socket gpsd
sudo systemctl mask gpsd.socket gpsd
```

Audio service, plus permission for the button to start and stop it:

```
sudo cp pi/audio-log.service /etc/systemd/system/
sudo systemctl daemon-reload
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl start audio-log, /usr/bin/systemctl stop audio-log" | sudo tee /etc/sudoers.d/audio-log
sudo chmod 440 /etc/sudoers.d/audio-log
```

Permission for `record.py` to set the clock from GPS:

```
echo "$USER ALL=(root) NOPASSWD: /usr/bin/date" | sudo tee /etc/sudoers.d/gps-clock
sudo chmod 440 /etc/sudoers.d/gps-clock
```

Button autostart:

```
mkdir -p ~/.config/autostart
cp pi/driveby-button.desktop pi/driveby-spotify.desktop ~/.config/autostart/
```

Paths assume the user `debo` and scripts in the home folder; edit `pi/` files and the paths at the top of the scripts if yours differ. The mic's ALSA card name (`Device`) and the GPS device path are also set there.

`DriveBy.py` also needs `ultralytics` and `opencv-python`. It loads them from `~/packages`.

## Usage

Tap the on-screen button, or from a terminal:

```
python3 record.py     # record-only (video + GPS)
python3 DriveBy.py    # live detection + overlay (press q to quit)
python3 spotify_logger.py   # song log (normally started with the desktop)
```

## Annotator (runs on a GPU machine)

The Pi only records. Detection, tracking, rendering and the final edit happen afterward on a Windows PC with an NVIDIA GPU, in `annotator/`.

### `process_driveby.bat` — one-click pipeline

Drag a drive folder onto it, or run it and paste the path. It runs six steps, and each one skips finished work, so it's safe to stop and re-run:

1. **Remux** raw `.h264` chunks to `.mp4` with ffmpeg
2. **Detect** with `detect.py` (YOLO26l + tracking on the GPU)
3. **Render** the HUD with `render_parallel.py`, several chunks at once
4. **Snapshots** of interesting objects with `snapshots.py`
5. **Spotify** songs played during the drive with `spotify_recent.py`
6. **Finalize** with `finalize.py`: cabin audio and a now-playing card

Settings (model, confidence, workers, render options) are at the top of the `.bat`.

### `detect.py` — GPU detection + tracking

Runs YOLO26l with ByteTrack or BoT-SORT (pipeline defaults: confidence 0.05, 960px input) and writes one `.jsonl` sidecar per chunk with every detection: frame, class, track ID, confidence and box. It filters nothing, so all decisions happen at render time without re-running the GPU pass. Sidecars are named per tracker, so runs with different trackers sit side by side.

### `render.py` — the HUD

Reads a chunk, its detection sidecar and its GPS sidecar, and draws:

- **Boxes and track IDs** with a live leaderboard of object counts (Russian or English labels)
- **GTA-style minimap** on real OpenStreetMap streets: heading-up, tilted, glowing route, north badge, speed and distance, with a custom car marker
- **Whole-drive overview map** showing the route so far
- **Stats card** with current, average and max altitude and speed
- **Weather card** with town, temperature and conditions from Open-Meteo (free, no API key), cached per area and day

Filtering (confidence floor, minimum track length, class groups like `vehicles` / `road` / `animals`) is applied here. Every overlay can be turned off with a flag (`--no-map`, `--no-overview`, `--no-stats`, `--no-weather`, `--no-leaderboard`); run `python render.py -h` for the full list.

### `render_parallel.py` — render a whole drive fast

Pass 1 walks the chunks in order and works out what each one starts with: leaderboard counts, distance driven and stats totals. Pass 2 renders the chunks in parallel, each handed its starting state, so the result matches a one-at-a-time render.

### Audio, music and the final video

- `spotify_recent.py` pulls the songs played during the drive (Spotify sign-in with PKCE, no client secret; the login is saved to `~/.driveby_spotify.json`, outside the repo). Spotify only keeps the last 50 plays, so run it the same day.
- `merge_spotify.py` fills in songs from a play log kept on the Pi, for drives longer than 50 songs.
- `finalize.py` adds the matching window of cabin mic audio (high-passed and lightly denoised) and a now-playing card with album art, title and artist. Uses NVENC when available.
- `join_drive.py` joins the finished chunks into one video for the whole drive.
- `pip_clips.py` pops phone clips into a rounded picture-in-picture box at chosen times, labelled with the date they were recorded.

### Utilities

- `snapshots.py` saves one photo of each tracked object at its highest-confidence frame, skipping road vehicles by default.
- `fetch_weather.py` pre-fetches weather for a drive folder.
- `fix_chunk_clock.py` repairs chunks recorded while the Pi's clock was wrong, using GPS time.
- `preview_overview.py` previews the whole-drive overview map without rendering video.

### Setup

- Python venv with `ultralytics`, `opencv-python`, `pillow` and `numpy` (CUDA build of PyTorch); `truststore` is optional
- `ffmpeg` and `ffprobe` on PATH
- Set `PY=` at the top of `process_driveby.bat` to your venv's `python.exe`

## Privacy

Recordings, audio, and GPS logs contain location data. They're saved outside this folder and excluded by `.gitignore`.
