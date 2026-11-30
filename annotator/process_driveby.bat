@echo off
REM ============================================================
REM  DriveBy - one-click pipeline
REM  Remux .h264 -> .mp4, detect, render (continuous counts),
REM  snapshots, Spotify songs, final videos with audio.
REM  Skips finished work, so it is safe to stop and re-run.
REM ============================================================

setlocal enabledelayedexpansion

REM ---------- SETTINGS ----------
set "FOLDER="
if not "%~1"=="" set "FOLDER=%~1"
if not defined FOLDER set /p "FOLDER=Drag a project folder here and press Enter: "
set "FOLDER=%FOLDER:"=%"
if not exist "%FOLDER%\" (echo Folder not found: %FOLDER% & pause & exit /b 1)
set "PY=C:\Users\ndarl\driveby-env\Scripts\python.exe"
REM scripts live next to this .bat (the repo's annotator folder)
set "SCRIPTS=%~dp0"
if "%SCRIPTS:~-1%"=="\" set "SCRIPTS=%SCRIPTS:~0,-1%"
set "FPS=30"
set "DET_CONF=0.05"
set "DET_IMGSZ=960"
set "MODEL=yolo26l.pt"
set "REN_CONF=0.4"
set "REN_MINFRAMES=30"
REM extra render options, e.g. --marker ufo --marker-size 0.3
set "REN_OPTS=--marker ufo --marker-size 0.3"
REM chunks rendered at the same time (each uses about 1 CPU core and 1-2 GB RAM)
set "WORKERS=6"
REM extra finalize options, e.g. --mic-gain 0.6
set "FIN_OPTS="
REM ------------------------------

echo.
echo ===========================================
echo   DriveBy pipeline
echo   folder:  %FOLDER%
echo   scripts: %SCRIPTS%
echo   started: %DATE% %TIME%
echo ===========================================

cd /d "%FOLDER%" || (echo Could not open %FOLDER% & pause & exit /b 1)

REM ---------------------------------------------------------
REM  STEP 1 - remux any .h264 that has no .mp4 yet
REM ---------------------------------------------------------
echo.
echo --- STEP 1: remux ---
set /a NREMUX=0
for %%F in (*.h264) do (
    if not exist "%%~nF.mp4" (
        echo   remuxing %%~nxF
        ffmpeg -hide_banner -loglevel error -framerate %FPS% -i "%%F" -c copy "%%~nF.mp4"
        if errorlevel 1 (echo   [FAILED] %%~nxF) else (set /a NREMUX+=1)
    )
)
echo   %NREMUX% file^(s^) remuxed

REM ---------------------------------------------------------
REM  STEP 2 - detect. Skips anything that already has a sidecar.
REM ---------------------------------------------------------
echo.
echo --- STEP 2: detect ---
"%PY%" "%SCRIPTS%\detect.py" "%FOLDER%" --model %MODEL% --conf %DET_CONF% --imgsz %DET_IMGSZ%

REM ---------------------------------------------------------
REM  STEP 3 - render, several chunks at once. Counts, distance and
REM  stats still carry across the whole drive. Skips chunks that
REM  already have an .annotated.mp4.
REM ---------------------------------------------------------
echo.
echo --- STEP 3: render (%WORKERS% at a time) ---
"%PY%" "%SCRIPTS%\fetch_weather.py" "%FOLDER%"
"%PY%" "%SCRIPTS%\render_parallel.py" "%FOLDER%" --workers %WORKERS% --conf %REN_CONF% --min-frames %REN_MINFRAMES% %REN_OPTS%

REM ---------------------------------------------------------
REM  STEP 4 - snapshots of non-road-vehicle objects
REM ---------------------------------------------------------
echo.
echo --- STEP 4: snapshots ---
if exist "%FOLDER%\snapshots\" (
    echo   snapshots folder exists, skipped
) else (
    "%PY%" "%SCRIPTS%\snapshots.py" "%FOLDER%" --conf %REN_CONF% --min-frames %REN_MINFRAMES%
)

REM ---------------------------------------------------------
REM  STEP 5 - Spotify songs (last 50 plays; run the same day)
REM ---------------------------------------------------------
echo.
echo --- STEP 5: spotify ---
if exist "%FOLDER%\spotify_tracks.json" (
    echo   spotify_tracks.json exists, skipped
) else (
    "%PY%" "%SCRIPTS%\spotify_recent.py" "%FOLDER%"
    if errorlevel 1 echo   [spotify step failed - continuing without songs]
)

REM ---------------------------------------------------------
REM  STEP 6 - final videos: mic audio + now-playing box
REM ---------------------------------------------------------
echo.
echo --- STEP 6: finalize ---
"%PY%" "%SCRIPTS%\finalize.py" "%FOLDER%" %FIN_OPTS%
"%PY%" "%SCRIPTS%\join_drive.py" "%FOLDER%"

echo.
echo ===========================================
echo   DONE  %DATE% %TIME%
echo ===========================================
echo.
pause
