#!/usr/bin/env python3
import tkinter as tk, subprocess, signal, os, time

REC  = ["python3", "-u", "/home/debo/record.py"]
LOG  = "/home/debo/record.log"
SIZE = 260
BIG, SMALL = ("DejaVu Sans", 34, "bold"), ("DejaVu Sans", 24, "bold")
last_tap = 0
state = "idle"          # idle | starting | recording | saving | saved
saved_until = 0

def rec_pid():
    r = subprocess.run(["pgrep", "-f", "python3 -u /home/debo/record.py"],
                       capture_output=True, text=True)
    p = r.stdout.split()
    return int(p[0]) if p else None

def elapsed(pid):
    r = subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)], capture_output=True, text=True)
    s = int(r.stdout.strip() or 0)
    return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"

def show(text, bg, font=BIG):
    lbl.config(text=text, bg=bg, font=font)

def toggle(e=None):
    global last_tap, state
    if time.time() - last_tap < 2 or state == "saving":
        return                                   # ignore double taps / taps while saving
    last_tap = time.time()
    pid = rec_pid()
    if pid:
        os.kill(pid, signal.SIGINT)
        subprocess.run(["sudo", "-n", "systemctl", "stop", "audio-log"])
        state = "saving"
        show("Saving…", "#b26a00", SMALL)
    else:
        f = open(LOG, "a")
        subprocess.Popen(REC, stdout=f, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
        subprocess.run(["sudo", "-n", "systemctl", "start", "audio-log"])
        state = "starting"
        show("Starting…", "#555555", SMALL)

def refresh():
    global state, saved_until
    pid = rec_pid()
    if pid:
        subprocess.run(["xset", "s", "reset"])   # keep the screen on while recording
    if state == "saving":
        if pid is None:
            subprocess.run(["sync"])             # everything on the card before we say so
            state, saved_until = "saved", time.time() + 4
            show("Saved ✓", "#2e7d32", SMALL)
    elif state == "saved":
        if time.time() > saved_until:
            state = "idle"
    elif state == "starting" and time.time() - last_tap < 2:
        pass
    else:
        if pid:
            state = "recording"
            show(f"STOP\n{elapsed(pid)}", "#c62828")
        else:
            state = "idle"
            show("DriveBy", "#2e7d32")
    root.after(1000, refresh)

root = tk.Tk()
root.overrideredirect(True)
root.attributes("-topmost", True)
W, H = root.winfo_screenwidth(), root.winfo_screenheight()
root.geometry(f"{SIZE}x{SIZE}+{W-SIZE-40}+{H-SIZE-80}")
lbl = tk.Label(root, text="DriveBy", fg="white", bg="#2e7d32", font=BIG, wraplength=SIZE-20, justify="center")
lbl.pack(fill="both", expand=True)
lbl.bind("<Button-1>", toggle)
refresh()
root.mainloop()
