"""Add --start-state to DriveBy render.py so chunks can be rendered in parallel.

    python patch_render_parallel.py D:\\Code\\DriveBy\\annotator\\render.py

render_parallel.py passes each chunk its starting distance and speed/altitude
totals this way (counts already use --carry-in). Backup saved as render.py.bak2.
"""
import shutil
import sys
from pathlib import Path

EDITS = [
    ("    ap.add_argument(\"--no-weather\", action=\"store_true\",\n",
     "    ap.add_argument(\"--start-state\", default=None,\n"
     "                    help=\"JSON with starting distance/stats (used by render_parallel.py)\")\n"
     "    ap.add_argument(\"--no-weather\", action=\"store_true\",\n"),
    ("                       alt_now=0.0, alt_sum=0.0, alt_n=0, alt_max=-1e9)\n",
     "                       alt_now=0.0, alt_sum=0.0, alt_n=0, alt_max=-1e9)\n"
     "    if args.start_state:\n"
     "        _ss = json.loads(Path(args.start_state).read_text())\n"
     "        args._dist_m = float(_ss.get(\"dist_m\", 0.0))\n"
     "        args._stats.update(_ss.get(\"stats\", {}))\n"),
]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    p = Path(sys.argv[1])
    src = p.read_text(encoding="utf-8")
    if "--start-state" in src:
        sys.exit("already patched - nothing to do")
    if "class Context:" not in src:
        sys.exit("apply patch_render_hud.py first")
    for old, new in EDITS:
        if src.count(old) != 1:
            sys.exit(f"stopped, nothing changed: no unique match for:\n{old[:100]}")
        src = src.replace(old, new)
    shutil.copy(p, p.with_suffix(".py.bak2"))
    p.write_text(src, encoding="utf-8")
    print(f"patched {p}")


if __name__ == "__main__":
    main()
