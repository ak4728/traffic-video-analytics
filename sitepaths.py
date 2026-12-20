"""Where each street's files live. A "site" is named after its video: "Aldrich Rd.mp4" -> "Aldrich Rd".

    <site>.mp4                      the video
    <site> georef.json              control points saved by the georef tool
    <site> lines.json               count lines
    <site> satflow.json             saturation flow approaches
    <site> counters.json            virtual counters
    out/<site>/                     everything computed for that street
    out/<site>/<site> trajectories.csv, <site> tracks.csv   the trajectory deliverables
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")


class Site:
    def __init__(self, name):
        p = Path(str(name))
        self.name = p.stem if p.suffix.lower() in VIDEO_EXT else p.name
        videos = [ROOT / f"{self.name}{e}" for e in VIDEO_EXT if (ROOT / f"{self.name}{e}").exists()]
        self.video = videos[0] if videos else ROOT / f"{self.name}.mp4"
        self.out = ROOT / "out" / self.name
        self.georef = ROOT / f"{self.name} georef.json"
        self.lines = ROOT / f"{self.name} lines.json"
        self.satflow = ROOT / f"{self.name} satflow.json"
        self.counters = ROOT / f"{self.name} counters.json"
        self.refcount = ROOT / f"{self.name} reference count.csv"      # optional: somebody else's count to compare with
        self.raw = self.out / "tracks_raw.csv"
        if not self.raw.exists() and self.raw.with_name("tracks_raw.csv.gz").exists():
            self.raw = self.raw.with_name("tracks_raw.csv.gz")     # the published, compressed copy; pandas reads it directly
        self.motion = self.out / "camera_motion.csv"
        self.reference = self.out / "reference.jpg"
        self.trajectories = self.out / f"{self.name} trajectories.csv"
        self.tracks = self.out / f"{self.name} tracks.csv"


def pick(arg=None):
    """Site from a command-line argument, or the only video in the folder."""
    if arg:
        return Site(arg)
    videos = sorted(p for p in ROOT.iterdir() if p.suffix.lower() in VIDEO_EXT)
    if len(videos) == 1:
        return Site(videos[0].name)
    raise SystemExit("say which street: " + ", ".join(f'"{v.stem}"' for v in videos) if videos else "no video found")


def tracked(cfg, quarters):
    """True for each 15-minute interval (given by its start) that lies inside the hours that were tracked.

    "hours": ["07:00-09:00", "16:00-18:00"] in a street's settings file names the clock-time windows the video
    was tracked for (track.py --hours). Without it the whole video was. An interval outside the windows was
    never looked at, so it is left out of every table instead of being reported as a count of zero."""
    import re

    import numpy as np
    import pandas as pd
    quarters = pd.DatetimeIndex(quarters)
    if not cfg.get("hours"):
        return np.ones(len(quarters), bool)
    minute = np.asarray(quarters.hour * 60 + quarters.minute)
    on = np.zeros(len(quarters), bool)
    for text in cfg["hours"]:
        m = re.fullmatch(r"(\d{1,2}):?(\d{2})-(\d{1,2}):?(\d{2})", text.strip())
        if not m:
            raise SystemExit(f'cannot read "hours" entry "{text}" - write it like 07:00-09:00')
        on |= (minute >= int(m[1]) * 60 + int(m[2])) & (minute + 15 <= int(m[3]) * 60 + int(m[4]))
    return on


def clock_rate(cfg):
    """Clock seconds per video second. The clock burned into the picture and the frame count can drift apart over
    a day; "clock_check": {"video_s": 43201.8, "clock": "2025-04-22 19:00:00"} in a settings file is a second
    moment, late in the video, to fit the clock to. Without it one video second is one clock second."""
    import pandas as pd
    chk = cfg.get("clock_check")
    if not chk:
        return 1.0
    return (pd.Timestamp(chk["clock"]) - pd.Timestamp(cfg["start_clock"])).total_seconds() / float(chk["video_s"])


def stretches(on):
    """[[first, one past last], ...] for each run of True: how the pages are told which intervals were tracked."""
    import numpy as np
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(on, int), 0]))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


def write_index():
    """out/sites.js lists the streets the HTML tools can open."""
    import json
    out = ROOT / "out"
    names = sorted(d.name for d in out.iterdir() if d.is_dir() and (d / "reference.jpg").exists())
    counted = [n for n in names if (out / n / "counter_data.js").exists()]       # streets counters.html can show
    hours = {n: covered(n) for n in names}
    (out / "sites.js").write_text("window.SITES = " + json.dumps(names) + ";\nwindow.COUNTER_SITES = " + json.dumps(counted) +
                                  ";\n// clock-time windows each street has results for, in seconds of the day (the page with the tabs greys out a peak hour outside them)"
                                  "\nwindow.SITE_HOURS = " + json.dumps(hours, separators=(",", ":")) + ";")


def covered(name):
    """[[from, to], ...] in clock seconds of the day that a street has results for: its "hours" where they are given, else
    from its start_clock for the length of the video (clock_check, or the video itself), taken over its settings files."""
    import json
    import re
    spans = []
    for f in (ROOT / f"{name} lines.json", ROOT / f"{name} counters.json"):
        try:
            cfg = json.loads(f.read_text(encoding="utf-8"))
            h, m, sec = (int(v) for v in cfg["start_clock"].split(" ")[1].split(":"))
        except Exception:
            continue
        start = h * 3600 + m * 60 + sec
        if cfg.get("hours"):
            for text in cfg["hours"]:
                g = re.fullmatch(r"(\d{1,2}):?(\d{2})-(\d{1,2}):?(\d{2})", text.strip())
                if g:
                    spans.append([int(g[1]) * 3600 + int(g[2]) * 60, int(g[3]) * 3600 + int(g[4]) * 60])
            continue
        length = None
        if cfg.get("clock_check"):
            length = float(cfg["clock_check"]["video_s"]) * clock_rate(cfg)
        else:
            video = Site(name).video
            if video.exists():
                try:
                    import cv2
                    cap = cv2.VideoCapture(str(video))
                    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    cap.release()
                    length = n / fps if fps > 0 and n > 0 else None
                except Exception:
                    length = None
        if length:
            spans.append([start, int(round(start + length))])
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged
