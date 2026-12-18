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


def write_index():
    """out/sites.js lists the streets the HTML tools can open."""
    import json
    out = ROOT / "out"
    names = sorted(d.name for d in out.iterdir() if d.is_dir() and (d / "reference.jpg").exists())
    counted = [n for n in names if (out / n / "counter_data.js").exists()]       # streets counters.html can show
    (out / "sites.js").write_text("window.SITES = " + json.dumps(names) + ";\nwindow.COUNTER_SITES = " + json.dumps(counted) + ";")
