"""Turn raw tracks into vehicle counts and trajectory outputs.

    .venv\\Scripts\\python.exe analyze.py "Aldrich Rd"

Reads  out/<street>/tracks_raw.csv     (from track.py)
       out/<street>/camera_motion.csv  (from stabilize.py; optional but recommended)
       <street> lines.json             (count lines, in out/<street>/reference.jpg pixels)
       <street> georef.json            (from the georef tool; optional)

A vehicle is counted when its track crosses a count line in that line's
count_direction ("left"/"right"/"up"/"down" in the image, or "both"). Each track is
counted at most once per line. Re-run freely after editing lines.json; it takes seconds.

Optional in lines.json:
  "point": "bottom" on a line   the bottom centre of the box (where the wheels are) has to cross, not its middle
  "clock_check": {"video_s": .., "clock": ".."}   the clock shown at a later point in the video, for a video
                                that runs slightly fast or slow
  "hours": ["07:00-09:00", ..]  only these clock hours were tracked: nothing is reported outside them
Optional in georef.json:
  "lens": {"center": [x, y], "f": .., "k1": ..}   a wide lens bends straight lines, and then no set of control
                                points fits. Each pixel is first moved out from the centre by 1 + k1 (r / f)^2
  "max_range_m": 150            how far from the control points a position is still shown in the animation. Less
                                for a low camera, whose far field lands metres off the road

Writes to out/<street>/:
  crossings.csv           one row per counted vehicle (line, class, clock time)
  counts_total.csv        totals per line and vehicle class
  counts_15min.csv        15-minute volumes per line and class
  <street> tracks.csv         one row per moving vehicle track (street, direction, class, times)
  <street> trajectories.csv   every point of every moving track: street, direction, reference-view
                              pixels (x,y = box centre; gx,gy = ground point) and lat,lon once georeferenced
  animation.js            compact positions for animate.html (needs the georef)
  georef_data.js          sample of tracks for the georeferencing tool (georef.html)
  trajectories.png        all trajectories drawn over the reference view
  volume_15min.png        volume over the day per count line
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sitepaths import clock_rate, pick, tracked, write_index

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIRS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}


def stabilize(df, motion_csv, xcol, ycol):
    """Map image points to the reference view using the time-varying homography."""
    m = pd.read_csv(motion_csv)
    t = df.time_s.to_numpy()
    H = [np.interp(t, m.time_s, m[f"h{i}{j}"]) for i in range(3) for j in range(3)]
    x, y = df[xcol].to_numpy(), df[ycol].to_numpy()
    w = H[6] * x + H[7] * y + H[8]
    return (H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w


M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0


def straighten(x, y, lens):
    """Undo a wide lens: move each pixel out from the centre by 1 + k1 (r / f)^2, r its distance from the centre.
    lens = {"center": [x, y], "f": .., "k1": ..} from the georef file, or None for a lens that keeps lines straight."""
    if not lens:
        return x, y
    cx, cy = lens["center"]
    s = 1 + lens["k1"] * ((x - cx) ** 2 + (y - cy) ** 2) / lens["f"] ** 2
    return cx + (x - cx) * s, cy + (y - cy) * s


def georeference(gx, gy, georef):
    """Reference-view pixels -> lat/lon, from the control points saved by georef.html."""
    pairs = georef["pairs"]
    lat0, lon0 = np.mean([p["lat"] for p in pairs]), np.mean([p["lon"] for p in pairs])
    kx = M_PER_DEG_LON * np.cos(np.radians(lat0))
    src = np.float64([p["px"] for p in pairs])
    src = np.c_[straighten(src[:, 0], src[:, 1], georef.get("lens"))]
    gx, gy = straighten(gx, gy, georef.get("lens"))
    dst = np.float64([[(p["lon"] - lon0) * kx, (p["lat"] - lat0) * M_PER_DEG_LAT] for p in pairs])
    H, _ = cv2.findHomography(src, dst, 0)
    w = H[2, 0] * gx + H[2, 1] * gy + H[2, 2]
    near = np.sign((H[2, 0] * src[:, 0] + H[2, 1] * src[:, 1] + H[2, 2]).sum())
    w = np.where(w * near > 0, w, np.nan)                   # a point above the horizon would land behind the camera: no position
    e = (H[0, 0] * gx + H[0, 1] * gy + H[0, 2]) / w
    n = (H[1, 0] * gx + H[1, 1] * gy + H[1, 2]) / w
    return lat0 + n / M_PER_DEG_LAT, lon0 + e / kx


ANIM_DIRS = ["NB", "SB", "EB", "WB", ""]
ANIM_CLS = ["car", "truck", "bus", "motorcycle", "bicycle"]


def export_animation(df, tr, georef, name, start_clock, path, hours=None):
    """Compact 1-second positions for animate.html: decimetres east/north of the georef origin."""
    pairs = georef["pairs"]
    lat0, lon0 = float(np.mean([p["lat"] for p in pairs])), float(np.mean([p["lon"] for p in pairs]))
    kx = M_PER_DEG_LON * np.cos(np.radians(lat0))
    e, n = (df.lon.to_numpy() - lon0) * kx, (df.lat.to_numpy() - lat0) * M_PER_DEG_LAT
    t, tid = df.time_s.to_numpy(), df.track_id.to_numpy()
    ok = np.flatnonzero(np.hypot(e, n) < georef.get("max_range_m", 150))   # far-field points project unreliably
    bounds = np.flatnonzero(np.r_[True, tid[ok][1:] != tid[ok][:-1], True])
    kern = np.array([0.25, 0.5, 0.25])
    tracks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        i = ok[a:b]
        if t[i[-1]] - t[i[0]] < 2:
            continue
        ts = np.arange(np.ceil(t[i[0]]), t[i[-1]] + 1e-9, 1.0)
        pts = []
        for v in (e[i], n[i]):
            s = np.interp(ts, t[i], v)
            pts.append(np.convolve(np.pad(s, 1, mode="edge"), kern, mode="valid"))   # light smoothing
        q = np.round(np.c_[pts[0], pts[1]] * 10).astype(int)
        q[1:] -= q[:-1].copy()                                                       # delta-encode
        row = tr.loc[tid[i[0]]]
        tracks.append([int(ts[0]), ANIM_DIRS.index(row.direction), ANIM_CLS.index(row.cls), q.ravel().tolist()])
    tracks.sort(key=lambda r: r[0])
    data = {"name": name, "start_clock": start_clock, "duration_s": float(t.max()), "origin": {"lat": lat0, "lon": lon0},
            "m_per_deg": [M_PER_DEG_LAT, kx], "dirs": ANIM_DIRS, "cls": ANIM_CLS, "tracks": tracks}
    if hours:                                               # only these clock-time windows were tracked; the page says so in between
        data["hours"] = list(hours)
    path.write_text("(window.STREET_ANIM = window.STREET_ANIM || {})[" + json.dumps(name) + "] = "
                    + json.dumps(data, separators=(",", ":")) + ";")


def crossings(df, line):
    """First crossing of the line per track, in the wanted direction. df sorted by track, frame."""
    p1, p2 = np.array(line["p1"], float), np.array(line["p2"], float)
    d = p2 - p1
    bottom = line.get("point", "center") == "bottom"        # the ground point crosses, not the middle of the box
    x, y, tid = (df.gx if bottom else df.x).to_numpy(), (df.gy if bottom else df.y).to_numpy(), df.track_id.to_numpy()
    side = d[0] * (y - p1[1]) - d[1] * (x - p1[0])
    same = tid[1:] == tid[:-1]
    flip = same & (np.sign(side[1:]) != np.sign(side[:-1])) & (side[1:] != side[:-1])
    i = np.flatnonzero(flip)
    # the step a->b must hit the segment p1..p2 itself, not just the infinite line
    f = side[i] / (side[i] - side[i + 1])
    ix, iy = x[i] + f * (x[i + 1] - x[i]), y[i] + f * (y[i + 1] - y[i])
    u = ((ix - p1[0]) * d[0] + (iy - p1[1]) * d[1]) / (d @ d)
    ok = (u >= 0) & (u <= 1)
    want = line.get("count_direction", "both")
    if want != "both":
        vx, vy = DIRS[want]
        ok &= ((x[i + 1] - x[i]) * vx + (y[i + 1] - y[i]) * vy) > 0
    hit = df.iloc[i[ok] + 1][["track_id", "frame", "time_s"]].drop_duplicates("track_id")
    return hit.assign(line=line["name"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd" (optional when the folder has one video)')
    args = ap.parse_args()
    site = pick(args.site)
    args.tracks, args.motion, args.config, args.background, args.georef = site.raw, site.motion, site.lines, site.reference, site.georef
    out = site.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(args.config).read_text())
    t0, rate = pd.Timestamp(cfg["start_clock"]), clock_rate(cfg)

    df = pd.read_csv(args.tracks)
    df["cx"], df["cy"] = (df.x1 + df.x2) / 2, (df.y1 + df.y2) / 2
    if Path(args.motion).exists():
        df["x"], df["y"] = stabilize(df, args.motion, "cx", "cy")
        # ground point = bottom centre of the box; this is what gets projected onto the map
        df["gx"], df["gy"] = stabilize(df, args.motion, "cx", "y2")
    else:
        print("no camera motion file - using raw image coordinates")
        df["x"], df["y"], df["gx"], df["gy"] = df.cx, df.cy, df.cx, df.y2
    df = df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)

    # one row per track; class = the label with the most total confidence
    g = df.groupby("track_id")
    tr = g.agg(n_points=("frame", "size"), t_start=("time_s", "first"), t_end=("time_s", "last"),
               x_start=("x", "first"), y_start=("y", "first"), x_end=("x", "last"), y_end=("y", "last"))
    tr["travel_px"] = np.hypot(g.x.max() - g.x.min(), g.y.max() - g.y.min())
    cls = df.groupby(["track_id", "cls"]).conf.sum().reset_index().sort_values("conf").drop_duplicates("track_id", keep="last")
    tr["cls"] = cls.set_index("track_id").cls
    # drop parked vehicles and short detector flicker
    tr = tr[(tr.n_points >= cfg.get("min_points", 8)) & (tr.travel_px >= cfg.get("min_travel_px", 40))].copy()
    df = df[df.track_id.isin(tr.index)]

    cr = pd.concat([crossings(df, ln) for ln in cfg["lines"]], ignore_index=True)
    cr["cls"] = cr.track_id.map(tr.cls)
    cr["clock"] = t0 + pd.to_timedelta(cr.time_s * rate, unit="s")
    cr = cr[tracked(cfg, cr.clock.dt.floor("15min"))]       # with "hours" in the lines file: nothing is reported outside the hours that were tracked
    cr = cr.sort_values("time_s")[["line", "clock", "time_s", "frame", "track_id", "cls"]]
    cr.assign(clock=cr.clock.dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(out / "crossings.csv", index=False)

    total = cr.pivot_table(index="line", columns="cls", values="track_id", aggfunc="count", fill_value=0)
    total["total"] = total.sum(axis=1)
    total.to_csv(out / "counts_total.csv")

    cr["bin"] = cr.clock.dt.floor("15min")
    q = cr.pivot_table(index="bin", columns=["line", "cls"], values="track_id", aggfunc="count", fill_value=0)
    per_line = cr.pivot_table(index="bin", columns="line", values="track_id", aggfunc="count", fill_value=0)
    full = pd.date_range(t0.floor("15min"), (t0 + pd.to_timedelta(df.time_s.max() * rate, unit="s")).floor("15min"), freq="15min")
    full = full[tracked(cfg, full)]
    q, per_line = q.reindex(full, fill_value=0), per_line.reindex(full, fill_value=0)
    flat = q.copy()
    flat.columns = [f"{a} | {b}" for a, b in q.columns]
    for name in per_line:
        flat[f"{name} | total"] = per_line[name]
    flat.rename_axis("interval_start").to_csv(out / "counts_15min.csv")

    tr["clock_start"] = (t0 + pd.to_timedelta(tr.t_start * rate, unit="s")).dt.strftime("%H:%M:%S")
    tr["lines_crossed"] = cr.groupby("track_id").line.agg("; ".join)
    tr["lines_crossed"] = tr.lines_crossed.fillna("")
    cols = ["frame", "time_s", "track_id", "cls", "x", "y", "gx", "gy"]
    df = df.round({"x": 1, "y": 1, "gx": 1, "gy": 1})
    if Path(args.georef).exists():
        lat, lon = georeference(df.gx.to_numpy(), df.gy.to_numpy(), json.loads(Path(args.georef).read_text()))
        df["lat"], df["lon"] = np.round(lat, 7), np.round(lon, 7)
        cols += ["lat", "lon"]

    # name every trajectory after its street, and give it a travel direction:
    # the count line it crossed if any, otherwise the compass bearing of its net movement
    tr["street"] = site.name
    line_dir = {ln["name"]: ln.get("direction") for ln in cfg["lines"]}
    tr["direction"] = cr.drop_duplicates("track_id").set_index("track_id").line.map(line_dir)
    if "lat" in df:
        ends = df.groupby("track_id").agg(la0=("lat", "first"), lo0=("lon", "first"), la1=("lat", "last"), lo1=("lon", "last"))
        # "northbound_bearing" in lines.json: the compass bearing northbound traffic really drives on, for a road that
        # does not run north-south (side-street traffic at 45 degrees would otherwise be split between two directions)
        brg = (np.degrees(np.arctan2((ends.lo1 - ends.lo0) * np.cos(np.radians(ends.la0)), ends.la1 - ends.la0))
               - cfg.get("northbound_bearing", 0)) % 360
        compass = pd.Series(np.array(["NB", "EB", "SB", "WB"])[((brg + 45) // 90 % 4).astype(int)], index=ends.index)
        tr["direction"] = tr.direction.fillna(compass)
    tr["direction"] = tr.direction.fillna("")
    df["street"], df["direction"] = site.name, df.track_id.map(tr.direction)
    tr.round(1).to_csv(site.tracks)
    df[cols[:4] + ["street", "direction"] + cols[4:]].to_csv(site.trajectories, index=False)
    if "lat" in df:
        export_animation(df, tr, json.loads(Path(args.georef).read_text()), site.name, cfg["start_clock"], out / "animation.js", hours=cfg.get("hours"))
    write_index()

    # ---- trajectories over the reference view ----
    bg = cv2.cvtColor(cv2.imread(args.background), cv2.COLOR_BGR2RGB)
    h, w = bg.shape[:2]
    fig, ax = plt.subplots(figsize=(w / 50, h / 50), dpi=150)
    ax.imshow(bg, alpha=0.75)
    names = [ln["name"] for ln in cfg["lines"]]
    first_line = cr.drop_duplicates("track_id").set_index("track_id").line
    rng = np.random.default_rng(0)

    # ---- sample of tracks for the georeferencing tool ----
    ids = tr.index.to_numpy()
    if len(ids) > 3000:
        ids = rng.choice(ids, 3000, replace=False)
    sample = []
    for tid, p in df[df.track_id.isin(ids)].groupby("track_id"):
        pts = p[["gx", "gy"]].to_numpy()
        pts = np.vstack([pts[::3], pts[-1:]])
        name = first_line.get(tid)
        sample.append({"l": names.index(name) if name in names else -1, "c": tr.cls[tid],
                       "p": [round(float(v), 1) for v in pts.ravel()]})
    data = {"image": {"w": w, "h": h}, "lines": cfg["lines"], "n_tracks_total": int(len(tr)), "tracks": sample}
    (out / "georef_data.js").write_text("window.GEOREF_DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    groups = [(None, "#8a8a8a", 0.10)] + [(n, SERIES[k % 3], 0.18) for k, n in enumerate(names)]
    for name, color, alpha in groups:
        ids = tr.index[~tr.index.isin(first_line.index)] if name is None else first_line.index[first_line == name]
        if len(ids) > 2500:  # enough to show the pattern without turning into a solid blob
            ids = rng.choice(ids, 2500, replace=False)
        for _, p in df[df.track_id.isin(ids)].groupby("track_id"):
            ax.plot(p.x.to_numpy(), p.y.to_numpy(), color=color, lw=0.6, alpha=alpha, solid_capstyle="round")
    for k, ln in enumerate(cfg["lines"]):
        (xa, ya), (xb, yb) = ln["p1"], ln["p2"]
        ax.plot([xa, xb], [ya, yb], color="white", lw=4, solid_capstyle="round")
        ax.plot([xa, xb], [ya, yb], color=SERIES[k % 3], lw=2, solid_capstyle="round")
        n = int(total.loc[ln["name"], "total"]) if ln["name"] in total.index else 0
        ax.plot([], [], color=SERIES[k % 3], lw=2, label=f"{ln['name']}: {n:,} vehicles")
    ax.plot([], [], color="#8a8a8a", lw=2, label="other moving tracks (turns, cross street)")
    ax.legend(loc="lower left", fontsize=7, frameon=True, facecolor="white", edgecolor="none", labelcolor=INK)
    ax.set_xlim(0, w), ax.set_ylim(h, 0), ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out / "trajectories.png")
    plt.close(fig)

    # ---- volume over the day ----
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    complete = per_line if cfg.get("hours") else per_line.iloc[1:-1] if len(per_line) > 3 else per_line  # first/last bins may be partial
    runs = np.split(np.arange(len(complete)), np.flatnonzero(np.diff(complete.index.to_numpy()) > np.timedelta64(15, "m")) + 1)   # a line per tracked stretch
    for k, name in enumerate(names):
        if name in complete:
            for j, r in enumerate(runs):
                ax.plot(complete.index[r], complete[name].iloc[r], color=SERIES[k % 3], lw=2, label=None if j else name)
    ax.set_ylim(0, None)
    ax.set_ylabel("vehicles per 15 min", color=INK2, fontsize=9)
    ax.set_title("Vehicle volume by 15-minute interval", loc="left", color=INK, fontsize=11)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(out / "volume_15min.png")
    plt.close(fig)

    print(f"{len(tr):,} moving vehicle tracks\n")
    print(total.to_string())
    print(f"\noutputs in {out.resolve()}")


if __name__ == "__main__":
    main()
