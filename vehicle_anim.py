"""One position a second for every counted vehicle, for the map animation (animate.html).

    .venv\\Scripts\\python.exe vehicle_anim.py "Georgia Tavern Rd"

analyze.py writes animation.js from the raw tracks: one dot per piece of track, so a vehicle the tracker lost
and found again is two dots with nothing in between. This script writes the same kind of file from the vehicle
table of vehicles.py: one dot per vehicle that counts in the totals, along its whole path, with the stretches
that were filled in (not seen) marked, and with its number and movement. animate.html plays this file for a
street that has one, and animation.js for the others.

Needs a georeference ("<street> georef.json", so that vehicle_points.csv.gz has lat and lon). Without one nothing
is written. Positions further from the control points than "max_range_m" of the georeference are left out, as in
animation.js: out there a pixel is many metres. A path is shown from its first to its last point within that range.

Reads   out/<street>/vehicles.csv, out/<street>/vehicle_points.csv.gz (vehicles.py), "<street> georef.json",
        "<street> lines.json" (clock)
Writes  out/<street>/vehicle_animation.js
  (window.STREET_VEH_ANIM = window.STREET_VEH_ANIM || {})["<street>"] = {
    "name", "start_clock", "duration_s" (video seconds), "clock_rate" (clock seconds per video second),
    "hours": the tracked clock windows (only for a street tracked for some hours),
    "origin": {"lat", "lon"}, "m_per_deg": [north, east]      as in animation.js
    "movements": ["NBT", ...], "cls": ["car", ...],
    "left_out": {"double counts": n, "no path to draw": n}    vehicles of the table that are not in "vehicles": the second
                                                             count of a vehicle already counted; a counted vehicle with
                                                             less than one second of path within range
    "vehicles": [[vehicle, movement index, class index, start, [e, n, de, dn, de, dn, ...], [seen, filled, seen, ...]], ...]
                 start          video seconds of its first position; one position a second from there on. A path is cut
                                to whole seconds, the part of a second left over taken off its two ends alike
                 positions      decimetres east and north of the origin; the first pair as it is, every later pair as
                                the step from the one before (as in animation.js)
                 run lengths    of positions that were seen, filled in, seen, ... (the first run is seen and may be 0)
  }
A position is the mean of the path's points within 0.4 s of that moment (less at the two ends of a path, where there
are no points on one side), which takes the tracker's jitter out without cutting the corner of a turn.
"""
import argparse
import json

import numpy as np
import pandas as pd

from analyze import M_PER_DEG_LAT, M_PER_DEG_LON
from sitepaths import clock_rate, pick

HALF = 0.45               # points up to 0.4 s either side of a moment make its position


def build(site):
    """The data for vehicle_animation.js, or None (with the reason printed) for a street that cannot have one."""
    table, points = site.out / "vehicles.csv", site.out / "vehicle_points.csv.gz"
    if not table.exists() or not points.exists():
        print(f'{site.name}: no vehicle table - run vehicles.py "{site.name}" first; vehicle_animation.js not written')
        return None
    if not site.georef.exists():
        print(f"{site.name}: no georeference, so no positions on the map; vehicle_animation.js not written")
        return None
    georef, cfg = json.loads(site.georef.read_text(encoding="utf-8")), json.loads(site.lines.read_text(encoding="utf-8"))
    V = pd.read_csv(table, keep_default_na=False)
    P = pd.read_csv(points, usecols=["vehicle", "time_s", "src", "lat", "lon"])
    duration = float(P.time_s.max()) if len(P) else 0.0
    P = P.dropna(subset=["lat", "lon"])
    if not len(P):
        print(f"{site.name}: the vehicle paths have no lat and lon (made without the georeference?); vehicle_animation.js not written")
        return None

    pairs = georef["pairs"]                                  # the same origin and scale as analyze.export_animation
    lat0, lon0 = float(np.mean([p["lat"] for p in pairs])), float(np.mean([p["lon"] for p in pairs]))
    kx = M_PER_DEG_LON * np.cos(np.radians(lat0))
    P = P.assign(e=(P.lon - lon0) * kx, n=(P.lat - lat0) * M_PER_DEG_LAT).sort_values(["vehicle", "time_s"], kind="stable")
    near_enough = (np.hypot(P.e, P.n) < georef.get("max_range_m", 150)).to_numpy()          # far-field points project unreliably

    movements = list(pd.unique(V.movement[V.movement != ""]))
    classes = ["car", "truck", "bus", "motorcycle", "bicycle"]
    classes += [c for c in pd.unique(V.cls) if c not in classes]
    counted = V[(V.counted == 1) & (V.movement != "")].set_index("vehicle")
    vid, t, e, n, src = (P[c].to_numpy() for c in ("vehicle", "time_s", "e", "n", "src"))
    bounds = np.flatnonzero(np.r_[True, vid[1:] != vid[:-1], True])
    rows = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        v = int(vid[a])
        if v not in counted.index:
            continue
        ok = near_enough[a:b]
        if ok.sum() < 2:
            continue
        tt = t[a:b][ok]                                      # the path from its first to its last point within range; out of range in between, it is drawn straight across
        whole = np.floor(tt[-1] - tt[0] + 1e-6)              # whole seconds the path lasts; the rest is trimmed off its two ends alike
        if whole < 1:                                        # two positions make a path the page can move a dot along
            continue
        ts = np.round(tt[0] + (tt[-1] - tt[0] - whole) / 2, 2) + np.arange(whole + 1)
        half = np.minimum(HALF, np.minimum(ts - tt[0], tt[-1] - ts) + 0.05)                 # as far forward as back, so an end of the path is not pulled inward
        lo, hi = np.searchsorted(tt, ts - half - 1e-6), np.searchsorted(tt, ts + half + 1e-6, "right")
        got = hi > lo
        pos = []
        for c in (e[a:b][ok], n[a:b][ok]):
            cs = np.r_[0.0, np.cumsum(c)]
            pos.append(np.where(got, (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1), np.interp(ts, tt, c)))
        j = np.clip(np.searchsorted(t[a:b], ts - 0.05), 0, b - a - 1)
        seen = src[a:b][j] == 1                                                              # the path's own point at that moment, in range or not
        seen &= ~((j > 0) & (t[a:b][j] - t[a:b][np.maximum(j - 1, 0)] > 0.25))              # inside a hole vehicles.py left open: not seen, drawn straight across
        edges = np.flatnonzero(np.r_[True, seen[1:] != seen[:-1], True])
        runs = np.diff(edges).tolist()
        if not seen[0]:
            runs = [0] + runs
        q = np.round(np.c_[pos[0], pos[1]] * 10).astype(int)
        q[1:] -= q[:-1].copy()                                                               # delta-encode
        row = counted.loc[v]
        rows.append([v, movements.index(row.movement), classes.index(row.cls), round(float(ts[0]), 2), q.ravel().tolist(), runs])
    rows.sort(key=lambda r: (r[3], r[0]))
    data = {"name": site.name, "start_clock": cfg["start_clock"], "duration_s": duration, "clock_rate": clock_rate(cfg),
            "origin": {"lat": lat0, "lon": lon0}, "m_per_deg": [M_PER_DEG_LAT, kx], "movements": movements, "cls": classes,
            "left_out": {"double counts": int((V.counted != 1).sum()), "no path to draw": len(counted) - len(rows)}, "vehicles": rows}
    if cfg.get("hours"):                                     # only these clock-time windows were tracked; the page says so in between
        data["hours"] = list(cfg["hours"])
    return data


def write(site):
    """Write out/<street>/vehicle_animation.js from the street's vehicle table. Returns its path, or None if it has no georeference."""
    data = build(site)
    if data is None:
        return None
    path = site.out / "vehicle_animation.js"
    path.write_text("(window.STREET_VEH_ANIM = window.STREET_VEH_ANIM || {})[" + json.dumps(site.name) + "] = "
                    + json.dumps(data, separators=(",", ":")) + ";", encoding="utf-8")
    left = data["left_out"]
    print(f"{site.name}: {len(data['vehicles']):,} vehicles in the animation; left out {left['double counts']:,} double counts and "
          f"{left['no path to draw']:,} counted vehicles with no path to draw (under one second within range) -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Georgia Tavern Rd"')
    write(pick(ap.parse_args().site))
