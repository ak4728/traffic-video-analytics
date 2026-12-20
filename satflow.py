"""Extract stop-line crossing events for saturation flow analysis.

    .venv\\Scripts\\python.exe satflow.py "Aldrich Rd"
    .venv\\Scripts\\python.exe satflow.py "Aldrich Rd" --source tracks        (the raw tracks even when vehicles.py has run)
    (then open satflow.html)

For every approach in "<street> satflow.json" this finds each vehicle's crossing time at the
measurement line (interpolated between frames), which lane it was in, and whether
the tracker saw it standing still earlier (i.e. it was in the queue).
An approach with "point": "bottom" is measured where the bottom of the vehicle's box crosses the line
(where the wheels are) instead of its centre; lanes seen from the side are told apart much better that way.
The headway / saturation flow arithmetic itself lives in satflow_calc.js so the
HTML viewer and the command line give identical numbers.

Two places the crossings can come from (--source; without it, the vehicle paths when the street has them):
  tracks     every piece of track that crosses the line, one crossing per piece. Traffic from the side street
             is told from where the piece first appeared ("side_street_origin" / "mainline_origin" boxes)
  vehicles   the vehicle paths of vehicles.py: one crossing at most per counted vehicle (double counts are
             left out), the first time its path crosses the line in the counting direction. The path is the
             point on the ground (bottom centre of the box) whatever "point" says. Traffic from the side
             street is told from the vehicle's approach: "origin": ["S"] on an approach of the satflow file
             names the legs whose vehicles are its own; without it, the leg most of the line's crossings
             come from. Each crossing also carries its movement, and whether the path was seen there or
             filled in (a filled-in crossing has a time that was never observed). A path ends with the last
             box that was whole in the picture, which at a line near the edge is a few pixels short of it:
             each path is carried straight on for half a second past its end, and a crossing made that way
             counts as not seen ("carried_on" on the approach says how many)

Reads   "<street> satflow.json", "<street> lines.json" (clock), and
        tracks:    out/<street>/tracks_raw.csv, camera_motion.csv
        vehicles:  out/<street>/vehicles.csv, vehicle_points.csv.gz, "<street> counters.json" (movement names)
Writes  out/<street>/satflow_data.js   (or --out)
        window.SATFLOW_DATA = {site, start_clock, clock_rate (clock seconds per video second), duration_s, cls, source, approaches: [{name, note, queue_method,
          lanes, lane_edges, n_lanes, pooled, events}]}   and with vehicles also: movements, legs, and on each
          approach "origin" (the legs counted as its own traffic) and "carried_on"
        events rows: [time_s, lateral position 0-1, lane, stopped earlier, from side street, class]
                     and with vehicles two more: movement (index into movements, -1 unknown), seen 1 / filled in 0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import DIRS, stabilize
from sitepaths import clock_rate, pick, write_index

CLS = ["car", "truck", "bus", "motorcycle", "bicycle"]
CARRY_S, CARRY_FROM_S = 0.5, 0.2        # vehicle paths: how far past its end a path is carried on, at the speed of its last ... seconds


def crossings(a, x, y, key):
    """Where consecutive rows of one path (same key) lie on either side of the approach's line, going its counting
    direction -> (row before the crossing, fraction of the way to the next row, position along the line 0-1)."""
    p1, p2 = np.array(a["p1"], float), np.array(a["p2"], float)
    d = p2 - p1
    side = d[0] * (y - p1[1]) - d[1] * (x - p1[0])
    flip = (key[1:] == key[:-1]) & (np.sign(side[1:]) != np.sign(side[:-1])) & (side[1:] != side[:-1])
    i = np.flatnonzero(flip)
    f = side[i] / (side[i] - side[i + 1])
    ix, iy = x[i] + f * (x[i + 1] - x[i]), y[i] + f * (y[i + 1] - y[i])
    u = ((ix - p1[0]) * d[0] + (iy - p1[1]) * d[1]) / (d @ d)
    vx, vy = DIRS[a["count_direction"]]
    keep = (u >= 0) & (u <= 1) & (((x[i + 1] - x[i]) * vx + (y[i + 1] - y[i]) * vy) > 0)
    return i[keep], f[keep], u[keep]


def slow_so_far(slow, key):
    """Number of slow rows in this path up to each row, and the row each path starts at."""
    first = np.r_[True, key[1:] != key[:-1]]
    start_idx = np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
    cs = np.cumsum(slow)
    return cs - cs[start_idx] + slow[start_idx], start_idx


def approach_out(a, ev, more=()):
    """Gives each crossing its lane; returns the approach as the pages read it."""
    lanes = a.get("lanes")
    if lanes:
        ev["lane"] = -1
        top = max(ln["u"][1] for ln in lanes)          # the lane at the far end of the line also takes u = 1
        for n, ln in enumerate(lanes):                 # (lanes may be listed in either order along the line)
            ev.loc[(ev.u >= ln["u"][0]) & (ev.u < ln["u"][1] + (ln["u"][1] == top)), "lane"] = n
    else:
        ev["lane"] = 0
    cols = [ev[c].tolist() for c in more]
    return {
        "name": a["name"], "note": a.get("note", ""), "queue_method": a.get("queue_method", "platoon"),
        "lanes": [ln["name"] for ln in lanes] if lanes else ["All lanes pooled"],
        "lane_edges": [ln["u"] for ln in lanes] if lanes else None,
        "n_lanes": len(lanes) if lanes else a.get("n_lanes", 1), "pooled": not lanes,
        # compact rows: [time_s, lateral position 0-1, lane, stopped earlier, from side street, class (, movement, seen)]
        "events": [[round(r.t, 2), round(r.u, 3), int(r.lane), int(r.stopped), int(r.side), CLS.index(r.cls)]
                   + [int(c[n]) for c in cols] for n, r in enumerate(ev.itertuples())],
    }


def from_tracks(site, cfg, args):
    df = pd.read_csv(site.raw, nrows=args.nrows)
    df["cx"], df["cy"] = (df.x1 + df.x2) / 2, (df.y1 + df.y2) / 2
    df["x"], df["y"] = stabilize(df, site.motion, "cx", "cy")
    _, df["gy"] = stabilize(df, site.motion, "cx", "y2")
    df = df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
    x, yc, yb, tid, t = df.x.to_numpy(), df.y.to_numpy(), df.gy.to_numpy(), df.track_id.to_numpy(), df.time_s.to_numpy()
    y = yc
    fr = df.frame.to_numpy()

    # "standing still": moved less than stopped_px_per_s over the previous second
    fps = int(round((fr.max() - fr.min()) / max(t.max() - t.min(), 1e-9)))     # frames a second of this video (10 on the first streets)
    k = fps
    slow = np.zeros(len(df), bool)
    ok = tid[k:] == tid[:-k]
    speed = np.hypot(x[k:] - x[:-k], y[k:] - y[:-k]) / np.maximum((fr[k:] - fr[:-k]) / fps, 0.1)
    slow[k:] = ok & (speed < cfg.get("stopped_px_per_s", 2.0))
    n_slow, start_idx = slow_so_far(slow, tid)                # slow frames in this track up to each row
    x0, y0 = x[start_idx], y[start_idx]

    out = {"duration_s": float(t.max()), "approaches": []}
    for a in cfg["approaches"]:
        y = yb if a.get("point", "center") == "bottom" else yc
        i, f, u = crossings(a, x, y, tid)
        ev = pd.DataFrame({"t": t[i] + f * (t[i + 1] - t[i]), "u": u, "track": tid[i],
                           "stopped": n_slow[i] >= fps,               # at least 1 s standing before crossing
                           "x0": x0[i], "y0": y0[i], "cls": df.cls.to_numpy()[i]})
        ev = ev.sort_values("t").drop_duplicates("track")
        so = a.get("side_street_origin")
        ev["side"] = (ev.x0 >= so["x_min"]) & (ev.y0 <= so["y_max"]) if so else False
        mo = a.get("mainline_origin")                    # alternative: everything first seen outside this box is side-street traffic
        if mo:
            ev["side"] = ~(ev.x0.between(*mo["x"]) & ev.y0.between(*mo["y"]))
        out["approaches"].append(approach_out(a, ev))
        print(f"{a['name']}: {len(ev):,} crossings, {ev.stopped.mean():.0%} seen stopped first, "
              f"{ev.side.mean():.0%} from side street")
    return out


def from_vehicles(site, cfg, args):
    files = [site.out / "vehicles.csv", site.out / "vehicle_points.csv.gz"]
    if not all(f.exists() for f in files):
        raise SystemExit(f'no vehicle paths for this street yet: run  vehicles.py "{site.name}"  first')
    veh = pd.read_csv(files[0])
    veh = veh[veh.counted == 1].set_index("vehicle")                  # a double count is another vehicle's second row
    p = pd.read_csv(files[1], usecols=["vehicle", "time_s", "x", "y", "src"])
    p = p[p.vehicle.isin(veh.index)].sort_values(["vehicle", "time_s"], kind="stable").reset_index(drop=True)
    x, y, vid, t, seen = p.x.to_numpy(), p.y.to_numpy(), p.vehicle.to_numpy(), p.time_s.to_numpy(), p.src.to_numpy() == 1
    mv = json.loads(site.counters.read_text())["movements"]
    names = list(dict.fromkeys(mv["turns"].values()))

    # "standing still": two points the tracker saw, a second apart, less than stopped_px_per_s apart
    k = max(1, int(round(1 / np.median(np.diff(t)[vid[1:] == vid[:-1]]))))     # points a second (10)
    slow = np.zeros(len(p), bool)
    span = t[k:] - t[:-k]
    ok = (vid[k:] == vid[:-k]) & seen[k:] & seen[:-k] & (span < 1.5)
    slow[k:] = ok & (np.hypot(x[k:] - x[:-k], y[k:] - y[:-k]) / np.maximum(span, 0.1) < cfg.get("stopped_px_per_s", 2.0))
    n_slow, _ = slow_so_far(slow, vid)

    # A path ends with the last box that was whole in the picture. At a line close to the edge the vehicles in the
    # near lanes are already cut off as they reach it, so their paths stop a few pixels short: each path is carried
    # straight on from its end, at the speed of its last CARRY_FROM_S seconds, for CARRY_S seconds
    n = max(1, int(round(CARRY_FROM_S * k)))
    end = np.flatnonzero(np.r_[vid[1:] != vid[:-1], True])            # the last point of each path
    end = end[end >= n]
    end = end[(vid[end - n] == vid[end]) & (t[end] > t[end - n])]
    back = end - n
    rate = CARRY_S / (t[end] - t[back])
    ex = np.column_stack([x[end], x[end] + (x[end] - x[back]) * rate]).ravel()
    ey = np.column_stack([y[end], y[end] + (y[end] - y[back]) * rate]).ravel()
    ekey = np.repeat(vid[end], 2)

    # a path can have a hole left open (vehicles.py leaves no points where it would not guess): no crossing is made up across it
    piece = np.cumsum(np.r_[True, (vid[1:] != vid[:-1]) | (np.diff(t) > 3 / k)])

    out = {"duration_s": float(t.max()), "movements": names, "legs": mv.get("legs", {}), "approaches": []}
    for a in cfg["approaches"]:
        i, f, u = crossings(a, x, y, piece)
        ev = pd.DataFrame({"t": t[i] + f * (t[i + 1] - t[i]), "u": u, "vehicle": vid[i],
                           "stopped": n_slow[i] >= k,                 # at least 1 s standing before crossing
                           "seen": (seen[i] & seen[i + 1]).astype(int),    # 0: the path was filled in where it crosses
                           "carried": False})
        i, f, u = crossings(a, ex, ey, ekey)                          # i is even: the end of path number i / 2
        e = end[i // 2]
        ev = pd.concat([ev, pd.DataFrame({"t": t[e] + f * CARRY_S, "u": u, "vehicle": vid[e], "stopped": n_slow[e] >= k,
                                          "seen": 0, "carried": True})], ignore_index=True)
        ev = ev.sort_values("t").drop_duplicates("vehicle")           # the first time it crosses
        ev["cls"] = veh.cls.reindex(ev.vehicle).to_numpy()
        ev["origin"] = veh.origin.reindex(ev.vehicle).to_numpy()
        ev["mov"] = [names.index(m) if m in names else -1 for m in veh.movement.reindex(ev.vehicle)]
        own = a.get("origin") or list(ev.origin.mode()[:1])           # the legs whose vehicles are this approach's own
        ev["side"] = ~ev.origin.isin(own)
        o = approach_out(a, ev, ("mov", "seen"))
        o["origin"], o["carried_on"] = own, int(ev.carried.sum())
        out["approaches"].append(o)
        print(f"{a['name']}: {len(ev):,} crossings, {ev.stopped.mean():.0%} seen stopped first, "
              f"{ev.side.mean():.0%} from side street (own traffic: from {', '.join(own)}), "
              f"{1 - ev.seen.mean():.0%} not seen crossing: {int((ev.seen == 0).sum() - ev.carried.sum()):,} on filled-in path, "
              f"{int(ev.carried.sum()):,} carried on past the end of the path")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd" (optional when the folder has one video)')
    ap.add_argument("--source", choices=["tracks", "vehicles"], default=None,
                    help="where the crossings come from: the vehicle paths of vehicles.py or the raw tracks "
                         "(default: the vehicle paths when the street has them, else the tracks)")
    ap.add_argument("--out", default=None, help="write the data here instead of out/<street>/satflow_data.js "
                                                "(to compare; the street list of the pages is then left alone)")
    ap.add_argument("--nrows", type=int, default=None, help="only read the first N rows of the tracks (for testing)")
    args = ap.parse_args()
    site = pick(args.site)
    cfg = json.loads(Path(site.satflow).read_text())
    lines_cfg = json.loads(site.lines.read_text())
    start_clock = lines_cfg["start_clock"]

    if args.source is None:                  # the vehicle paths are the better source wherever both exist
        have = (site.out / "vehicles.csv").exists() and (site.out / "vehicle_points.csv.gz").exists()
        args.source = "vehicles" if have else "tracks"
        print(f"source: {args.source}" + ("" if have else f'  (no vehicle paths yet: vehicles.py "{site.name}" makes them)'))
    got = (from_vehicles if args.source == "vehicles" else from_tracks)(site, cfg, args)
    out = {"site": site.name, "start_clock": start_clock, "clock_rate": clock_rate(lines_cfg), "duration_s": got.pop("duration_s"), "cls": CLS,
           "source": args.source, **got}
    path = Path(args.out) if args.out else site.out / "satflow_data.js"
    path.write_text("window.SATFLOW_DATA = " + json.dumps(out, separators=(",", ":")) + ";")
    if not args.out:
        write_index()
    print(f"-> {path}")


if __name__ == "__main__":
    main()
