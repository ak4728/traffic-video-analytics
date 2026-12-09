"""Extract stop-line crossing events for saturation flow analysis.

    .venv\\Scripts\\python.exe satflow.py "Aldrich Rd"
    (then open satflow.html)

For every approach in "<street> satflow.json" this finds each vehicle's crossing time at the
measurement line (interpolated between frames), which lane it was in, and whether
the tracker saw it standing still earlier (i.e. it was in the queue).
The headway / saturation flow arithmetic itself lives in satflow_calc.js so the
HTML viewer and the command line give identical numbers.

Reads   out/<street>/tracks_raw.csv, camera_motion.csv, "<street> satflow.json", "<street> lines.json" (clock)
Writes  out/<street>/satflow_data.js
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import DIRS, stabilize
from sitepaths import pick, write_index

CLS = ["car", "truck", "bus", "motorcycle", "bicycle"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd" (optional when the folder has one video)')
    ap.add_argument("--nrows", type=int, default=None, help="only read the first N rows (for testing)")
    args = ap.parse_args()
    site = pick(args.site)
    args.tracks, args.motion, args.config, args.out = site.raw, site.motion, site.satflow, site.out / "satflow_data.js"
    cfg = json.loads(Path(args.config).read_text())
    start_clock = json.loads(site.lines.read_text())["start_clock"]

    df = pd.read_csv(args.tracks, nrows=args.nrows)
    df["cx"], df["cy"] = (df.x1 + df.x2) / 2, (df.y1 + df.y2) / 2
    df["x"], df["y"] = stabilize(df, args.motion, "cx", "cy")
    df = df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
    x, y, tid, t = df.x.to_numpy(), df.y.to_numpy(), df.track_id.to_numpy(), df.time_s.to_numpy()
    fr = df.frame.to_numpy()

    # "standing still": moved less than stopped_px_per_s over the previous second
    k = 10
    slow = np.zeros(len(df), bool)
    ok = tid[k:] == tid[:-k]
    speed = np.hypot(x[k:] - x[:-k], y[k:] - y[:-k]) / np.maximum((fr[k:] - fr[:-k]) / 10.0, 0.1)
    slow[k:] = ok & (speed < cfg.get("stopped_px_per_s", 2.0))
    first = np.r_[True, tid[1:] != tid[:-1]]
    start_idx = np.maximum.accumulate(np.where(first, np.arange(len(df)), 0))
    cs = np.cumsum(slow)
    slow_so_far = cs - cs[start_idx] + slow[start_idx]   # slow frames in this track up to each row
    x0, y0 = x[start_idx], y[start_idx]

    out = {"site": site.name, "start_clock": start_clock, "duration_s": float(t.max()), "cls": CLS, "approaches": []}
    for a in cfg["approaches"]:
        p1, p2 = np.array(a["p1"], float), np.array(a["p2"], float)
        d = p2 - p1
        side = d[0] * (y - p1[1]) - d[1] * (x - p1[0])
        flip = (tid[1:] == tid[:-1]) & (np.sign(side[1:]) != np.sign(side[:-1])) & (side[1:] != side[:-1])
        i = np.flatnonzero(flip)
        f = side[i] / (side[i] - side[i + 1])
        ix, iy = x[i] + f * (x[i + 1] - x[i]), y[i] + f * (y[i + 1] - y[i])
        u = ((ix - p1[0]) * d[0] + (iy - p1[1]) * d[1]) / (d @ d)
        vx, vy = DIRS[a["count_direction"]]
        keep = (u >= 0) & (u <= 1) & (((x[i + 1] - x[i]) * vx + (y[i + 1] - y[i]) * vy) > 0)
        i, f, u = i[keep], f[keep], u[keep]
        ev = pd.DataFrame({"t": t[i] + f * (t[i + 1] - t[i]), "u": u, "track": tid[i],
                           "stopped": slow_so_far[i] >= 10,          # at least 1 s standing before crossing
                           "x0": x0[i], "y0": y0[i], "cls": df.cls.to_numpy()[i]})
        ev = ev.sort_values("t").drop_duplicates("track")
        lanes = a.get("lanes")
        if lanes:
            ev["lane"] = -1
            for n, ln in enumerate(lanes):
                ev.loc[(ev.u >= ln["u"][0]) & (ev.u < ln["u"][1] + (n == len(lanes) - 1)), "lane"] = n
        else:
            ev["lane"] = 0
        so = a.get("side_street_origin")
        ev["side"] = (ev.x0 >= so["x_min"]) & (ev.y0 <= so["y_max"]) if so else False
        mo = a.get("mainline_origin")                    # alternative: everything first seen outside this box is side-street traffic
        if mo:
            ev["side"] = ~(ev.x0.between(*mo["x"]) & ev.y0.between(*mo["y"]))
        out["approaches"].append({
            "name": a["name"], "note": a.get("note", ""), "queue_method": a.get("queue_method", "platoon"),
            "lanes": [ln["name"] for ln in lanes] if lanes else ["All lanes pooled"],
            "lane_edges": [ln["u"] for ln in lanes] if lanes else None,
            "n_lanes": len(lanes) if lanes else a.get("n_lanes", 1), "pooled": not lanes,
            # compact rows: [time_s, lateral position 0-1, lane, stopped earlier, from side street, class]
            "events": [[round(r.t, 2), round(r.u, 3), int(r.lane), int(r.stopped), int(r.side), CLS.index(r.cls)]
                       for r in ev.itertuples()],
        })
        print(f"{a['name']}: {len(ev):,} crossings, {ev.stopped.mean():.0%} seen stopped first, "
              f"{ev.side.mean():.0%} from side street")
    Path(args.out).write_text("window.SATFLOW_DATA = " + json.dumps(out, separators=(",", ":")) + ";")
    write_index()
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
