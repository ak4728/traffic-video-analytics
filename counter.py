"""Virtual counters: count the vehicles passing a short line drawn across the lanes.

    .venv\\Scripts\\python.exe counter.py "Elton-Adelphia SB"
    .venv\\Scripts\\python.exe counter.py "Elton-Adelphia SB" --check 16:00 08:15     (also draw check strips)

A counter works like a loop detector: it sits at one spot and counts what passes, so it
does not need a vehicle to be followed all the way through the view. Put one where a
movement has the road to itself (the through lanes in the middle of the intersection,
a slip lane) and its count is that movement.

The tracker often loses a vehicle for a moment (behind a pole or another vehicle, or a
few missed detections) and picks it up again as a "new" vehicle. A counter copes with that:

  1. pieces of the same vehicle are joined first, where the second piece starts where the first
     one was heading, at a matching speed and size;
  2. a vehicle that vanishes before the counter and comes back after it is still counted,
     at the time it would have passed ("bridged");
  3. track ends and track starts left over around the counter are paired up by lane
     position and timing ("paired");
  4. a vehicle the detector boxed twice (as car and as truck, or as cab and whole truck)
     is counted once, and so is one whose box jumps back and forth over the line.

Reads   out/<street>/tracks_raw.csv (or the file named by "tracks"), camera_motion.csv, "<street> counters.json"
Writes  out/<street>/counter_events.csv    one row per counted vehicle (counter, clock, class, how it was counted)
        out/<street>/counter_total.csv     totals per counter and class
        out/<street>/counter_hourly.csv, counter_15min.csv
        out/<street>/counters.png          the counters drawn over the reference view with the pieces of track they counted
        out/<street>/counter_data.js       the same counts for counters.html (open that page in a browser)
        out/<street>/counter_not_in_view.csv  only if the camera turned so far during the day that a counter's line
                                           reached the edge of the picture or left it: which counter, from when to when.
                                           Those intervals are blank in the tables, not zero
        out/<street>/counter_check/        with --check: per minute a video clip and one strip per counter, see below

"<street> counters.json":
  start_clock       clock time of the first video frame
  tracks            optional: a tracks file in out/<street>/ to read instead of tracks_raw.csv, for a street whose
                    tracks_raw.csv (from the built-in tracker) is kept for the other scripts while the counters
                    use tracks made by link.py:  link.py "<street>" --out "out/<street>/tracks_linked.csv"
  clock_check       optional {"video_s": .., "clock": ".."}: the clock shown at a later point in the video,
                    so counts land in the right 15 minutes even if the video runs slightly fast or slow
  counters          each: name, p1, p2 (reference-view pixels), count_direction ("left"/"right"/"up"/"down")
      point         "center" (default) or "bottom": which point of the vehicle's box has to cross. The bottom
                    is where the wheels meet the road, so it tells lanes apart better; a tall truck's centre
                    sits a lane further away than its wheels.
      min_length_px / max_length_px   only vehicles whose box is this long where it crosses (tells a near
                    road from a far one when they overlap in the picture)
      after_a_turn  true where vehicles reach the line coming out of a tight turn, so that a moment earlier
                    they were driving the other way (a right turn seen from behind, say). Without it such
                    a vehicle is taken for a box that wobbled over the line and is not counted
      pair          false: do not pair up loose track ends and starts around this line (step 3 above). For a line
                    in the middle of an intersection, where the tracks of other movements end and start nearby
      max_gap_s     a vehicle not seen for longer than this while it crossed is not counted here (step 2 above
                    otherwise believes any gap the joined track has)
      report        false for a helper line that is only there for the rules below
      edge_px (25)  how far inside the picture the middle of the line has to be for its counts to be reported
                    (a camera that turns can carry a line out of view). Less for a line drawn at the edge on
                    purpose, to count vehicles as they leave the picture
      movements     optional, for movements.py: the turning movements this counter is meant to count, e.g.
                    ["NBT"] or ["SBT", "EBR"]. movements.py then puts the two counts side by side
      skip_if_came_from / only_if_came_from   {"other counter": seconds}: drop (or keep only) a vehicle that
                    crossed the other counter within that many seconds BEFORE this one
      skip_if_goes_on_to / only_if_goes_on_to {"other counter": seconds}: the same for crossing it AFTER
                    Example: through traffic is what crosses the line in the through lanes without having
                    come out of the side street a few seconds earlier.
      skip_if_seen_in / only_if_seen_in       {"zone": seconds}: drop (or keep only) a vehicle that was inside the
                    zone within that many seconds before crossing. Unlike the line rules this still works when the
                    vehicle was lost and found again while it stood there, e.g. in a queue behind passing traffic.
  zones             optional, each: name, points (a polygon), point ("center"/"bottom"), min_frames (3): frames the
                    vehicle must have been inside; within (a larger polygon) + min_share (0.5): of the last
                    last_frames (15) frames it spent in the larger area before crossing, at least this share
                    must be inside the zone, i.e. the zone is where it came out of
  note              optional sentence or two shown on the counters.html page for this street (what was checked, what to distrust)
  max_gap_s (4), pair_gap_s (6), min_travel_px (40)   optional tuning, see the code

--check HH:MM writes, for one minute from that time:
  * HHMMSS.mp4: the video with the counters drawn in. A vehicle's box lights up in the counter's
    colour as it is counted and the running totals are shown, so you can count along by eye;
  * a strip per counter: what a one-pixel slit along the counter saw. Every passing vehicle is a
    smear and every count is a tick above it (grey: a vehicle going the other way, or one the
    counter's rules left out). A smear without a tick is a missed vehicle; two ticks on one smear
    is a double count. Strips of far-side counters also show near-side traffic passing in front.
"""
import argparse
import json
import re

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from analyze import DIRS, INK, INK2, GRID, SERIES, stabilize
from sitepaths import ROOT, pick, stretches, tracked, write_index

CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]
HOW = ["tracked", "bridged", "paired"]
# one per counter, in this fixed order; the same eight colours counters.html uses, so a counter keeps
# its colour in the pictures, the check clips and the page
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def use_tracks(site, cfg, arg=None):
    """Point site.raw at the tracks to read: --tracks if given, else "tracks" in the counters file (a file in
    out/<street>/, for a street whose tracks_raw.csv is kept for the other scripts), else tracks_raw.csv."""
    if arg:
        site.raw = ROOT / arg if not re.match(r"^([A-Za-z]:|[\\/])", arg) else type(site.raw)(arg)
    elif cfg.get("tracks"):
        site.raw = site.out / cfg["tracks"]
        if not site.raw.exists() and site.raw.with_name(site.raw.name + ".gz").exists():
            site.raw = site.raw.with_name(site.raw.name + ".gz")     # the published, compressed copy


def load(site, cfg, nrows=None):
    """Raw tracks -> rows with reference-view positions (x, y = box centre, gy = box bottom)."""
    df = pd.read_csv(site.raw, nrows=nrows)
    df["cx"] = (df.x1 + df.x2) / 2
    df["cy"] = (df.y1 + df.y2) / 2
    df["bw"], df["bh"] = df.x2 - df.x1, df.y2 - df.y1
    if site.motion.exists():
        df["x"], df["y"] = stabilize(df, site.motion, "cx", "cy")
        _, df["gy"] = stabilize(df, site.motion, "cx", "y2")
    else:
        print("no camera motion file - using raw image coordinates")
        df["x"], df["y"], df["gy"] = df.cx, df.cy, df.y2
    return df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)


def stitch(tr, max_gap):
    """Join each track end to the track start that continues it. Returns a chain id per track.

    The second piece has to start where the first one would be by then (driving on at the average of the
    two pieces' speeds), within a margin that grows with the gap and with how different the two speeds are,
    and scaled to the vehicle's size: in the distance, where a car is ten pixels long, a few pixels off is
    already another vehicle."""
    order = np.argsort(tr.t0.to_numpy())
    t0s = tr.t0.to_numpy()[order]
    t1, x1, y1, vx, vy, z1 = (tr[c].to_numpy() for c in ("t1", "x1", "y1", "vx1", "vy1", "size1"))
    x0, y0, ux, uy, z0 = (tr[c].to_numpy() for c in ("x0", "y0", "vx0", "vy0", "size0"))
    lo, hi = np.searchsorted(t0s, t1, "right"), np.searchsorted(t0s, t1 + max_gap, "right")
    cand = []
    for a in range(len(tr)):
        b = order[lo[a]:hi[a]]
        if not len(b):
            continue
        dt = t0s[lo[a]:hi[a]] - t1[a]
        mvx, mvy = 0.5 * (vx[a] + ux[b]), 0.5 * (vy[a] + uy[b])              # average velocity over the gap
        ex, ey = x0[b] - x1[a] - mvx * dt, y0[b] - y1[a] - mvy * dt          # how far off the start is
        sa, sb, sm = np.hypot(vx[a], vy[a]), np.hypot(ux[b], uy[b]), np.hypot(mvx, mvy)
        size = 0.5 * (z1[a] + z0[b])
        tol = 0.5 * size + (0.25 * np.hypot(vx[a] - ux[b], vy[a] - uy[b]) + 0.15 * sm) * dt
        hx, hy = mvx / np.maximum(sm, 1e-6), mvy / np.maximum(sm, 1e-6)
        along = ex * hx + ey * hy
        across = np.abs(-ex * hy + ey * hx)
        moving = sm > 8
        near = np.where(moving, (np.abs(along) <= tol) & (across <= 0.35 * size + 0.05 * sm * dt), np.hypot(ex, ey) <= tol)
        same_way = (vx[a] * ux[b] + vy[a] * uy[b] > 0) | (sa <= 8) | (sb <= 8)
        ratio = (z0[b] / z1[a]) ** 2
        ok = near & same_way & (ratio < 3) & (ratio > 1 / 3)
        cand += [(np.hypot(ex[k], ey[k]) / tol[k], a, b[k]) for k in np.flatnonzero(ok)]
    cand.sort()
    nxt, taken = {}, set()
    for _, a, b in cand:                       # best matches first, one successor and one predecessor each
        if a not in nxt and b not in taken:
            nxt[a] = b
            taken.add(b)
    chain = np.arange(len(tr))
    for a in np.argsort(t1)[::-1]:             # resolve from the latest track backwards
        if a in nxt:
            chain[a] = chain[nxt[a]]
    return chain


def chains(df, cfg):
    """Join the pieces of each vehicle. Returns the per-piece table and a chain id per row of df."""
    g = df.groupby("track_id")
    i, j = g.cumcount(), g.cumcount(ascending=False)
    head, tail = df[i < 6].groupby("track_id"), df[j < 6].groupby("track_id")      # first / last 0.6 s
    tr = pd.DataFrame({"n": g.size(), "t0": g.time_s.first(), "t1": g.time_s.last(),
                       "x0": g.x.first(), "y0": g.y.first(), "x1": g.x.last(), "y1": g.y.last(),
                       "xmin": g.x.min(), "xmax": g.x.max(), "ymin": g.y.min(), "ymax": g.y.max()})
    for tag, grp in (("0", head), ("1", tail)):
        dt = (grp.time_s.last() - grp.time_s.first()).clip(lower=0.1)
        tr["vx" + tag], tr["vy" + tag] = (grp.x.last() - grp.x.first()) / dt, (grp.y.last() - grp.y.first()) / dt
        tr["size" + tag] = np.sqrt(grp.bw.median() * grp.bh.median())
    cls = df.groupby(["track_id", "cls"]).conf.sum().reset_index().sort_values("conf").drop_duplicates("track_id", keep="last")
    tr["cls"], tr["w"] = cls.set_index("track_id").cls, cls.set_index("track_id").conf
    tr = tr.reset_index()
    ok = (tr.n >= 3).to_numpy()                                                    # one- and two-frame flicker joins nothing
    tr["chain"] = -1
    tr.loc[ok, "chain"] = tr.index[ok].to_numpy()[stitch(tr[ok].reset_index(drop=True), cfg.get("max_gap_s", 4.0))]
    tr = tr[ok].copy()
    c = tr.groupby("chain")
    veh = pd.DataFrame({"travel": np.hypot(c.xmax.max() - c.xmin.min(), c.ymax.max() - c.ymin.min()),
                        "cls": tr.sort_values("w").groupby("chain").cls.last(), "w": c.w.sum(), "pieces": c.size()})
    return tr, veh


class Gate:
    """A counter line. s = distance past the line in the count direction (px), u = position along it (0..1)."""

    def __init__(self, c):
        self.cfg, self.name = c, c["name"]
        self.p1, self.p2 = np.array(c["p1"], float), np.array(c["p2"], float)
        d = self.p2 - self.p1
        self.len = float(np.hypot(*d))
        self.along = d / self.len
        n = np.array([-self.along[1], self.along[0]])
        want = np.array(DIRS[c["count_direction"]], float)
        self.normal = n if n @ want > 0 else -n
        if abs(self.normal @ want) < 0.2:
            raise SystemExit(f'counter "{self.name}": count_direction "{c["count_direction"]}" runs along the line, not across it')

    def su(self, x, y):
        rx, ry = x - self.p1[0], y - self.p1[1]
        return rx * self.normal[0] + ry * self.normal[1], (rx * self.along[0] + ry * self.along[1]) / self.len


def body_time(length, speed):
    """Seconds a vehicle's box takes to pass a point: nothing else in that lane can pass meanwhile."""
    return length / np.maximum(speed, 1.0)


def count_gate(gate, df, cfg, pair=True):
    """All vehicles passing one counter. df: rows sorted by chain, time, with chain >= 0."""
    ycol = "gy" if gate.cfg.get("point", "center") == "bottom" else "y"
    x, y, t = df.x.to_numpy(), df[ycol].to_numpy(), df.time_s.to_numpy()
    ch, tid, fr = df.chain.to_numpy(), df.track_id.to_numpy(), df.frame.to_numpy()
    s, u = gate.su(x, y)
    same = ch[1:] == ch[:-1]
    fwd = np.flatnonzero(same & (s[:-1] < 0) & (s[1:] >= 0))
    f = -s[fwd] / (s[fwd + 1] - s[fwd])
    uc = u[fwd] + f * (u[fwd + 1] - u[fwd])
    keep = (uc >= 0) & (uc <= 1)
    fwd, f, uc = fwd[keep], f[keep], uc[keep]

    # how far the vehicle came from behind the line and went on past it, around each crossing:
    # a box that only wobbles over the line is not a passing vehicle
    first = np.r_[True, ~same]
    seg = np.cumsum(first) - 1                              # chain run number per row
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(df)]
    min_cross = cfg.get("min_cross_px", 8.0)
    turning = bool(gate.cfg.get("after_a_turn"))
    ev = []
    last_by_chain = {}
    for k, i in enumerate(fwd):
        a, b = starts[seg[i]], ends[seg[i]]
        lo = max(a, i - 30)
        hi = min(b, i + 31)
        if turning:                                         # measure from where it turned round, not from before the turn
            lo += int(np.argmin(s[lo:i + 1]))
        before, after = s[lo:i + 1].min(), s[i + 1:hi].max()
        if after - before < min_cross:
            continue
        dt = max(t[hi - 1] - t[lo], 0.1)
        speed = (s[hi - 1] - s[lo]) / dt                    # px/s across the line
        if speed <= 0 or (turning and s[hi - 1] - s[lo] < min_cross):   # ... and it must still be past the line afterwards
            continue
        wbox = np.hypot((df.x2.iat[i + 1] - df.x1.iat[i + 1]) * gate.normal[0], (df.y2.iat[i + 1] - df.y1.iat[i + 1]) * gate.normal[1])
        tc = t[i] + f[k] * (t[i + 1] - t[i])
        prev = last_by_chain.get(ch[i])
        # the same vehicle again (its box jumped back over the line): the body is still passing
        if prev is not None and tc - prev[0] < 0.75 * body_time(max(wbox, prev[1]), speed):
            continue
        gap = t[i + 1] - t[i]
        if gap > gate.cfg.get("max_gap_s", np.inf):
            continue
        if gap > 0.45:
            # Not seen while crossing. Believe it only if the vehicle was driving this way before it vanished
            # and drives on this way after it is back; a track that lands on some other vehicle for one frame
            # (one coming the other way, or one standing in a queue) does neither.
            v_gap = (s[i + 1] - s[i]) / gap
            on = i + 2 < b and t[i + 2] - t[i + 1] <= 1.0 and (s[i + 2] - s[i + 1]) / (t[i + 2] - t[i + 1]) > 0.25 * v_gap
            was = i - 1 >= a and t[i] - t[i - 1] <= 1.0 and s[i] - s[i - 1] > 0
            if not (on and was):
                continue
        last_by_chain[ch[i]] = (tc, wbox)
        ev.append((tc, uc[k], ch[i], tid[i + 1], fr[i + 1], "bridged" if gap > 0.45 else "tracked", speed, wbox, i + 1))
    ev = pd.DataFrame(ev, columns=["time_s", "u", "chain", "track_id", "frame", "how", "speed", "box", "row"])

    # ---- loose ends around the counter: a vehicle lost before the line, a "new" one appearing after it ----
    pair_gap = cfg.get("pair_gap_s", 6.0)
    crossed = set(ev.chain)
    a_idx, b_idx = ends - 1, starts                         # last / first row of every chain
    k = 6
    def vel(i0, i1):                                        # speed across the line over a short stretch
        return (s[i1] - s[i0]) / np.maximum(t[i1] - t[i0], 0.1)
    v_end = vel(np.maximum(a_idx - k, starts), a_idx)
    v_start = vel(b_idx, np.minimum(b_idx + k, ends - 1))
    cid = ch[starts]
    not_crossed = ~np.isin(cid, list(crossed))
    long_enough = (ends - starts) >= 5
    e_ok = not_crossed & long_enough & (s[a_idx] < 0) & (v_end > 5) & (-s[a_idx] / np.maximum(v_end, 1) < pair_gap) & (u[a_idx] > -0.15) & (u[a_idx] < 1.15)
    b_ok = not_crossed & long_enough & (s[b_idx] >= 0) & (v_start > 5) & (s[b_idx] / np.maximum(v_start, 1) < pair_gap) & (u[b_idx] > -0.15) & (u[b_idx] < 1.15)
    E, B = (np.flatnonzero(e_ok), np.flatnonzero(b_ok)) if pair and gate.cfg.get("pair", True) else (np.zeros(0, int), np.zeros(0, int))
    cand = []
    if len(E) and len(B):
        tb = t[b_idx[B]]
        order = np.argsort(tb)
        tb_sorted = tb[order]
        hbox = (df.y2 - df.y1).to_numpy()
        for e in E:
            te = t[a_idx[e]]
            for j in order[np.searchsorted(tb_sorted, te, "right"):np.searchsorted(tb_sorted, te + pair_gap, "right")]:
                b = B[j]
                gap = t[b_idx[b]] - te
                v = 0.5 * (v_end[e] + v_start[b])
                need = (s[b_idx[b]] - s[a_idx[e]]) / v                       # time the gap should have taken
                lat = abs(u[b_idx[b]] - u[a_idx[e]]) * gate.len
                tol = max(10.0, 0.6 * 0.5 * (hbox[a_idx[e]] + hbox[b_idx[b]]))
                if abs(gap - need) <= max(0.7, 0.5 * need) and lat <= tol:
                    cand.append((abs(gap - need) + lat / 20.0, e, b, gap, need))
    cand.sort()
    used_e, used_b, paired = set(), set(), []
    for _, e, b, gap, need in cand:
        if e in used_e or b in used_b:
            continue
        used_e.add(e), used_b.add(b)
        ia, ib = a_idx[e], b_idx[b]
        frac = -s[ia] / (s[ib] - s[ia])
        wbox = np.hypot((df.x2.iat[ib] - df.x1.iat[ib]) * gate.normal[0], (df.y2.iat[ib] - df.y1.iat[ib]) * gate.normal[1])
        paired.append((t[ia] + frac * gap, u[ia] + frac * (u[ib] - u[ia]), ch[ib], tid[ib], fr[ib], "paired",
                       0.5 * (v_end[e] + v_start[b]), wbox, ib))
    if paired:
        ev = pd.concat([ev, pd.DataFrame(paired, columns=ev.columns)], ignore_index=True)
    ev = ev[(ev.box >= gate.cfg.get("min_length_px", 0)) & (ev.box <= gate.cfg.get("max_length_px", np.inf))]
    stats = {"loose_ends_before": int(len(E)), "loose_starts_after": int(len(B)), "paired": len(paired)}
    return ev.sort_values("time_s").reset_index(drop=True), stats


def drop_duplicates(ev, df, gate, cfg):
    """Two tracks on one vehicle. Returns ev without the repeats."""
    if len(ev) < 2:
        return ev, 0
    tid, fr = df.track_id.to_numpy(), df.frame.to_numpy()
    box = df[["x1", "y1", "x2", "y2"]].to_numpy()
    key = pd.MultiIndex.from_arrays([tid, fr])
    pos = pd.Series(np.arange(len(df)), index=key)
    pos = pos[~pos.index.duplicated()]
    t, uu, spd, wb, row = (ev[c].to_numpy() for c in ("time_s", "u", "speed", "box", "row"))
    etid = ev.track_id.to_numpy()
    dup_iou, window = cfg.get("duplicate_iou", 0.55), cfg.get("duplicate_window_s", 1.5)
    drop = np.zeros(len(ev), bool)
    for a in range(len(ev)):
        if drop[a]:
            continue
        b = a + 1
        while b < len(ev) and t[b] - t[a] <= window:
            if not drop[b] and ev.chain.iat[a] != ev.chain.iat[b]:
                # the two tracks' boxes on a frame where both exist
                same_box = False
                for frame, own, other in ((fr[row[b]], row[b], etid[a]), (fr[row[a]], row[a], etid[b])):
                    j = pos.get((other, frame))
                    if j is None:
                        continue
                    p, q = box[own], box[j]
                    iw = min(p[2], q[2]) - max(p[0], q[0])
                    ih = min(p[3], q[3]) - max(p[1], q[1])
                    if iw <= 0 or ih <= 0:
                        continue
                    inter = iw * ih
                    ap, aq = (p[2] - p[0]) * (p[3] - p[1]), (q[2] - q[0]) * (q[3] - q[1])
                    iou, inside = inter / (ap + aq - inter), inter / min(ap, aq)
                    # same box under two labels, or a part of the vehicle (cab, trailer) boxed on its own
                    if iou >= dup_iou or (inside >= 0.85 and min(ap, aq) / max(ap, aq) < 0.6
                                          and abs(uu[a] - uu[b]) * gate.len < 0.35 * max(p[3] - p[1], q[3] - q[1])):
                        same_box = True
                        break
                if same_box:
                    drop[b] = True
            b += 1
    return ev[~drop].reset_index(drop=True), int(drop.sum())


RULES = (("skip_if_came_from", -1, False), ("only_if_came_from", -1, True),
         ("skip_if_goes_on_to", 1, False), ("only_if_goes_on_to", 1, True))


def zone_rows(cfg, d):
    """Per zone: the rows (chain, time) each vehicle spent in the zone's wider area, flagged where inside the zone."""
    out = {}
    for z in cfg.get("zones", []):
        pts = np.c_[d.x.to_numpy(), d["gy" if z.get("point", "center") == "bottom" else "y"].to_numpy()]
        box = np.array(z.get("within", z["points"]), float)
        near = np.flatnonzero((pts[:, 0] >= box[:, 0].min()) & (pts[:, 0] <= box[:, 0].max()) & (pts[:, 1] >= box[:, 1].min()) & (pts[:, 1] <= box[:, 1].max()))
        near = near[Polygon(box).contains_points(pts[near])]
        rows = d.iloc[near][["chain", "time_s"]].rename(columns={"time_s": "time_z"})
        rows["inside"] = Polygon(np.array(z["points"], float)).contains_points(pts[near])
        out[z["name"]] = (rows, z.get("min_frames", 3), z.get("min_share", 0.5) if "within" in z else 0.0, z.get("last_frames", 15))
    return out


def apply_rules(gates, raw, zones):
    """Keep or drop each crossing by what the same vehicle did at another counter shortly before or after."""
    out = {}
    for g in gates:
        ev = raw[g.name]
        keep = np.ones(len(ev), bool)
        for key, sign, want in RULES:
            for other, seconds in (g.cfg.get(key) or {}).items():
                if other not in raw:
                    raise SystemExit(f'counter "{g.name}": {key} names "{other}", which is not a counter')
                o = raw[other]
                hit = np.zeros(len(ev), bool)
                if len(o) and len(ev):
                    m = ev.reset_index()[["index", "chain", "time_s"]].merge(o[["chain", "time_s"]], on="chain", suffixes=("", "_o"))
                    dt = sign * (m.time_s_o - m.time_s)                 # seconds the other crossing lies before (sign -1) / after (sign 1)
                    hit[m["index"][(dt > 0) & (dt <= seconds)].unique()] = True
                keep &= hit if want else ~hit
        for key, want in (("skip_if_seen_in", False), ("only_if_seen_in", True)):
            for zone, seconds in (g.cfg.get(key) or {}).items():
                if zone not in zones:
                    raise SystemExit(f'counter "{g.name}": {key} names "{zone}", which is not a zone')
                rows, min_frames, min_share, last_frames = zones[zone]
                hit = np.zeros(len(ev), bool)
                if len(rows) and len(ev):
                    m = ev.reset_index()[["index", "chain", "time_s"]].merge(rows, on="chain")
                    m = m[(m.time_s - m.time_z >= 0) & (m.time_s - m.time_z <= seconds)]
                    if min_share > 0:                                   # judge by where it was last, not by its whole history
                        m = m.sort_values("time_z").groupby("index").tail(last_frames)
                    n = m.groupby("index").inside.agg(["sum", "size"])
                    hit[n.index[(n["sum"] >= min_frames) & (n["sum"] >= min_share * n["size"])]] = True
                keep &= hit if want else ~hit
        out[g.name] = ev[keep].reset_index(drop=True)
    return out


def not_in_view(site, cfg, gates, starts, edge=25.0):
    """{counter name: one bool per 15-minute interval in starts, True where its line was not in the picture}.

    A camera that turns during the day (camera_motion.csv) can carry a line to the edge of the frame or past
    it. Vehicles there are cut off or not in the picture at all, and what gets counted is not a count. A line
    is in the picture when both its ends are inside the frame and its middle is at least `edge` pixels inside
    (about half a vehicle: one that is half out of the frame is not detected). A counter whose rules lean on
    another counter (skip_if_came_from and the like) cannot tell its vehicles apart while that one is blind."""
    if not (site.motion.exists() and site.reference.exists()) or not len(starts):
        return {}
    h, w = cv2.imread(str(site.reference)).shape[:2]
    m = pd.read_csv(site.motion)
    quarter = pd.DatetimeIndex(clock_of(cfg, m.time_s)[0]).floor("15min")
    inv = np.linalg.inv(m[[f"h{i}{j}" for i in range(3) for j in range(3)]].to_numpy(float).reshape(-1, 3, 3))    # reference view -> frame

    def frame(pt):
        v = inv @ np.array([pt[0], pt[1], 1.0])
        return v[:, 0] / v[:, 2], v[:, 1] / v[:, 2]
    out = {}
    for g in gates:
        (xa, ya), (xb, yb), (xm, ym) = frame(g.p1), frame(g.p2), frame((g.p1 + g.p2) / 2)
        ends = (np.minimum(xa, xb) >= 0) & (np.maximum(xa, xb) <= w - 1) & (np.minimum(ya, yb) >= 0) & (np.maximum(ya, yb) <= h - 1)
        e = g.cfg.get("edge_px", edge)                                        # less for a line drawn at the edge on purpose
        middle = (xm >= e) & (xm <= w - 1 - e) & (ym >= e) & (ym <= h - 1 - e)
        seen = pd.Series(~(ends & middle), index=quarter).groupby(level=0).any().reindex(starts)
        out[g.name] = seen.ffill().fillna(False).astype(bool).to_numpy()      # an interval with no sample of its own: as the one before
    own = {name: b.copy() for name, b in out.items()}
    for g in gates:
        for key, _, _ in RULES:
            for other in (g.cfg.get(key) or {}):
                if other in own:
                    out[g.name] = out[g.name] | own[other]
    return {name: b for name, b in out.items() if b.any()}


def clock_of(cfg, time_s):
    """Video seconds -> clock time, stretched to fit clock_check if the config has one."""
    t0 = pd.Timestamp(cfg["start_clock"])
    rate = 1.0
    chk = cfg.get("clock_check")
    if chk:
        rate = (pd.Timestamp(chk["clock"]) - t0).total_seconds() / float(chk["video_s"])
    return t0 + pd.to_timedelta(np.asarray(time_s, float) * rate, unit="s"), rate


def check_strips(site, cfg, gates, events, times, minutes=1.0, other=None):
    """Slit pictures: what each counter line saw, frame by frame, with the counts ticked on top."""
    folder = site.out / "counter_check"
    folder.mkdir(exist_ok=True)
    t0 = pd.Timestamp(cfg["start_clock"])
    _, rate = clock_of(cfg, [0])
    motion = pd.read_csv(site.motion) if site.motion.exists() else None
    cap = cv2.VideoCapture(str(site.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    made = []
    for text in times:
        m = re.fullmatch(r"(\d{1,2}):?(\d{2})(?::(\d{2}))?", text.strip())
        if not m:
            raise SystemExit(f'cannot read check time "{text}" - write it like 16:00 or 16:00:30')
        clock = t0.normalize() + pd.Timedelta(hours=int(m[1]), minutes=int(m[2]), seconds=int(m[3] or 0))
        v0 = (clock - t0).total_seconds() / rate                                   # video seconds
        f0, n = int(round(v0 * fps)), int(round(minutes * 60 * fps))
        Hinv = np.eye(3)
        if motion is not None:                                                      # reference view -> this moment's image
            H = np.array([np.interp(v0 + minutes * 30, motion.time_s, motion[f"h{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
            Hinv = np.linalg.inv(H)
        maps = []
        for g in gates:                                                             # the line widened to 3 px, sampled every half pixel
            k = max(2, int(round(g.len * 2)))
            pts = g.p1[None, :] + np.linspace(-0.15, 1.15, k)[:, None] * (g.p2 - g.p1)[None, :]
            q = cv2.perspectiveTransform(pts[None].astype(np.float64), Hinv)[0].astype(np.float32)
            maps.append(q)
        cols = [[] for _ in gates]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for _ in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            for q, col in zip(maps, cols):
                col.append(cv2.remap(frame, q[:, 0].reshape(-1, 1), q[:, 1].reshape(-1, 1), cv2.INTER_LINEAR)[:, 0])
        for g, col in zip(gates, cols):
            if not col:
                continue
            strip = np.stack(col, axis=1)                                           # height = along the line, width = frames
            px = 6                                                                  # screen pixels per frame
            h = int(np.clip(strip.shape[0], 90, 170))
            strip = cv2.resize(strip, (strip.shape[1] * px, h), interpolation=cv2.INTER_AREA if h < strip.shape[0] else cv2.INTER_LINEAR)
            e = events[(events.counter == g.name) & (events.time_s >= v0) & (events.time_s < v0 + minutes * 60)]
            o = other[g.name] if other else e.iloc[:0]
            o = o[(o.time_s >= v0) & (o.time_s < v0 + minutes * 60)]
            per_row = int(15 * fps) * px                                            # 15 s per row
            rows = []
            for r0 in range(0, strip.shape[1], per_row):
                part = strip[:, r0:r0 + per_row]
                canvas = np.full((h + 34, per_row, 3), 255, np.uint8)
                canvas[34:, :part.shape[1]] = part
                for r in o.itertuples():                                            # seen crossing, but not counted here
                    xx = (r.time_s - v0) * fps * px - r0
                    if 0 <= xx < per_row:
                        cv2.line(canvas, (int(xx), 12), (int(xx), 22), (150, 150, 150), 1)
                        cv2.circle(canvas, (int(xx), 34 + int((r.u + 0.15) / 1.3 * h)), 3, (150, 150, 150), 1, cv2.LINE_AA)
                for sec in range(0, 16, 5):                                         # time ruler
                    xx = min(int(sec * fps * px), per_row - 1)
                    cv2.line(canvas, (xx, 26), (xx, 33), (120, 120, 120), 1)
                    label = (clock + pd.Timedelta(seconds=(r0 / px / fps + sec) * rate)).strftime("%H:%M:%S")
                    cv2.putText(canvas, label, (min(xx + 3, per_row - 62), 32), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (90, 90, 90), 1, cv2.LINE_AA)
                for r in e.itertuples():
                    xx = (r.time_s - v0) * fps * px - r0
                    if 0 <= xx < per_row:
                        colr = {"tracked": (0, 150, 0), "bridged": (0, 130, 255), "paired": (200, 0, 200)}[r.how]
                        yy = 34 + int((r.u + 0.15) / 1.3 * h)
                        cv2.line(canvas, (int(xx), 2), (int(xx), 22), colr, 2)
                        cv2.circle(canvas, (int(xx), yy), 4, colr, 1, cv2.LINE_AA)
                rows.append(canvas)
            img = np.vstack(rows)
            head = np.full((22, img.shape[1], 3), 255, np.uint8)
            cv2.putText(head, f"{g.name}   {clock:%H:%M:%S} + {minutes:g} min   counted {len(e)}   "
                              "(green tracked, orange bridged, purple paired, grey = seen but not this counter's)",
                        (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
            path = folder / f"{clock:%H%M%S}_{slug(g.name)}.png"
            cv2.imwrite(str(path), np.vstack([head, img]))
            made.append(path)
    cap.release()
    return made


def check_clips(site, cfg, gates, events, d, times, minutes=1.0):
    """The video for each checked minute with counters, counted vehicles and running totals drawn in."""
    folder = site.out / "counter_check"
    folder.mkdir(exist_ok=True)
    t0 = pd.Timestamp(cfg["start_clock"])
    _, rate = clock_of(cfg, [0])
    motion = pd.read_csv(site.motion) if site.motion.exists() else None
    cap = cv2.VideoCapture(str(site.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    k = 2 if W <= 960 else 1                                                        # enlarge small video so labels are readable
    bgr = [tuple(int(c[i:i + 2], 16) for i in (5, 3, 1)) for c in COLORS]
    made = []
    for text in times:
        m = re.fullmatch(r"(\d{1,2}):?(\d{2})(?::(\d{2}))?", text.strip())
        clock = t0.normalize() + pd.Timedelta(hours=int(m[1]), minutes=int(m[2]), seconds=int(m[3] or 0))
        v0 = (clock - t0).total_seconds() / rate
        f0, n = int(round(v0 * fps)), int(round(minutes * 60 * fps))
        Hinv = np.eye(3)
        if motion is not None:
            Hm = np.array([np.interp(v0 + minutes * 30, motion.time_s, motion[f"h{i}{j}"]) for i in range(3) for j in range(3)]).reshape(3, 3)
            Hinv = np.linalg.inv(Hm)
        ends = [cv2.perspectiveTransform(np.array([[g.p1, g.p2]], np.float64), Hinv)[0] * k for g in gates]
        e = events[(events.frame >= f0) & (events.frame < f0 + n)]
        by_frame = {f: grp for f, grp in e.groupby("frame")}
        rows = d[(d.frame >= f0) & (d.frame < f0 + n + 10)]
        box = {(r.track_id, r.frame): (r.x1, r.y1, r.x2, r.y2) for r in rows[rows.track_id.isin(e.track_id.unique())].itertuples()}
        path = folder / f"{clock:%H%M%S}.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (W * k, H * k))      # H.264: plays in a browser
        if not vw.isOpened():
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * k, H * k))  # plays in VLC and the like
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        tally = {g.name: 0 for g in gates}
        lit = []                                                                    # (frames left, counter index, track id, last box)
        for f in range(f0, f0 + n):
            ok, frame = cap.read()
            if not ok:
                break
            if k != 1:
                frame = cv2.resize(frame, (W * k, H * k), interpolation=cv2.INTER_CUBIC)
            for r in (by_frame[f].itertuples() if f in by_frame else ()):
                gi = next(i for i, g in enumerate(gates) if g.name == r.counter)
                tally[r.counter] += 1
                lit.append([8, gi, r.track_id, box.get((r.track_id, f))])
            flash = {gi for left, gi, _, _ in lit}
            for gi, (a, b) in enumerate(ends):
                cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 255), 5 if gi in flash else 3, cv2.LINE_AA)
                cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), bgr[gi % len(bgr)], 3 if gi in flash else 1, cv2.LINE_AA)
            for item in lit:
                item[3] = box.get((item[2], f), item[3])
                if item[3] is not None:
                    x1, y1, x2, y2 = (int(v * k) for v in item[3])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr[item[1] % len(bgr)], 2)
                item[0] -= 1
            lit = [item for item in lit if item[0] > 0]
            pad = 16 + 20 * len(gates)
            frame[:pad, :330] = (0.35 * frame[:pad, :330] + 0.65 * 255).astype(np.uint8)
            for gi, g in enumerate(gates):
                cv2.line(frame, (8, 18 + 20 * gi), (26, 18 + 20 * gi), bgr[gi % len(bgr)], 4)
                cv2.putText(frame, f"{g.name}: {tally[g.name]}", (34, 23 + 20 * gi), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
            vw.write(frame)
        vw.release()
        made.append(path)
    cap.release()
    return made


def write_page_data(site, cfg, gates, ev, q15, t_end, blind=None, on=None):
    """out/<street>/counter_data.js: what counters.html shows."""
    names = [g.name for g in gates]
    q15 = q15.fillna(0)
    quarter = ev.clock.dt.floor("15min")

    def split(col, values):                       # per value of a column: 15-minute counts per counter
        out = {}
        for v in values:
            e = ev[ev[col] == v]
            if len(e):
                t = e.pivot_table(index=quarter[e.index], columns="counter", values="chain", aggfunc="count", fill_value=0)
                out[v] = t.reindex(index=q15.index, columns=names, fill_value=0).astype(int).to_numpy().tolist()
        return out
    by_class, by_how = split("cls", CLASSES), split("how", HOW)
    how = ev.pivot_table(index="counter", columns="how", values="chain", aggfunc="count", fill_value=0).reindex(index=names, columns=HOW, fill_value=0)
    checks = {}
    folder = site.out / "counter_check"
    by_slug = {slug(n): n for n in names}
    for f in sorted(folder.glob("*")) if folder.exists() else []:
        m = re.fullmatch(r"(\d{2})(\d{2})(\d{2})(?:_(.+))?\.(png|mp4)", f.name)
        if not m:
            continue
        c = checks.setdefault(m[1] + m[2] + m[3], {"t": f"{m[1]}:{m[2]}:{m[3]}", "clip": None, "strips": {}})
        if m[5] == "mp4":
            c["clip"] = f.name
        elif m[4] in by_slug:
            c["strips"][by_slug[m[4]]] = f.name
    data = {"site": site.name, "start": q15.index[0].isoformat(), "clock_start": cfg["start_clock"], "clock_end": t_end.strftime("%Y-%m-%d %H:%M:%S"),
            "cols": names, "rows": q15.astype(int).to_numpy().tolist(), "classes": list(by_class), "by_class": by_class, "by_how": by_how,
            "how": {n: {h: int(how.loc[n, h]) for h in HOW} for n in names},
            "counters": [{"name": g.name, "direction": g.cfg.get("direction", ""), "count_direction": g.cfg["count_direction"]} for g in gates],
            "checks": [checks[k] for k in sorted(checks)], "picture": "counters.png" if site.reference.exists() else None, "note": cfg.get("note", "")}
    if on is not None and not on.all():                     # only some hours were tracked: [first, one past last] 15-minute interval of each
        data["tracked"] = stretches(on)
    if blind:                                               # per counter: [first, one past last] 15-minute interval of each stretch it was not in the picture
        data["blind"] = {}
        for n, b in blind.items():
            edges = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0]))
            data["blind"][n] = [[int(a), int(e)] for a, e in zip(edges[::2], edges[1::2])]
    (site.out / "counter_data.js").write_text("window.COUNTER_DATA = " + json.dumps(data, separators=(",", ":")) + ";", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Elton-Adelphia SB"')
    ap.add_argument("--check", nargs="+", metavar="HH:MM", help="draw check strips for one minute from each of these clock times")
    ap.add_argument("--check-minutes", type=float, default=1.0)
    ap.add_argument("--tracks", default=None, help="read this tracks file instead of out/<street>/tracks_raw.csv (for trying things on a clip)")
    ap.add_argument("--out", default=None, help="write to this folder instead of out/<street>/")
    args = ap.parse_args()
    site = pick(args.site)
    cfg = json.loads(site.counters.read_text(encoding="utf-8"))
    use_tracks(site, cfg, args.tracks)
    if args.out:
        site.out = type(site.out)(args.out)
        site.out.mkdir(parents=True, exist_ok=True)
    gates = [Gate(c) for c in cfg["counters"]]

    df = load(site, cfg)
    tr, veh = chains(df, cfg)
    df["chain"] = df.track_id.map(tr.set_index("track_id").chain).fillna(-1).astype(int)
    moving = veh.index[veh.travel >= cfg.get("min_travel_px", 40)]                  # not parked vehicles or flicker
    d = df[df.chain.isin(moving)].sort_values(["chain", "time_s"], kind="stable").reset_index(drop=True)

    raw, notes = {}, {}
    for g in gates:
        ev, stats = count_gate(g, d, cfg)
        ev, stats["duplicates_removed"] = drop_duplicates(ev, d, g, cfg)
        raw[g.name], notes[g.name] = ev, stats
    kept = apply_rules(gates, raw, zone_rows(cfg, d))
    for g in gates:
        notes[g.name]["dropped_by_rules"] = len(raw[g.name]) - len(kept[g.name])
        kept[g.name] = kept[g.name].assign(counter=g.name, cls=kept[g.name].chain.map(veh.cls))
    all_ev = pd.concat(kept.values(), ignore_index=True).sort_values("time_s").reset_index(drop=True)
    gates_all, gates = gates, [g for g in gates if g.cfg.get("report", True)]
    names = [g.name for g in gates]
    ev = all_ev[all_ev.counter.isin(names)].reset_index(drop=True)
    ev["clock"], rate = clock_of(cfg, ev.time_s)

    out = site.out
    t_end, _ = clock_of(cfg, [df.time_s.max()])
    q_first, q_last = pd.Timestamp(cfg["start_clock"]).floor("15min"), (t_end[0] - pd.Timedelta(seconds=1)).floor("15min")
    sliver = pd.Timedelta(minutes=1)                        # a video that starts seconds before a quarter-hour, or ends seconds after one:
    if q_first + pd.Timedelta(minutes=15) - pd.Timestamp(cfg["start_clock"]) < sliver:      # that scrap of an interval is not a row
        q_first += pd.Timedelta(minutes=15)
    if t_end[0] - q_last < sliver:
        q_last -= pd.Timedelta(minutes=15)
    ev = ev[(ev.clock >= q_first) & (ev.clock < q_last + pd.Timedelta(minutes=15))].reset_index(drop=True)
    quarters = pd.date_range(q_first, q_last, freq="15min")
    on = tracked(cfg, quarters)                             # with "hours" in the counters file only those were tracked; the rest is not a count of zero
    ev = ev[ev.clock.dt.floor("15min").isin(quarters[on])].reset_index(drop=True)
    blind = {n: b for n, b in not_in_view(site, cfg, gates_all, quarters).items() if n in names}
    if blind:                                               # what a line "counted" while it was not in the picture is not a count
        gone = pd.Series(False, index=ev.index)
        for n, b in blind.items():
            gone |= (ev.counter == n) & ev.clock.dt.floor("15min").isin(quarters[b])
        ev = ev[~gone].reset_index(drop=True)
    cols = ["counter", "clock", "time_s", "cls", "how", "u", "speed", "box", "chain", "track_id", "frame"]
    ev.assign(clock=ev.clock.dt.strftime("%Y-%m-%d %H:%M:%S"), time_s=ev.time_s.round(2), u=ev.u.round(3), speed=ev.speed.round(0), box=ev.box.round(0))[cols] \
        .rename(columns={"u": "position", "speed": "speed_px_s", "box": "length_px", "chain": "vehicle"}).to_csv(out / "counter_events.csv", index=False)

    total = ev.pivot_table(index="counter", columns="cls", values="chain", aggfunc="count", fill_value=0)
    total = total.reindex(index=names, columns=[c for c in CLASSES if c in total], fill_value=0)
    total["total"] = total.sum(axis=1)
    how = ev.pivot_table(index="counter", columns="how", values="chain", aggfunc="count", fill_value=0).reindex(index=names, columns=HOW, fill_value=0)
    total = total.join(how)
    total.to_csv(out / "counter_total.csv")

    tables = {}
    for freq, fname in (("h", "counter_hourly.csv"), ("15min", "counter_15min.csv")):
        q = ev.pivot_table(index=ev.clock.dt.floor(freq), columns="counter", values="chain", aggfunc="count", fill_value=0)
        full = pd.date_range(q_first.floor(freq), q_last.floor(freq), freq=freq)
        q = q.reindex(index=full, columns=names, fill_value=0).rename_axis("interval_start")
        q = q[full.isin(quarters[on].floor(freq))]          # no rows for hours that were not tracked
        if blind:                                           # blank, not zero: an hour is blank if any part of it was not seen
            q = q.astype("Int64")
            for n, b in blind.items():
                q.loc[q.index.isin(quarters[b].floor(freq)), n] = pd.NA
        q.to_csv(out / fname)
        tables[freq] = q
    spans = []                                              # (counter, from, to) for each stretch a line was not in the picture
    for n, b in blind.items():
        edges = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0]))
        spans += [(n, quarters[a], min(quarters[e - 1] + pd.Timedelta(minutes=15), t_end[0].round("min"))) for a, e in zip(edges[::2], edges[1::2])]
    gone_file = out / "counter_not_in_view.csv"
    if spans:
        pd.DataFrame([(n, a.strftime("%Y-%m-%d %H:%M"), e.strftime("%Y-%m-%d %H:%M")) for n, a, e in spans], columns=["counter", "from", "to"]).to_csv(gone_file, index=False)
    elif gone_file.exists():
        gone_file.unlink()

    # ---- picture: the counters over the reference view, with a sample of the paths each one counted ----
    if site.reference.exists():
        bg = cv2.cvtColor(cv2.imread(str(site.reference)), cv2.COLOR_BGR2RGB)
        h, w = bg.shape[:2]
        fig, ax = plt.subplots(figsize=(w / 50, h / 50), dpi=200)
        ax.imshow(bg, alpha=0.8)
        rng = np.random.default_rng(0)
        piece, tt, xx = d.groupby("track_id").indices, d.time_s.to_numpy(), d.x.to_numpy()
        for k, g in enumerate(gates):
            mine = ev[ev.counter == g.name]
            if len(mine) > 400:
                mine = mine.iloc[rng.choice(len(mine), 400, replace=False)]
            yy = d["gy" if g.cfg.get("point", "center") == "bottom" else "y"].to_numpy()
            for tid, t_x in zip(mine.track_id, mine.time_s):          # the piece of track that crossed, around the crossing: a chain can hold other vehicles too
                r = piece.get(tid, np.zeros(0, int))
                r = r[np.abs(tt[r] - t_x) <= 20]
                ax.plot(xx[r], yy[r], color=COLORS[k % len(COLORS)], lw=0.4, alpha=0.15, solid_capstyle="round")
        for g in gates_all:
            if g not in gates:
                ax.plot([g.p1[0], g.p2[0]], [g.p1[1], g.p2[1]], color="#dddddd", lw=1.0, ls=(0, (2, 1.5)))
        for z in cfg.get("zones", []):
            ax.add_patch(plt.Polygon(z["points"], closed=True, fill=False, ec="#dddddd", lw=0.8, ls=(0, (2, 1.5))))
        for k, g in enumerate(gates):
            ax.plot([g.p1[0], g.p2[0]], [g.p1[1], g.p2[1]], color="white", lw=3.2, solid_capstyle="round")
            ax.plot([g.p1[0], g.p2[0]], [g.p1[1], g.p2[1]], color=COLORS[k % len(COLORS)], lw=1.6, solid_capstyle="round")
            mid = (g.p1 + g.p2) / 2
            ax.annotate("", xy=mid + 14 * g.normal, xytext=mid, arrowprops=dict(arrowstyle="->", color="white", lw=1.2))
            n = int(total.loc[g.name, "total"]) if g.name in total.index else 0
            ax.plot([], [], color=COLORS[k % len(COLORS)], lw=2, label=f"{g.name}: {n:,}")
        ax.legend(loc="lower left", fontsize=6, frameon=True, facecolor="white", edgecolor="none", labelcolor=INK)
        ax.set_xlim(0, w), ax.set_ylim(h, 0), ax.axis("off")
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(out / "counters.png")
        plt.close(fig)

    q = tables["15min"]
    if len(q) > 3:
        fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
        runs = np.split(np.arange(len(q)), np.flatnonzero(np.diff(q.index.to_numpy()) > np.timedelta64(15, "m")) + 1)     # a line per tracked stretch
        for k, name in enumerate(names):
            for j, r in enumerate(runs):
                ax.plot(q.index[r], q[name].iloc[r], color=COLORS[k % len(COLORS)], lw=2, label=None if j else name)
        ax.set_ylim(0, None)
        ax.set_ylabel("vehicles per 15 min", color=INK2, fontsize=9)
        ax.set_title("Virtual counters: vehicles per 15 minutes", loc="left", color=INK, fontsize=11)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(out / "counter_15min.png", bbox_inches="tight")
        plt.close(fig)
    pd.set_option("display.width", 200)
    print(f"{len(veh):,} vehicles after joining {len(tr):,} track pieces; {len(moving):,} of them moved\n")
    print(total.to_string())
    print()
    for name, s in notes.items():
        print(f"{name}: {s['duplicates_removed']} double boxes removed, {s['dropped_by_rules']} dropped by its rules"
              + ("" if name in names else "   (helper, not reported)"))
    show = tables["h"].copy()
    show.index = show.index.strftime("%H:%M")
    show.loc["Total"] = show.sum()
    print("\n" + show.to_string(na_rep="-"))
    for n, a, e in spans:
        print(f"{n}: its line was at the edge of the picture or outside it (or a counter it depends on was) from {a:%H:%M} to {e:%H:%M}; "
              "nothing is reported for it there, and its totals are without that time")
    if abs(rate - 1) > 1e-5:
        print(f"\nclock: one video second = {rate:.5f} clock seconds (from clock_check)")
    if args.check:
        # what else crossed each line: vehicles the rules dropped, and vehicles going the other way
        flip = {"left": "right", "right": "left", "up": "down", "down": "up"}
        other = {}
        for g in gates:
            back, _ = count_gate(Gate({**g.cfg, "count_direction": flip[g.cfg["count_direction"]]}), d, cfg, pair=False)
            dropped = raw[g.name][~raw[g.name].row.isin(kept[g.name].row)]
            other[g.name] = pd.concat([back, dropped], ignore_index=True)
        made = check_strips(site, cfg, gates, ev, args.check, args.check_minutes, other)
        clips = check_clips(site, cfg, gates, ev, d, args.check, args.check_minutes)
        print(f"\n{len(clips)} check clips and {len(made)} check strips -> {site.out / 'counter_check'}")
    write_page_data(site, cfg, gates, ev, tables["15min"].reindex(quarters), t_end[0], blind, on)
    if not args.out:
        write_index()
        print(f"\nto look at the counts, open counters.html?site={site.name.replace(' ', '%20')} in a browser")
    print(f"\noutputs in {out.resolve()}")


if __name__ == "__main__":
    main()
