"""One record and one path per vehicle, from the entry and exit gates of movements.py.

    .venv\\Scripts\\python.exe vehicles.py "Georgia Tavern Rd"
    .venv\\Scripts\\python.exe vehicles.py "Georgia Tavern Rd" --from 07:00 --to 09:00

movements.py decides each vehicle's movement from the gates it crossed, but leaves its track in pieces: the
stretch seen coming in, the stretch seen going out, and nothing in between. This script puts every vehicle
together: one row in a table, one path from where it was first seen to where it was last seen, the holes
filled along the way that movement is normally driven and marked as filled. Everything else that needs
"a vehicle" (the time-space diagram, saturation flow, the turning-movement page, the animation) reads these
files instead of going back to the raw tracks.

How a path is made
  seen, matched      the stretch at the entry gate, the stretch at the exit gate (the same piece of track,
                     or two pieces that movements.py paired), and the hole between them filled in.
                     A pair is two vehicles, not one, when its two tracks were in the picture at once in
                     different places, when the leaving one begins too far off to have been driven to, or
                     when it begins behind where the entering one had got to: the path then keeps the track
                     that came in only (complete = 0; t_out stays in the table, the count is the gates')
  before and after   the path follows its track back from the entry gate - to the gate crossing before its
                     own on that track, the start of the track, or 180 s - and on from the exit gate (60 s).
                     Only real rows of the track. A track can hold more than one vehicle, so the path stops
                     at the point furthest back from the gate, where the track runs the wrong way along the
                     movement's usual path, and at a joint between two pieces of track that does not look
                     like one vehicle driving on (see extend(), forwards())
  jumps              two points further apart than can be driven in the time between them: points are given
                     up either side until the hole can be driven, and it is filled; where that does not do
                     it, the path begins after the jump (before its first gate) or ends before it (see mend()).
                     Steps that are still too long are listed when the script runs, not hidden
  exit predicted,    only what was seen. A vehicle never seen leaving (or never seen coming in) gets no
  entry from signal  invented path beyond its own track: its path is marked incomplete
  holes              inside a stretch, and between the two stretches, the position is carried along the
                     movement's usual path (the median path of the vehicles followed all the way), keeping
                     the vehicle's own offset from it, at a steady speed. Filled points are marked: src = 0.
                     Where a vehicle is not on its movement's usual path at one end of a hole, where the
                     way round a tight turn would come out much longer than the turn itself, and in a
                     movement too rare to have a usual path, the hole is filled in a straight line.
                     A hole is left open - no points, complete = 0 - when the vehicle moved across it and it
                     lasted more than three times what the movement usually takes from gate to gate (8 s at
                     least, 20 s at most): the pairing is doubtful or the vehicle waited unseen, and a slow
                     creep would be made up. Also when no vehicle gets across it in the time (35 m/s). A
                     hole across which the vehicle did not move by a box width is filled: it stood
  ends               a path begins and ends with a box that is whole in the picture: a box cut off by the
                     edge has its bottom centre in the wrong place (kept only between the gates, where a
                     gate lies at the very edge, and then without a distance along the path)

Double counts
  The gates count a vehicle wherever its track crossed one; when the track broke at the wrong moment, or two
  boxes sat on one vehicle, it can be counted twice. Three tests, each tightened until the cases it flags,
  drawn on the video, were one vehicle:
  same path     two vehicles whose own tracks were in the picture together for half a second or more, the
                bottom centres within half a box width and the boxes on top of each other (IoU 0.4)
  continues     a vehicle whose track begins on top of another vehicle's track (as above, from its first
                frames on) within two seconds of that track's end
  two halves    a vehicle seen only leaving whose track begins where a vehicle of the same movement, seen
                only coming in and lost a few seconds before, would be by then. That vehicle keeps the
                count and takes the leaving stretch into its path
  The first two only where the two rows can be one vehicle at all (the same approach if both were seen coming
  in, the same exit if both were seen leaving); the row that says less about the vehicle is the double count.
  Such a vehicle keeps its row, with counted = 0 and duplicate_of = the vehicle it repeats, so nothing
  disappears silently. The movement totals of this script are therefore the gates' totals minus the double
  counts, and vehicle_summary.csv shows both side by side.

Reads   the same as movements.py (tracks, camera_motion.csv, "<street> counters.json"), and
        "<street> georef.json" if there is one (then distances are in metres as well as pixels)
Writes  out/<street>/vehicles.csv            one row per vehicle (see VEHICLE_COLUMNS)
        out/<street>/vehicle_points.csv.gz   its path, ten points a second (see POINT_COLUMNS)
        out/<street>/vehicle_summary.csv     per movement: gates' count (gates), double counts by kind (same_path,
                                             two_halves, continues), vehicles counted (counted), share with a complete
                                             path (complete_pct), share of path time that was filled in (filled_pct),
                                             and what its usual path was made from (usual_path)
        out/<street>/vehicle_data.js         the same, compact, for the pages (see below)

vehicles.csv
  vehicle        1, 2, 3 ... in order of time
  movement       NBT, EBL ... (the names in "turns" of the counters file)
  origin, exit   the legs (N, E, S, W)
  cls            car, truck, bus ...
  basis          seen | matched | exit predicted | entry from signal   (as movements.py)
  origin_from    how its approach was settled (as movements.py)
  clock          clock time it is counted at (entry gate if seen there, else exit gate)
  t_in, t_out    video seconds at the entry and exit gate; empty if not seen there (a vehicle that was given
                 its leaving half by the "two halves" test has the exit of that half)
  u_in, u_out    where along the entry / exit gate it crossed, 0 at p1 to 1 at p2 (its lane); empty if not seen there
  gate_in        name of the entry gate it crossed; empty if not seen there
  t_first, t_last  video seconds of the first and last point of its path
  seen_s, filled_s seconds of its path that were tracked / filled in
  complete       1 if the path runs from the entry gate to the exit gate with no hole left open, else 0
  pieces         the track ids it is made of, joined by ";"
  counted        1 if it counts in the totals, 0 if it is a double count
  duplicate_of   the vehicle it repeats (empty if none)
  duplicate_why  which test said so (empty if none)

vehicle_points.csv.gz
  vehicle, time_s  ten points a second. Two points of a vehicle more than 0.1 s apart: a hole left open
  x, y           reference-view pixels of the point on the ground (bottom centre of the box, camera motion removed)
  s_px           distance along the movement's usual path in pixels: 0 at the entry gate, negative before it.
                 A movement never seen at an entry gate is measured from its exit gate instead (0 there). Beyond
                 the stretch the usual path was seen on, it is carried straight on. Empty where the box is cut off
                 by the edge of the picture. In a movement with no usual path: the distance the vehicle itself drove.
                 Each point is looked for on the path next to the one before it (not on another part of the path that
                 happens to be nearer), and the distance is a running median over a second either side, which leaves
                 a vehicle driving on as it is and takes out a box that leapt for a few frames. Empty where it would
                 have the vehicle doing more than 35 m/s over a second: it is not on this path there
  s_m            the same in metres (only with a georeference; else empty). Empty where the metres are not to be
                 trusted: further out than one and a half times the georeference's max_range_m, from where a pixel
                 along the path is more than 2 m, and from where the movement's vehicles would usually be doing
                 more than 35 m/s
  src            1 seen, 0 filled in
  lat, lon       only with a georeference

vehicle_data.js   window.VEHICLE_DATA = {
  "site", "start_clock", "duration_s", "clock_rate" (clock seconds per video second),
  "hours": the tracked clock windows or null,
  "unit": "m" or "px"                      what s is measured in below (metres when georeferenced)
  "step_s": 0.5                            seconds between two s of a vehicle in "tracks"
  "cls": [...], "basis": [...], "movements": [...names...],
  "legs": {"N": "US 9 SB (from the north)", ...},
  "approach": {"NBT": "S", ...}            the entry leg of each movement
  "s_exit": {"NBT": 41.2, ...}             where the exit gate lies on each movement's path (the entry gate is at 0); null if unknown;
                                           0 for a movement never seen at an entry gate, whose path is measured from the exit gate
  "phases": {"names": [...], "runs": [[start_s, end_s, index into names], ...]}   which approaches were moving, from movements.py
  "vehicles": [[vehicle, movement index, class index, basis index, t_in or null, t_out or null, u_in or null, counted 0/1, duplicate_of or 0], ...]
  "tracks":   [[t0, [s, s, ...], [n, n, ...]], ...]   in the same order as "vehicles": t0 = video seconds of the first
                                           point, then one s every step_s from t0 on (rounded to 0.1; null where
                                           it is not known), and run lengths of seen, filled, seen, ... counted in
                                           those same s (they add up to the length of the s list; the first run is
                                           seen and may be 0). Inside a hole left open s is null and the run is a
                                           filled one. A vehicle left without a point of its own: [null, [], [0]]
}
Times in the pages: clock = start_clock + clock_rate * video seconds.
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

import counter as C
import movements as M
from analyze import M_PER_DEG_LAT, M_PER_DEG_LON, georeference
from sitepaths import pick, write_index

VEHICLE_COLUMNS = ["vehicle", "movement", "origin", "exit", "cls", "basis", "origin_from", "clock", "t_in", "t_out", "u_in", "u_out", "gate_in",
                   "t_first", "t_last", "seen_s", "filled_s", "complete", "pieces", "counted", "duplicate_of", "duplicate_why"]
POINT_COLUMNS = ["vehicle", "time_s", "x", "y", "s_px", "s_m", "src", "lat", "lon"]

STEP = 3.0                # pixels between the points of a usual path
REACH = 400               # a usual path is built this many steps each side of its gate
MIN_PATHS = 8             # vehicles needed to say how a movement is usually driven
TICK = 0.1                # seconds between two points of a path
HOLE = 0.15               # seconds between two points of a track from which the path has a hole
SAME_PATH, TWO_HALVES, CONTINUES = "same path as another vehicle", "the leaving half of a vehicle seen coming in", "one track broken in two"
KINDS = {SAME_PATH: "same_path", TWO_HALVES: "two_halves", CONTINUES: "continues"}
SAME_BOX = 0.4            # two boxes this much on top of each other (IoU, median over the frames they share) are one vehicle. At 0.3 the
                          # tests also caught trailers and towed cars boxed on their own, but 2 of 28 pairs looked at were two vehicles
TWO_HALVES_S = 4.0        # longest hole, in seconds, across which a leaving track is taken for the rest of an entering one
MAX_M_PER_PX = 2.0        # where a pixel along a usual path is more metres than this, no distance in metres: the box shaking by a
                          # pixel or two would show as a vehicle leaping several metres
MAX_M_PER_S = 35.0        # nor where the vehicles of the movement would usually be doing more than this (the georeference stretches
                          # distances there), nor where one vehicle would be: it is not on this path, or its track is another's by then
STEADY_S = 1.0            # the distance along the path is a running median over this long either side: a box that leaps for a few
                          # frames is not a vehicle driving back and forth (a vehicle driving on is left exactly as it is)
LONG_HOLE = (8.0, 3.0, 20.0)   # a hole the vehicle moved across is left open when it lasted longer than three times what the movement
                          # usually takes from gate to gate - 8 s at least, 20 s at most
STEP_S = 0.5              # seconds between the distances of a vehicle in vehicle_data.js
TRACE = None              # set to a list to collect what each double-count test measured (for checking the tests)


def load(name, t_from=None, t_to=None, tracks=None):
    """The tracks and the gates' vehicles, exactly as movements.py reads and counts them."""
    site = pick(name)
    cfg = json.loads(site.counters.read_text(encoding="utf-8"))
    C.use_tracks(site, cfg, tracks)
    if "movements" not in cfg:
        raise SystemExit(f'"{site.counters.name}" has no "movements" part - see the top of movements.py')
    t0 = pd.Timestamp(cfg["start_clock"])
    _, rate = C.clock_of(cfg, [0])

    def video_s(text, default):
        if not text:
            return default
        h, m = (int(p) for p in text.split(":")[:2])
        return (t0.normalize() + pd.Timedelta(hours=h, minutes=m) - t0).total_seconds() / rate

    df = C.load(site, cfg)
    duration = float(df.time_s.max())
    a, b = video_s(t_from, 0.0), video_s(t_to, duration + 1)
    df = df[(df.time_s >= a - 120) & (df.time_s < b + 120)].reset_index(drop=True)
    tr, veh = C.chains(df, cfg)
    df["chain"] = df.track_id.map(tr.set_index("track_id").chain).fillna(-1).astype(int)
    moving = veh.index[veh.travel >= cfg.get("min_travel_px", 40)]
    d = df[df.chain.isin(moving)].sort_values(["chain", "time_s"], kind="stable").reset_index(drop=True)
    v, extra = M.analyse(cfg, d, veh)
    c, tabs, names = M.tables(v, cfg, a, b)
    georef = json.loads(site.georef.read_text(encoding="utf-8")) if site.georef.exists() else None
    return SimpleNamespace(site=site, cfg=cfg, d=d, v=v, extra=extra, c=c.reset_index(drop=True), tabs=tabs, names=names,
                           rate=rate, duration=duration, georef=georef)


def metres(x, y, georef):
    """Reference-view pixels -> metres east and north of the middle of the control points (nan where the picture shows sky)."""
    lat, lon = georeference(np.asarray(x, float), np.asarray(y, float), georef)
    lat0, lon0 = np.mean([p["lat"] for p in georef["pairs"]]), np.mean([p["lon"] for p in georef["pairs"]])
    return (lon - lon0) * M_PER_DEG_LON * np.cos(np.radians(lat0)), (lat - lat0) * M_PER_DEG_LAT


def thin(x, y, step):
    """Indices of the points where a track had moved on by `step` pixels. A box standing in a queue shakes, and that is not distance."""
    keep, kx, ky = [0], x[0], y[0]
    for i in range(1, len(x)):
        if abs(x[i] - kx) >= step or abs(y[i] - ky) >= step or np.hypot(x[i] - kx, y[i] - ky) >= step:
            keep.append(i)
            kx, ky = x[i], y[i]
    return np.array(keep)


def travelled(t, x, y, w, t_gate):
    """(time, x, y, distance driven) of a track at the points where it moved on; the distance is 0 at t_gate."""
    k = thin(x, y, max(2.0, 0.08 * w))
    dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(x[k]), np.diff(y[k])))]
    return t[k], x[k], y[k], dist - np.interp(t_gate, t[k], dist)


def whole_parts(t, x, y, gap=1.5, jump=60.0):
    """The stretches of a track that have no long hole in them, as slices."""
    cut = np.flatnonzero((np.diff(t) > gap) | (np.hypot(np.diff(x), np.diff(y)) > jump)) + 1
    return [slice(i, j) for i, j in zip(np.r_[0, cut], np.r_[cut, len(t)]) if j - i >= 3]


class Line:
    """How a movement is usually driven: a line in the reference view and the distance along it, 0 at the gate."""

    def __init__(self, p, zero, bounds, georef):
        def run_on(a, b):                                  # straight on from an end of the line, to the edge of the picture
            way = (a - b) / max(np.hypot(*(a - b)), 1e-9)
            q = a + way * STEP * np.arange(1, 2 * REACH)[:, None]
            inside = (q[:, 0] > bounds[0]) & (q[:, 0] < bounds[2]) & (q[:, 1] > bounds[1]) & (q[:, 1] < bounds[3])
            return q[:len(inside) if inside.all() else int(np.argmin(inside))]
        k = min(15, len(p) - 1)
        before, after = run_on(p[0], p[k])[::-1], run_on(p[-1], p[-1 - k])
        self.lo, self.hi = len(before), len(before) + len(p) - 1          # the part that vehicles were seen on
        self.p = np.vstack([before, p, after])
        zero += len(before)
        self.d = np.diff(self.p, axis=0)
        self.len = np.hypot(self.d[:, 0], self.d[:, 1])
        self.cum = np.r_[0.0, np.cumsum(self.len)]
        self.cum -= self.cum[zero]
        self.m = None
        if georef:
            e, n = metres(self.p[:, 0], self.p[:, 1], georef)
            far = 1.5 * georef.get("max_range_m", 150)                     # further out a pixel is many metres: no distance
            e[np.hypot(e, n) > far] = np.nan
            seg = np.hypot(np.diff(e), np.diff(n))
            seg[seg > MAX_M_PER_PX * np.maximum(self.len, 1e-9)] = np.nan       # from there outwards (the sums below carry it on)
            self.m = np.r_[-np.cumsum(seg[:zero][::-1])[::-1], 0.0, np.cumsum(seg[zero:])]

    def shift(self, s0):
        """Put the zero at distance s0 of the line as it is now."""
        if self.m is not None:
            self.m = self.m - np.interp(s0, self.cum, self.m)
        self.cum = self.cum - s0

    def project(self, x, y):
        """Per point: distance along the line of the nearest point on it, and how far to the side it is (left of the way driven is +)."""
        s, off = np.empty(len(x)), np.empty(len(x))
        a, d, l2 = self.p[:-1], self.d, np.maximum(self.len ** 2, 1e-12)
        for i in range(0, len(x), 6000):
            px, py = x[i:i + 6000, None] - a[:, 0], y[i:i + 6000, None] - a[:, 1]
            u = np.clip((px * d[:, 0] + py * d[:, 1]) / l2, 0.0, 1.0)
            d2 = (px - u * d[:, 0]) ** 2 + (py - u * d[:, 1]) ** 2
            j = d2.argmin(1)
            r = np.arange(len(j))
            s[i:i + 6000] = self.cum[j] + u[r, j] * self.len[j]
            off[i:i + 6000] = np.sign(d[j, 0] * py[r, j] - d[j, 1] * px[r, j]) * np.sqrt(d2[r, j])
        return s, off

    def distrust(self, s, v):
        """No metres where this movement's vehicles would usually be doing more than MAX_M_PER_S. s, v: where along the line
        (pixels) vehicles were seen and how fast they were there (pixels a second)."""
        if self.m is None or len(s) < 50:
            return
        n = 5                                              # segments taken together (15 pixels of line)
        b = np.clip(np.searchsorted(self.cum, s, "right") - 1, 0, len(self.len) - 1) // n
        order = np.argsort(b, kind="stable")
        edge = np.searchsorted(b[order], np.arange(len(self.len) // n + 2))
        scale = np.diff(self.m) / np.maximum(self.len, 1e-9)
        fast = np.zeros(len(edge) - 1, bool)
        for i in range(len(fast)):
            part = scale[i * n:(i + 1) * n]
            if edge[i + 1] - edge[i] >= 10 and np.isfinite(part).any():
                fast[i] = np.median(v[order[edge[i]:edge[i + 1]]]) * np.nanmedian(part) > MAX_M_PER_S
        z = (int(np.searchsorted(self.cum, 0.0, "right")) - 1) // n
        on, back = np.flatnonzero(fast[z + 1:]), np.flatnonzero(fast[:z])
        if len(on):
            self.m[(z + 1 + on[0]) * n + 1:] = np.nan
        if len(back):
            self.m[:(back[-1] + 1) * n] = np.nan

    def follow(self, x, y, k, expect=None):
        """The same for the points of one path, in order of time, where the nearest point of the line is not always the right
        one: far away two parts of a line come close to each other, and a path lying between them leaps from one to the
        other. From point k (taken within 80 pixels of distance `expect`, if given) outwards, each point is looked for no
        further along the line from the one before it than twice the pixels between the two, and 15."""
        a, d, l2 = self.p[:-1], self.d, np.maximum(self.len ** 2, 1e-12)
        px, py = x[:, None] - a[:, 0], y[:, None] - a[:, 1]
        u = np.clip((px * d[:, 0] + py * d[:, 1]) / l2, 0.0, 1.0)
        d2 = (px - u * d[:, 0]) ** 2 + (py - u * d[:, 1]) ** 2
        sc = self.cum[:-1] + u * self.len
        j = np.zeros(len(x), int)
        near = np.abs(sc[k] - expect) <= 80.0 if expect is not None and expect == expect else np.zeros(0, bool)
        j[k] = int(np.argmin(np.where(near, d2[k], np.inf))) if near.any() else int(np.argmin(d2[k]))
        reach = 2.0 * np.hypot(np.diff(x), np.diff(y)) + 15.0
        for i in range(k + 1, len(x)):
            j[i] = int(np.argmin(np.where(np.abs(sc[i] - sc[i - 1, j[i - 1]]) <= reach[i - 1], d2[i], np.inf)))
        for i in range(k - 1, -1, -1):
            j[i] = int(np.argmin(np.where(np.abs(sc[i] - sc[i + 1, j[i + 1]]) <= reach[i], d2[i], np.inf)))
        r = np.arange(len(x))
        return sc[r, j], np.sign(d[j, 0] * py[r, j] - d[j, 1] * px[r, j]) * np.sqrt(d2[r, j])

    def at(self, s, off):
        """The point at distance s along the line and `off` to the side of it."""
        j = np.clip(np.searchsorted(self.cum, s, "right") - 1, 0, len(self.len) - 1)
        u = (s - self.cum[j]) / np.maximum(self.len[j], 1e-9)
        nx, ny = -self.d[j, 1] / np.maximum(self.len[j], 1e-9), self.d[j, 0] / np.maximum(self.len[j], 1e-9)
        return self.p[j, 0] + u * self.d[j, 0] + off * nx, self.p[j, 1] + u * self.d[j, 1] + off * ny

    def in_metres(self, s):
        return np.interp(s, self.cum, self.m) if self.m is not None else np.full(len(s), np.nan)


def median_line(runs, n, share):
    """runs: per vehicle (index, distance, x, y), distance rising. The median position at every STEP of distance, over the
    stretch around 0 where at least `share` of the n vehicles were seen. Returns (points, index of the point at 0) or None."""
    X, Y = np.full((n, 2 * REACH + 1), np.nan), np.full((n, 2 * REACH + 1), np.nan)
    for i, dist, x, y in runs:
        k0, k1 = max(int(np.ceil(dist[0] / STEP)), -REACH), min(int(np.floor(dist[-1] / STEP)), REACH)
        if k1 > k0:
            ks = np.arange(k0, k1 + 1)
            X[i, ks + REACH], Y[i, ks + REACH] = np.interp(ks * STEP, dist, x), np.interp(ks * STEP, dist, y)
    ok = np.isfinite(X).sum(0) >= max(5, int(round(share * n)))
    if not ok[REACH]:
        return None
    lo = hi = REACH
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < 2 * REACH and ok[hi + 1]:
        hi += 1
    if hi - lo < 6:
        return None
    p = np.c_[np.nanmedian(X[:, lo:hi + 1], axis=0), np.nanmedian(Y[:, lo:hi + 1], axis=0)]
    pad = np.r_[np.repeat(p[:1], 2, axis=0), p, np.repeat(p[-1:], 2, axis=0)]         # smoothed lightly; the two ends stay where they are
    q = np.c_[np.convolve(pad[:, 0], np.ones(5) / 5, "valid"), np.convolve(pad[:, 1], np.ones(5) / 5, "valid")]
    q[0], q[-1] = p[0], p[-1]
    return q, REACH - lo


def usual_path(tracks, bounds, georef, entry=True):
    """The median path of some vehicles of one movement. tracks: [(t, x, y, box width, time at the gate)], the points with a whole box.
    The vehicles are lined up by the distance each had driven from the gate; the line runs as far each way as four in ten of them
    were seen (further out the ones still in the picture are those of one lane, and the median wanders off to them).
    entry: the gate is the one the movement comes in by (else the one it leaves by)."""
    tracks = [k for k in tracks if len(k[0]) >= 3]
    if len(tracks) < MIN_PATHS:
        return None
    tracks = tracks[::int(np.ceil(len(tracks) / 1500))]
    runs = []
    for i, (t, x, y, w, tg) in enumerate(tracks):
        for part in whole_parts(t, x, y):
            if t[part][0] <= tg <= t[part][-1]:
                _, xk, yk, dist = travelled(t[part], x[part], y[part], w, tg)
                if len(xk) >= 2:
                    runs.append((i, dist, xk, yk))
    found = median_line(runs, len(tracks), 0.4)
    if found is None:
        return None
    p, zero = found
    # an end that doubles back is the first or last boxes of tracks far away jumping about: the line stops short of it. Away from
    # the junction (before an entry gate, past an exit gate) the road runs on and any sharp bend counts; on the junction's side
    # a tight turn far away is a turn, and only a turn back counts.
    k = 3
    if len(p) > 4 * k:
        a, b = p[k:-k] - p[:-2 * k], p[2 * k:] - p[k:-k]
        turn = (a * b).sum(1) / np.maximum(np.hypot(a[:, 0], a[:, 1]) * np.hypot(b[:, 0], b[:, 1]), 1e-9)
        sharp, back = np.flatnonzero(turn < 0.25) + k, np.flatnonzero(turn < -0.3) + k
        up, down = (sharp, back) if entry else (back, sharp)
        lo = max([q for q in up if q < zero - k], default=-1) + 1
        hi = min([q for q in down if q > zero + k], default=len(p))
        p, zero = p[lo:hi], zero - lo
    cut = min(4, zero, len(p) - 1 - zero)                                  # the last steps of each end are the least sure
    if len(p) - 2 * cut >= 8:
        p, zero = p[cut:len(p) - cut], zero - cut
    if len(p) < 6:
        return None
    return Line(p, zero, bounds, georef)


def stretches(S):
    """Per vehicle: the rows of the tracks that are its own, in order of time (the stretch at the entry gate, then the one at the exit gate)."""
    t = S.d.time_s.to_numpy()
    out = []
    for r, mine in zip(S.c.itertuples(), M.own_rows(S.c, S.d)):
        parts = [np.arange(i0, i1) for i0, i1 in mine]
        if len(parts) == 2 and len(parts[0]) and len(parts[1]):               # two pieces of track in the picture at once: one, then the other
            a, b = parts
            lo, hi = max(t[a[0]], t[b[0]]), min(t[a[-1]], t[b[-1]])
            cut = min(max((lo + hi) / 2, r.t_in), r.t_out - 0.05) if hi >= lo else t[a[-1]]
            parts = [a[t[a] <= cut], b[t[b] > cut]]
        out.append(np.concatenate(parts) if parts else np.zeros(0, int))
    return claims(out, t, np.fmin(S.c.t_in.to_numpy(), S.c.t_out.to_numpy()), np.fmax(S.c.t_in.to_numpy(), S.c.t_out.to_numpy()))


def claims(rows, t, first, last, takes=None):
    """A track that went on from one vehicle to the next (they swap in the distance) is claimed by both. A row goes to the
    vehicle that is between its gates then, else to the one on its way to its first gate, not to the one that has passed
    its last. first, last: each vehicle's first and last gate time. takes: the vehicles that take part (all, if not given).
    Changes rows in place and returns it."""
    part = range(len(rows)) if takes is None else np.flatnonzero(takes)
    held = np.zeros(len(t), np.int8)
    for n in part:
        held[rows[n]] += 1
    if (held > 1).any():
        rank = {}                                                             # row -> (how well it is held, by which vehicle)
        for n in part:
            r = rows[n]
            for i in r[held[r] > 1]:
                how = 2 if first[n] <= t[i] <= last[n] else 1 if t[i] < first[n] else 0
                if i not in rank or how > rank[i][0]:
                    rank[i] = (how, n)
        for n in part:
            r = rows[n]
            twice = held[r] > 1
            if twice.any():
                rows[n] = r[~twice | np.array([rank.get(i, (0, n))[1] == n for i in r])]
    return rows


def pace(tt, xx, yy):
    """Pixels from each point of a track to the next, per tick; nan across a hole."""
    return np.where(np.diff(tt) <= HOLE, np.hypot(np.diff(xx), np.diff(yy)), np.nan)


def pace_at(p, a, b):
    """How fast a track was going just before its point a and just after its point b: the median of its three steps there
    (no more: towards the camera every step is a third longer than the one before, and a median of five lags behind that)."""
    back, on = p[:a], p[b:]
    back, on = back[np.isfinite(back)][-3:], on[np.isfinite(on)][:3]
    return (float(np.median(back)) if len(back) else 0.0), (float(np.median(on)) if len(on) else 0.0)


def slack(wide):
    """Pixels the bottom centre of a box may leap from one frame to the next without the vehicle having moved: half the box
    width (10 at least; 30 at most, a lorry close to the camera is very wide)."""
    return np.minimum(np.maximum(0.5 * wide, 10.0), 30.0)


def drivable(dist, dt, before, after, wide):
    """Can a vehicle get `dist` pixels on in `dt` seconds? At twice what it was doing either side (pixels a tick) at the most,
    plus what its box may leap (once), plus what it gains by speeding up all the way (a box width and a half a second, every
    second - about what a car can do)."""
    return dist <= 2.0 * max(before, after) * dt / TICK + float(slack(wide)) + 0.75 * wide * dt * dt + 1e-6


def open_hole(tt, xx, yy, ww, p, a, b, a_min, b_max):
    """Points a and b of a path, one after the other, are further apart than can be driven in the time between them. Give up
    points on either side, as few as it takes, until that is no longer so; the hole is then filled like any other. Returns the
    new (a, b), or None if it cannot be done without going past a_min or b_max."""
    while True:
        before, after = pace_at(p, a, b)
        if drivable(np.hypot(xx[b] - xx[a], yy[b] - yy[a]), tt[b] - tt[a], before, after, max(ww[a], ww[b])):
            return a, b
        ways = []
        if a > a_min:
            ways.append((np.hypot(xx[b] - xx[a - 1], yy[b] - yy[a - 1]) / (tt[b] - tt[a - 1]), a - 1, b))
        if b < b_max:
            ways.append((np.hypot(xx[b + 1] - xx[a], yy[b + 1] - yy[a]) / (tt[b + 1] - tt[a]), a, b + 1))
        if not ways:
            return None
        _, a, b = min(ways)


def join_halves(S, rows, V):
    """A vehicle paired from two tracks (matched): where the stretch at the entry gate hands over to the stretch at the exit
    gate the two can be far apart, when both were in the picture at once or one began as the other ended. Points are given up
    either side of the hand-over (JOIN_N at most, never a gate crossing) until the hole between can be driven. Where it cannot
    - the track that leaves begins too soon and too far away to be the same vehicle - and where the two tracks were in the
    picture at the same moment in different places (movements.py refuses such a pair only from half a second together), the
    path keeps only the track that came in.
    Returns (rows, which vehicles were left without their leaving stretch, how many hand-overs were opened into a hole)."""
    d = S.d
    t, x, y, w, chain = (d[k].to_numpy() for k in ("time_s", "x", "gy", "bw", "chain"))
    t_in, t_out = V.t_in.to_numpy(), V.t_out.to_numpy()
    lone, opened = np.zeros(len(rows), bool), 0
    mine = M.own_rows(S.c, S.d)
    for n in np.flatnonzero((S.c.chain_in.to_numpy() >= 0) & (S.c.chain_out.to_numpy() >= 0) & (S.c.chain_in.to_numpy() != S.c.chain_out.to_numpy())):
        r = rows[n]
        other = np.flatnonzero(chain[r] != S.c.chain_in.iat[n]) if len(r) else np.zeros(0, int)
        if not len(other) or other[0] == 0:
            continue
        k = int(other[0])                                   # r[:k] came in, r[k:] goes out
        tt, xx, yy, ww = t[r], x[r], y[r], w[r]
        if len(mine[n]) == 2:                               # the two stretches as they are, before one was cut where the other begins
            a, b = (np.arange(i0, i1) for i0, i1 in mine[n])
            if len(a) and len(b) and min(t[a[-1]], t[b[-1]]) >= max(t[a[0]], t[b[0]]):
                at = np.linspace(max(t[a[0]], t[b[0]]), min(t[a[-1]], t[b[-1]]), 5)
                gap = np.hypot(np.interp(at, t[a], x[a]) - np.interp(at, t[b], x[b]), np.interp(at, t[a], y[a]) - np.interp(at, t[b], y[b]))
                if gap.min() > max(15.0, 0.75 * max(np.median(w[a]), np.median(w[b]))):
                    rows[n], lone[n] = r[:k], True
                    continue
        p = pace(tt, xx, yy)
        before, after = pace_at(p, k - 1, k)
        if drivable(np.hypot(xx[k] - xx[k - 1], yy[k] - yy[k - 1]), tt[k] - tt[k - 1], before, after, max(ww[k - 1], ww[k])):
            continue
        a_min = max(min(int(np.searchsorted(tt[:k], t_in[n])), k - 1), k - 1 - JOIN_N)                 # the first point past the entry gate stays
        b_max = min(max(k + int(np.searchsorted(tt[k:], t_out[n], "right")) - 1, k), k + JOIN_N)       # and the last one before the exit gate
        got = open_hole(tt, xx, yy, ww, p, k - 1, k, a_min, b_max)
        if got is None:
            rows[n], lone[n] = r[:k], True
        else:
            rows[n], opened = np.r_[r[:got[0] + 1], r[got[1]:]], opened + 1
    return rows, lone, opened


def gate_for(S):
    """Per vehicle: the line of the first gate it crossed and of the last, as (gate, which y its point is measured at)."""
    mv, d = S.cfg["movements"], S.d
    t, x, yb, yc, chain = (d[k].to_numpy() for k in ("time_s", "x", "gy", "y", "chain"))
    ins = {e["name"]: C.Gate(e) for e in mv["entries"]}
    outs = {}
    for e in mv["exits"]:
        outs.setdefault(e["name"], []).append(C.Gate(e))
    ent = S.extra["ent"]
    name_in = dict(zip(zip(ent.chain, ent.time_s), ent.gate))

    def crossed(c, when, lines):                           # of several lines across one way out: the one it was on then
        if len(lines) == 1:
            return lines[0]
        lo, hi = np.searchsorted(chain, c), np.searchsorted(chain, c, "right")
        i = min(lo + int(np.searchsorted(t[lo:hi], when)), hi - 1)
        return min(lines, key=lambda g: abs(g.su(x[i], (yb if g.cfg.get("point", "center") == "bottom" else yc)[i])[0]))

    head, tail = [], []
    for r in S.c.itertuples():
        g_in = ins.get(name_in.get((r.chain_in, r.t_in))) if r.chain_in >= 0 else None
        g_out = crossed(r.chain_out, r.t_out, outs[r.exit]) if r.chain_out >= 0 and r.exit in outs else None
        head.append(g_in or g_out)
        tail.append(g_out or g_in)
    return head, tail


UP_S, DOWN_S = 180.0, 60.0    # how long before its first gate, and after its last, a path may follow its track
JOINT_LAP = 0.3               # two pieces of track either side of a break are one vehicle only with their boxes this much on top of each
                              # other (IoU). Without it 2 or 3 of 24 joints looked at led on to the next vehicle in a queue; at 0.2, and
                              # asked only of short breaks, 4 of 24 were still a box width apart or on the next car after 2-3 s
JOIN_N, MEND_N = 5, 10        # points given up either side, at most, to open a hole that can be driven: where two tracks were
                              # paired into one vehicle, and at a jump inside a path


def extend(S, rows, V, lines, lone):
    """More of each vehicle's track than movements.py gave it. Back along its track from where its stretch begins, as far as
    the gate crossing before its own on that track (another vehicle's), the start of the track, or UP_S seconds before its
    gate; and on after its last gate, as far as the next gate crossing on that track, its end, or DOWN_S seconds. Only rows of
    the tracks, nothing made up. A track can hold more than one vehicle, so walking away from the gate the path stops
      - at the point furthest back from the gate line (what the track did before it turned towards the gate is not this vehicle),
      - where the track moves the wrong way along the movement's usual path by more than half a box width,
      - at a joint between two pieces of track that does not look like one vehicle driving on: the new piece has to begin where
        the old one would be by then, in its lane, with a box of about the same size that lies on the old one, or on
        where the old one would be by then (JOINT_LAP).
    Returns (rows, what stopped each walk: a count per reason, and per vehicle (rows taken before, rows taken after, why the
    walk back stopped, why the walk on stopped, rows it could have taken before, rows it could have taken after))."""
    d = S.d
    t, x, y, yc, w, h, piece, chain = (d[k].to_numpy() for k in ("time_s", "x", "gy", "y", "bw", "bh", "track_id", "chain"))
    box = d[["x1", "y1", "x2", "y2"]].to_numpy()
    ev = pd.concat([S.extra["ent"][["chain", "time_s"]], S.extra["ext"][["chain", "time_s"]]]).sort_values(["chain", "time_s"])
    events = {c: g.to_numpy() for c, g in ev.groupby("chain").time_s}
    none = np.zeros(0)
    t_in, t_out, mov = V.t_in.to_numpy(), V.t_out.to_numpy(), V.movement.to_numpy()
    g_head, g_tail = gate_for(S)
    why, detail = {}, {}

    def past(g, i):                                        # how far past a gate line the rows are, and where along it, in pixels
        s_, u_ = g.su(x[i], (y if g.cfg.get("point", "center") == "bottom" else yc)[i])
        return s_, u_ * g.len

    # ---- how far each walk may go at all ----
    reach = {}
    for n, r in enumerate(rows):
        if not len(r):
            continue
        up = down = np.zeros(0, int)
        i0, i1 = r[0], r[-1]
        t0 = t_in[n] if t_in[n] == t_in[n] else t_out[n]
        c = chain[i0]
        lo = np.searchsorted(chain, c)
        e = events.get(c, none)
        k = np.searchsorted(e, t0)
        j = lo + np.searchsorted(t[lo:i0], max(e[k - 1] if k > 0 else -np.inf, t0 - UP_S), "right")
        if j < i0 and g_head[n] is not None:               # not before the point furthest back from the gate (to within a quarter box:
            to = lo + np.searchsorted(t[lo:np.searchsorted(chain, c, "right")], t0, "right")   # one that stood there shakes)
            back = past(g_head[n], np.arange(j, max(to, i0 + 1)))[0]
            far = int(np.argmax(back <= back.min() + max(3.0, 0.25 * float(np.median(w[j:i0 + 1])))))
            why["furthest back"] = why.get("furthest back", 0) + (far > 0)
            j += far
        if j < i0:
            up = np.arange(j, i0)
        t1 = t_in[n] if lone[n] or t_out[n] != t_out[n] else t_out[n]
        c = chain[i1]
        hi = np.searchsorted(chain, c, "right")
        e = events.get(c, none)
        k = np.searchsorted(e, t1, "right")
        j = i1 + 1 + np.searchsorted(t[i1 + 1:hi], min(e[k] if k < len(e) else np.inf, t1 + DOWN_S))
        if j > i1 + 1:
            down = np.arange(i1 + 1, j)
        if len(up) or len(down):
            reach[n] = (up, down)

    # ---- and where it stops on the way ----
    def stop(q, s_, o_, n_new, back):
        """q: rows in order of time, the new ones (n_new of them) and a few of the vehicle's own next to them (after them if
        `back`, else before). Returns how many of the new rows to take, counted from the vehicle's own, and what stopped it."""
        if not back:                                       # the same walk, turned round: away from the gate is always to the left
            q, s_, o_ = q[::-1], -s_[::-1], o_[::-1]
        ww, pp, tt = w[q], piece[q], t[q]
        take, reason = n_new, "as far as it goes"
        later = np.minimum.accumulate(s_[:n_new + 1][::-1])[::-1]             # the least distance along the path from here to the vehicle's own
        wrong = np.flatnonzero(s_[:n_new] > later[1:] + np.maximum(8.0, np.minimum(0.5 * ww[:n_new], 40.0)))
        first = 0
        if len(wrong):                                     # back to where it turned round, not just to where that shows
            v = int(wrong[-1])
            sub = s_[v + 1:n_new]
            first = v + 1 + int(np.argmax(sub <= sub.min() + max(3.0, 0.15 * float(np.median(ww[v + 1:n_new]))))) if len(sub) else n_new
            reason = "wrong way"
        for j in np.flatnonzero(pp[:-1] != pp[1:])[::-1]:                      # joints, from the vehicle's own outwards
            if j >= n_new or j < first:
                continue
            a0 = j - int(np.argmax(np.r_[pp[j::-1] != pp[j], True])) + 1       # the old piece runs a0..j, the new one j+1..b1 (in time: turned round, the other way)
            b1 = j + int(np.argmax(np.r_[pp[j + 1:] != pp[j + 1], True]))
            ka, kb = max(a0, j - 5), min(b1, j + 6)
            va = (s_[j] - s_[ka]) / abs(tt[j] - tt[ka]) if j > ka else 0.0
            vb = (s_[kb] - s_[j + 1]) / abs(tt[kb] - tt[j + 1]) if kb > j + 1 else 0.0
            dt, size, speed = abs(tt[j + 1] - tt[j]), max(ww[j], ww[j + 1]), max((va + vb) / 2, 0.0)
            area = (ww[j] * h[q[j]]) / max(ww[j + 1] * h[q[j + 1]], 1e-9)
            rate = [np.array([x[q[i1]] - x[q[i0]], y[q[i1]] - y[q[i0]]]) / (tt[i1] - tt[i0])       # the new box lies on the old one, as it is
                    for i0, i1 in ((ka, j), (j + 1, kb)) if i1 > i0 and tt[i1] != tt[i0]]                  # or moved on at the pace of the two pieces
            lap = float(iou_of(box[q[j]][None], box[q[j + 1]][None])[0])
            if rate and speed * dt > 0.25 * size:          # (one that stood is not moved on: the pace of a standing box is its shaking)
                on = np.mean(rate, axis=0) * (tt[j + 1] - tt[j])
                lap = max(lap, float(iou_of((box[q[j]] + np.r_[on, on])[None], box[q[j + 1]][None])[0]))
            if (abs(s_[j + 1] - s_[j] - speed * dt) > max(0.5 * size, 0.35 * speed * dt) or abs(o_[j + 1] - o_[j]) > 0.5 * size
                    or not 0.5 <= area <= 2.0 or lap < JOINT_LAP):
                first, reason = j + 1, "joint"
                break
        return n_new - first, reason

    for m in pd.unique(mov):
        of = [n for n in reach if mov[n] == m]
        line = lines.get(m)
        if line is not None and of:
            need = np.unique(np.concatenate([np.r_[reach[n][0], rows[n][:6], rows[n][-6:], reach[n][1]] for n in of]))
            s_all, o_all = line.project(x[need], y[need])
        for n in of:
            up, down = reach[n]
            r = rows[n]
            took = [np.zeros(0, int), np.zeros(0, int), "", ""]
            for new, own, back, g in ((up, r[:6], True, g_head[n]), (down, r[-6:], False, g_tail[n])):
                if not len(new):
                    continue
                q = np.r_[new, own] if back else np.r_[own, new]
                if line is not None:
                    at = np.searchsorted(need, q)
                    s_, o_ = s_all[at], o_all[at]
                elif g is not None:                        # no usual path: how far past the gate line, and where along it
                    s_, o_ = past(g, q)
                else:
                    continue
                take, reason = stop(q, s_, o_, len(new), back)
                if back:
                    took[0], took[2] = new[len(new) - take:], reason
                    r = np.r_[took[0], r]
                else:
                    took[1], took[3] = new[:take], reason
                    r = np.r_[r, took[1]]
                why[reason] = why.get(reason, 0) + 1
            rows[n] = r
            detail[n] = (took[0], took[1], took[2], took[3], up, down)
    return rows, why, detail


def forwards(tt, ss, ww, first, last):
    """Outside its gates a vehicle drives forwards along its movement's path. Where a path, walked from its first gate back,
    lies further along than everything nearer the gate by more than half a box width (8 pixels at least, 40 at most), what
    lies beyond is not this vehicle - a track that leapt to the vehicle in front while it was lost, or went on with another
    one - and the path begins where it was furthest back. The same after its last gate. tt, ss, ww: time, distance along
    the path and box width of the points. Returns (a, b): the points a..b-1 stay."""
    def turn(s_, w_):                                      # from the far end to the gate: how many points to drop at the far end
        if len(s_) < 2:
            return 0
        later = np.minimum.accumulate(s_[::-1])[::-1]
        wrong = np.flatnonzero(s_[:-1] > later[1:] + np.maximum(8.0, np.minimum(0.5 * w_[:-1], 40.0)))
        if not len(wrong):
            return 0
        v = int(wrong[-1])
        sub = s_[v + 1:]
        return v + 1 + int(np.argmax(sub <= sub.min() + max(3.0, 0.15 * float(np.median(w_[v + 1:])))))
    k0 = min(int(np.searchsorted(tt, first)), len(tt) - 1)                 # the first point at or past the first gate
    k1 = max(int(np.searchsorted(tt, last, "right")) - 1, 0)               # the last one at or before the last gate
    return turn(ss[:k0 + 1], ww[:k0 + 1]), len(tt) - turn(-ss[k1:][::-1], ww[k1:][::-1])


def steady(tt, ss):
    """The distance along the path as a running median over STEADY_S either side (less at the ends of the path, and never
    across a hole left open). Where the distance only rises - a vehicle driving on, however it speeds up or slows down - that
    changes nothing; where a box leapt for a few frames it takes the leap out."""
    out = ss.copy()
    cuts = np.r_[0, np.flatnonzero(np.diff(tt) > HOLE) + 1, len(tt)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 3:
            continue
        q, h = ss[a:b], min(int(round(STEADY_S / TICK)), b - a - 1)
        pad = np.r_[2 * q[0] - q[h:0:-1], q, 2 * q[-1] - q[-2:-h - 2:-1]]           # carried on past each end the way it came
        out[a:b] = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1), axis=1)
    return out


def mend(rows, t, x, y, w, first, last):
    """Takes the jumps out of the paths. Where two points one after the other (or the two ends of a hole) are further apart
    than can be driven in the time between them - a box that leapt for a frame, a track that went on with another vehicle, two
    pieces joined across a gap - points are given up either side (MEND_N at most, never the points at a gate) until the hole
    can be driven, and it is filled like any other. Where that does not do it, what lies beyond the jump is not this vehicle:
    before its first gate the path begins after the jump, after its last gate it ends before it. Between its gates the jump
    stays (and is listed at the end). first, last: the time of each vehicle's first and last gate on this track.
    Returns (rows, holes opened, paths cut short at a jump, jumps left as they are)."""
    opened = cut = left = 0
    for n, r in enumerate(rows):
        if len(r) < 2:
            continue
        tt, xx, yy, ww = t[r], x[r], y[r], w[r]
        dt, wide = np.diff(tt), np.maximum(ww[1:], ww[:-1])
        sus = np.flatnonzero(np.hypot(np.diff(xx), np.diff(yy)) > slack(wide) + 0.75 * wide * dt * dt)
        if not len(sus):
            continue
        p = pace(tt, xx, yy)
        hold = []
        for g in (first[n], last[n]):                      # the two points either side of a gate crossing stay
            k = int(np.searchsorted(tt, g))
            hold += [i for i in (k - 1, k) if 0 <= i < len(r) and abs(tt[i] - g) <= 0.35]
        hold = np.unique(hold).astype(int)
        keep, floor = np.ones(len(r), bool), 0
        for a in sus:
            a, b = int(a), int(a) + 1
            if a < floor:                                  # inside a hole just opened
                continue
            if drivable(np.hypot(xx[b] - xx[a], yy[b] - yy[a]), tt[b] - tt[a], *pace_at(p, a, b), max(ww[a], ww[b])):
                continue
            a_min = max([floor, a - MEND_N] + [int(i) for i in hold[hold <= a][-1:]])
            b_max = min([len(r) - 1, b + MEND_N] + [int(i) for i in hold[hold >= b][:1]])
            got = open_hole(tt, xx, yy, ww, p, a, b, a_min, b_max)
            if got is not None:
                keep[got[0] + 1:got[1]] = False
                opened, floor = opened + 1, got[1]
            elif tt[b] <= first[n]:
                keep[:b] = False
                cut, floor = cut + 1, b
            elif tt[a] >= last[n]:
                keep[b:] = False
                cut += 1
                break
            else:
                left += 1
        if not keep.all():
            rows[n] = r[keep]
    return rows, opened, cut, left


def jumps(veh, tt, xx, yy, wide, src):
    """The finished paths, checked the way mend() works: from each seen point to the next seen point of its vehicle (one
    step, or a filled stretch), can that be driven - drivable(), with what the track was doing either side taken from its
    three seen steps there - and is a filled stretch at a steady speed. Returns {vehicle: its longest step that fails}."""
    seen = np.flatnonzero(src == 1)
    i, j = seen[:-1], seen[1:]
    ok = veh[i] == veh[j]
    i, j = i[ok], j[ok]
    if not len(i):
        return {}
    st = np.where(veh[1:] == veh[:-1], np.hypot(np.diff(xx), np.diff(yy)), 0.0)
    along = np.r_[0.0, np.cumsum(st)]
    way, ticks = along[j] - along[i], j - i                # the points of a path are a tick apart,
    shut = np.abs((tt[j] - tt[i]) / TICK - ticks) < 0.5    # but for a hole that was left open
    one = (ticks == 1) & shut
    F, FV = way[one], veh[i][one]                          # the single steps, in order
    at = np.cumsum(one) - one                              # how many of them come before each link

    def doing(first):                                      # median of the three single steps from `first` on, of the same vehicle
        got = np.full((len(way), 3), np.nan)
        for o in range(3):
            k = first + o
            good = (k >= 0) & (k < len(F))
            kk = np.clip(k, 0, max(len(F) - 1, 0))
            if len(F):
                good &= FV[kk] == veh[i]
                got[good, o] = F[kk[good]]
        got = np.sort(got, axis=1)                         # nan last
        have = np.isfinite(got).sum(1)
        return np.where(have == 3, got[:, 1], np.where(have == 2, (got[:, 0] + got[:, 1]) / 2, np.where(have == 1, got[:, 0], 0.0)))
    before, after = np.nan_to_num(doing(at - 3)), np.nan_to_num(doing(at + one))
    w_, T = np.maximum(wide[i], wide[j]), ticks * TICK
    hop = np.maximum.reduceat(st, i)                       # the longest step of each link (i rises; past the last seen point of a vehicle the steps are 0)
    bad = shut & ((way > 2.0 * np.maximum(before, after) * ticks + slack(w_) + 0.75 * w_ * T * T + 1e-6) | (~one & (hop > 2.0 * way / ticks + 2.0 + 1e-6)))
    out = {}
    for v, h in zip(veh[i][bad], hop[bad]):
        out[int(v)] = max(out.get(int(v), 0.0), float(h))
    return out


def together(ra, rb, fr, x, y, w, box):
    """What two tracks did on the frames they share: (frames shared, share of them with the two ground points within half
    a box width, median overlap of the two boxes as IoU, median distance in box widths)."""
    common, ka, kb = np.intersect1d(fr[ra], fr[rb], return_indices=True)
    if not len(common):
        return 0, 0.0, 0.0, np.inf
    ia, ib = ra[ka], rb[kb]
    dist = np.hypot(x[ia] - x[ib], y[ia] - y[ib]) / np.minimum(w[ia], w[ib])
    return len(common), float((dist <= 0.5).mean()), float(np.median(iou_of(box[ia], box[ib]))), float(np.median(dist))


def iou_of(p, q):
    iw = np.clip(np.minimum(p[:, 2], q[:, 2]) - np.maximum(p[:, 0], q[:, 0]), 0, None)
    ih = np.clip(np.minimum(p[:, 3], q[:, 3]) - np.maximum(p[:, 1], q[:, 1]), 0, None)
    return iw * ih / np.maximum((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) + (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]) - iw * ih, 1e-9)


def double_counts(S, rows, V, lines, whole):
    """One vehicle that the gates counted twice. Fills V.counted, V.duplicate_of and V.duplicate_why, and gives a vehicle
    seen only coming in the leaving stretch that turned out to be its own (rows is changed in place).

    same path    two vehicles whose own tracks were in the picture together for half a second or more, one box on the other
    continues    a vehicle whose track begins on top of another vehicle's track just as that one ends
    two halves   a vehicle seen only leaving that fits a vehicle of the same movement seen only coming in

    The first two only where the two rows can be one vehicle at all: the same approach if both were seen coming in, the same
    exit if both were seen leaving. The row that says less about the vehicle is the double count."""
    d, c, mv = S.d, S.c, S.cfg["movements"]
    t, x, y, w, piece, fr = (d[k].to_numpy() for k in ("time_s", "x", "gy", "bw", "track_id", "frame"))
    box = d[["x1", "y1", "x2", "y2"]].to_numpy()
    basis, origin, leave, mov = (V[k].to_numpy() for k in ("basis", "origin", "exit", "movement"))
    came, left = basis != M.ENTRY_GUESSED, basis != M.EXIT_GUESSED          # seen at an entry gate / at an exit gate
    counted, dup_of, why = np.ones(len(V), int), np.zeros(len(V), int), np.full(len(V), "", object)
    t_out, u_out = V.t_out.to_numpy().copy(), V.u_out.to_numpy().copy()

    def one_vehicle(a, b):
        """Can rows a and b be one vehicle (a's track the earlier)? Returns the row that is then the double count, or -1."""
        if not counted[a] or not counted[b]:
            return -1
        if (came[a] and came[b] and origin[a] != origin[b]) or (left[a] and left[b] and leave[a] != leave[b]):
            return -1
        if not (came[a] and came[b]) and not (left[a] and left[b]) and mov[a] != mov[b]:      # one seen only coming in, one only leaving
            return -1
        return b if int(came[b]) + int(left[b]) <= int(came[a]) + int(left[a]) else a

    def settle(a, b, lose, reason, *measured):
        keep = a if lose == b else b
        if TRACE is not None:
            TRACE.append((reason, a + 1, b + 1, lose + 1) + measured)
        counted[lose], dup_of[lose], why[lose] = 0, keep + 1, reason
        if not left[keep] and not came[lose] and mov[keep] == mov[lose]:      # the leaving half of a vehicle seen coming in: its path goes on
            mine, other = rows[keep], rows[lose]
            other = other[t[other] > (t[mine[-1]] if len(mine) else -np.inf)]
            rows[keep] = np.r_[mine, other]
            t_out[keep], u_out[keep] = t_out[lose], u_out[lose]
            left[keep] = True

    # ---- same path: found on the frames two vehicles share, a grid of cells to look only at neighbours ----
    n_of = np.array([len(r) for r in rows])
    who, at = np.repeat(np.arange(len(rows)), n_of), (np.concatenate(rows) if len(rows) else np.zeros(0, int))
    P = pd.DataFrame({"v": who, "f": fr[at], "x": x[at], "y": y[at], "w": w[at]})
    cell = max(20.0, float(np.median(w))) if len(at) else 20.0
    P["cx"], P["cy"] = (P.x // cell).astype(int), (P.y // cell).astype(int)
    near = []
    for dx, dy in ((0, 0), (1, -1), (1, 0), (1, 1), (0, 1)):
        m = P.merge(P.assign(cx=P.cx + dx, cy=P.cy + dy), on=["f", "cx", "cy"], suffixes=("", "_b"))
        m = m[(m.v < m.v_b) if (dx, dy) == (0, 0) else (m.v != m.v_b)]
        m = m[np.hypot(m.x - m.x_b, m.y - m.y_b) <= 0.5 * np.minimum(m.w, m.w_b)]
        near.append(pd.DataFrame({"a": np.minimum(m.v, m.v_b), "b": np.maximum(m.v, m.v_b)}))
    near = pd.concat(near).value_counts().reset_index(name="n")
    start = np.array([t[r[0]] if len(r) else np.inf for r in rows])
    for a, b in near[near.n >= 4][["a", "b"]].sort_values(["a", "b"]).to_numpy():
        if start[b] < start[a]:
            a, b = b, a
        n, share, iou, _ = together(rows[a], rows[b], fr, x, y, w, box)
        if n >= 5 and share >= 0.8 and iou >= SAME_BOX:
            lose = one_vehicle(a, b)
            if lose >= 0:
                settle(a, b, lose, SAME_PATH, n, share, iou)

    # ---- continues: a track that begins on top of another vehicle's track as that one ends ----
    span = d.groupby("track_id").time_s.agg(["min", "max"])
    first, last = span["min"].to_dict(), span["max"].to_dict()
    has = n_of > 0
    i0, i1 = np.array([r[0] if len(r) else 0 for r in rows]), np.array([r[-1] if len(r) else 0 for r in rows])
    ended = has & np.array([last[piece[i]] == t[i] for i in i1])             # the track itself stopped there, the path was not just cut
    began = has & np.array([first[piece[i]] == t[i] for i in i0])
    B = np.flatnonzero(began)
    B = B[np.argsort(t[i0[B]])]
    tb = t[i0[B]]
    for a in np.flatnonzero(ended):
        ta = t[i1[a]]
        for b in B[np.searchsorted(tb, ta - 2.0):np.searchsorted(tb, ta + 0.3, "right")]:
            if b == a or (left[a] and came[b]):                              # after leaving, nobody comes in
                continue
            n, _, iou, dist = together(rows[a], rows[b], fr, x, y, w, box)
            if n < 3 or iou < SAME_BOX or dist > 0.6:
                continue
            born = rows[b][:5]                                               # and it was there from its first frames on: two vehicles
            n0, _, iou0, dist0 = together(rows[a], born, fr, x, y, w, box)    # side by side whose boxes met later are not one
            if n0 >= 2 and iou0 >= SAME_BOX and dist0 <= 0.6:
                lose = one_vehicle(a, b)
                if lose >= 0:
                    settle(a, b, lose, CONTINUES, n, dist, iou, t[i0[b]] - ta)

    # ---- two halves: seen only leaving, and a vehicle of the same movement seen only coming in shortly before ----
    # Timing alone does not do it: in a busy hour there is always some vehicle that was lost coming in within max_trip_s
    # before any vehicle seen leaving, and drawn on the video such pairs were mostly two vehicles. So the two tracks have
    # to make one drive along the movement's usual path: the leaving track begins within a few seconds of the end of the
    # entering one, where that vehicle would be by then at the speed the two tracks were driving, in its lane, and
    # wherever both were in the picture at once they were on the same vehicle
    max_trip = mv.get("max_trip_s", 45.0)
    t_in = V.t_in.to_numpy()
    lone_in = np.flatnonzero((basis == M.EXIT_GUESSED) & (counted == 1) & ~left)
    lone_out = np.flatnonzero((basis == M.ENTRY_GUESSED) & (counted == 1))

    def end_of(n, line, first):
        """(time, distance along the line, to the side of it, speed along it, box width) at the start or the end of a track."""
        r = rows[n][whole[rows[n]]]
        r = r[:6] if first else r[-6:]
        if len(r) < 3:
            return None
        sr, off = line.project(x[r], y[r])
        k = 0 if first else -1
        return t[r[k]], sr[k], off[k], (sr[-1] - sr[0]) / max(t[r[-1]] - t[r[0]], 0.1), w[r[k]]

    edges = []
    for b in lone_out:
        line = lines.get(mov[b])
        eb = end_of(b, line, True) if line is not None else None
        if eb is None:
            continue
        for a in lone_in[(mov[lone_in] == mov[b]) & (t_in[lone_in] < t_out[b]) & (t_in[lone_in] >= t_out[b] - max_trip)]:
            ea = end_of(a, line, False)
            if ea is None:
                continue
            n, _, iou, dist = together(rows[a], rows[b], fr, x, y, w, box)
            if n and (iou < SAME_BOX or dist > 0.6):                         # in the picture together, and not on one vehicle
                continue
            dt, size, speed = eb[0] - ea[0], max(ea[4], eb[4]), max((ea[3] + eb[3]) / 2, 0.0)
            if n == 0 and not 0 < dt <= TWO_HALVES_S:
                continue
            miss = abs(eb[1] - ea[1] - speed * max(dt, 0.0))                 # where it should be by then, and where the new track begins
            if miss <= max(0.75 * size, 0.35 * speed * max(dt, 0.0)) and abs(eb[2] - ea[2]) <= size:
                edges.append((miss / size, a, b, n, dt, eb[1] - ea[1], speed))
    for _, a, b, n, dt, ds, speed in sorted(edges):                          # one to one, the best fits first
        if counted[a] and counted[b] and not left[a]:
            settle(a, b, b, TWO_HALVES, n, dt, ds, speed)

    V["counted"], V["duplicate_of"], V["duplicate_why"], V["t_out"], V["u_out"] = counted, dup_of, why, t_out, u_out
    return rows


def build(S):
    """Returns (vehicles, points, lines): the table, every path point, and each movement's usual path."""
    d, c, cfg = S.d, S.c, S.cfg
    t, x, y, w, piece = (d[k].to_numpy() for k in ("time_s", "x", "gy", "bw", "track_id"))
    tick = 0.1
    ent, ext = S.extra["ent"], S.extra["ext"]
    u_in = dict(zip(zip(ent.chain, ent.time_s), ent.u))
    gate = dict(zip(zip(ent.chain, ent.time_s), ent.gate))
    u_out = dict(zip(zip(ext.chain, ext.time_s), ext.u))
    V = pd.DataFrame({"vehicle": np.arange(1, len(c) + 1), "movement": c.movement, "origin": c.origin, "exit": c.exit, "cls": c.cls, "basis": c.basis,
                      "origin_from": c.origin_from, "clock": c.clock.dt.strftime("%Y-%m-%d %H:%M:%S"), "t_in": c.t_in, "t_out": c.t_out,
                      "u_in": [u_in.get(k, np.nan) for k in zip(c.chain_in, c.t_in)], "u_out": [u_out.get(k, np.nan) for k in zip(c.chain_out, c.t_out)],
                      "gate_in": [gate.get(k, "") for k in zip(c.chain_in, c.t_in)], "counted": 1, "duplicate_of": 0, "duplicate_why": ""})
    rows = stretches(S)

    # ---- how each movement is usually driven ----
    if S.site.reference.exists():
        h_, w_ = cv2.imread(str(S.site.reference)).shape[:2]
    else:
        h_, w_ = float(d.y2.max()), float(d.x2.max())
    bounds = (-10.0, -10.0, w_ + 10.0, h_ + 10.0)
    # a box cut off by the edge of the picture: its bottom centre is not where the vehicle is
    whole = ((d.x1 > 1.5) & (d.y1 > 1.5) & (d.x2 < w_ - 1.5) & (d.y2 < h_ - 1.5)).to_numpy()

    def usual():
        lines, anchor, how = {}, {}, {}
        for m in S.names:
            of = np.flatnonzero((V.movement == m).to_numpy())
            for label, pick_, key in (("vehicles followed from gate to gate", V.basis.to_numpy()[of] == M.SEEN, "t_in"),
                                      ("vehicles seen coming in", V.t_in.notna().to_numpy()[of], "t_in"),
                                      ("vehicles seen leaving", V.t_out.notna().to_numpy()[of], "t_out")):
                tg = V[key].to_numpy()
                tracks = [(t[r], x[r], y[r], float(np.median(w[r])), tg[n]) for n in of[pick_]
                          for r in [rows[n][whole[rows[n]] | (np.abs(t[rows[n]] - tg[n]) < 0.15)]] if len(r) >= 3]      # and the crossing itself
                line = usual_path(tracks, bounds, S.georef, entry=key == "t_in")
                if line is not None:
                    lines[m], anchor[m], how[m] = line, key, label
                    break
        return lines, anchor, how

    lines, anchor, how = usual()
    rows = double_counts(S, rows, V, lines, whole)

    # ---- each path as long as its track allows, and without jumps ----
    did = {}
    rows, lone, did["hand-overs opened into a hole"] = join_halves(S, rows, V)
    did["leaving stretch not kept"] = int(lone.sum())
    rows, did["walks"], grown = extend(S, rows, V, lines, lone)
    first, last = np.fmin(V.t_in.to_numpy(), V.t_out.to_numpy()), np.fmax(V.t_in.to_numpy(), V.t_out.to_numpy())
    rows = claims(rows, t, first, last, takes=V.counted.to_numpy() == 1)
    lines, anchor, how = usual()                           # again: the paths now reach further back and further on
    for n, r in enumerate(rows):                           # so a path starts and ends with a whole box, or at its gate if that is at the edge
        keep = np.flatnonzero(whole[r] | ((t[r] >= first[n] - HOLE) & (t[r] <= last[n] + HOLE)))
        if len(keep) and len(keep) < len(r):
            rows[n] = r[keep[0]:keep[-1] + 1]
    rows, did["jumps opened into a hole"], did["paths cut short at a jump"], did["jumps left"] = mend(
        rows, t, x, y, w, first, np.where(lone, V.t_in.to_numpy(), last))

    # ---- every point of every path: where it is along its movement's line, and the holes filled ----
    who = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    at = np.concatenate(rows) if len(rows) else np.zeros(0, int)
    start = np.r_[0, np.cumsum([len(r) for r in rows])]
    s, off = np.full(len(at), np.nan), np.full(len(at), np.nan)
    mov = V.movement.to_numpy()
    s_exit, aside = {}, {}
    did["projected again, following the path"] = 0
    for m, line in lines.items():
        of = np.flatnonzero(mov == m)
        tg = V[anchor[m]].to_numpy()
        gx = np.array([np.interp(tg[n], t[rows[n]], x[rows[n]]) if len(rows[n]) and tg[n] == tg[n] else np.nan for n in of])
        gy = np.array([np.interp(tg[n], t[rows[n]], y[rows[n]]) if len(rows[n]) and tg[n] == tg[n] else np.nan for n in of])
        firm = np.isfinite(gx) & ((V.basis.to_numpy()[of] == M.SEEN) if how[m].startswith("vehicles followed") else True)
        if firm.any():                                     # the zero is where these vehicles crossed the gate
            line.shift(float(np.median(line.project(gx[firm], gy[firm])[0])))
        sel = np.isin(who, of)
        s[sel], off[sel] = line.project(x[at[sel]], y[at[sel]])
        if anchor[m] == "t_out":
            s_exit[m] = 0.0
        else:
            to = V.t_out.to_numpy()
            out = [n for n in of if to[n] == to[n] and len(rows[n]) and V.basis.iat[n] in (M.SEEN, M.MATCHED) and not lone[n]]
            if len(out) >= 3:
                s_exit[m] = float(np.median(line.project(np.array([np.interp(to[n], t[rows[n]], x[rows[n]]) for n in out]),
                                                         np.array([np.interp(to[n], t[rows[n]], y[rows[n]]) for n in out]))[0]))
        # a path whose distance leaps where the vehicle did not (the nearest point of the line was on another part of it):
        # again, from its gate outwards, each point close to the one before
        for n in of:
            a, b, r = start[n], start[n + 1], rows[n]
            if b - a < 2 or (np.abs(np.diff(s[a:b])) <= 2.0 * np.hypot(np.diff(x[r]), np.diff(y[r])) + 15.0).all():
                continue
            if tg[n] == tg[n]:
                when, expect = tg[n], 0.0
            else:                                          # seen at the other gate only
                when, expect = (V.t_out.iat[n], s_exit.get(m)) if anchor[m] == "t_in" else (V.t_in.iat[n], None)
            s[a:b], off[a:b] = line.follow(x[r], y[r], int(np.argmin(np.abs(t[r] - when))), expect)
            did["projected again, following the path"] += 1
        # how far to the side of the line this movement is driven: a point further off is not on its way along it
        on = sel & whole[at] & (s >= line.cum[line.lo]) & (s <= line.cum[line.hi]) & np.isin(who, of[V.basis.to_numpy()[of] == M.SEEN] if (V.basis.to_numpy()[of] == M.SEEN).sum() >= MIN_PATHS else of)
        aside[m] = max(10.0, 1.5 * float(np.quantile(np.abs(off[on]), 0.98))) if on.any() else 10.0

    # ---- what runs backwards is another vehicle ----
    # a pair whose leaving track begins behind where the entering one had got to is two vehicles: the path keeps the one that
    # came in. And outside its gates a path only runs forwards (forwards()).
    keep = np.ones(len(at), bool)
    chain, c_in, c_out, t_in_ = d.chain.to_numpy(), c.chain_in.to_numpy(), c.chain_out.to_numpy(), V.t_in.to_numpy()
    did["leaving stretch behind the entering one, not kept"] = did["paths cut where they ran backwards"] = 0
    for n in range(len(rows)):
        a, r = start[n], rows[n]
        if mov[n] not in lines or len(r) < 2:
            continue
        ss, ww = s[a:a + len(r)], w[r]
        k = np.flatnonzero(chain[r] != c_in[n]) if not lone[n] and c_in[n] >= 0 and c_out[n] >= 0 and c_in[n] != c_out[n] else []
        if len(k) and k[0] > 0:                            # two tracks paired: each forwards on its own, up to where one hands over to the other
            h = int(k[0])
            i0, i1 = forwards(t[r[:h]], ss[:h], ww[:h], t_in_[n], t_in_[n])
            j0, j1 = (h + q for q in forwards(t[r[h:]], ss[h:], ww[h:], last[n], last[n]))
            if ss[j0] < ss[i1 - 1] - max(8.0, min(0.5 * max(ww[i1 - 1], ww[j0]), 40.0)):
                j0 = j1 = len(r)
                lone[n] = True
                did["leaving stretch behind the entering one, not kept"] += 1
            stay = np.zeros(len(r), bool)
            stay[i0:i1] = stay[j0:j1] = True
        else:
            i0, i1 = forwards(t[r], ss, ww, first[n], t_in_[n] if lone[n] else last[n])
            stay = np.zeros(len(r), bool)
            stay[i0:i1] = True
        if not stay.all():
            keep[a:a + len(r)] = stay
            did["paths cut where they ran backwards"] += 1
    if not keep.all():
        rows = [r[keep[a:b]] for r, a, b in zip(rows, start[:-1], start[1:])]
        who, at, s, off = who[keep], at[keep], s[keep], off[keep]
        start = np.r_[0, np.cumsum([len(r) for r in rows])]
    did["leaving stretch not kept"] = int(lone.sum())
    if S.georef and len(at) > 1:                           # no metres where they would have the vehicles flying
        nxt = (who[1:] == who[:-1]) & (t[at[1:]] - t[at[:-1]] <= HOLE)
        pace_, mid, mv_ = np.diff(s)[nxt] / (t[at[1:]] - t[at[:-1]])[nxt], ((s[1:] + s[:-1]) / 2)[nxt], mov[who[:-1]][nxt]
        for m, line in lines.items():
            line.distrust(mid[mv_ == m], pace_[mv_ == m])

    # a hole is left open, not drawn as a vehicle creeping, when it lasted much longer than the movement takes
    both = V.t_in.notna() & V.t_out.notna() & (V.counted == 1)
    took = (V.t_out - V.t_in)[both & (V.basis == M.SEEN)].groupby(V.movement).median()
    took = took.reindex(S.names).fillna((V.t_out - V.t_in)[both].groupby(V.movement).median().reindex(S.names))
    long_hole = {m: min(max(LONG_HOLE[0], LONG_HOLE[1] * (took[m] if took[m] == took[m] else 0.0)), LONG_HOLE[2]) for m in S.names}
    open_n, flown = np.zeros(len(rows), int), 0
    P = []
    seen_n, filled_n = np.zeros(len(rows), int), np.zeros(len(rows), int)
    sm_own = {}
    for n in range(len(rows)):
        r = rows[n]
        if not len(r):
            continue
        tt, xx, yy = t[r], x[r], y[r]
        line = lines.get(mov[n])
        ss, oo = s[start[n]:start[n + 1]], off[start[n]:start[n + 1]]
        sm = None
        if line is None:                                   # no usual path: the distance the vehicle itself drove, from the gate it crossed
            tg = V.t_in.iat[n] if V.t_in.iat[n] == V.t_in.iat[n] else V.t_out.iat[n]
            tk, xk, yk, dist = travelled(tt, xx, yy, float(np.median(w[r])), tg)
            ss = np.interp(tt, tk, dist)
            if S.georef:
                e, nn = metres(xk, yk, S.georef)
                dm = np.r_[0.0, np.cumsum(np.hypot(np.diff(e), np.diff(nn)))]
                sm = np.interp(tt, tk, dm - np.interp(tg, tk, dm))
        gaps = np.flatnonzero(np.diff(tt) > HOLE)
        src = np.ones(len(tt), np.int8)
        wide = w[r]
        if len(gaps):
            p = pace(tt, xx, yy)
            T, X, Y, Sx, SM, SRC, last = [], [], [], [], [], [], 0
            for g in gaps:
                k = int(round((tt[g + 1] - tt[g]) / tick)) - 1
                T.append(tt[last:g + 1]); X.append(xx[last:g + 1]); Y.append(yy[last:g + 1]); Sx.append(ss[last:g + 1]); SRC.append(src[last:g + 1])
                if sm is not None:
                    SM.append(sm[last:g + 1])
                last = g + 1
                if k < 1:
                    continue
                if tt[g + 1] - tt[g] > long_hole.get(mov[n], LONG_HOLE[0]) and np.hypot(xx[g + 1] - xx[g], yy[g + 1] - yy[g]) > max(wide[g], wide[g + 1], 15.0):
                    open_n[n] += 1                         # (a vehicle that stood where it was all that time is filled in: it stood)
                    continue
                if line is not None and line.m is not None:                # nor a hole no vehicle gets across in the time, in metres
                    ma, mb = line.in_metres(np.array([ss[g], ss[g + 1]]))
                    leap = float(slack(max(wide[g], wide[g + 1]))) / max(abs(ss[g + 1] - ss[g]), 1e-9)       # the share of it a box may leap
                    if abs(mb - ma) * max(1.0 - leap, 0.0) > MAX_M_PER_S * (tt[g + 1] - tt[g]):
                        open_n[n] += 1
                        continue
                f = np.arange(1, k + 1) / (k + 1)
                fs = ss[g] + f * (ss[g + 1] - ss[g])
                along = line is not None and max(abs(oo[g]), abs(oo[g + 1])) <= aside[mov[n]]
                if along:                                  # along the usual path, keeping its own distance to the side of it
                    fx, fy = line.at(fs, oo[g] + f * (oo[g + 1] - oo[g]))
                    ax, ay = line.at(ss[g], oo[g])
                    bx, by = line.at(ss[g + 1], oo[g + 1])
                    fx += (xx[g] - ax) * (1 - f) + (xx[g + 1] - bx) * f
                    fy += (yy[g] - ay) * (1 - f) + (yy[g + 1] - by) * f
                    # round the outside of a tight turn far away that comes out much longer than the turn itself: not believed
                    # (nor one that could not be driven in the time, where the straight line across can,
                    # nor one that is not at a steady speed (far off a tight turn the way jumps from one side of the bend to the other)
                    hop = np.hypot(np.diff(np.r_[xx[g], fx, xx[g + 1]]), np.diff(np.r_[yy[g], fy, yy[g + 1]]))
                    way = hop.sum()
                    along = (way <= 1.5 * abs(ss[g + 1] - ss[g]) + 20.0 and hop.max() <= 2.0 * way / (k + 1) + 2.0
                             and drivable(way, tt[g + 1] - tt[g], *pace_at(p, g, g + 1), max(wide[g], wide[g + 1])))
                if not along:
                    fx, fy = xx[g] + f * (xx[g + 1] - xx[g]), yy[g] + f * (yy[g + 1] - yy[g])
                    if sm is not None:
                        SM.append(sm[g] + f * (sm[g + 1] - sm[g]))
                T.append(tt[g] + f * (tt[g + 1] - tt[g])); X.append(fx); Y.append(fy); Sx.append(fs); SRC.append(np.zeros(k, np.int8))
            for L, a in ((T, tt), (X, xx), (Y, yy), (Sx, ss), (SRC, src)):
                L.append(a[last:])
            if sm is not None:
                SM.append(sm[last:])
                sm = np.concatenate(SM)
            at_ = np.searchsorted(tt, np.concatenate(T))   # a filled point counts as wide as the wider end of its hole
            wide = np.maximum(wide[np.clip(at_ - 1, 0, None)], wide[np.minimum(at_, len(tt) - 1)])
            tt, xx, yy, ss, src = (np.concatenate(L) for L in (T, X, Y, Sx, SRC))
        seen_n[n], filled_n[n] = int(src.sum()), int(len(src) - src.sum())
        if line is not None:
            ss = steady(tt, ss)
            if line.m is not None and len(ss) > 5:         # no distance where it would have the vehicle flying
                mm, bad = line.in_metres(ss), np.zeros(len(ss), bool)
                cuts = np.r_[0, np.flatnonzero(np.diff(tt) > HOLE) + 1, len(tt)]
                for a_, b_ in zip(cuts[:-1], cuts[1:]):
                    k = min(int(round(1.0 / TICK)), b_ - a_ - 1)
                    if k >= 5:
                        for i in np.flatnonzero(np.abs(mm[a_ + k:b_] - mm[a_:b_ - k]) > MAX_M_PER_S * k * TICK):
                            bad[a_ + i:a_ + i + k + 1] = True
                if bad.any():
                    ss, flown = np.where(bad, np.nan, ss), flown + 1
            ss[src == 1] = np.where(whole[r], ss[src == 1], np.nan)       # no distance where the box was cut off
        if sm is not None:
            sm_own[n] = sm
        P.append((n, tt, xx, yy, ss, src, wide))
    pts = pd.DataFrame({"vehicle": np.concatenate([np.full(len(p[1]), p[0] + 1) for p in P]), "time_s": np.concatenate([p[1] for p in P]),
                        "x": np.concatenate([p[2] for p in P]), "y": np.concatenate([p[3] for p in P]), "s_px": np.concatenate([p[4] for p in P]),
                        "s_m": np.nan, "src": np.concatenate([p[5] for p in P]), "lat": np.nan, "lon": np.nan})
    if S.georef:
        pm = pts.vehicle.map(dict(zip(V.vehicle, V.movement))).to_numpy()
        for m, line in lines.items():
            sel = pm == m
            pts.loc[sel, "s_m"] = line.in_metres(pts.s_px.to_numpy()[sel])
        if sm_own:
            first = pts.groupby("vehicle").indices
            col = pts.s_m.to_numpy().copy()
            for n, sm in sm_own.items():
                col[first[n + 1]] = sm
            pts["s_m"] = col
        pts["lat"], pts["lon"] = georeference(pts.x.to_numpy(), pts.y.to_numpy(), S.georef)

    span = pts.groupby("vehicle").time_s.agg(["min", "max"]).reindex(V.vehicle)
    V["t_first"], V["t_last"] = span["min"].to_numpy(), span["max"].to_numpy()
    V["seen_s"], V["filled_s"] = seen_n * tick, filled_n * tick
    V["complete"] = (V.t_in.notna() & V.t_out.notna() & (V.t_first <= V.t_in) & (V.t_last >= V.t_out) & ~lone & (open_n == 0)).astype(int)
    did["paths with a hole left open"] = int((open_n > 0).sum())
    did["paths with distances left out where they were too fast to be true"] = flown
    did["steps too long"] = jumps(pts.vehicle.to_numpy(), pts.time_s.to_numpy(), pts.x.to_numpy(), pts.y.to_numpy(), np.concatenate([p[6] for p in P]), pts.src.to_numpy())
    V["pieces"] = [";".join(str(k) for k in pd.unique(piece[r])) for r in rows]
    return V[VEHICLE_COLUMNS], pts[POINT_COLUMNS], SimpleNamespace(lines=lines, s_exit=s_exit, how=how, anchor=anchor, aside=aside, rows=rows, did=did, lone=lone, grown=grown)


def summary(S, V, U):
    """Per movement: what the gates counted, the double counts, what is left, and how whole the paths are."""
    gates = S.c.movement.value_counts()
    rows = []
    for m in S.names:
        g = V[V.movement == m]
        k = g[g.counted == 1]
        path_s = float((k.seen_s + k.filled_s).sum())
        rows.append({"movement": m, "gates": int(gates.get(m, 0)), **{name: int((g.duplicate_why == why).sum()) for why, name in KINDS.items()},
                     "counted": len(k), "complete_pct": round(100 * k.complete.mean(), 1) if len(k) else np.nan,
                     "filled_pct": round(100 * float(k.filled_s.sum()) / path_s, 1) if path_s else np.nan,
                     "usual_path": U.how.get(m, "none: too few vehicles" if len(g) else "")})
    t = pd.DataFrame(rows)
    # the gates' numbers are movements.py's own; nothing may be lost or made up on the way
    assert len(V) == len(S.c) and (V.movement.to_numpy() == S.c.movement.to_numpy()).all(), "not one row per vehicle of movements.py"
    assert (t.gates.to_numpy() == S.tabs["15min"].sum().reindex(S.names).to_numpy()).all(), "movement totals differ from movements.py"
    assert (t.counted + t[list(KINDS.values())].sum(axis=1) == t.gates).all(), "counted + double counts is not the gates' count"
    return t


def write(S, V, pts, U):
    out = S.site.out
    r = V.copy()
    for k, n in (("t_in", 2), ("t_out", 2), ("u_in", 3), ("u_out", 3), ("t_first", 2), ("t_last", 2), ("seen_s", 1), ("filled_s", 1)):
        r[k] = r[k].round(n)
    r["duplicate_of"] = r.duplicate_of.where(r.duplicate_of > 0, "")
    ready = []                                             # (written as, its name): a reader never finds a file half written

    def under(name):
        ready.append((out / (name + ".writing"), out / name))
        return ready[-1][0]
    r.to_csv(under("vehicles.csv"), index=False)
    q = pts.copy()
    for k, n in (("time_s", 2), ("x", 1), ("y", 1), ("s_px", 1), ("s_m", 2), ("lat", 7), ("lon", 7)):
        q[k] = q[k].round(n)
    q.to_csv(under("vehicle_points.csv.gz"), index=False, compression={"method": "gzip", "compresslevel": 6})
    t = summary(S, V, U)
    t.to_csv(under("vehicle_summary.csv"), index=False)

    unit = "m" if S.georef else "px"
    col = pts.s_m.to_numpy() if S.georef else pts.s_px.to_numpy()
    tt, src = pts.time_s.to_numpy(), pts.src.to_numpy()
    edge = np.r_[0, np.flatnonzero(np.diff(pts.vehicle.to_numpy())) + 1, len(pts)]
    has = dict(zip(pts.vehicle.to_numpy()[edge[:-1]], zip(edge[:-1], edge[1:])))
    tracks = []
    for n in V.vehicle:
        if n not in has:
            tracks.append([None, [], [0]])
            continue
        a, b = has[n]
        each = tt[a] + STEP_S * np.arange(int(np.floor((tt[b - 1] - tt[a]) / STEP_S + 1e-6)) + 1)
        ok = np.isfinite(col[a:b])
        val = np.interp(each, tt[a:b][ok], col[a:b][ok]) if ok.any() else np.full(len(each), np.nan)
        if ok.any() and not ok.all():                      # not across a stretch where the distance is not known
            val[np.interp(each, tt[a:b], ok.astype(float)) < 0.999] = np.nan
        i = np.clip(np.searchsorted(tt[a:b], each + 1e-6, "right") - 1, 0, b - a - 1)       # the point at each of these moments, or the one before
        gone = (tt[a:b][np.minimum(i + 1, b - a - 1)] - tt[a:b][i] > HOLE) & (each > tt[a:b][i] + 1e-6)      # inside a hole left open
        val[gone] = np.nan
        seen = (src[a:b][i] == 1) & ~gone
        runs = np.diff(np.r_[0, np.flatnonzero(np.diff(seen)) + 1, len(seen)]).tolist()
        tracks.append([round(float(tt[a]), 1), [None if q != q else round(float(q), 1) for q in val], runs if seen[0] else [0] + runs])
    cls = sorted(set(V.cls))
    ph = S.extra["phases"]

    def num(q, n=1):
        return None if q != q else round(float(q), n)
    exit_at = {}
    for m in S.names:
        q = U.s_exit.get(m)
        if q is not None and m in U.lines and S.georef:
            q = float(U.lines[m].in_metres(np.array([q]))[0])
        exit_at[m] = None if q is None or q != q else round(q, 1)
    data = {"site": S.site.name, "start_clock": S.cfg["start_clock"], "duration_s": round(S.duration, 1), "clock_rate": S.rate,
            "hours": S.cfg.get("hours") or None, "unit": unit, "step_s": STEP_S, "cls": cls, "basis": M.BASIS, "movements": S.names,
            "legs": S.cfg["movements"].get("legs", {}), "approach": {name: key.split(">")[0] for key, name in S.cfg["movements"]["turns"].items()},
            "s_exit": exit_at,
            "phases": {"names": ph.names, "runs": [[a, b, ph.names.index(name)] for a, b, name in ph.runs()]},
            "vehicles": [[int(r.vehicle), S.names.index(r.movement), cls.index(r.cls), M.BASIS.index(r.basis), num(r.t_in), num(r.t_out), num(r.u_in, 3),
                          int(r.counted), int(r.duplicate_of)] for r in V.itertuples()],
            "tracks": tracks}
    under("vehicle_data.js").write_text("window.VEHICLE_DATA = " + json.dumps(data, separators=(",", ":")) + ";", encoding="utf-8")
    for tmp, path in ready:                                # all four at once, as nearly as that can be
        for again in range(40):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:                        # open in another program just now
                if again == 39:
                    raise
                time.sleep(0.5)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Georgia Tavern Rd"')
    ap.add_argument("--from", dest="t_from", default=None, metavar="HH:MM", help="clock time to start at (default: start of the video)")
    ap.add_argument("--to", dest="t_to", default=None, metavar="HH:MM", help="clock time to stop at (default: end of the video)")
    ap.add_argument("--tracks", default=None, help="read this tracks file instead of out/<street>/tracks_raw.csv")
    args = ap.parse_args()
    S = load(args.site, args.t_from, args.t_to, args.tracks)
    V, pts, U = build(S)
    t = write(S, V, pts, U)
    pd.set_option("display.width", 250)
    print("\n" + t.to_string(index=False))
    none = [m for m in S.names if m not in U.lines and (V.movement == m).any()]
    if none:
        print("no usual path (too few vehicles): " + ", ".join(none) + " - their holes are filled in a straight line")
    walks = U.did.get("walks", {})
    print("paths: " + "; ".join(f"{k} {v:,}" for k, v in U.did.items() if not isinstance(v, dict)))
    print("following each track back and on from its gates stopped: " + "; ".join(f"{k} {v:,}" for k, v in walks.items()))
    far = U.did["steps too long"]
    if far:                                                # not an error: listed so that they can be looked at
        worst = sorted(far.items(), key=lambda kv: -kv[1])
        print(f"WARNING: {len(far)} vehicles have a step in their path longer than a vehicle can drive (vehicle: pixels in a tenth of a second): "
              + ", ".join(f"{v}: {h:.0f}" for v, h in worst[:40]) + (" ..." if len(worst) > 40 else ""))
    print(f"\n{len(V):,} vehicles, {int(V.counted.sum()):,} counted, {len(pts):,} path points -> {S.site.out.resolve()}")
    try:                                                   # the animation of whole vehicles is drawn from these files
        import vehicle_anim
        vehicle_anim.write(S.site)
    except Exception as e:
        print(f"WARNING: vehicle_animation.js not written ({type(e).__name__}: {e})")
    write_index()


if __name__ == "__main__":
    main()
