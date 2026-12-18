"""Join saved detections into vehicle tracks. An alternative to the tracker built into track.py.

    .venv\\Scripts\\python.exe track.py "Elton-Adelphia SB" --detect-only --conf 0.1
    .venv\\Scripts\\python.exe link.py "Elton-Adelphia SB"

Why: the built-in tracker (ByteTrack) only starts a track when a vehicle's box overlaps
itself from one frame to the next. At 10 frames a second a vehicle at 80 km/h moves about
half its own length per frame, the overlap test fails, and the vehicle is never tracked at
all even though the detector sees it in every frame. This linker matches boxes by how far
the centre moved and how the box size changed, so fast vehicles are kept. Because it works
from saved detections it takes a minute or two and can be re-run with other settings
without running the detector again.

  * a box is matched to the track whose predicted position is nearest, within a reach that
    depends on the track's size and speed (wide while a track is new and its speed unknown);
  * weak detections (below --high) can continue a track that was seen a moment ago, but never
    start one and never revive a lost one;
  * a track that loses its vehicle coasts on at its last speed for --max-lost frames, so a
    short disappearance behind a pole or another vehicle does not split it. It may be picked
    up again further along its heading, but not off to the side of it or behind it;
  * a vehicle the detector labels twice in one frame (car and truck) keeps one box.

Reads   out/<street>/detections_raw.csv   (frame, time_s, cls, conf, x1, y1, x2, y2)
Writes  out/<street>/tracks_raw.csv       (the same plus track_id; what every later step reads)
"""
import argparse
import time
from pathlib import Path

import lap
import numpy as np
import pandas as pd

from sitepaths import pick

BIG = 1e4


def agnostic_nms(x1, y1, x2, y2, conf, thresh):
    """Indices to keep: of two boxes on the same vehicle, the more confident one."""
    n = len(conf)
    if n < 2:
        return np.ones(n, bool)
    area = (x2 - x1) * (y2 - y1)
    iw = np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :])
    ih = np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    iou = inter / (area[:, None] + area[None, :] - inter)
    keep = np.ones(n, bool)
    for i in np.argsort(-conf):
        if keep[i]:
            drop = (iou[i] > thresh) & (conf <= conf[i])
            drop[i] = False
            keep &= ~drop
    return keep


def assign(px, py, reach, t_area, dx, dy, d_area, max_size_change, tx, ty, tvx, tvy, steady, hx, hy, gap, side):
    """Best one-to-one matching of tracks (rows) to detections (columns). Returns (track_idx, det_idx) arrays."""
    if not len(px) or not len(dx):
        return np.zeros(0, int), np.zeros(0, int)
    d = np.hypot(px[:, None] - dx[None, :], py[:, None] - dy[None, :])
    size = np.abs(np.log(d_area[None, :] / t_area[:, None]))
    cost = d / reach[:, None] + 0.3 * size
    cost[(d > reach[:, None]) | (size > np.log(max_size_change))] = BIG
    # A vehicle under way does not jump backwards. Without this, where the two directions overlap in
    # the distance a track is handed from a vehicle going away to one coming back.
    mx, my = dx[None, :] - tx[:, None], dy[None, :] - ty[:, None]
    step = np.hypot(mx, my)
    # seen in the last frame or two: only a sharp reversal is refused, so a vehicle may still turn
    sharp = mx * tvx[:, None] + my * tvy[:, None] < -0.5 * step * np.hypot(tvx, tvy)[:, None]
    cost[sharp & (step > 3) & steady[:, None]] = BIG
    # picked up again after being lost: it must lie ahead of where the track was heading over its last second or so
    behind = (mx * hx[:, None] + my * hy[:, None] < 0) & (step > 3)
    cost[behind & ((gap >= 3) & (np.hypot(hx, hy) >= 6))[:, None]] = BIG
    # a lost track is uncertain about how far it has got, not about which lane it is in
    sp = np.hypot(tvx, tvy)
    off = np.abs((dx[None, :] - px[:, None]) * (-tvy / np.maximum(sp, 1e-6))[:, None]
                 + (dy[None, :] - py[:, None]) * (tvx / np.maximum(sp, 1e-6))[:, None])
    cost[(off > side[:, None]) & ((gap >= 2) & (sp >= 2.0))[:, None]] = BIG
    if cost.min() >= BIG:
        return np.zeros(0, int), np.zeros(0, int)
    _, rows, _ = lap.lapjv(cost, extend_cost=True, cost_limit=BIG / 2)
    ti = np.flatnonzero(rows >= 0)
    return ti, rows[ti]


def link(det, high=0.25, new=0.3, max_lost=20, min_hits=3, nms=0.7, max_size_change=2.5, progress=True):
    """det: DataFrame sorted by frame. Returns a track id per row (-1 = not part of a track)."""
    fr = det.frame.to_numpy()
    X1, Y1, X2, Y2, CF = (det[c].to_numpy(float) for c in ("x1", "y1", "x2", "y2", "conf"))
    ids = np.full(len(det), -1, np.int64)
    bounds = np.flatnonzero(np.r_[True, fr[1:] != fr[:-1], True])

    # live tracks, one entry each: last centre, size, speed (px/frame), last frame seen, hits, id
    tx = ty = tw = th = tvx = tvy = tsx = tsy = np.zeros(0)   # tsx, tsy: where the track was about a second ago
    tlast = thits = tid = np.zeros(0, np.int64)
    next_id = 1
    t0 = time.time()
    for b in range(len(bounds) - 1):
        a, z = bounds[b], bounds[b + 1]
        f = fr[a]
        keep = agnostic_nms(X1[a:z], Y1[a:z], X2[a:z], Y2[a:z], CF[a:z], nms)
        di = a + np.flatnonzero(keep)                       # rows of this frame's detections
        dx, dy = (X1[di] + X2[di]) / 2, (Y1[di] + Y2[di]) / 2
        dw, dh, dc = X2[di] - X1[di], Y2[di] - Y1[di], CF[di]
        d_area = dw * dh

        alive = (f - tlast) <= np.where(thits >= min_hits, max_lost, 1)       # a track not yet established gets one missed frame
        if not alive.all():
            tx, ty, tw, th, tvx, tvy, tsx, tsy, tlast, thits, tid = (v[alive] for v in (tx, ty, tw, th, tvx, tvy, tsx, tsy, tlast, thits, tid))
        gap = f - tlast
        px, py = tx + tvx * gap, ty + tvy * gap
        speed = np.hypot(tvx, tvy)
        # how far from the predicted spot the vehicle may be: generous while the speed is still unknown
        reach = np.where(thits == 1, np.maximum(8, 0.8 * tw),
                         np.where(thits == 2, np.maximum.reduce([np.full(len(tw), 8.0), 0.4 * tw, 0.5 * speed]),
                                  np.maximum.reduce([np.full(len(tw), 5.0), 0.3 * tw, 0.35 * speed])))
        # a lost track's position gets less certain each frame, but never by more than about its own length
        reach = np.minimum(reach + (gap - 1) * np.maximum.reduce([np.full(len(tw), 0.5), 0.15 * speed, 0.05 * tw]),
                           np.maximum.reduce([reach, 1.0 * tw + 0.5 * speed]))
        t_area = tw * th
        side = np.maximum(4.0, 0.5 * np.minimum(tw, th)) + 0.25 * (gap - 1)   # sideways drift allowed while lost
        fresh = gap <= 2                                                      # seen in one of the last two frames
        hx, hy = tx - tsx, ty - tsy
        steady = (thits >= 4) & (speed >= 2.0)              # under way, with a speed we can trust

        free_t = np.ones(len(tx), bool)
        free_d = np.ones(len(di), bool)
        match_t, match_d = [], []
        strong = dc >= high
        # established tracks first, on confident detections, then on weak ones; brand-new tracks last
        for t_sel, d_sel in ((thits >= 2, strong), ((thits >= 2) & fresh, ~strong), (thits == 1, strong)):
            ts, ds = np.flatnonzero(free_t & t_sel), np.flatnonzero(free_d & d_sel)
            i, j = assign(px[ts], py[ts], reach[ts], t_area[ts], dx[ds], dy[ds], d_area[ds], max_size_change,
                          tx[ts], ty[ts], tvx[ts], tvy[ts], steady[ts], hx[ts], hy[ts], gap[ts], side[ts])
            if len(i):
                match_t.append(ts[i]), match_d.append(ds[j])
                free_t[ts[i]] = False
                free_d[ds[j]] = False
        if match_t:
            mt, md = np.concatenate(match_t), np.concatenate(match_d)
            g = gap[mt]
            nvx, nvy = (dx[md] - tx[mt]) / g, (dy[md] - ty[mt]) / g
            k = np.where(thits[mt] == 1, 1.0, 0.5)          # first speed estimate replaces the unknown, later ones are blended in
            tvx[mt], tvy[mt] = k * nvx + (1 - k) * tvx[mt], k * nvy + (1 - k) * tvy[mt]
            a = np.minimum(0.1 * g, 1.0)
            tsx[mt], tsy[mt] = tsx[mt] + a * (tx[mt] - tsx[mt]), tsy[mt] + a * (ty[mt] - tsy[mt])
            tx[mt], ty[mt], tw[mt], th[mt] = dx[md], dy[md], dw[md], dh[md]
            tlast[mt] = f
            thits[mt] += 1
            ids[di[md]] = tid[mt]
        born = np.flatnonzero(free_d & (dc >= new))
        if len(born):
            n = len(born)
            new_ids = np.arange(next_id, next_id + n)
            next_id += n
            ids[di[born]] = new_ids
            tx, ty, tw, th = (np.concatenate([v, w]) for v, w in ((tx, dx[born]), (ty, dy[born]), (tw, dw[born]), (th, dh[born])))
            tvx, tvy = np.concatenate([tvx, np.zeros(n)]), np.concatenate([tvy, np.zeros(n)])
            tsx, tsy = np.concatenate([tsx, dx[born]]), np.concatenate([tsy, dy[born]])
            tlast = np.concatenate([tlast, np.full(n, f)])
            thits = np.concatenate([thits, np.ones(n, np.int64)])
            tid = np.concatenate([tid, new_ids])
        if progress and b % 20000 == 0 and b:
            rate = b / (time.time() - t0)
            print(f"\r{b:,}/{len(bounds) - 1:,} frames  {rate:.0f} per s  ETA {(len(bounds) - 1 - b) / rate / 60:.1f} min", end="", flush=True)

    hits = np.bincount(ids[ids >= 0], minlength=next_id)
    ids[(ids >= 0) & (hits[np.maximum(ids, 0)] < min_hits)] = -1               # one- and two-frame flicker is not a track
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Elton-Adelphia SB"')
    ap.add_argument("--detections", default=None, help="detections file (default out/<street>/detections_raw.csv)")
    ap.add_argument("--out", default=None, help="output CSV (default out/<street>/tracks_raw.csv)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    ap.add_argument("--high", type=float, default=0.25, help="detections below this confidence can continue a track but not start one")
    ap.add_argument("--new", type=float, default=0.3, help="confidence needed to start a track")
    ap.add_argument("--max-lost", type=int, default=20, help="frames a track coasts without its vehicle before it ends")
    ap.add_argument("--min-hits", type=int, default=3, help="detections a track needs to be kept")
    args = ap.parse_args()
    site = pick(args.site)
    src = Path(args.detections) if args.detections else site.out / "detections_raw.csv"
    out = Path(args.out) if args.out else site.out / "tracks_raw.csv"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists - add --overwrite to replace it, or --out to write somewhere else")

    t0 = time.time()
    det = pd.read_csv(src).sort_values("frame", kind="stable").reset_index(drop=True)
    det["track_id"] = link(det, high=args.high, new=args.new, max_lost=args.max_lost, min_hits=args.min_hits)
    tr = det[det.track_id >= 0]
    tr[["frame", "time_s", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]].to_csv(out, index=False)
    print(f"\n{len(det):,} detections -> {tr.track_id.nunique():,} tracks ({len(tr):,} rows) -> {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
