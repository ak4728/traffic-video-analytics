"""Hourly turning movement counts from the tracks.

    .venv\\Scripts\\python.exe tmc.py "Aldrich Rd"

A vehicle's movement is (leg it entered from) -> (leg it left by), using the entry and
exit zones in "<street> tmc.json". The tracker often loses a vehicle part-way (behind the
barrier, behind a truck) and picks it up again under a new id, so broken tracks are first
stitched back together: a track that ends is joined to one that starts within max_gap_s
close to where the first one was heading.

Reads   out/<street>/tracks_raw.csv, camera_motion.csv, "<street> tmc.json", "<street> lines.json" (clock)
Writes  out/<street>/tmc_hourly.csv      movements by clock hour
        out/<street>/tmc_15min.csv       movements by 15 minutes
        out/<street>/tmc_hourly_adjusted.csv   hourly, with vehicles lost mid-way spread over that
                                         approach's known movements (assumes loss does not depend on the turn)
        out/<street>/tmc_hourly_by_class.csv   vehicles entering per approach and class, by hour
        out/<street>/buses.csv           every bus seen: exact clock and video times, legs, snapshot file
        out/<street>/buses/              one snapshot per bus
        out/<street>/tmc_data.js         the same counts for tmc.html
        out/<street>/tmc_vehicles.csv    one row per vehicle: time, approach, movement, class
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

from analyze import stabilize
from sitepaths import pick

LEGS = ["N", "E", "S", "W"]                                  # clockwise
APPROACH = {"N": "SB", "E": "WB", "S": "NB", "W": "EB"}      # entering from the north leg = southbound
TURN = {0: "U", 1: "L", 2: "T", 3: "R"}                      # exit leg, counted clockwise from the entry leg
CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]
ORDER = [f"{a} {m}" for a in ("NB", "SB", "EB", "WB") for m in ("L", "T", "R", "U", "?")]


def in_zone(x, y, zones):
    z = np.full(len(x), "", object)
    for leg, r in zones.items():
        m = (x >= r["x"][0]) & (x < r["x"][1]) & (y >= r["y"][0]) & (y < r["y"][1])
        for key, sign in (("above", -1), ("below", 1)):     # optional sloped edge: only points above / below this line
            if key in r:
                (ax, ay), (bx, by) = r[key]
                m &= sign * (y - (ay + (by - ay) * (x - ax) / (bx - ax))) > 0
        z[m] = leg
    return z


def stitch(tr, max_gap, median=None):
    """Join each track end to the best following track start. Returns a chain id per track."""
    order = np.argsort(tr.t0.to_numpy())
    t0s = tr.t0.to_numpy()[order]
    cand = []
    t1, x1, y1, vx, vy = (tr[c].to_numpy() for c in ("t1", "x1", "y1", "vx1", "vy1"))
    x0, y0, ux, uy = (tr[c].to_numpy() for c in ("x0", "y0", "vx0", "vy0"))
    def side(x, y):                            # which side of the median barrier; 0 beyond its end
        if not median:
            return np.zeros(len(x))
        (ax, ay), (bx, by) = median
        return np.where(x >= ax, np.sign((bx - ax) * (y - ay) - (by - ay) * (x - ax)), 0)
    s_end, s_start = side(x1, y1), side(x0, y0)
    lo, hi = np.searchsorted(t0s, t1, "right"), np.searchsorted(t0s, t1 + max_gap, "right")
    for a in range(len(tr)):
        b = order[lo[a]:hi[a]]
        if not len(b):
            continue
        dt = t0s[lo[a]:hi[a]] - t1[a]
        d = np.hypot(x1[a] + vx[a] * dt - x0[b], y1[a] + vy[a] * dt - y0[b])   # miss distance from where A was heading
        sa, sb = np.hypot(vx[a], vy[a]), np.hypot(ux[b], uy[b])
        fast = (sa > 8) & (sb > 8)
        same_way = (vx[a] * ux[b] + vy[a] * uy[b]) > 0
        # a queued vehicle must not be joined to one driving past it on the other carriageway
        ok = (d < 12 + 6 * dt) & (same_way | ~fast) & (np.abs(sb - sa) < 40 + 15 * dt) & (s_end[a] * s_start[b] >= 0)
        cand += [(d[k], a, b[k]) for k in np.flatnonzero(ok)]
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


def bus_log(df, tr, veh, site, t_clock):
    """Every bus the tracker saw: exact clock times plus a snapshot, so the operator can be checked by eye."""
    chains = veh.index[veh.cls == "bus"]
    member = tr.loc[tr.chain.isin(chains), ["track_id", "chain"]]
    rows = df.merge(member, on="track_id")
    rows = rows[rows.cls == "bus"]
    cap = cv2.VideoCapture(str(site.video))
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    whole = (rows.x1 > 2) & (rows.y1 > 2) & (rows.x2 < W - 2) & (rows.y2 < H - 2)       # not cut off by the frame edge
    rows = rows.assign(score=(rows.x2 - rows.x1) * (rows.y2 - rows.y1) * rows.conf * np.where(whole, 1.0, 0.3))
    n_bus = rows.groupby("chain").size()
    best = rows.loc[rows.groupby("chain").score.idxmax()].set_index("chain")
    best = best[n_bus.reindex(best.index) >= 5].sort_values("frame")                       # ignore one-frame flicker
    folder = site.out / "buses"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    out = []
    for n, (chain, r) in enumerate(best.iterrows(), 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
        ok, frame = cap.read()
        v, name = veh.loc[chain], ""
        if ok:
            px, py = 0.25 * (r.x2 - r.x1) + 6, 0.25 * (r.y2 - r.y1) + 6
            crop = frame[max(0, int(r.y1 - py)):int(r.y2 + py), max(0, int(r.x1 - px)):int(r.x2 + px)]
            if crop.size:
                k = max(1, min(4, round(220 / crop.shape[1])))                             # enlarge small far-away buses
                name = f"bus_{n:04d}.jpg"
                cv2.imwrite(str(folder / name), cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))
        leg = {"": "?"}
        a, b = v.from_leg, v.to_leg
        move = f"{APPROACH[a]} {TURN[(LEGS.index(b) - LEGS.index(a)) % 4]}" if a and b else (APPROACH[a] if a else "")
        out.append({"n": n, "first_seen": float(v.t), "last_seen": float(v.t_end), "snapshot_at": float(r.time_s),
                    "from_leg": a or "?", "to_leg": b or "?", "movement": move, "confidence": round(float(r.conf), 2), "image": name})
    cap.release()
    log = pd.DataFrame(out)
    if len(log):
        for c in ("first_seen", "last_seen", "snapshot_at"):
            log[c + "_clock"] = (t_clock + pd.to_timedelta(log[c], unit="s")).dt.strftime("%H:%M:%S")
            log[c + "_video"] = pd.to_timedelta(log[c].round(), unit="s").astype(str).str[-8:]
        log[["n", "first_seen_clock", "last_seen_clock", "snapshot_at_clock", "snapshot_at_video", "from_leg", "to_leg", "movement",
             "confidence", "image"]].to_csv(site.out / "buses.csv", index=False)
    return [[round(o["first_seen"], 1), round(o["last_seen"], 1), round(o["snapshot_at"], 1), o["from_leg"], o["to_leg"], o["movement"], o["image"]] for o in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd"')
    args = ap.parse_args()
    site = pick(args.site)
    cfg = json.loads((site.out.parent.parent / f"{site.name} tmc.json").read_text())
    t_clock = pd.Timestamp(json.loads(site.lines.read_text())["start_clock"])

    df = pd.read_csv(site.raw)
    df["cx"], df["cy"] = (df.x1 + df.x2) / 2, (df.y1 + df.y2) / 2
    df["x"], df["y"] = stabilize(df, site.motion, "cx", "cy")
    df = df.sort_values(["track_id", "frame"], kind="stable")
    g = df.groupby("track_id")
    df["i"], df["j"] = g.cumcount(), g.cumcount(ascending=False)
    head, tail = df[df.i < 6].groupby("track_id"), df[df.j < 6].groupby("track_id")   # first / last 0.6 s
    tr = pd.DataFrame({
        "n": g.size(), "t0": g.time_s.first(), "t1": g.time_s.last(),
        "x0": g.x.first(), "y0": g.y.first(), "x1": g.x.last(), "y1": g.y.last(),
        "xmin": g.x.min(), "xmax": g.x.max(), "ymin": g.y.min(), "ymax": g.y.max(),
    })
    for tag, grp in (("0", head), ("1", tail)):
        dt = (grp.time_s.last() - grp.time_s.first()).clip(lower=0.1)
        tr["vx" + tag], tr["vy" + tag] = (grp.x.last() - grp.x.first()) / dt, (grp.y.last() - grp.y.first()) / dt
    cls = df.groupby(["track_id", "cls"]).conf.sum().reset_index().sort_values("conf").drop_duplicates("track_id", keep="last")
    tr["cls"], tr["w"] = cls.set_index("track_id").cls, cls.set_index("track_id").conf
    tr = tr[tr.n >= 3].reset_index()

    tr["chain"] = stitch(tr, cfg.get("max_gap_s", 4.0), cfg.get("median"))
    tr = tr.sort_values("t0")
    c = tr.groupby("chain")
    veh = pd.DataFrame({
        "t": c.t0.first(), "t_end": c.t1.last(), "x0": c.x0.first(), "y0": c.y0.first(), "x1": c.x1.last(), "y1": c.y1.last(),
        "travel": np.hypot(c.xmax.max() - c.xmin.min(), c.ymax.max() - c.ymin.min()), "pieces": c.size(),
        "cls": tr.sort_values("w").groupby("chain").cls.last(),
    })
    veh = veh[veh.travel >= 40].copy()                       # parked vehicles and flicker
    veh["from_leg"] = in_zone(veh.x0.to_numpy(), veh.y0.to_numpy(), cfg["entry"])
    veh["to_leg"] = in_zone(veh.x1.to_numpy(), veh.y1.to_numpy(), cfg["exit"])
    known = veh[veh.from_leg != ""].copy()
    known["approach"] = known.from_leg.map(APPROACH)
    turn = [TURN[(LEGS.index(b) - LEGS.index(a)) % 4] if b else "?" for a, b in zip(known.from_leg, known.to_leg)]
    known["movement"] = known.approach + " " + turn
    known["clock"] = t_clock + pd.to_timedelta(known.t, unit="s")
    known = known.sort_values("t")

    cols = [m for m in ORDER if m in set(known.movement)]
    for freq, name in (("h", "tmc_hourly.csv"), ("15min", "tmc_15min.csv")):
        tab = known.pivot_table(index=known.clock.dt.floor(freq), columns="movement", values="t", aggfunc="count", fill_value=0)
        tab = tab.reindex(columns=cols, fill_value=0).rename_axis("interval_start")
        tab.to_csv(site.out / name)
        if freq == "h":
            hourly = tab
    # adjusted: spread lost vehicles (and impossible U-turns) over the known movements of the same approach
    adj = pd.DataFrame(index=hourly.index)
    for a in ("NB", "SB", "EB", "WB"):
        good = [m for m in (f"{a} L", f"{a} T", f"{a} R") if m in hourly]
        if not good:
            continue
        total = hourly[[m for m in hourly if m.startswith(a + " ")]].sum(axis=1)
        seen = hourly[good].sum(axis=1).replace(0, np.nan)
        for m in good:
            adj[m] = (hourly[m] * total / seen).fillna(0).round().astype(int)
    adj.to_csv(site.out / "tmc_hourly_adjusted.csv")

    q = known.pivot_table(index=known.clock.dt.floor("15min"), columns="movement", values="t", aggfunc="count", fill_value=0)
    q = q.reindex(pd.date_range(q.index.min(), q.index.max(), freq="15min"), fill_value=0).reindex(columns=cols, fill_value=0)
    data = {"site": site.name, "start": q.index[0].strftime("%Y-%m-%dT%H:%M:%S"), "cols": cols, "rows": q.to_numpy().tolist(),
            "vehicles": len(veh), "entry_known": len(known), "both_known": int((known.to_leg != "").sum()),
            "classes": CLASSES, "by_class": {},
            # buses: [first seen s, last seen s, snapshot s, from leg, to leg, movement, image] - seconds after clock_start
            "clock_start": str(t_clock), "buses": bus_log(df, tr, veh, site, t_clock)}
    for c_name in CLASSES:      # the same 15-minute table per vehicle class, for classification percentages
        k = known[known.cls == c_name]
        qc = k.pivot_table(index=k.clock.dt.floor("15min"), columns="movement", values="t", aggfunc="count", fill_value=0)
        data["by_class"][c_name] = qc.reindex(q.index, fill_value=0).reindex(columns=cols, fill_value=0).to_numpy().tolist()
    cls_tab = known.pivot_table(index=known.clock.dt.floor("h"), columns=["approach", "cls"], values="t", aggfunc="count", fill_value=0)
    cls_tab.columns = [f"{a} {c}" for a, c in cls_tab.columns]
    cls_tab.rename_axis("interval_start").to_csv(site.out / "tmc_hourly_by_class.csv")
    (site.out / "tmc_data.js").write_text("window.TMC_DATA = " + json.dumps(data, separators=(",", ":")) + ";")

    out = known[["clock", "approach", "movement", "from_leg", "to_leg", "cls", "pieces"]].copy()
    out["clock"] = out.clock.dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(site.out / "tmc_vehicles.csv", index=False)

    show = hourly.copy()
    show.index = show.index.strftime("%H:%M")
    show.loc["Total"] = show.sum()
    print(show.to_string())
    n_all, n_from, n_both = len(veh), len(known), int((known.to_leg != "").sum())
    print(f"\n{n_all:,} vehicles after stitching ({len(tr):,} track pieces). Entry leg known for {n_from:,} "
          f"({n_from / n_all:.0%}); entry and exit both known for {n_both:,} ({n_both / n_all:.0%}).")
    print('Columns ending in "?" entered on that approach but were lost before reaching an exit.')
    show = adj.copy()
    show.index = show.index.strftime("%H:%M")
    show.loc["Total"] = show.sum()
    print()
    print("Adjusted (lost vehicles spread over each approach's known movements):")
    print(show.to_string())
    print(f"-> {site.out}")


if __name__ == "__main__":
    main()
