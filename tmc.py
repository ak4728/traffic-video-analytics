"""Hourly turning movement counts from the tracks.

    .venv\\Scripts\\python.exe tmc.py "Aldrich Rd"

A vehicle's movement is (leg it entered from) -> (leg it left by), using the entry and
exit zones in "<street> tmc.json". The tracker often loses a vehicle part-way (behind the
barrier, behind a truck) and picks it up again under a new id, so broken tracks are first
stitched back together: a track that ends is joined to one that starts within max_gap_s
close to where the first one was heading.

Where two approaches come into the picture at the same spot, or the tracks break too often for a vehicle to
be followed from one edge to the other, zones do not work. Such a street has {"source": "gates"} in its
tmc.json: its movements are then the ones movements.py counted with entry and exit gates (run that first),
put into the same tables and the same page. Movements listed there as "cannot_see" are left out.
Where vehicles.py has made its vehicle table for the street, the vehicles are read from that instead: the same
vehicles, less the ones it found to be a second count of a vehicle already counted (counted = 0 there).

Reads   out/<street>/tracks_raw.csv, camera_motion.csv, "<street> tmc.json", "<street> lines.json" (clock)
        with "source": "gates": "<street> counters.json" instead of the zones, and out/<street>/vehicles.csv
        (vehicles.py) or, where that is not there, out/<street>/movement_events.csv (movements.py)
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
from sitepaths import clock_rate, pick, stretches, tracked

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


def bus_log(df, tr, veh, site, t_clock, rate=1.0):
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
        a, b = v.from_leg, v.to_leg
        move = v.get("movement") or (f"{APPROACH[a]} {TURN[(LEGS.index(b) - LEGS.index(a)) % 4]}" if a and b else (APPROACH[a] if a else ""))
        out.append({"n": n, "first_seen": float(v.t), "last_seen": float(v.t_end), "snapshot_at": float(r.time_s),
                    "from_leg": a or "?", "to_leg": b or "?", "movement": move, "confidence": round(float(r.conf), 2), "image": name})
    cap.release()
    log = pd.DataFrame(out)
    if len(log):
        for c in ("first_seen", "last_seen", "snapshot_at"):
            log[c + "_clock"] = (t_clock + pd.to_timedelta(log[c] * rate, unit="s")).dt.strftime("%H:%M:%S")
            log[c + "_video"] = pd.to_timedelta(log[c].round(), unit="s").astype(str).str[-8:]
        log[["n", "first_seen_clock", "last_seen_clock", "snapshot_at_clock", "snapshot_at_video", "from_leg", "to_leg", "movement",
             "confidence", "image"]].to_csv(site.out / "buses.csv", index=False)
    return [[round(o["first_seen"] * rate, 1), round(o["last_seen"] * rate, 1), round(o["snapshot_at"] * rate, 1), o["from_leg"], o["to_leg"], o["movement"], o["image"]] for o in out]


def from_gates(site, lines_cfg, t_clock):
    """The vehicles movements.py counted with its gates, as this script's tables want them: from the vehicle table of
    vehicles.py where there is one (a vehicle the gates counted twice is then counted once), else from movement_events.csv.
    Returns (rows of the tracks, track pieces with their chain, the buses by chain, one row per vehicle, the movements left out,
    the double counts left out as {which test said so: how many}; None without a vehicle table)."""
    import counter as C
    gates = json.loads(site.counters.read_text(encoding="utf-8"))
    table, events = site.out / "vehicles.csv", site.out / "movement_events.csv"
    if not table.exists() and not events.exists():
        raise SystemExit(f'{events} is not there - run movements.py "{site.name}" first')
    ev = pd.read_csv(table if table.exists() else events, parse_dates=["clock"], keep_default_na=False, na_values={"t_in": [""], "t_out": [""]})
    hidden = [m for m in gates["movements"].get("cannot_see", []) if m in set(ev.movement)]
    ev = ev[(ev.movement != "") & ~ev.movement.isin(hidden)]
    ev = ev[tracked(lines_cfg, ev.clock.dt.floor("15min"))]
    doubles = None
    if table.exists():                                        # only what the tables show: not the hidden movements, not the hours left untracked
        doubles = {why: int(n) for why, n in ev[ev.counted == 0].duplicate_why.value_counts().items()}
        ev = ev[ev.counted == 1]
    # "NBT" is shown as "NB T"; a movement named otherwise ("SB ramp") stays as it is
    known = pd.DataFrame({"t": ev.t_in.fillna(ev.t_out), "t_end": ev.t_out.fillna(ev.t_in), "clock": ev.clock, "approach": ev.movement.str[:2],
                          "movement": np.where(ev.movement.str.fullmatch(r"[NSEW]B[LTRU?]"), ev.movement.str[:2] + " " + ev.movement.str[2:], ev.movement), "from_leg": ev.origin, "to_leg": ev.exit, "cls": ev.cls,
                          "basis": ev.basis, "chain": ev.vehicle if table.exists() else np.where(ev.chain_in >= 0, ev.chain_in, ev.chain_out)})
    known = known.sort_values("t")
    C.use_tracks(site, gates, None)
    df = C.load(site, gates)
    if table.exists():                                        # a vehicle's pieces of track are in its row; its number stands in for the chain
        bus = ev[ev.cls == "bus"]
        tr = pd.DataFrame([(int(k), v) for v, p in zip(bus.vehicle, bus.pieces) for k in str(p).split(";") if k], columns=["track_id", "chain"])
    else:
        tr, _ = C.chains(df, gates)                           # the same joining of track pieces as movements.py, so the same chain numbers
    buses = known[known.cls == "bus"].drop_duplicates("chain").set_index("chain")
    return df, tr, buses, known, hidden, doubles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd"')
    args = ap.parse_args()
    site = pick(args.site)
    cfg = json.loads((site.out.parent.parent / f"{site.name} tmc.json").read_text())
    lines_cfg = json.loads(site.lines.read_text())
    t_clock, rate = pd.Timestamp(lines_cfg["start_clock"]), clock_rate(lines_cfg)
    if cfg.get("source") == "gates":
        df, tr, veh, known, hidden, doubles = from_gates(site, lines_cfg, t_clock)
        report(site, cfg, lines_cfg, t_clock, rate, df, tr, veh, known, hidden, doubles)
        return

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
    if lines_cfg.get("hours"):                               # only some hours were tracked: a vehicle first seen in the margin of a window is not reported
        veh = veh[tracked(lines_cfg, (t_clock + pd.to_timedelta(veh.t * rate, unit="s")).dt.floor("15min"))].copy()
    veh["from_leg"] = in_zone(veh.x0.to_numpy(), veh.y0.to_numpy(), cfg["entry"])
    veh["to_leg"] = in_zone(veh.x1.to_numpy(), veh.y1.to_numpy(), cfg["exit"])
    known = veh[veh.from_leg != ""].copy()
    known["approach"] = known.from_leg.map(APPROACH)
    turn = [TURN[(LEGS.index(b) - LEGS.index(a)) % 4] if b else "?" for a, b in zip(known.from_leg, known.to_leg)]
    known["movement"] = known.approach + " " + turn
    known["clock"] = t_clock + pd.to_timedelta(known.t * rate, unit="s")
    known = known.sort_values("t")
    report(site, cfg, lines_cfg, t_clock, rate, df, tr, veh, known)


def report(site, cfg, lines_cfg, t_clock, rate, df, tr, veh, known, hidden=None, doubles=None):
    """Tables, page data and the bus log. hidden is not None for a street counted with gates: the movements left out.
    doubles is not None where the vehicles came from the vehicle table: the double counts left out, by kind."""
    gates = hidden is not None
    cols = [m for m in ORDER if m in set(known.movement)]
    cols += sorted(set(known.movement) - set(ORDER))           # a movement named otherwise ("SB ramp") is kept, after the usual ones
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
    n_all, n_from, n_both = len(veh), len(known), int((known.to_leg != "").sum())
    if gates:                                                # every vehicle here was counted; how many of them were seen at both gates
        n_all, n_from, n_both = len(known), int((known.basis != "entry from signal").sum()), int(known.basis.isin(["seen", "matched"]).sum())
    data = {"site": site.name, "start": q.index[0].strftime("%Y-%m-%dT%H:%M:%S"), "cols": cols, "rows": q.to_numpy().tolist(),
            "vehicles": n_all, "entry_known": n_from, "both_known": n_both,
            "classes": CLASSES, "by_class": {},
            # buses: [first seen s, last seen s, snapshot s, from leg, to leg, movement, image] - seconds after clock_start
            "clock_start": str(t_clock), "buses": bus_log(df, tr, veh, site, t_clock, rate)}
    if gates:
        data["source"], data["left_out"], data["note"] = "gates", hidden, cfg.get("note", "")
    if doubles is not None:                                  # {which test of vehicles.py said so: vehicles left out}; {} when it found none
        data["doubles"] = doubles
    if not tracked(lines_cfg, q.index).all():                # [first, one past last] 15-minute interval of each stretch that was tracked
        data["tracked"] = stretches(tracked(lines_cfg, q.index))
    for c_name in CLASSES:      # the same 15-minute table per vehicle class, for classification percentages
        k = known[known.cls == c_name]
        qc = k.pivot_table(index=k.clock.dt.floor("15min"), columns="movement", values="t", aggfunc="count", fill_value=0)
        data["by_class"][c_name] = qc.reindex(q.index, fill_value=0).reindex(columns=cols, fill_value=0).to_numpy().tolist()
    cls_tab = known.pivot_table(index=known.clock.dt.floor("h"), columns=["approach", "cls"], values="t", aggfunc="count", fill_value=0)
    cls_tab.columns = [f"{a} {c}" for a, c in cls_tab.columns]
    cls_tab.rename_axis("interval_start").to_csv(site.out / "tmc_hourly_by_class.csv")
    (site.out / "tmc_data.js").write_text("window.TMC_DATA = " + json.dumps(data, separators=(",", ":")) + ";")

    out = known[["clock", "approach", "movement", "from_leg", "to_leg", "cls", "basis" if gates else "pieces"]].copy()
    out["clock"] = out.clock.dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(site.out / "tmc_vehicles.csv", index=False)

    show = hourly.copy()
    show.index = show.index.strftime("%H:%M")
    show.loc["Total"] = show.sum()
    print(show.to_string())
    if gates:
        print(f"\n{n_all:,} vehicles counted by the gates of movements.py; {n_both:,} ({n_both / n_all:.0%}) were seen at an entry and an exit gate."
              + (f" Left out, because the camera cannot see them: {', '.join(hidden)}." if hidden else ""))
        if doubles is not None:
            print(f"From the vehicle table of vehicles.py. Double counts left out: {sum(doubles.values())}"
                  + (" (" + ", ".join(f"{n} {why}" for why, n in doubles.items()) + ")" if doubles else "") + ".")
        print(f"-> {site.out}")
        return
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
