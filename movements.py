"""Turning movements from entry and exit gates, for a view that cannot be georeferenced.

    .venv\\Scripts\\python.exe movements.py "Elton-Adelphia SB" --from 07:00 --to 09:00
    .venv\\Scripts\\python.exe movements.py "Elton-Adelphia SB" --from 07:00 --to 09:00 --check 08:00 08:20

A vehicle's movement is where it came in and where it went out. Every vehicle is looked for twice: at an
ENTRY gate as it comes into the intersection and at an EXIT gate as it leaves. The tracker often loses a
vehicle in between (behind other traffic, or while it turns), so three things fill the holes:

  1. seen      the same track crossed an entry gate and then an exit gate;
  2. matched   the track was lost after the entry gate, and an untracked vehicle left by an exit gate just
               when this one would have got there (travel times are learned from the vehicles that were
               followed all the way);
  3. predicted what is still open is settled by the signal. Only one group of approaches moves at a time, so
               the vehicles around an unknown one tell which approach it came from; and a vehicle that came
               in and was never seen at an exit the camera sees well must have left by the one it sees badly.

An entry gate can serve two approaches whose paths lie on top of each other in the picture. Which approach a
vehicle came from is then decided by, in this order: where it was seen before (an evidence gate or zone
marked "strong"), the signal phase at that moment, the exit it went on to, weaker evidence.

A movement is counted where it is seen best: at the exit gate if that exit is seen well, at the entry gate
if the exit is marked "hard_to_see". So nothing is counted twice when a vehicle's two halves could not be
put together.

Before anything is paired, each track is checked against the way vehicles can travel in this picture:

  - a vehicle that crosses a second entry gate on the same unbroken piece of track, without having left, is the
    same vehicle (a wide left turn can carry it over another approach's line). It came in where it first
    crossed, and it is not counted again;
  - a lost vehicle is not paired with an exit track that was in the picture at the same moment somewhere else;
  - each movement goes only so far right, left, down and up in the picture, and the limits are learned from the
    vehicles followed all the way. A pairing whose joined path breaks them is refused (a westbound through
    vehicle never runs right to left), and a vehicle seen only leaving cannot have come from an approach whose
    movement its own track could not have made.

One chain of track can hold more than one vehicle (far away, a track is sometimes taken over by a vehicle coming
the other way), so the picture and the clips show each vehicle's own stretch between its gates, never the whole
chain.

The virtual counters of counter.py are put next to the gates. A counter that lists the movements it is meant to
count gets its count beside the gates' count of those movements, and every vehicle whose own track was counted by
a counter not meant to count its movement is reported. The two methods read the same tracks and reason
differently, so where they part one of them is wrong; that is how a counter that also caught wide left turns,
and a counter that misses vehicles first seen behind its line, were found.

Reads   out/<street>/tracks_raw.csv (or the file named by "tracks" in the counters file), camera_motion.csv,
        the "movements" part of "<street> counters.json",
        and "<street> reference count.csv" if there is one: somebody else's count of the same day to compare
        with (interval_start plus one column per movement; lines starting with # say where it is from).
        Such a count belongs to whoever made it: .gitignore keeps it out of the repository, and nothing
        that is published (the csv files, movement_data.js) carries its numbers
Writes  out/<street>/movement_events.csv   one row per vehicle: movement, entry and exit time, how it was settled
        out/<street>/movement_15min.csv, movement_hourly.csv
        out/<street>/movement_vs_counters.csv  per 15 minutes: each counter that lists its movements, and the gates' count of them
        out/<street>/movements.png         paths coloured by movement, one panel per approach
        out/<street>/movement_data.js      the same for counters.html
        out/<street>/movement_reference.js the reference count for counters.html, if there is one; stays on this computer (.gitignore)
        out/<street>/movement_check/       with --check: one-minute clips, every vehicle boxed and labelled with its movement

"movements" in the counters file:
  phases        {"name": [legs that move together]}
  entries       each: name, p1, p2, count_direction, point, legs (one or two), default (the leg to assume
                when nothing else is known). after_a_turn as for a counter (see counter.py), on any
                gate. before_stop_line: true for a gate that vehicles also cross
                on red and then wait behind: it is left out when the signal is worked out, and its lost
                vehicles are not matched to exits by travel time (they fall to lost_goes_to).
                front_of_queue: true for a gate a car length or two ahead of the stop line, which the first
                vehicles of a queue cross on red and the rest on green: it still counts towards the signal and
                is matched by travel time, but one of its vehicles never seen leaving is taken to be a vehicle
                seen leaving a little later with no entry (when the signal says its approach was moving), and
                is not counted a second time.
                turns_on_red: true for a gate that only right turns cross: they also go on red, so it is
                left out when the signal is worked out. pair, max_gap_s as for a counter, on any gate.
                skip_if_came_from / skip_if_goes_on_to {"other entry gate": seconds}: a vehicle whose track
                also crossed the other entry gate within that many seconds before / after is left to that
                gate (for a gate inside the intersection that tells which approach a vehicle came from,
                when the gate at the edge of the picture serves two approaches)
  evidence      each either a gate (name, p1, p2, count_direction, ...) or {"zone": name, "seconds": n}, with
                leg and optionally strong: a vehicle that passed it before the entry gate came from that leg
  exits         each: name, leg, p1, p2, count_direction, point, optionally min_length_px / max_length_px and
                hard_to_see. Two lines may share a name where the vehicles using one way out do not all pass
                the same spot; a vehicle that crosses both is counted once
  turns         {"N>S": "SBT", ...}: the movements that exist. Anything else is taken to be a tracking mistake
  lost_goes_to  {"W": "N", ...}: per entry leg, the exit a vehicle is taken to have used if it was never seen
                leaving (normally the hard_to_see one). Legs not listed: such vehicles are left out and reported
  cannot_see    movements that happen outside the picture or behind something: they are still listed, but
                the few that get counted are not a count of them
  max_trip_s (45)   longest time between entry and exit on one track
  path_check (true) false switches the checks on the tracks off (see above)
and in "counters", per counter: movements, the list of movements that counter is meant to count, e.g. ["NBT"]
"""
import argparse
import json
import re

import cv2
import matplotlib

matplotlib.use("Agg")
import lap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import counter as C
from analyze import INK
from sitepaths import ROOT, pick, stretches, tracked, write_index

SEEN, MATCHED, EXIT_GUESSED, ENTRY_GUESSED = "seen", "matched", "exit predicted", "entry from signal"
BASIS = [SEEN, MATCHED, EXIT_GUESSED, ENTRY_GUESSED]


def gate_events(spec, d, cfg):
    g = C.Gate(spec)
    ev, _ = C.count_gate(g, d, cfg)
    ev, _ = C.drop_duplicates(ev, d, g, cfg)
    return ev


def seen_in_zone(ev, zone, seconds):
    """Per event: was its vehicle in the zone shortly before? (same test as counter.py's zone rules)"""
    rows, min_frames, min_share, last_frames = zone
    hit = np.zeros(len(ev), bool)
    if len(rows) and len(ev):
        m = ev.reset_index(drop=True).reset_index()[["index", "chain", "time_s"]].merge(rows, on="chain")
        m = m[(m.time_s - m.time_z >= 0) & (m.time_s - m.time_z <= seconds)]
        if min_share > 0:
            m = m.sort_values("time_z").groupby("index").tail(last_frames)
        n = m.groupby("index").inside.agg(["sum", "size"])
        hit[n.index[(n["sum"] >= min_frames) & (n["sum"] >= min_share * n["size"])]] = True
    return hit


def travel(x, y):
    """How far a path went right, left, down and up in the picture, each measured from its furthest point the other way."""
    if len(x) < 2:
        return np.zeros(4)
    return np.array([(x - np.minimum.accumulate(x)).max(), (np.maximum.accumulate(x) - x).max(),
                     (y - np.minimum.accumulate(y)).max(), (np.maximum.accumulate(y) - y).max()])


class Paths:
    """The rows of d by chain and by piece of track (track_id), for looking at what a vehicle's own track did."""

    def __init__(self, d):
        self.t, self.x, self.y, self.yc, self.w = (d[c].to_numpy() for c in ("time_s", "x", "gy", "y", "bw"))
        self.chain = d.chain.to_numpy()                               # d is sorted by chain, then time
        self.of_piece = d.groupby("track_id").indices
        span = d.groupby("track_id").time_s.agg(["min", "max"])
        self.first, self.last = span["min"].to_dict(), span["max"].to_dict()

    def rows(self, chain, a, b):
        """Row range of a chain between two times."""
        lo, hi = np.searchsorted(self.chain, chain), np.searchsorted(self.chain, chain, "right")
        return lo + np.searchsorted(self.t[lo:hi], a), lo + np.searchsorted(self.t[lo:hi], b, "right")

    def piece(self, track, a, b):
        """Rows of one piece of track between two times."""
        r = self.of_piece.get(track, np.zeros(0, int))
        return r[(self.t[r] >= a) & (self.t[r] <= b)]

    def apart(self, a, b):
        """Were these two pieces of track in the picture at the same moment, in different places? Then they are two vehicles."""
        if not len(a) or not len(b):
            return False
        lo, hi = max(self.t[a[0]], self.t[b[0]]), min(self.t[a[-1]], self.t[b[-1]])
        if hi - lo < 0.5:
            return False
        ts = np.linspace(lo, hi, 5)
        gap = np.hypot(np.interp(ts, self.t[a], self.x[a]) - np.interp(ts, self.t[b], self.x[b]),
                       np.interp(ts, self.t[a], self.y[a]) - np.interp(ts, self.t[b], self.y[b]))
        return bool(gap.min() > max(15.0, 0.75 * max(np.median(self.w[a]), np.median(self.w[b]))))


class Phases:
    """Which group of approaches is moving, second by second, from the vehicles whose approach is known."""

    def __init__(self, mv, t, leg, weight, t_end, half=5):
        self.names = list(mv["phases"])
        self.of_leg = {l: p for p, legs in mv["phases"].items() for l in legs}
        self.legs = mv["phases"]
        n = int(t_end) + 2
        score = np.zeros((len(self.names), n))
        for k, name in enumerate(self.names):
            sel = np.array([self.of_leg.get(l) == name for l in leg], bool)
            np.add.at(score[k], np.clip(t[sel].astype(int), 0, n - 1), weight[sel])
        score = np.array([np.convolve(s, np.ones(2 * half + 1), "same") for s in score])
        order = np.sort(score, axis=0)
        top, second = order[-1], (order[-2] if len(self.names) > 1 else np.zeros(n))
        self.idx = np.where((top >= 2) & (top >= 2 * second), score.argmax(0), -1)

    def at(self, t):
        i = self.idx[np.clip(np.asarray(t).astype(int), 0, len(self.idx) - 1)]
        return np.array([self.names[k] if k >= 0 else "" for k in i], dtype=object)

    def runs(self):
        """[(start_s, end_s, name)] for drawing."""
        cut = np.flatnonzero(np.diff(self.idx)) + 1
        starts = np.r_[0, cut]
        return [(int(a), int(b), self.names[self.idx[a]]) for a, b in zip(starts, np.r_[cut, len(self.idx)]) if self.idx[a] >= 0]


def analyse(cfg, d, veh, quiet=False):
    """Returns (vehicles, extra): one row per vehicle with its movement, plus what is needed for pictures and checks."""
    mv = cfg["movements"]
    turns = mv["turns"]
    reach = {}                                                        # exit name -> legs that can get there
    for key in turns:
        o, x = key.split(">")
        reach.setdefault(x, set()).add(o)
    max_trip = mv.get("max_trip_s", 45.0)
    check = mv.get("path_check", True)
    zones = C.zone_rows(cfg, d)

    # ---- every crossing of every gate ----
    ent = []
    for e in mv["entries"]:
        ev = gate_events(e, d, cfg)
        ent.append(ev.assign(gate=e["name"]))
    ent = pd.concat(ent, ignore_index=True).sort_values("time_s").reset_index(drop=True)
    # a vehicle that two entry gates both see is left to one of them (a gate at the edge of the picture and one
    # further in that tells its approach; a turn's gate that the outer through lane also clips)
    left_to = np.zeros(len(ent), bool)
    for e in mv["entries"]:
        for rule, sign in (("skip_if_came_from", 1), ("skip_if_goes_on_to", -1)):
            for other, seconds in e.get(rule, {}).items():
                m = ent.reset_index()[(ent.gate == e["name"]).to_numpy()][["index", "chain", "time_s"]].merge(
                    ent[ent.gate == other][["chain", "time_s"]], on="chain", suffixes=("", "_o"))
                dt = sign * (m.time_s - m.time_s_o)
                left_to[m["index"][(dt > 0) & (dt <= seconds)].unique()] = True
    ent = ent[~left_to].reset_index(drop=True)
    legs_of = {e["name"]: list(e["legs"]) for e in mv["entries"]}
    default_of = {e["name"]: e.get("default", "") for e in mv["entries"]}
    ext = []
    for x in mv["exits"]:
        ev = gate_events(x, d, cfg)
        ext.append(ev.assign(exit=x["name"]))
    ext = pd.concat(ext, ignore_index=True).sort_values("time_s").reset_index(drop=True)
    if len({x["name"] for x in mv["exits"]}) < len(mv["exits"]):       # two lines across one way out: a vehicle crossing both left once
        again = ext.duplicated(["chain", "exit"]) & (ext.time_s - ext.groupby(["chain", "exit"]).time_s.transform("first") <= 30)
        ext = ext[~again].reset_index(drop=True)
    hard = {x["name"] for x in mv["exits"] if x.get("hard_to_see")}

    # ---- where each entering vehicle was seen before ----
    strong, weak = np.full(len(ent), "", object), np.full(len(ent), "", object)
    only = np.array([legs_of[g][0] if len(legs_of[g]) == 1 else "" for g in ent.gate], object)   # a gate of one approach
    waits = np.array([g in {e["name"] for e in mv["entries"] if e.get("before_stop_line")} for g in ent.gate], bool)
    front = np.array([g in {e["name"] for e in mv["entries"] if e.get("front_of_queue")} for g in ent.gate], bool)
    on_red = np.array([g in {e["name"] for e in mv["entries"] if e.get("turns_on_red")} for g in ent.gate], bool)
    for k, name in enumerate(ent.gate):
        weak[k] = default_of[name]
    for ev_spec in mv.get("evidence", []):
        leg = ev_spec["leg"]
        fits = np.array([leg in legs_of[g] for g in ent.gate], bool)
        if "zone" in ev_spec:
            hit = seen_in_zone(ent, zones[ev_spec["zone"]], ev_spec.get("seconds", 120))
        else:
            ev = gate_events(ev_spec, d, cfg)
            m = ent.reset_index()[["index", "chain", "time_s"]].merge(ev[["chain", "time_s"]], on="chain", suffixes=("", "_e"))
            dt = m.time_s - m.time_s_e
            hit = np.zeros(len(ent), bool)
            hit[m["index"][(dt > 0) & (dt <= ev_spec.get("seconds", 120))].unique()] = True
        (strong if ev_spec.get("strong") else weak)[hit & fits] = leg

    # ---- the same track at an entry gate and then at an exit gate ----
    a = pd.concat([ent[["chain", "time_s", "track_id"]].assign(kind=0, idx=np.arange(len(ent))),
                   ext[["chain", "time_s", "track_id"]].assign(kind=1, idx=np.arange(len(ext)))]).sort_values(["chain", "time_s"], kind="stable")
    ch, t, kind, idx, piece = (a[c].to_numpy() for c in ("chain", "time_s", "kind", "idx", "track_id"))
    to_exit = np.full(len(ent), -1)
    ok = (kind[:-1] == 0) & (kind[1:] == 1) & (ch[:-1] == ch[1:]) & (t[1:] - t[:-1] <= max_trip)
    to_exit[idx[:-1][ok]] = idx[1:][ok]
    # an entry gate crossed straight after another one, on the same unbroken piece of track and with no exit between:
    # the same vehicle, already inside (a wide turn can carry it over a second approach's line)
    came_in = np.full(len(ent), -1)
    if check:
        same = (kind[:-1] == 0) & (kind[1:] == 0) & (ch[:-1] == ch[1:]) & (piece[:-1] == piece[1:]) & (t[1:] - t[:-1] <= max_trip)
        came_in[idx[1:][same]] = idx[:-1][same]
    ex_name = ext.exit.to_numpy()
    implied = np.full(len(ent), "", object)                           # the only leg of this gate that can reach that exit
    for k in np.flatnonzero(to_exit >= 0):
        can = [l for l in legs_of[ent.gate.iat[k]] if l in reach.get(ex_name[to_exit[k]], ())]
        if len(can) == 1:
            implied[k] = can[0]

    # ---- the signal, from everything whose approach is known so far ----
    te = ent.time_s.to_numpy()
    known = np.where(only != "", only, np.where(strong != "", strong, np.where(implied != "", implied, weak)))
    wgt = np.where((only != "") | (strong != "") | (implied != ""), 2.0, 1.0)
    use = (known != "") & ~waits & ~on_red                            # a gate ahead of the stop line is crossed on red too
    ph = Phases(mv, te[use], known[use], wgt[use], d.time_s.max())
    phase_e = ph.at(te)
    origin = np.full(len(ent), "", object)
    why = np.full(len(ent), "", object)
    for k in range(len(ent)):
        legs = legs_of[ent.gate.iat[k]]
        by_phase = [l for l in legs if l in ph.legs.get(phase_e[k], ())]
        for leg, reason in ((only[k], "its gate"), (strong[k], "seen before"), (by_phase[0] if len(by_phase) == 1 else "", "signal"), (implied[k], "its exit"),
                            (weak[k], "lane"), (legs[0], "assumed")):
            if leg:
                origin[k], why[k] = leg, reason
                break
    ent["origin"], ent["why"], ent["phase"] = origin, why, phase_e

    # a link that makes a movement that does not exist is two vehicles on one track. A vehicle that crossed
    # several entry gates on its way to the exit came in at the first one that gives a real movement
    tx = ext.time_s.to_numpy()
    again = np.zeros(len(ent), bool)                                  # second crossings: not another vehicle
    for k in np.flatnonzero(to_exit >= 0):
        j, run = to_exit[k], [k]
        while came_in[run[-1]] >= 0 and tx[j] - te[came_in[run[-1]]] <= max_trip:
            run.append(came_in[run[-1]])
        first = next((e for e in reversed(run) if f"{origin[e]}>{ex_name[j]}" in turns), -1)
        to_exit[k] = -1
        if first >= 0:
            to_exit[first] = j
            again[run[:run.index(first)]] = True
    again[(to_exit < 0) & (came_in >= 0)] = True                      # and where it was never seen leaving
    linked_exit = np.zeros(len(ext), bool)
    linked_exit[to_exit[to_exit >= 0]] = True

    # ---- how far each movement travels each way in the picture, from the vehicles followed all the way ----
    P = Paths(d)
    e_chain, e_piece, x_piece = ent.chain.to_numpy(), ent.track_id.to_numpy(), ext.track_id.to_numpy()
    limit, sample = {}, {}
    if check:
        firm = np.isin(why, ("its gate", "seen before"))
        for k in np.flatnonzero(to_exit >= 0):
            i0, i1 = P.rows(e_chain[k], te[k], tx[to_exit[k]])
            sample.setdefault(turns[f"{origin[k]}>{ex_name[to_exit[k]]}"], []).append((firm[k], *travel(P.x[i0:i1], P.y[i0:i1])))
        for m, rows_ in sample.items():
            r = np.array(rows_)
            r = r[r[:, 0] > 0, 1:] if (r[:, 0] > 0).sum() >= 8 else r[:, 1:]
            if len(r) >= 8:
                limit[m] = np.quantile(r, 0.95, axis=0) * 1.25 + 30.0
    refused = {"two places at once": 0, "wrong way": 0}

    def fits(o, j, rows_):
        """Could a vehicle from approach o have travelled this path to exit j?"""
        lim = limit.get(turns.get(f"{o}>{ex_name[j]}", ""))
        return lim is None or bool((travel(P.x[rows_], P.y[rows_]) <= lim).all())

    # ---- match lost entries to exits nobody was seen arriving at, by travel time ----
    gate_e = ent.gate.to_numpy()
    span = {}
    for (g, x), grp in pd.DataFrame({"g": gate_e[to_exit >= 0], "x": ex_name[to_exit[to_exit >= 0]], "dt": tx[to_exit[to_exit >= 0]] - te[to_exit >= 0]}).groupby(["g", "x"]):
        if len(grp) >= 8:
            span[(g, x)] = (grp.dt.quantile(0.02) - 1.0, grp.dt.quantile(0.98) + 2.0, grp.dt.median())
    lost, orphan = np.flatnonzero((to_exit < 0) & ~waits & ~again), np.flatnonzero(~linked_exit)
    order = orphan[np.argsort(tx[orphan])]
    txo = tx[order]
    edges = []
    for i in lost:
        for j in order[np.searchsorted(txo, te[i]):np.searchsorted(txo, te[i] + max_trip)]:
            sp = span.get((gate_e[i], ex_name[j]))
            if sp and f"{origin[i]}>{ex_name[j]}" in turns and sp[0] <= tx[j] - te[i] <= sp[1]:
                if check and e_piece[i] != x_piece[j]:                # do the two pieces of track make one vehicle's path?
                    pa, pb = P.piece(e_piece[i], te[i], tx[j]), P.piece(x_piece[j], te[i] - max_trip, tx[j])
                    if P.apart(pa, pb):
                        refused["two places at once"] += 1
                        continue
                    if not fits(origin[i], j, np.r_[pa, pb[P.t[pb] > (P.t[pa[-1]] if len(pa) else -np.inf)]]):
                        refused["wrong way"] += 1
                        continue
                edges.append((i, j, abs(tx[j] - te[i] - sp[2])))
    matched = np.full(len(ent), -1)
    if edges:
        E = pd.DataFrame(edges, columns=["i", "j", "cost"])
        # groups of entries and exits that compete with each other, each solved on its own
        parent = {}
        def find(v):
            while parent.setdefault(v, v) != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v
        for i, j in zip(E.i, E.j):
            parent[find(("e", i))] = find(("x", j))
        E["grp"] = [find(("e", i)) for i in E.i]
        for _, grp in E.groupby("grp"):
            ii, jj = np.unique(grp.i), np.unique(grp.j)
            cost = np.full((len(ii), len(jj)), 1e6)
            cost[np.searchsorted(ii, grp.i), np.searchsorted(jj, grp.j)] = grp.cost
            _, rows, _ = lap.lapjv(cost, extend_cost=True, cost_limit=1e3)
            for r, c in enumerate(rows):
                if c >= 0 and cost[r, c] < 1e5:
                    matched[ii[r]] = jj[c]
    taken = linked_exit.copy()
    taken[matched[matched >= 0]] = True

    # ---- one row per vehicle ----
    lost_to = mv.get("lost_goes_to", {})
    cls = veh.cls
    rows = []
    for k in range(len(ent)):
        j = to_exit[k] if to_exit[k] >= 0 else matched[k]
        if again[k]:
            rows.append((origin[k], "", te[k], np.nan, "again", ent.chain.iat[k], -1, why[k]))
        elif j >= 0:
            rows.append((origin[k], ex_name[j], te[k], tx[j], SEEN if to_exit[k] >= 0 else MATCHED, ent.chain.iat[k], ext.chain.iat[j], why[k]))
        elif origin[k] in lost_to:
            rows.append((origin[k], lost_to[origin[k]], te[k], np.nan, EXIT_GUESSED, ent.chain.iat[k], -1, why[k]))
        else:
            rows.append((origin[k], "", te[k], np.nan, "left out", ent.chain.iat[k], -1, why[k]))
    # exits with no entry: the approach is the one the signal was serving, else the usual one for that exit
    usual, trips = {}, {}
    if rows:
        r0 = pd.DataFrame(rows, columns=["o", "x", "t_in", "t_out", "basis", "c_in", "c_out", "why"])
        usual = r0[r0.basis == SEEN].groupby("x").o.agg(lambda s: s.mode().iat[0]).to_dict()
        trips = r0[r0.basis == SEEN].groupby(["x", "o"]).size().to_dict()
    phase_x = ph.at(tx)
    waiting = {}                                                      # approach -> its vehicles seen at a gate ahead of the stop line and not since
    for n, r in enumerate(rows):
        if r[4] == EXIT_GUESSED and (waits[n] or front[n]):
            waiting.setdefault(r[0], []).append(n)
    spoken = set()
    by_path = 0
    for j in np.flatnonzero(~taken):
        x = ex_name[j]
        if x in hard:
            rows.append(("", x, np.nan, tx[j], "left out", -1, ext.chain.iat[j], ""))
            continue
        legs = sorted(reach.get(x, [""]))
        if check:                                                     # approaches this track cannot have come from, by the way it travelled
            own = P.piece(x_piece[j], tx[j] - max_trip, tx[j])
            legs = [l for l in legs if fits(l, j, own)] or legs
        can = [l for l in ph.legs.get(phase_x[j], ()) if l in legs]
        if len(can) > 1:                                              # several approaches move in this phase
            can = sorted(can, key=lambda l: -trips.get((x, l), 0))[:1]
        if len(legs) == 1 and len(reach.get(x, ())) > 1:
            can, said = legs, "its path"
            by_path += 1
        else:
            said = "signal" if len(can) == 1 else "assumed"
        o = can[0] if len(can) == 1 else (usual[x] if usual.get(x) in legs else sorted(legs, key=lambda l: -trips.get((x, l), 0))[0])
        mine = [n for n in waiting.get(o, ()) if n not in spoken and 0 < tx[j] - rows[n][2] <= max_trip] if len(can) == 1 else []
        if mine:                                                      # the latest of them: it is that vehicle, seen coming in
            n = mine[-1]
            spoken.add(n)
            rows[n] = (o, x, rows[n][2], tx[j], MATCHED, rows[n][5], ext.chain.iat[j], rows[n][7])
            continue
        rows.append((o, x, np.nan, tx[j], ENTRY_GUESSED, -1, ext.chain.iat[j], said))
    v = pd.DataFrame(rows, columns=["origin", "exit", "t_in", "t_out", "basis", "chain_in", "chain_out", "origin_from"])
    v = v[v.basis != "again"].reset_index(drop=True)

    # ---- each vehicle's own stretch of track: a chain can hold more than one vehicle, so not the whole chain ----
    kept = pd.concat([ent[~again][["chain", "time_s"]], ext[["chain", "time_s"]]]).sort_values(["chain", "time_s"])
    events = {c: g.to_numpy() for c, g in kept.groupby("chain").time_s}
    piece_in = dict(zip(zip(ent.chain, ent.time_s), ent.track_id))
    piece_out = dict(zip(zip(ext.chain, ext.time_s), ext.track_id))
    line_in = dict(zip(zip(ent.chain, ent.time_s), ent.gate.map({e["name"]: C.Gate(e) for e in mv["entries"]})))

    def before(c, t0):
        e = events.get(c, np.zeros(0))
        i = np.searchsorted(e, t0)
        return e[i - 1] if i > 0 else -np.inf

    def after(c, t0):
        e = events.get(c, np.zeros(0))
        i = np.searchsorted(e, t0, "right")
        return e[i] if i < len(e) else np.inf

    spans = []
    for r in v.itertuples():
        a_in = b_in = a_out = b_out = np.nan
        if r.chain_in >= 0:
            a_in = max(before(r.chain_in, r.t_in), P.first[piece_in[(r.chain_in, r.t_in)]], r.t_in - max_trip)
            g = line_in[(r.chain_in, r.t_in)]                         # not what the track did before it turned towards the gate
            i0, i1 = P.rows(r.chain_in, a_in, r.t_in)
            if i1 > i0:
                a_in = P.t[i0 + int(np.argmin(g.su(P.x[i0:i1], (P.y if g.cfg.get("point", "center") == "bottom" else P.yc)[i0:i1])[0]))]
            b_in = min(after(r.chain_in, r.t_in), P.last[piece_in[(r.chain_in, r.t_in)]], r.t_in + max_trip)
        if r.chain_out >= 0:
            b_out = min(after(r.chain_out, r.t_out), P.last[piece_out[(r.chain_out, r.t_out)]], r.t_out + 5.0)
            if r.chain_out == r.chain_in:
                b_in, b_out = b_out, np.nan
            else:
                a_out = max(before(r.chain_out, r.t_out), P.first[piece_out[(r.chain_out, r.t_out)]], r.t_out - max_trip)
                b_in = min(b_in, r.t_out)
        spans.append((a_in, b_in, a_out, b_out))
    v[["a_in", "b_in", "a_out", "b_out"]] = np.array(spans, float).reshape(-1, 4)
    v["movement"] = [turns.get(f"{o}>{x}", "") for o, x in zip(v.origin, v.exit)]
    v["time_s"] = v.t_in.fillna(v.t_out)
    v["cls"] = [cls.get(a if a >= 0 else b, "") for a, b in zip(v.chain_in, v.chain_out)]
    v = v.sort_values("time_s").reset_index(drop=True)
    if not quiet:
        print(f"{len(ent):,} entry-gate crossings, {len(ext):,} exit-gate crossings")
        print(f"  followed entry to exit {int((to_exit >= 0).sum()):,}, matched by timing {int((matched >= 0).sum()):,}, "
              f"exit predicted {int((v.basis == EXIT_GUESSED).sum()):,}, entry from the signal {int((v.basis == ENTRY_GUESSED).sum()):,}, "
              f"left out {int((v.basis == 'left out').sum()):,}")
        for key, sp in sorted(span.items()):
            print(f"  {key[0]} -> {key[1]}: {sp[0] + 1:.1f}-{sp[1] - 2:.1f} s, usually {sp[2]:.1f} s")
        if check:
            print(f"  path check: {int(again.sum() + left_to.sum()):,} crossings of a second entry gate by a vehicle already inside (not counted again), "
                  f"{refused['two places at once']:,} pairings refused because both tracks were in the picture at once, "
                  f"{refused['wrong way']:,} because the path does not fit the movement, {by_path:,} approaches settled by the path")
    return v, {"ent": ent[~again].reset_index(drop=True), "ext": ext, "phases": ph, "limit": limit, "again": int(again.sum() + left_to.sum()),
               "refused": refused, "by_path": by_path}


def own_rows(v, d):
    """Per vehicle of v: the row ranges of d that are its own stretch of track."""
    chain, t = d.chain.to_numpy(), d.time_s.to_numpy()
    out = []
    for r in v.itertuples():
        mine = []
        for c, a, b in ((r.chain_in, r.a_in, r.b_in), (r.chain_out, r.a_out, r.b_out)):
            if c >= 0 and a == a and b == b:
                lo, hi = np.searchsorted(chain, c), np.searchsorted(chain, c, "right")
                mine.append((lo + np.searchsorted(t[lo:hi], a), lo + np.searchsorted(t[lo:hi], b, "right")))
        out.append(mine)
    return out


def tables(v, cfg, t_from, t_to):
    mv = cfg["movements"]
    names = list(dict.fromkeys(mv["turns"].values()))
    c = v[(v.movement != "") & (v.time_s >= t_from) & (v.time_s < t_to)].copy()
    c["clock"], _ = C.clock_of(cfg, c.time_s)
    lo, hi = C.clock_of(cfg, [t_from, t_to - 1])[0]
    quarter, sliver = pd.Timedelta(minutes=15), pd.Timedelta(minutes=1)
    first, last = lo.floor("15min"), hi.floor("15min")
    if first + quarter - lo < sliver:                       # a video that starts seconds before a quarter-hour, or ends seconds
        first += quarter                                    # after one: that scrap of an interval is not a row
    if hi - last < sliver:
        last -= quarter
    c = c[(c.clock >= first) & (c.clock < last + quarter)]
    grid = pd.date_range(first, last, freq="15min")
    on = tracked(cfg, grid)                                 # with "hours" in the counters file only those were tracked
    c = c[c.clock.dt.floor("15min").isin(grid[on])]
    out = {"grid": grid, "on": on}                          # every 15 minutes from first to last, for the page; the tables have the tracked ones only
    for freq in ("15min", "h"):
        q = c.pivot_table(index=c.clock.dt.floor(freq), columns="movement", values="time_s", aggfunc="count", fill_value=0)
        full = pd.date_range(first.floor(freq), last.floor(freq), freq=freq)
        q = q.reindex(index=full, columns=names, fill_value=0).rename_axis("interval_start")
        out[freq] = q[full.isin(grid[on].floor(freq))].astype(int)
    return c, out, names


def picture(site, cfg, v, d, path):
    """Paths coloured by movement, one panel per approach."""
    mv = cfg["movements"]
    bg = cv2.cvtColor(cv2.imread(str(site.reference)), cv2.COLOR_BGR2RGB)
    h, w = bg.shape[:2]
    legs = [l for l in dict.fromkeys(k.split(">")[0] for k in mv["turns"])]
    fig, axes = plt.subplots(2, 2, figsize=(2 * w / 80, 2 * h / 80), dpi=160)
    rng = np.random.default_rng(0)
    v = v.reset_index(drop=True)
    X, Y = d.x.to_numpy(), d.gy.to_numpy()
    for ax, leg in zip(axes.ravel(), legs):
        ax.imshow(bg, alpha=0.75)
        mine = [k for k in mv["turns"] if k.startswith(leg + ">")]
        for n, key in enumerate(mine):
            col = C.COLORS[n % len(C.COLORS)]
            vv = v[v.movement == mv["turns"][key]]
            pick_ = vv if len(vv) <= 250 else vv.iloc[rng.choice(len(vv), 250, replace=False)]
            for mine in own_rows(pick_, d):                           # its own stretch of track, not everything on the chain
                for i0, i1 in mine:
                    ax.plot(X[i0:i1], Y[i0:i1], color=col, lw=0.5, alpha=0.25, solid_capstyle="round")
            ax.plot([], [], color=col, lw=2.5, label=f"{mv['turns'][key]}: {len(vv):,}")
        for spec, style in [(e, "-") for e in mv["entries"]] + [(x, (0, (3, 2))) for x in mv["exits"]]:
            ax.plot([spec["p1"][0], spec["p2"][0]], [spec["p1"][1], spec["p2"][1]], color="white", lw=1.4, ls=style)
        ax.legend(loc="lower left", fontsize=7, frameon=True, facecolor="white", edgecolor="none", labelcolor=INK,
                  title=f"from {mv.get('legs', {}).get(leg, leg)}", title_fontsize=7)
        ax.set_xlim(0, w), ax.set_ylim(h, 0), ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, 0.01, 0.01)
    fig.savefig(path)
    plt.close(fig)


def check_clips(site, cfg, v, d, extra, times, minutes=1.0):
    """One-minute clips: every vehicle boxed in its approach's colour and labelled with its movement."""
    mv = cfg["movements"]
    folder = site.out / "movement_check"
    folder.mkdir(exist_ok=True)
    t0 = pd.Timestamp(cfg["start_clock"])
    _, rate = C.clock_of(cfg, [0])
    motion = pd.read_csv(site.motion) if site.motion.exists() else None
    cap = cv2.VideoCapture(str(site.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    k = 2 if W <= 960 else 1
    legs = list(dict.fromkeys(key.split(">")[0] for key in mv["turns"]))
    bgr = {l: tuple(int(C.COLORS[n % 8][i:i + 2], 16) for i in (5, 3, 1)) for n, l in enumerate(legs)}
    v = v[v.movement != ""].reset_index(drop=True)
    whose = np.full(len(d), -1)                                       # row of d -> the vehicle it belongs to
    for n, mine in enumerate(own_rows(v, d)):
        for i0, i1 in mine:
            whose[i0:i1] = n
    label, colour = v.movement.to_numpy(), [bgr[o] for o in v.origin]
    guessed = v.basis.isin((EXIT_GUESSED, ENTRY_GUESSED)).to_numpy()
    names = list(dict.fromkeys(mv["turns"].values()))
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
        lines = [(cv2.perspectiveTransform(np.array([[s["p1"], s["p2"]]], np.float64), Hinv)[0] * k, kind)
                 for kind, group in (("in", mv["entries"]), ("out", mv["exits"])) for s in group]
        rows = d.assign(veh=whose)[(d.frame >= f0) & (d.frame < f0 + n) & (whose >= 0)]
        by_frame = {f: g for f, g in rows.groupby("frame")}
        counted = v[(v.movement != "") & (v.time_s >= v0) & (v.time_s < v0 + minutes * 60)].sort_values("time_s")
        runs = [r for r in extra["phases"].runs() if r[1] > v0 and r[0] < v0 + minutes * 60]
        path = folder / f"{clock:%H%M%S}.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (W * k, H * k))
        if not vw.isOpened():
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * k, H * k))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for f in range(f0, f0 + n):
            ok, frame = cap.read()
            if not ok:
                break
            if k != 1:
                frame = cv2.resize(frame, (W * k, H * k), interpolation=cv2.INTER_CUBIC)
            for (a, b), kind in lines:
                cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 255) if kind == "in" else (200, 200, 200), 2 if kind == "in" else 1, cv2.LINE_AA)
            for r in (by_frame[f].itertuples() if f in by_frame else ()):
                x1, y1, x2, y2 = (int(q * k) for q in (r.x1, r.y1, r.x2, r.y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour[r.veh], 1 if guessed[r.veh] else 2)
                cv2.putText(frame, label[r.veh], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, label[r.veh], (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            now = f / fps
            tally = counted[counted.time_s <= now].movement.value_counts()
            phase = next((r[2] for r in runs if r[0] <= now < r[1]), "")
            pad = 34 + 18 * ((len(names) + 1) // 2)
            frame[:pad, :300] = (0.3 * frame[:pad, :300] + 0.7 * 255).astype(np.uint8)
            cv2.putText(frame, f"{clock + pd.Timedelta(seconds=(f - f0) / fps * rate):%H:%M:%S}   signal: {phase or '-'}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
            for i, name in enumerate(names):
                cv2.putText(frame, f"{name}: {int(tally.get(name, 0))}", (8 + 146 * (i % 2), 40 + 18 * (i // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
            vw.write(frame)
        vw.release()
        made.append(path)
    cap.release()
    return made


def beside_counters(site, cfg, d, c, index):
    """The virtual counters next to the gates, for the counters that say which movements they count ("movements").
    Returns (15-minute table with a "<counter> | counter" and a "<counter> | gates" column, list of
    (movement, counter, vehicles) where a vehicle's own track was counted by a counter that does not count its
    movement), or None. The two methods share the tracks but not the reasoning, so where they part one of them is wrong."""
    gates = [C.Gate(k) for k in cfg.get("counters", [])]
    said = {g.name: list(g.cfg["movements"]) for g in gates if g.cfg.get("movements")}
    if not said:
        return None
    raw = {}
    for g in gates:
        ev, _ = C.count_gate(g, d, cfg)
        raw[g.name], _ = C.drop_duplicates(ev, d, g, cfg)
    kept = C.apply_rules(gates, raw, C.zone_rows(cfg, d))
    blind = C.not_in_view(site, cfg, gates, index)
    table = pd.DataFrame(index=index)
    own = pd.concat([c[["chain_in", "a_in", "b_in", "movement"]].set_axis(["chain", "a", "b", "movement"], axis=1),
                     c[["chain_out", "a_out", "b_out", "movement"]].set_axis(["chain", "a", "b", "movement"], axis=1)]).dropna()
    odd = []
    for name, ms in said.items():
        ev = kept[name]
        clock, _ = C.clock_of(cfg, ev.time_s)
        n = pd.Series(1, index=pd.DatetimeIndex(clock).floor("15min")).groupby(level=0).sum().reindex(index, fill_value=0).astype("Int64")
        g = c[c.movement.isin(ms)].groupby(c.clock.dt.floor("15min")).size().reindex(index, fill_value=0).astype("Int64")
        if name in blind:                                             # the camera had turned the line out of the picture
            n[blind[name]] = pd.NA
        table[f"{name} | counter"], table[f"{name} | gates"] = n, g
        m = ev[["chain", "time_s"]].merge(own, on="chain")
        m = m[(m.time_s >= m.a) & (m.time_s <= m.b) & ~m.movement.isin(ms)]
        odd += [(mvt, name, int(k)) for mvt, k in m.movement.value_counts().items()]
    return table.rename_axis("interval_start"), sorted(odd, key=lambda r: -r[2]), said


def compare(site, q15, cannot_see=()):
    """Side by side with somebody else's count of the same day, if the street has one."""
    if not site.refcount.exists():
        return None
    man = pd.read_csv(site.refcount, comment="#")
    day = q15.index[0].normalize()
    man.index = [day + pd.Timedelta(hours=int(s.split(":")[0]), minutes=int(s.split(":")[1])) for s in man.pop("interval_start").astype(str)]
    both = man.index.intersection(q15.index)
    cols = [c for c in q15.columns if c in man.columns]
    if not len(both) or not cols:
        return None
    a, b = man.loc[both, cols].sum(), q15.loc[both, cols].sum()
    out = pd.DataFrame({"reference": a, "counted": b, "difference": b - a})
    out["percent"] = (100 * (b - a) / a.where(a > 0)).round(0)
    out[""] = ["not visible from this camera" if m in cannot_see else "" for m in out.index]
    return out, both, man.loc[both, cols], q15.loc[both, cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Elton-Adelphia SB"')
    ap.add_argument("--from", dest="t_from", default=None, metavar="HH:MM", help="clock time to start at (default: start of the video)")
    ap.add_argument("--to", dest="t_to", default=None, metavar="HH:MM", help="clock time to stop at (default: end of the video)")
    ap.add_argument("--check", nargs="+", metavar="HH:MM", help="write a labelled one-minute clip from each of these clock times")
    ap.add_argument("--check-minutes", type=float, default=1.0)
    ap.add_argument("--tracks", default=None, help="read this tracks file instead of out/<street>/tracks_raw.csv")
    args = ap.parse_args()
    site = pick(args.site)
    cfg = json.loads(site.counters.read_text(encoding="utf-8"))
    C.use_tracks(site, cfg, args.tracks)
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
    t_from, t_to = video_s(args.t_from, 0.0), video_s(args.t_to, float(df.time_s.max()) + 1)
    df = df[(df.time_s >= t_from - 120) & (df.time_s < t_to + 120)].reset_index(drop=True)      # a margin, so vehicles at the edges are whole
    tr, veh = C.chains(df, cfg)
    df["chain"] = df.track_id.map(tr.set_index("track_id").chain).fillna(-1).astype(int)
    moving = veh.index[veh.travel >= cfg.get("min_travel_px", 40)]
    d = df[df.chain.isin(moving)].sort_values(["chain", "time_s"], kind="stable").reset_index(drop=True)

    v, extra = analyse(cfg, d, veh)
    c, tabs, names = tables(v, cfg, t_from, t_to)
    out = site.out
    c.assign(clock=c.clock.dt.strftime("%Y-%m-%d %H:%M:%S"), t_in=c.t_in.round(2), t_out=c.t_out.round(2))[
        ["movement", "clock", "origin", "exit", "basis", "origin_from", "cls", "t_in", "t_out", "chain_in", "chain_out"]].to_csv(out / "movement_events.csv", index=False)
    tabs["15min"].to_csv(out / "movement_15min.csv")
    tabs["h"].to_csv(out / "movement_hourly.csv")

    pd.set_option("display.width", 250)
    how = c.pivot_table(index="movement", columns="basis", values="time_s", aggfunc="count", fill_value=0).reindex(index=names, columns=BASIS, fill_value=0)
    how.insert(0, "vehicles", how.sum(axis=1))
    print("\n" + how.to_string())
    left = v[(v.basis == "left out") & (v.time_s >= t_from) & (v.time_s < t_to)]
    if len(left):
        print("\nnot counted: " + ", ".join([f"{n} seen coming in from {o} and never leaving" for o, n in left[left.origin != ""].origin.value_counts().items()]
                                              + [f"{n} seen leaving by {x} with no entry (that exit is counted at the entry gates)" for x, n in left[left.origin == ""].exit.value_counts().items()]))
    show = tabs["15min"].copy()
    show.index = show.index.strftime("%H:%M")
    show.loc["Total"] = show.sum()
    print("\n" + show.to_string())
    # a camera that turns during the day can carry a gate out of the picture; the movements through it are then not counts
    lines = [C.Gate(g) for part in ("entries", "evidence", "exits") for g in cfg["movements"].get(part, []) if "p1" in g]
    for k, g in enumerate(lines):
        g.name = f"{g.name} #{k}"                         # two exit lines may share a name
    for n, b in C.not_in_view(site, cfg, lines, tabs["15min"].index).items():
        when = tabs["15min"].index[b]
        print(f"\nWARNING: the gate \"{n.rsplit(' #', 1)[0]}\" was at the edge of the picture or outside it in {int(b.sum())} of the intervals "
              f"(first {when[0]:%H:%M}, last {when[-1]:%H:%M}). The movements that use it are not counted properly there.")
    side = beside_counters(site, cfg, d, c, tabs["15min"].index)
    if side:
        both = side[0]
        rows_ = []
        for name, ms in side[2].items():
            a, b = both[f"{name} | counter"], both[f"{name} | gates"]
            seen = a.notna()
            rows_.append((name, " + ".join(ms), int(a[seen].sum()), int(b[seen].sum()), "" if seen.all() else f"only the {int(seen.sum())} intervals the line was in the picture"))
        t = pd.DataFrame(rows_, columns=["counter", "movements", "counter count", "gates", ""]).set_index("counter")
        t.insert(3, "difference", t["gates"] - t["counter count"])
        t.insert(4, "percent", (100 * t["difference"] / t["counter count"].where(t["counter count"] > 0)).round(0))
        print("\nthe virtual counters next to the gates (the movements each counter says it counts):\n" + t.to_string())
        if side[1]:
            print("vehicles whose own track was counted by a counter that does not count their movement: "
                  + ", ".join(f"{k} {m} by \"{n}\"" for m, n, k in side[1][:8]) + (" ..." if len(side[1]) > 8 else ""))
        both.to_csv(out / "movement_vs_counters.csv")
    elif (out / "movement_vs_counters.csv").exists():
        (out / "movement_vs_counters.csv").unlink()
    cmp_ = compare(site, tabs["15min"], cfg["movements"].get("cannot_see", []))
    if cmp_:
        print(f"\nagainst the reference count ({site.refcount.name}), {cmp_[1][0]:%H:%M}-{cmp_[1][-1] + pd.Timedelta(minutes=15):%H:%M}:\n" + cmp_[0].to_string())

    if site.reference.exists():
        picture(site, cfg, c, d, out / "movements.png")
    if args.check:
        made = check_clips(site, cfg, c, d, extra, args.check, args.check_minutes)
        print(f"\n{len(made)} check clips -> {out / 'movement_check'}")
    grid = tabs["grid"]
    data = {"site": site.name, "start": grid[0].isoformat(), "cols": names, "rows": tabs["15min"].reindex(grid, fill_value=0).to_numpy().tolist(),
            "basis": BASIS, "how": {n: [int(q) for q in how.loc[n, BASIS]] for n in names},
            "by_basis": {b: c[c.basis == b].pivot_table(index=c.clock[c.basis == b].dt.floor("15min"), columns="movement", values="time_s", aggfunc="count", fill_value=0)
                         .reindex(index=grid, columns=names, fill_value=0).astype(int).to_numpy().tolist() for b in BASIS},
            "cannot_see": cfg["movements"].get("cannot_see", []), "legs": cfg["movements"].get("legs", {}),
            "counters": [{"name": n, "movements": ms, "rows": [None if pd.isna(q) else int(q) for q in side[0][f"{n} | counter"].reindex(grid, fill_value=0)]}
                         for n, ms in side[2].items()] if side else [],
            "disagree": [list(r) for r in side[1][:12]] if side else [],
            "checked": {"again": extra["again"], "refused": int(sum(extra["refused"].values())), "by_path": extra["by_path"]} if cfg["movements"].get("path_check", True) else None,
            "picture": "movements.png" if site.reference.exists() else None,
            "checks": sorted(p.name for p in (out / "movement_check").glob("*.mp4")) if (out / "movement_check").exists() else []}
    if not tabs["on"].all():                                # only some hours were tracked: [first, one past last] 15-minute interval of each
        data["tracked"] = stretches(tabs["on"])
    # somebody else's count is not ours to publish: it goes into a file of its own, which .gitignore keeps out of the repository
    ref_js = out / "movement_reference.js"
    if cmp_:
        full = pd.read_csv(site.refcount, comment="#")
        said = [l.lstrip("# ").strip() for l in site.refcount.read_text(encoding="utf-8").splitlines() if l.startswith("#")]
        ref = {"site": site.name, "source": " ".join(said), "start": [str(s) for s in full.interval_start], "cols": [k for k in full.columns if k != "interval_start"],
               "rows": full.drop(columns="interval_start").to_numpy().tolist()}
        ref_js.write_text("window.MOVEMENT_REFERENCE = " + json.dumps(ref, separators=(",", ":")) + ";", encoding="utf-8")
    elif ref_js.exists():
        ref_js.unlink()
    (out / "movement_data.js").write_text("window.MOVEMENT_DATA = " + json.dumps(data, separators=(",", ":")) + ";", encoding="utf-8")
    write_index()
    print(f"\noutputs in {out.resolve()}")


if __name__ == "__main__":
    main()
