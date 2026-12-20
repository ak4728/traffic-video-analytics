// Saturation flow arithmetic, shared by satflow.html and the command line:
//     node satflow_calc.js "out/Aldrich Rd/satflow_data.js"     (prints a summary)
//
// Method (HCM field measurement, adapted to trajectory data):
//   1. Per lane, order the crossings at the measurement line by time.
//   2. A new discharge cycle starts at the first crossing after a gap of at least `redGap`
//      seconds (the red interval).
//   3. Within a cycle, vehicles are numbered 1..N in crossing order. The queued vehicles are
//        "stopped":  up to the last vehicle the tracker saw standing still before it crossed
//        "platoon":  up to the last vehicle before the first headway longer than `cutoff`
//      and never more than `maxPos` vehicles: positions beyond that are too likely to be
//      vehicles that arrived on green rather than discharged from the queue.
//   4. The first `skip` vehicles carry start-up reaction time and are dropped (HCM uses 4 per
//      lane). Headways of the remaining queued vehicles are saturation headways.
//   5. Saturation headway h = total time / number of those headways, pooled over cycles with at
//      least `minSat` usable headways. Saturation flow s = 3600 / h per lane.
//
// A crossing is a row [time_s, lateral position 0-1, lane, stopped earlier, from side street, class]; rows made from
// the vehicle paths (satflow.py --source vehicles) carry two more: movement (index into the data's "movements") and
// 1 if the vehicle was seen crossing, 0 if its path was filled in there. Settings: `lane` < 0 takes every lane (cycles
// are still found lane by lane); `excludeSide` leaves out side-street traffic; `movement` >= 0 keeps one movement only.
(function (root) {
  "use strict";

  function defaults(approach) {
    const pooled = approach.pooled, L = approach.n_lanes || 1;
    return { method: approach.queue_method || "platoon", redGap: pooled ? 12 : 15, skip: pooled ? 4 * L : 4,
             cutoff: pooled ? 4 / L + 0.5 : 4.0, maxPos: pooled ? 10 * L : 10, minSat: pooled ? 4 * L : 4, nLanes: L, excludeSide: true, lane: -1, movement: -1 };
  }

  // -> { cycles: [...], h, s, nHeadways, nCycles, byPos: [{pos, mean, n}], headways: [...], startupLost }
  function analyse(approach, p) {
    const laneIds = approach.pooled ? [0] : approach.lanes.map((_, i) => i).filter(i => p.lane < 0 || p.lane === i);
    const cycles = [];
    for (const lane of laneIds) {
      const ev = approach.events.filter(e => e[2] === lane && !(p.excludeSide && e[4]) && !(p.movement >= 0 && e[6] !== p.movement));
      let cur = null;
      for (let i = 0; i < ev.length; i++) {
        const gap = i ? ev[i][0] - ev[i - 1][0] : Infinity;
        if (gap >= p.redGap) { cur = { lane, t0: ev[i][0], gapBefore: gap, veh: [] }; cycles.push(cur); }
        cur.veh.push({ t: ev[i][0], h: cur.veh.length ? gap : null, stopped: !!ev[i][3], cls: ev[i][5], mov: ev[i][6], seen: ev[i][7] });
      }
    }
    let sumT = 0, nH = 0;
    const headways = [], pos = [];
    for (const c of cycles) {
      const v = c.veh;
      let last = 0;                                   // index of the last queued vehicle
      if (p.method === "stopped") { for (let i = 0; i < v.length; i++) if (v[i].stopped) last = i; }
      else { last = v.length - 1; for (let i = 1; i < v.length; i++) if (v[i].h > p.cutoff) { last = i - 1; break; } }
      if (p.maxPos > 0) last = Math.min(last, p.maxPos - 1);
      c.queued = last + 1;
      c.nSat = Math.max(0, c.queued - p.skip);
      c.used = c.nSat >= p.minSat && isFinite(c.gapBefore);
      c.hSat = c.nSat > 0 ? (v[last].t - v[p.skip - 1].t) / c.nSat : null;
      if (!c.used) continue;
      sumT += v[last].t - v[p.skip - 1].t; nH += c.nSat;
      for (let i = 1; i <= last; i++) {
        if (i >= p.skip) headways.push(v[i].h);
        (pos[i] = pos[i] || []).push(v[i].h);
      }
    }
    const h = nH ? sumT / nH : null, L = approach.pooled ? p.nLanes : 1;
    const byPos = [];
    for (let i = 1; i < pos.length && i < 30; i++) if (pos[i] && pos[i].length >= 5)
      byPos.push({ pos: i + 1, mean: pos[i].reduce((a, b) => a + b, 0) / pos[i].length, n: pos[i].length });
    // start-up lost time: extra time the first vehicles take beyond the saturation headway.
    // Vehicle 1's own headway (from green onset) is not observable here, so this is a lower bound.
    let lost = null;
    if (h) { lost = 0; for (const b of byPos) if (b.pos <= p.skip) lost += Math.max(0, b.mean - h); }
    return { cycles, h, hPerLane: h ? h * L : null, s: h ? 3600 / (h * L) : null, sTotal: h ? 3600 / h : null,
             nHeadways: nH, nCycles: cycles.filter(c => c.used).length, byPos, headways, startupLost: lost };
  }

  function byHour(approach, p, res) {
    const L = approach.pooled ? p.nLanes : 1, rows = new Map();
    for (const c of res.cycles) {
      if (!c.used) continue;
      const k = Math.floor(c.t0 / 3600), r = rows.get(k) || { hour: k, T: 0, n: 0, cycles: 0 };
      r.T += c.hSat * c.nSat; r.n += c.nSat; r.cycles++; rows.set(k, r);
    }
    return [...rows.values()].sort((a, b) => a.hour - b.hour).map(r => ({ ...r, h: r.T / r.n * L, s: 3600 / (r.T / r.n * L) }));
  }

  const api = { defaults, analyse, byHour };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SatFlow = api;

  if (typeof require !== "undefined" && require.main === module) {
    const fs = require("fs"), w = {};
    new Function("window", fs.readFileSync(process.argv[2], "utf8"))(w);
    // optional time window: node satflow_calc.js <file> 07:00 09:00
    const t0 = new Date(w.SATFLOW_DATA.start_clock.replace(" ", "T")), sec = v => { const [h, m] = v.split(":").map(Number);
      return (new Date(t0).setHours(h, m, 0, 0) - t0.getTime()) / 1000; };
    const from = process.argv[3] ? sec(process.argv[3]) : -Infinity, to = process.argv[4] ? sec(process.argv[4]) : Infinity;
    for (const a0 of w.SATFLOW_DATA.approaches) {
      const a = { ...a0, events: a0.events.filter(e => e[0] >= from && e[0] < to) };
      console.log("\n" + a.name);
      const lanes = a.pooled ? [-1] : a.lanes.map((_, i) => i).concat(a.lanes.length > 1 ? [-1] : []);
      for (const lane of lanes) for (const method of ["stopped", "platoon"]) {
        const p = { ...defaults(a), lane, method }, r = analyse(a, p);
        console.log(`  ${(lane < 0 ? "all lanes" : a.lanes[lane]).padEnd(24)} ${method.padEnd(8)} ` + (r.h
          ? `s = ${Math.round(r.s)} veh/h/ln   h = ${r.hPerLane.toFixed(2)} s   (${r.nCycles} cycles, ${r.nHeadways} headways)`
          : "not enough queued cycles"));
      }
    }
  }
})(typeof window !== "undefined" ? window : globalThis);
