"""Analyse picked time windows, e.g. the AM peak or a single hour.

    .venv\\Scripts\\python.exe period.py "Aldrich Rd" 07:00-09:00
    .venv\\Scripts\\python.exe period.py "Aldrich Rd" 07:00-09:00 14:00-15:00 16:30-18:00

For each window this reports count-line volumes, the peak hour and peak hour factor,
turning movements (raw and adjusted), vehicle classification, the buses seen, and the
saturation flow estimate using only that window. It works from the files the other
scripts already wrote, so it takes a second and needs no re-tracking.

Reads   out/<street>/crossings.csv      (analyze.py)
        out/<street>/tmc_vehicles.csv   (tmc.py)
        out/<street>/buses.csv          (tmc.py)
        out/<street>/satflow_data.js    (satflow.py; needs Node.js for this part)
Writes  out/<street>/periods/<HHMM-HHMM>/summary.txt, counts_15min.csv, tmc.csv,
        classification.csv, buses.csv
"""
import argparse
import re
import shutil
import subprocess

import numpy as np
import pandas as pd

from sitepaths import ROOT, pick

TURNS = ("L", "T", "R")


def parse_window(text, day):
    m = re.fullmatch(r"(\d{1,2}):?(\d{2})\s*-\s*(\d{1,2}):?(\d{2})", text.strip())
    if not m:
        raise SystemExit(f'cannot read window "{text}" - write it like 07:00-09:00')
    a = day + pd.Timedelta(hours=int(m[1]), minutes=int(m[2]))
    b = day + pd.Timedelta(hours=int(m[3]), minutes=int(m[4]))
    if b <= a:
        raise SystemExit(f'window "{text}" ends before it starts')
    return a, b


def peak_hour(quarters):
    """Busiest 60 minutes in a 15-minute series -> (start, volume, PHF), or None if under an hour."""
    if len(quarters) < 4:
        return None
    roll = quarters.rolling(4).sum().dropna()
    end = roll.idxmax()
    hour = quarters.loc[end - pd.Timedelta(minutes=45):end]
    return hour.index[0], int(hour.sum()), (hour.sum() / (4 * hour.max()) if hour.max() else np.nan)


def table(df):
    return df.to_string() if len(df) else "  (none)"


def analyse(site, a, b, out):
    L = [f"{site.name}   {a:%Y-%m-%d}   {a:%H:%M} to {b:%H:%M}   ({(b - a).total_seconds() / 3600:g} h)", ""]
    quarters = pd.date_range(a.floor("15min"), b - pd.Timedelta(seconds=1), freq="15min")
    hours = (b - a).total_seconds() / 3600

    # ---- count lines ----
    path = site.out / "crossings.csv"
    if path.exists():
        cr = pd.read_csv(path, parse_dates=["clock"])
        cr = cr[(cr.clock >= a) & (cr.clock < b)]
        by_cls = cr.pivot_table(index="line", columns="cls", values="track_id", aggfunc="count", fill_value=0)
        by_cls["total"] = by_cls.sum(axis=1)
        by_cls["per hour"] = (by_cls.total / hours).round().astype(int)
        heavy = by_cls.reindex(columns=["truck", "bus"], fill_value=0).sum(axis=1)
        by_cls["heavy %"] = (100 * heavy / by_cls.total.replace(0, np.nan)).round(1)
        L += ["COUNT LINES (vehicles crossing each line)", table(by_cls), ""]
        q = cr.pivot_table(index=cr.clock.dt.floor("15min"), columns="line", values="track_id", aggfunc="count", fill_value=0)
        q = q.reindex(quarters, fill_value=0).rename_axis("interval_start")
        q.to_csv(out / "counts_15min.csv")
        for line in q:
            pk = peak_hour(q[line])
            if pk:
                L.append(f"  peak hour, {line}: {pk[0]:%H:%M}-{pk[0] + pd.Timedelta(hours=1):%H:%M}, {pk[1]:,} vehicles, PHF {pk[2]:.2f}")
        L.append("")
    else:
        L += ["COUNT LINES: no crossings.csv - run analyze.py first", ""]

    # ---- turning movements ----
    path = site.out / "tmc_vehicles.csv"
    if path.exists():
        v = pd.read_csv(path, parse_dates=["clock"])
        v = v[(v.clock >= a) & (v.clock < b)]
        rows = []
        for ap in ("NB", "SB", "EB", "WB"):
            g = v[v.approach == ap]
            raw = {t: int((g.movement == f"{ap} {t}").sum()) for t in TURNS}
            seen, entered = sum(raw.values()), len(g)
            f = entered / seen if seen else 0          # lost and impossible (U) vehicles shared over L/T/R
            rows.append({"approach": ap, **{f"{t} raw": raw[t] for t in TURNS}, "lost": entered - seen,
                         **{f"{t} adj": round(raw[t] * f) for t in TURNS}, "entered": entered})
        tmc = pd.DataFrame(rows).set_index("approach")
        tmc.loc["Total"] = tmc.sum()
        tmc.to_csv(out / "tmc.csv")
        L += ['TURNING MOVEMENTS (raw = followed entry to exit; adj = lost vehicles shared over that approach\'s turns)', table(tmc)]
        pk = peak_hour(v.groupby(v.clock.dt.floor("15min")).size().reindex(quarters, fill_value=0))
        if pk:
            L.append(f"  peak hour, all approaches: {pk[0]:%H:%M}-{pk[0] + pd.Timedelta(hours=1):%H:%M}, {pk[1]:,} vehicles entering, PHF {pk[2]:.2f}")
        cls = v.pivot_table(index="approach", columns="cls", values="clock", aggfunc="count", fill_value=0)
        cls.loc["All"] = cls.sum()
        share = (100 * cls.div(cls.sum(axis=1), axis=0)).round(1)
        share["heavy % (truck+bus)"] = share.reindex(columns=["truck", "bus"], fill_value=0).sum(axis=1).round(1)
        share.insert(0, "vehicles", cls.sum(axis=1))
        share.to_csv(out / "classification.csv")
        L += ["", "CLASSIFICATION, % of vehicles entering on each approach (truck share reads high: pickups and SUVs)", table(share), ""]
    else:
        L += ["TURNING MOVEMENTS: no tmc_vehicles.csv - run tmc.py first", ""]

    # ---- buses ----
    path = site.out / "buses.csv"
    if path.exists():
        bus = pd.read_csv(path)
        t = pd.to_datetime(a.strftime("%Y-%m-%d ") + bus.first_seen_clock)
        bus = bus[(t >= a) & (t < b)]
        bus.to_csv(out / "buses.csv", index=False)
        L += [f"BUSES: {len(bus)} seen (snapshots in out/{site.name}/buses/, list in this folder's buses.csv)"]
        if len(bus):
            L.append(table(bus[["first_seen_clock", "last_seen_clock", "from_leg", "to_leg", "movement", "image"]].head(40).set_index("first_seen_clock")))
            if len(bus) > 40:
                L.append(f"  ... and {len(bus) - 40} more in buses.csv")
        L.append("")

    # ---- saturation flow ----
    data = site.out / "satflow_data.js"
    if data.exists() and shutil.which("node"):
        r = subprocess.run(["node", str(ROOT / "satflow_calc.js"), str(data), f"{a:%H:%M}", f"{b:%H:%M}"], capture_output=True, text=True)
        keep = [ln for ln in r.stdout.splitlines() if "stopped" not in ln]
        L += ["SATURATION FLOW (platoon estimate from this window only; sensitive to settings, see satflow.html)"] + keep + [""]
    elif data.exists():
        L += ["SATURATION FLOW: skipped - Node.js not found", ""]

    text = "\n".join(L)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", help='street / video name, e.g. "Aldrich Rd"')
    ap.add_argument("windows", nargs="+", help="one or more windows like 07:00-09:00")
    args = ap.parse_args()
    site = pick(args.site)
    import json
    day = pd.Timestamp(json.loads(site.lines.read_text())["start_clock"]).normalize()
    pd.set_option("display.width", 200)
    for w in args.windows:
        a, b = parse_window(w, day)
        out = site.out / "periods" / f"{a:%H%M}-{b:%H%M}"
        out.mkdir(parents=True, exist_ok=True)
        print(analyse(site, a, b, out))
        print(f"-> {out}\n" + "=" * 100)


if __name__ == "__main__":
    main()
