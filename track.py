"""Detect and track vehicles in a video; write one row per vehicle per frame.

    .venv\\Scripts\\python.exe track.py "Aldrich Rd"
    .venv\\Scripts\\python.exe track.py "Aldrich Rd" --hours 07:00-09:00 14:00-15:00
    .venv\\Scripts\\python.exe track.py "Aldrich Rd" --start 600 --end 900 --out out\\clip.csv --save-video out\\clip.mp4
    .venv\\Scripts\\python.exe track.py "Elton-Adelphia SB" --detect-only --conf 0.1      (then link.py)

--hours runs the detector only on the picked clock-time windows instead of the whole
video, which takes proportionally less time. The video's start time comes from --clock,
or from "<street> lines.json" if that exists. Frame numbers and times in the output stay
relative to the whole video, so the later steps work unchanged.

Output: out/<street>/tracks_raw.csv (frame, time_s, track_id, cls, conf, x1, y1, x2, y2).
Then run stabilize.py and analyze.py to turn it into counts and trajectories.

--detect-only skips the tracker and saves every box the detector finds to
out/<street>/detections_raw.csv (the same columns without track_id). link.py then joins
those boxes into tracks_raw.csv. Use this where vehicles cross the view fast: the built-in
tracker (ByteTrack) needs a vehicle's box to overlap itself from one frame to the next, and
at 10 frames a second a vehicle at speed moves too far for that, so it is never tracked.
"""
import argparse
import csv
import json
import re
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

from sitepaths import pick

VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def clock_windows(texts, clock, fps, total):
    """["07:00-09:00", ...] -> sorted [(first_frame, end_frame)], given the clock time of frame 0."""
    h0, m0, s0 = (int(v) for v in clock.split()[-1].split(":"))
    video_start = h0 * 3600 + m0 * 60 + s0                       # seconds after midnight
    out = []
    for text in texts:
        m = re.fullmatch(r"(\d{1,2}):?(\d{2})-(\d{1,2}):?(\d{2})", text.strip())
        if not m:
            raise SystemExit(f'cannot read window "{text}" - write it like 07:00-09:00')
        a = int(m[1]) * 3600 + int(m[2]) * 60 - video_start
        b = int(m[3]) * 3600 + int(m[4]) * 60 - video_start
        fa, fb = max(0, int(a * fps)), min(total, int(b * fps))
        if fb <= fa:
            raise SystemExit(f'window "{text}" is outside the video (it starts at {clock.split()[-1]} and runs {total / fps / 3600:.1f} h)')
        out.append((fa, fb))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd" (optional when the folder has one video)')
    ap.add_argument("--hours", nargs="+", metavar="HH:MM-HH:MM", help="only track these clock-time windows, e.g. 07:00-09:00 14:00-15:00")
    ap.add_argument("--clock", help='clock time of the first video frame, e.g. "2025-04-22 07:00:01" (default: start_clock in "<street> lines.json")')
    ap.add_argument("--out", default=None, help="output CSV (default out/<street>/tracks_raw.csv)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.15, help="detector confidence floor (the tracker applies its own thresholds on top)")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--agnostic-nms", action="store_true",
                    help="keep one box per vehicle even when the detector labels it twice (e.g. car and truck); "
                         "stops such a vehicle from being tracked, and counted, as two")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds into the video (ignored with --hours)")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds into the video (ignored with --hours)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--save-video", default=None, help="also write an annotated video (slow; use on short clips)")
    ap.add_argument("--detect-only", action="store_true",
                    help="save all detections without tracking (out/<street>/detections_raw.csv); link.py then builds the tracks")
    ap.add_argument("--batch", type=int, default=8, help="frames per detector call with --detect-only")
    args = ap.parse_args()
    site = pick(args.site)

    cap = cv2.VideoCapture(str(site.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {site.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    tfmt = "{:.1f}" if abs(10 / fps - round(10 / fps)) < 1e-9 else "{:.3f}"   # one decimal is exact at 10 frames a second; other rates need more
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if args.hours:
        clock = args.clock or (json.loads(site.lines.read_text())["start_clock"] if site.lines.exists() else None)
        if not clock:
            raise SystemExit('--hours needs the video start time: add --clock "YYYY-MM-DD HH:MM:SS"')
        windows = clock_windows(args.hours, clock, fps, total)
    else:
        windows = [(int(args.start * fps), min(total, int(args.end * fps)) if args.end else total)]
    n_total = sum(b - a for a, b in windows)

    out = Path(args.out) if args.out else site.out / ("detections_raw.csv" if args.detect_only else "tracks_raw.csv")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists - add --overwrite to replace it, or --out to write somewhere else")
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    quantize = 32 if args.device == "cpu" else 16

    writer = None
    trails = defaultdict(lambda: deque(maxlen=40))
    if args.save_video:
        Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    t0 = time.time()
    rows = done = max_id = 0
    with open(out, "w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["frame", "time_s"] + ([] if args.detect_only else ["track_id"]) + ["cls", "conf", "x1", "y1", "x2", "y2"])
        for f0, f1 in windows if not args.detect_only else []:
            # every window starts with a clean tracker; ids carry on from the last window so they never repeat
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            for trk in getattr(getattr(model, "predictor", None), "trackers", None) or []:
                trk.reset()
            id_offset = max_id
            for frame_idx in range(f0, f1):
                ok, frame = cap.read()
                if not ok:
                    print(f"\nvideo ended early at frame {frame_idx}")
                    break
                res = model.track(frame, persist=True, tracker=args.tracker, classes=list(VEHICLE_CLASSES),
                                  imgsz=args.imgsz, conf=args.conf, device=args.device, quantize=quantize,
                                  agnostic_nms=args.agnostic_nms, verbose=False)[0]
                boxes = res.boxes
                if boxes.id is not None:
                    for tid, c, cf, (x1, y1, x2, y2) in zip(boxes.id.int().tolist(), boxes.cls.int().tolist(),
                                                            boxes.conf.tolist(), boxes.xyxy.tolist()):
                        tid += id_offset
                        max_id = max(max_id, tid)
                        cw.writerow([frame_idx, tfmt.format(frame_idx / fps), tid, VEHICLE_CLASSES[c], f"{cf:.2f}",
                                     f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])
                        rows += 1
                        if writer:
                            trails[tid].append((int((x1 + x2) / 2), int(y2)))
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 1)
                            cv2.putText(frame, f"{tid} {VEHICLE_CLASSES[c]}", (int(x1), int(y1) - 3),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
                            pts = trails[tid]
                            for a, b in zip(pts, list(pts)[1:]):
                                cv2.line(frame, a, b, (0, 140, 255), 1, cv2.LINE_AA)
                if writer:
                    writer.write(frame)
                done += 1
                if done % 500 == 0:
                    rate = done / (time.time() - t0)
                    eta = (n_total - done) / rate / 60
                    print(f"\r{done}/{n_total} frames  {rate:.0f} fps  ETA {eta:.0f} min  rows {rows}", end="", flush=True)
                    fh.flush()

        for f0, f1 in windows if args.detect_only else []:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            frame_idx = f0
            while frame_idx < f1:
                frames = []
                while len(frames) < args.batch and frame_idx + len(frames) < f1:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames.append(frame)
                if not frames:
                    print(f"\nvideo ended early at frame {frame_idx}")
                    break
                results = model.predict(frames, classes=list(VEHICLE_CLASSES), imgsz=args.imgsz, conf=args.conf, device=args.device,
                                        quantize=quantize, agnostic_nms=args.agnostic_nms, verbose=False)
                for k, res in enumerate(results):
                    boxes = res.boxes
                    for c, cf, (x1, y1, x2, y2) in zip(boxes.cls.int().tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                        cw.writerow([frame_idx + k, tfmt.format((frame_idx + k) / fps), VEHICLE_CLASSES[c], f"{cf:.2f}",
                                     f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])
                        rows += 1
                        if writer:
                            cv2.rectangle(frames[k], (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 1)
                    if writer:
                        writer.write(frames[k])
                frame_idx += len(frames)
                if (done + len(frames)) // 500 > done // 500:
                    rate = (done + len(frames)) / (time.time() - t0)
                    print(f"\r{done + len(frames)}/{n_total} frames  {rate:.0f} fps  ETA {(n_total - done - len(frames)) / rate / 60:.0f} min  rows {rows}", end="", flush=True)
                    fh.flush()
                done += len(frames)

    cap.release()
    if writer:
        writer.release()
    print(f"\ndone: {rows} rows -> {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
