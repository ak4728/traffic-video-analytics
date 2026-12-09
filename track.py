"""Detect and track vehicles in a video; write one row per vehicle per frame.

    .venv\\Scripts\\python.exe track.py "Aldrich Rd"
    .venv\\Scripts\\python.exe track.py "Aldrich Rd" --start 600 --end 900 --out out\\clip.csv --save-video out\\clip.mp4

Output: out/<street>/tracks_raw.csv (frame, time_s, track_id, cls, conf, x1, y1, x2, y2).
Then run stabilize.py and analyze.py to turn it into counts and trajectories.
"""
import argparse
import csv
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

from sitepaths import pick

VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd" (optional when the folder has one video)')
    ap.add_argument("--out", default=None, help="output CSV (default out/<street>/tracks_raw.csv)")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.15, help="detector confidence floor (the tracker applies its own thresholds on top)")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--start", type=float, default=0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--device", default="0")
    ap.add_argument("--save-video", default=None, help="also write an annotated video (slow; use on short clips)")
    args = ap.parse_args()
    site = pick(args.site)
    args.video = str(site.video)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(args.start * fps)
    f1 = min(total, int(args.end * fps)) if args.end else total
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    out = Path(args.out) if args.out else site.raw
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    quantize = 32 if args.device == "cpu" else 16

    writer = None
    trails = defaultdict(lambda: deque(maxlen=40))
    if args.save_video:
        Path(args.save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    t0 = time.time()
    rows = 0
    with open(out, "w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["frame", "time_s", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])
        for frame_idx in range(f0, f1):
            ok, frame = cap.read()
            if not ok:
                print(f"\nvideo ended early at frame {frame_idx}")
                break
            res = model.track(frame, persist=True, tracker=args.tracker, classes=list(VEHICLE_CLASSES),
                              imgsz=args.imgsz, conf=args.conf, device=args.device, quantize=quantize, verbose=False)[0]
            boxes = res.boxes
            if boxes.id is not None:
                for tid, c, cf, (x1, y1, x2, y2) in zip(boxes.id.int().tolist(), boxes.cls.int().tolist(),
                                                        boxes.conf.tolist(), boxes.xyxy.tolist()):
                    cw.writerow([frame_idx, f"{frame_idx / fps:.1f}", tid, VEHICLE_CLASSES[c], f"{cf:.2f}",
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
            done = frame_idx - f0 + 1
            if done % 500 == 0:
                rate = done / (time.time() - t0)
                eta = (f1 - f0 - done) / rate / 60
                print(f"\r{done}/{f1 - f0} frames  {rate:.0f} fps  ETA {eta:.0f} min  rows {rows}", end="", flush=True)
                fh.flush()

    cap.release()
    if writer:
        writer.release()
    print(f"\ndone: {rows} rows -> {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
