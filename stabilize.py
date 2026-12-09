"""Estimate how the camera view drifts over the video.

The camera sags/rotates slowly over the day, so a pixel at 18:00 is not the same
piece of road as at 07:00. This samples the video every --step seconds, builds a
vehicle-free background (temporal median), and estimates the homography that maps
that moment's image coordinates onto the reference view (time --ref).

    .venv\\Scripts\\python.exe stabilize.py "Aldrich Rd"

Output: out/<street>/camera_motion.csv (time_s, 9 homography terms, inliers) and
out/<street>/reference.jpg (the vehicle-free reference view that count lines are drawn on).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from sitepaths import pick, write_index


def background(cap, fps, t, n=9, spacing=2.0):
    frames = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((t + i * spacing) * fps))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    return np.median(frames, axis=0).astype(np.uint8) if frames else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site", nargs="?", help='street / video name, e.g. "Aldrich Rd" (optional when the folder has one video)')
    ap.add_argument("--ref", type=float, default=0, help="reference time in seconds")
    ap.add_argument("--step", type=float, default=120)
    ap.add_argument("--rekey", type=int, default=150, help="switch keyframe when inliers fall below this")
    args = ap.parse_args()
    site = pick(args.site)
    args.video, args.out = str(site.video), site.motion

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    sift = cv2.SIFT_create(5000)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    mask = np.full((h, w), 255, np.uint8)
    mask[: int(h * 0.1), int(w * 0.25): int(w * 0.75)] = 0  # burned-in timestamp
    bf = cv2.BFMatcher()

    def feats(img):
        return sift.detectAndCompute(clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), mask)

    # long median (5 min) so vehicles queued at the signal don't end up in the reference view
    ref = background(cap, fps, args.ref, n=25, spacing=12.0)
    cv2.imwrite(str(out.parent / "reference.jpg"), ref)
    key_kp, key_des = feats(ref)
    H_key = np.eye(3)
    H_last = np.eye(3)

    times = np.arange(args.ref, dur - 20, args.step)
    with open(out, "w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["time_s"] + [f"h{i}{j}" for i in range(3) for j in range(3)] + ["inliers"])
        for n, t in enumerate(times):
            bg = background(cap, fps, t)
            kp, des = feats(bg)
            good = [a for a, b in bf.knnMatch(des, key_des, k=2) if a.distance < 0.75 * b.distance]
            inl = 0
            if len(good) >= 12:
                src = np.float32([kp[m.queryIdx].pt for m in good])
                dst = np.float32([key_kp[m.trainIdx].pt for m in good])
                Hs, m = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
                inl = int(m.sum()) if Hs is not None else 0
            if inl >= 30:
                H = H_key @ Hs
                H /= H[2, 2]
                H_last = H
                if inl < args.rekey:
                    key_kp, key_des, H_key = kp, des, H
            else:
                H = H_last  # unusable sample (e.g. view blocked): hold the last good estimate
            cw.writerow([f"{t:.0f}"] + [f"{v:.8g}" for v in H.ravel()] + [inl])
            if n % 20 == 0:
                print(f"\r{n}/{len(times)}  inliers {inl}", end="", flush=True)
    write_index()
    print(f"\ndone -> {out}")


if __name__ == "__main__":
    main()
