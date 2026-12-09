# traffic-video-analytics

Vehicle counts, trajectories, saturation flow estimates and turning movement counts from fixed traffic-camera video, with browser tools to georeference the camera view and inspect the results.

The repository includes the code, the tools, and the results for two 12-hour recordings (640×480, 10 fps). The videos themselves are not included.

| Street | Recorded | Status |
|---|---|---|
| Aldrich Rd | 2025-04-22, 07:00–19:00 | Fully processed and georeferenced |
| Robertsville Rd NB | 2025-04-29, 07:00–19:00 | Fully processed and georeferenced; settings are a first draft (see below) |

## Read this before using the numbers

Nothing here has been checked against a manual count. Treat every figure as an estimate.

- **Counts on the far carriageway run low.** Vehicles there are small and partly hidden by the median barrier and by trucks on the near side.
- **"Truck" is over-reported.** The detector (YOLO11, COCO classes) labels many pickups and large SUVs as trucks.
- **Saturation flow is a platoon-based estimate, not an HCM field measurement.** The queue is mostly out of view, so queued vehicles are inferred from headways, and the answer moves by a few hundred veh/h/lane with the headway cutoff. Signal timing is not known.
- **Turning movement counts are about 20% low** on the legs where they can be cross-checked. Only about half of vehicles are followed from entry to exit; an "adjusted" table spreads the rest over known movements.
- **Map positions are rough.** Georeferencing assumes a flat road and an undistorted lens; the cameras have visible fisheye distortion. Mean control-point error is 2.1 m (Aldrich Rd) and 3.9 m (Robertsville Rd NB).

## How it works

A street ("site") is named after its video: `Aldrich Rd.mp4` → `Aldrich Rd`. Its settings sit next to the video and its results go in `out/<street>/`.

| Step | Script | What it does |
|---|---|---|
| 1 | `track.py` | Detects and tracks vehicles (YOLO11m + ByteTrack). Writes one row per vehicle per frame. |
| 2 | `stabilize.py` | Measures how the camera view drifts over the day and builds a vehicle-free reference image. |
| 3 | `georef_tool.py` | Opens `georef.html`: click matching points in the camera view and on a satellite map to map pixels to latitude/longitude. |
| 4 | `analyze.py` | Counts vehicles crossing count lines, labels each track with street and direction, exports trajectories. |
| 5 | `satflow.py` | Extracts stop-line crossing events for the saturation flow viewer. |
| 6 | `tmc.py` | Stitches broken tracks, assigns entry and exit legs, writes turning movement counts and a bus log with snapshots. |

## Setup

Python 3.12 and a CUDA GPU are recommended (12 hours of video took about 1.8 hours to track on an RTX 5060 Ti).

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics lap opencv-python numpy pandas matplotlib
```

Model weights (`yolo11m.pt`) download automatically on first run. [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) is AGPL-3.0 licensed.

## Processing a new street

Put `My Street.mp4` in the project folder, then:

```
python track.py "My Street"
python stabilize.py "My Street"
python georef_tool.py "My Street"     # mark control points, press Save
```

Create `My Street lines.json` (copy `Aldrich Rd lines.json`; set `start_clock` and draw the count lines in reference-image pixels), then:

```
python analyze.py "My Street"
```

### Tracking only picked hours

Tracking is the slow step (about two hours for a 12-hour video on an RTX 5060 Ti). To run it on chosen clock-time windows only:

```
python track.py "My Street" --hours 07:00-09:00 14:00-15:00 --clock "2025-04-22 07:00:01"
```

`--clock` is the clock time of the first video frame; it can be left out once `My Street lines.json` has `start_clock`. Times in the output stay relative to the whole video, so every later step works unchanged and simply shows nothing outside the picked windows. `track.py` refuses to replace an existing `tracks_raw.csv` unless you add `--overwrite`; use `--out` to write a windowed run to a separate file.

To report on a time window of a street that is already fully processed, without re-tracking, run `python period.py "My Street" 07:00-09:00 14:00-15:00`. It writes counts, turning movements, classification, buses and saturation flow for each window to `out/My Street/periods/`.

For saturation flow and turning movements, copy and edit `Aldrich Rd satflow.json` and `Aldrich Rd tmc.json` (`Robertsville Rd NB tmc.json` shows a zone with a sloped edge, for legs that overlap in the view), then run `satflow.py` and `tmc.py` with the street name. `analyze.py`, `satflow.py` and `tmc.py` take seconds to minutes and can be re-run after any settings change without re-tracking.

## Browser tools

Open these from the project folder. Each has a street selector.

| Page | Shows |
|---|---|
| `georef.html` | Camera view beside a satellite map for placing control points, with per-point error in metres. Run it through `georef_tool.py` so it can save. |
| `animate.html` | Vehicles moving over the satellite map by time of day, coloured by direction. |
| `tmc.html` | Turning movement diagram, hourly or 15-minute table, time slicer, vehicle classification shares, and a bus log with timestamps and snapshots. |
| `satflow.html` | Saturation flow per approach and lane, with adjustable settings and a chart of how sensitive the estimate is. |

The map pages load tiles and the Leaflet library from the internet.

## Results

Each street has the same files in `out/<street>/`; the names below are for Aldrich Rd.

| File | Contents |
|---|---|
| `counts_total.csv`, `counts_15min.csv`, `crossings.csv` | Count-line volumes by class |
| `Aldrich Rd tracks.csv` | One row per vehicle track: street, direction, class, times |
| `Aldrich Rd trajectories.csv.gz` | Every point of every moving track: pixels, latitude, longitude |
| `tracks_raw.csv.gz` | Raw tracker output; the scripts read this compressed copy directly |
| `tmc_hourly.csv`, `tmc_hourly_adjusted.csv`, `tmc_15min.csv`, `tmc_hourly_by_class.csv` | Turning movement counts |
| `buses.csv`, `buses/` | Every bus seen, with clock time, video offset and a snapshot |
| `camera_motion.csv`, `reference.jpg` | Camera drift and the reference view |

Count-line totals for the 12 hours:

| Street | Northbound | Southbound |
|---|---|---|
| Aldrich Rd | 18,454 | 14,388 |
| Robertsville Rd NB | 24,428 | 19,073 |

### Robertsville Rd NB: what is weaker here

The camera looks along the main road at a shallow angle, so the far side of the intersection is squeezed into a few pixels.

- **Southbound through and eastbound right turns cannot be separated reliably.** Vehicles from the north leg and from the west leg first appear at the right edge of the view only a few pixels apart. Signal timing suggests that roughly 4 in 10 of the vehicles counted as eastbound right turns arrived while southbound traffic was flowing, so some of them are probably southbound through vehicles. The two movements added together are sound.
- **Both count lines include traffic that turned in from the side street**, so they are higher than the main-road through volumes.
- **Southbound saturation flow is unreliable**: lanes are pooled and the line also catches traffic from the west leg. Northbound lanes 1 and 2 sit close together in the view and are partly mixed.
- **About 1,700 southbound and 2,200 northbound "U-turns"** are tracking artefacts, not real U-turns. The adjusted table treats them as lost vehicles.

## Licence

Copyright (C) 2026 ak4728

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License, version 3, as published by the Free Software Foundation. It is distributed without any warranty. See [LICENSE](LICENSE) for the full text.
