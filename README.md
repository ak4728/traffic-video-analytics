# traffic-video-analytics

Vehicle counts, trajectories, saturation flow estimates and turning movement counts from fixed traffic-camera video, with browser tools to georeference the camera view and inspect the results.

The repository includes the code, the tools, and the results for six 12-hour recordings (640×480, 10 fps). On the three newest only the two peak periods were tracked. Two one-hour clips from a 511NJ traffic camera (768×432, heavily compressed) were run as a test of low-quality footage. The videos themselves are not included.

| Street | Recorded | Status |
|---|---|---|
| Aldrich Rd | 2025-04-22, 07:00–19:00 | Fully processed and georeferenced. Tracked a second time with `link.py` for virtual counters (whole day) and turning movements from entry and exit gates (07:00–09:00); not compared with another count |
| Robertsville Rd NB | 2025-04-29, 07:00–19:00 | Fully processed and georeferenced; settings are a first draft (see below). Tracked a second time with `link.py` for virtual counters (whole day) and turning movements from entry and exit gates (07:00–09:00); not compared with another count |
| Elton-Adelphia SB | 2025-04-24, 07:00–19:00 | Not georeferenced. Counts from virtual counters for the whole day, and turning movements from entry and exit gates for 07:00–09:00, checked against a data collection company's count for one hour (see below) |
| Schanck Rd 2 | 2025-04-22, 07:00–19:00 | Only 07:00–09:00 and 16:00–18:00 tracked. Virtual counters, turning movements from entry and exit gates, saturation flow, roughly georeferenced; not compared with another count |
| Georgia Tavern Rd | 2025-04-22, 07:00–19:00 | Only 07:00–09:00 and 16:00–18:00 tracked. Virtual counters, turning movements from entry and exit gates, saturation flow, georeferenced; not compared with another count |
| Salem Hill Rd | 2025-04-22, 07:00–19:00 | Only 07:00–09:00 and 16:00–18:00 tracked. Virtual counters, turning movements from entry and exit gates, saturation flow, georeferenced; not compared with another count |
| 511NJ Elton-Adelphia AM and PM | date not known (the clock is set to 2026-12-18), 07:45–08:45 and 16:45–17:45 | A test of low-quality footage from a 511NJ camera at US 9 and Elton-Adelphia Rd. Everything runs; the daylight hour is usable for the near half of the picture, the hour after dark is not (see below). Georeferenced; not compared with another count |

## Read this before using the numbers

Only Elton-Adelphia SB has been compared with another count, a data collection company's, and only for one hour (see below). Treat every figure as an estimate.

- **Counts on the far carriageway run low.** Vehicles there are small and partly hidden by the median barrier and by trucks on the near side. On Elton-Adelphia SB a second cause was found: the built-in tracker (ByteTrack) never starts a track for a vehicle that moves about half its own length between frames, which at 10 fps is ordinary highway speed, and it missed about 30% of the far-side vehicles in a 10-minute test. That street was processed with `link.py` instead. Aldrich Rd and Robertsville Rd NB have since been tracked a second time with `link.py`, and the built-in tracker had indeed missed many far-side vehicles there: in the same 55 minutes it followed 872 vehicles into the intersection on the far side at Robertsville Rd where the `link.py` tracks have 1,532, and 761 southbound against 1,008 at Aldrich Rd. **The count lines, `trajectories.csv.gz` and `tmc.py` zone tables of those two streets still come from the built-in tracker and are that much too low on the far side.** Their virtual counters, entry/exit-gate movements, vehicle paths (`vehicles.py`), saturation flow, time-space diagrams and map animation use the `link.py` tracks (`tracks_linked.csv.gz`).
- **A camera that turns during the day takes some of the picture away.** The Aldrich Rd camera pans slowly; by 16:45 the east leg is at the edge of the frame and then outside it. `counter.py` works out from `camera_motion.csv` when a counter's line is no longer in the picture and leaves those intervals blank instead of reporting the few vehicles it still caught (`counter_not_in_view.csv` lists them). `movements.py` prints a warning for a gate that has left the picture.
- **"Truck" is over-reported.** The detector (YOLO11, COCO classes) labels many pickups and large SUVs as trucks.
- **Saturation flow is a platoon-based estimate, not an HCM field measurement.** The queue is mostly out of view, so queued vehicles are inferred from headways, and the answer moves by a few hundred veh/h/lane with the headway cutoff. Signal timing is not known.
- **The `tmc.py` turning movement counts are about 20% low** on the legs where they can be cross-checked. Only about half of vehicles are followed from entry to exit; an "adjusted" table spreads the rest over known movements.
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

Two further scripts are for streets where only counts are wanted, or where vehicles cross the view fast:

| Script | What it does |
|---|---|
| `link.py` | An alternative to the tracker inside `track.py`. `track.py --detect-only` saves every detection; `link.py` joins them into tracks by how far each box moved, which keeps fast vehicles. Takes about two minutes for 12 hours and can be re-run without running the detector again. |
| `counter.py` | Virtual counters: short lines across the lanes that count what passes, like loop detectors. They do not need a vehicle to be followed through the whole view. |
| `movements.py` | Turning movements without georeferencing: every vehicle is caught at an entry gate and at an exit gate, and vehicles lost in between are matched by travel time or settled by the signal phase. |
| `vehicles.py` | One record and one whole path per vehicle, built on the vehicles `movements.py` counted: the stretches the tracker lost are filled in along the movement's usual path and marked, and a vehicle counted twice is flagged and counted once. The movement counts, saturation flow, time-space diagram and map read it. Run it after `movements.py`: `python vehicles.py "My Street"` (under a minute). |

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

Then tell the later steps which hours were tracked, in `My Street lines.json` and `My Street counters.json`: `"hours": ["07:00-09:00", "16:00-18:00"]`. Nothing is reported outside them, and the pages show the gap as "not tracked" instead of as zero vehicles. Where a video does not keep time with its own clock (12 hours of clock in a little more or less than 12 hours of video), add `"clock_check": {"video_s": 43225.1, "clock": "2025-04-22 19:00:00"}`, the clock read off the picture near the end, and times are stretched to fit.

To report on a time window of a street that is already fully processed, without re-tracking, run `python period.py "My Street" 07:00-09:00 14:00-15:00`. It writes counts, turning movements, classification, buses and saturation flow for each window to `out/My Street/periods/`.

For saturation flow and turning movements, copy and edit `Aldrich Rd satflow.json` and `Aldrich Rd tmc.json` (`Robertsville Rd NB tmc.json` shows a zone with a sloped edge, for legs that overlap in the view), then run `satflow.py` and `tmc.py` with the street name. `analyze.py`, `satflow.py` and `tmc.py` take seconds to minutes and can be re-run after any settings change without re-tracking.

A few settings for views where the defaults do not work (`Schanck Rd 2`, `Georgia Tavern Rd` and `Salem Hill Rd` use all of them):

- `My Street tmc.json` can be just `{"source": "gates", "note": "..."}`. `tmc.py` then takes the turning movements from `movements.py` (entry and exit gates) and not from its own zones, and `tmc.html` shows them with the note. Use it where zones cannot separate the legs.
- A count line in `lines.json` and an approach in `satflow.json` take `"point": "bottom"`: the bottom of the box (where the wheels are) is used, not its centre. A low camera needs this, because the centre of a tall vehicle lies over the next lane.
- `georef.json` takes `"lens": {"center": [x, y], "f": .., "k1": ..}` for a wide lens that bends straight lines (pixels are straightened before they are put on the map), and `"max_range_m"` for how far from the control points a position is still shown in the animation (150 if left out; less for a low camera, whose far field lands metres off).
- `lines.json` takes `"northbound_bearing": 336`, the compass bearing that northbound traffic really drives on, for a road that does not run north–south. A vehicle that crosses no count line gets its direction (its colour in the animation) from the bearing of its own movement measured against this. Without it, side-street traffic at a skewed intersection is split between two directions.

## Counts only: virtual counters

```
python track.py "My Street" --detect-only --conf 0.1
python link.py "My Street"
python stabilize.py "My Street"
python counter.py "My Street" --check 08:00 16:00
```

A street that already has a `tracks_raw.csv` from the built-in tracker, which the other scripts were run on, can keep it: write the `link.py` tracks to a second file and name it in the counters file.

```
python link.py "My Street" --out "out/My Street/tracks_linked.csv"       # and "tracks": "tracks_linked.csv" in My Street counters.json
```

Create `My Street counters.json` first (copy `Elton-Adelphia SB counters.json`). Each counter is a line in reference-image pixels with the direction to count. A counter copes with broken tracks in three ways: pieces of one vehicle are joined first; a vehicle that disappears before the line and is back after it is still counted ("bridged"); and a track that ends just before the line is paired with one that starts just after it in the same lane ("paired"). A vehicle the detector boxes twice is counted once.

Where two movements share the road at the line, a counter can look at what the same vehicle did elsewhere:

- `"point": "bottom"` uses the bottom of the box (where the wheels are) instead of its centre, which separates lanes better.
- `skip_if_came_from` / `only_if_came_from` / `skip_if_goes_on_to` / `only_if_goes_on_to` name another counter and a number of seconds, for example "crossed the through lanes, but came out of the side street less than 8 seconds earlier": a left turn, not through traffic.
- `skip_if_seen_in` / `only_if_seen_in` name a zone (a polygon), for example "was standing in the side-street queue".
- `min_length_px` / `max_length_px` tell a near road from a far one by the size of the box.
- `"report": false` makes a counter a helper for the rules only.
- `"after_a_turn": true` is for a line that vehicles reach coming out of a tight turn, so that a moment earlier they were driving the other way (a right turn seen from behind). Without it such a vehicle is taken for a box that wobbled over the line.
- `"pair": false` and `"max_gap_s": 1.5` are for a short line in the middle of an intersection, where tracks of other movements end and begin all around it: no pairing of loose track ends at this line, and a crossing made while the vehicle was out of sight for longer than that is not counted.
- `"edge_px": 12` lets a line sit closer to the edge of the picture than the usual 25 pixels before its counts are blanked as "not in view".

`--check HH:MM` is how to verify a counter. For one minute from each given time it writes to `out/My Street/counter_check/` a video clip with the counters drawn in, counted vehicles lighting up and running totals, and one strip picture per counter showing what a one-pixel slit along the line saw, with a tick over every counted vehicle. `counter.py` takes under a minute for 12 hours, so lines can be moved and re-checked quickly.

### Turning movements from entry and exit gates

```
python movements.py "My Street" --from 07:00 --to 09:00 --check 08:00 --check-minutes 2.5
```

A counter says how many vehicles passed one line. `movements.py` says where each vehicle came from and where it went, using the same tracks and the `"movements"` part of the counters file. Entry gates are lines every vehicle crosses on its way into the intersection, exit gates are lines it crosses on its way out, and a `turns` list names the pairs that exist (`"W>N": "EBL"`). The tracker rarely follows a vehicle all the way, so a movement is settled in one of four ways, and the output says which:

- **seen**: one track crossed an entry gate and then an exit gate.
- **matched**: the track was lost after the entry gate, and an untracked vehicle left by an exit gate just when this one would have got there. The travel times come from the vehicles that were seen all the way.
- **exit predicted**: it came in and was never seen at an exit. It is taken to have left by the exit marked `hard_to_see`, because it would have been seen at any other.
- **entry from signal**: it was only seen leaving. Its approach is the one the signal was serving at that moment.

The signal is worked out from the vehicles themselves: approaches that move together are listed under `phases`, and at any second the phase is the one whose known vehicles are in the intersection. This is also how one entry gate can serve two approaches whose paths lie on top of each other in the picture. It needs a signal that serves the approach groups one after another; where two groups move at once the phase cannot tell them apart.

Three things an entry or exit gate can say about itself:

- An entry gate with one approach in `legs` settles where its vehicles came from; a gate with two is for approaches that cannot be told apart at the line, and `evidence` gates further back (marked `strong`) or the signal phase decide.
- `"before_stop_line": true` is for an entry gate that the stop line lies beyond, because the approach is only seen well further back. Vehicles cross it on red and wait, so it is left out when the signal is worked out, and its lost vehicles are not matched to exits by travel time.
- `"front_of_queue": true` is for an entry gate a car length or two ahead of a stop line that is too far away to see well: the first vehicles of a queue cross it on red and the rest on green. It still counts towards the signal and is matched by travel time. But a vehicle that crossed it and was never seen leaving is taken to be a vehicle seen leaving a little later with no entry of its own, if the signal says its approach was moving then, and is not counted a second time. Without it, a vehicle whose track broke while it waited was counted twice.
- Two exit lines may share a name where the vehicles using one way out do not all pass the same spot (through traffic from the far side, and right turns that come round the corner). A vehicle that crosses both is counted once.
- `"turns_on_red": true` is for an entry gate whose vehicles also go when their approach has red (a right turn): it is left out when the signal is worked out.
- `skip_if_goes_on_to` / `skip_if_came_from` on an entry gate name another entry gate and a number of seconds. A vehicle that crosses both within that time is left to the other gate, for example "came in at the right edge, but crossed the eastbound line in the middle of the intersection less than 20 seconds later": from the side street, not from the main road.
- An entry gate takes the counter options `"pair"` and `"max_gap_s"` too.
- `"cannot_see": ["EBR"]` under `"movements"` names movements this camera cannot tell from another one. They are still worked out, so that their vehicles do not end up elsewhere, but they are reported as not a count.

Each movement is counted at the end where it is seen best: at the exit gate, or at the entry gate if the exit is `hard_to_see`. `--check` writes a clip with every vehicle boxed and labelled with its movement. If there is a `My Street reference count.csv` (somebody else's count of the same day: a column `interval_start` and one column per movement), the script prints the two side by side. Such a count belongs to whoever made it, so `.gitignore` keeps the file out of the repository, and the copy the page reads (`movement_reference.js`) with it; only the differences are written up here.

Before anything is paired, each track is checked against the way vehicles can travel in the picture (`"path_check": false` under `"movements"` switches this off):

- **One vehicle, one entry.** A vehicle that crosses a second entry gate on the same unbroken piece of track, without having left, is the same vehicle; a wide left turn can carry it over another approach's line. It came in where it first crossed and is not counted again.
- **Not in two places at once.** A lost vehicle is not paired with an exit track that was in the picture at the same moment somewhere else.
- **Not the wrong way.** Each movement goes only so far right, left, down and up in the picture; the limits are learned from the vehicles followed all the way. A pairing whose joined path breaks them is refused (a westbound through vehicle does not run right to left), and a vehicle seen only leaving cannot have come from an approach whose movement its own track could not have made.

One chain of track can hold more than one vehicle: far away, a track is sometimes taken over by a vehicle coming the other way. Each of the two is still counted at its own gates, so the counts are not affected, but `movements.png` and the check clips show each vehicle's own stretch between its gates and not the whole chain.

**Counters and gates side by side.** A counter can list the movements it is meant to count, `"movements": ["NBT"]` or `["SBT", "EBR"]`. `movements.py` then prints the counter's count beside the gates' count of those movements, writes both per 15 minutes to `movement_vs_counters.csv`, and reports every vehicle whose own track was counted by a counter not meant to count its movement. The two methods read the same tracks and reason differently, so where they agree the number is safer and where they part one of them is wrong. At Aldrich Rd this showed that the northbound through counter was also catching wide eastbound left turns (fixed with a `skip_if_came_from` rule) and that the eastbound approach counter misses vehicles first seen behind its line.

## Browser tools

Open `index.html` from the project folder. It holds every tool in one page with tabs, Movements first, and one street picker. The address keeps the street, the tab and the time: `index.html?site=Georgia%20Tavern%20Rd&from=07:45&to=08:45#satflow`. An old link to one of the tool pages opens its tab here; add `&standalone=1` to see a tool page by itself.

**Time** at the top: *Whole count*, *AM peak 07:45–08:45* or *PM peak 16:45–17:45*. The peak hours are the same at every intersection. Every tab follows the choice: the movement and counter tables, saturation flow (only the crossings inside that hour), the time-space diagram and the map. A peak the street was not tracked for is greyed out. The choice stays when you change street. A tab's own time slider can set another slice, which the other tabs follow too.

| Tab | Page | Shows |
|---|---|---|
| Movements | `tmc.html` | Turning movement diagram, hourly or 15-minute table, time slicer, vehicle classification shares, and a bus log with timestamps and snapshots. From `vehicles.py` where it was run: each vehicle once, with the double counts left out and named in the note. |
| Counters | `counters.html` | Virtual counter volumes: a line per counter, hourly or 15-minute table, time slicer, vehicle classes, how many counts were recovered from broken tracks, and the check strips and clips. Where `movements.py` was run it adds the turning movements, a reference count beside them on a computer that holds one (it is not published), the paths coloured by movement and the labelled clip. |
| Saturation flow | `satflow.html` | Saturation flow per approach, all lanes together by default and lane by lane on request, with adjustable settings and a chart of how sensitive the estimate is. From the vehicle paths where `vehicles.py` was run, otherwise from the raw tracks. |
| Time-space | `timespace.html` | One line per vehicle for an approach: time across, distance along its path up, the entry and exit gates marked, the signal phase along the top. Seen stretches are solid, filled-in stretches dashed. Needs `vehicles.py`. |
| Map | `animate.html` | Vehicles moving over the satellite map by time of day: one dot per counted vehicle coloured by approach (a ring where its path was filled in) where `vehicles.py` was run, otherwise pieces of track coloured by direction. |
| Georeference | `georef.html` | Camera view beside a satellite map for placing control points, with per-point error in metres. |

**Saving a georeference.** A street's georeference is `<street> georef.json` in the project folder; every script and page of that street reads that file. Open the pages with `python georef_tool.py` and *Save georef* writes it there directly. Opened any other way, the browser asks where to save it, with the name filled in: put it in the project folder. Then run `analyze.py` and `vehicles.py` again so the map, the trajectories and the time-space distances use it.

The map pages load tiles and the Leaflet library from the internet. After an update, reload with Ctrl+F5 so the browser does not keep an old copy of a page.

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
| `tracks_linked.csv.gz` | Tracks from `link.py`, kept beside `tracks_raw.csv.gz` (Aldrich Rd and Robertsville Rd NB; on Elton-Adelphia SB `tracks_raw.csv.gz` is already the `link.py` output). The counters and the entry/exit-gate movements read this |
| `counter_total.csv`, `counter_hourly.csv`, `counter_15min.csv`, `counter_events.csv` | Virtual counter volumes by class, by hour and by 15 minutes, and one row per counted vehicle. A blank cell means the counter's line was not in the picture then |
| `counter_not_in_view.csv` | Only where the camera turned a counter's line out of the picture: which counter, from when to when (Aldrich Rd) |
| `counters.png`, `counter_15min.png` | The counters drawn over the reference view, and volumes through the day |
| `movement_events.csv`, `movement_15min.csv`, `movement_hourly.csv`, `movements.png` | Turning movements from entry and exit gates: one row per vehicle with how its movement was settled, counts by interval, and paths coloured by movement (07:00–09:00 on the first three streets; all four tracked hours on Schanck Rd 2, Georgia Tavern Rd and Salem Hill Rd) |
| `movement_vs_counters.csv` | Per 15 minutes, each virtual counter beside the gates' count of the movements it is meant to count |
| `vehicles.csv`, `vehicle_summary.csv`, `vehicle_points.csv.gz` | From `vehicles.py`: one row per vehicle (movement, times, how much of its path was seen or filled in, double counts flagged), a summary, and every vehicle's whole path at 0.1 s |
| `vehicle_data.js`, `vehicle_animation.js` | The vehicle paths for the time-space diagram and the map |

Count-line totals for the 12 hours, from the built-in tracker (low on the far side, see above):

| Street | Northbound | Southbound |
|---|---|---|
| Aldrich Rd | 18,454 | 14,388 |
| Robertsville Rd NB | 24,428 | 19,073 |

### Saturation flow on every street

From the vehicle paths (`satflow.py` reads `vehicles.csv` and `vehicle_points.csv.gz` when they exist; `--source tracks` uses the raw tracks instead), all lanes together, default settings, veh/h/lane with the number of usable queued cycles in brackets. The page shows the same for any time slice.

| Street | Approach | Whole count | AM peak 07:45–08:45 | PM peak 16:45–17:45 |
|---|---|---|---|---|
| Aldrich Rd | US 9 NB | 1,794 (414) | 1,824 (44) | 1,865 (31) |
| | US 9 SB | 1,941 (156) | 1,737 (9) | 2,253 (18) |
| | Aldrich Rd EB | 1,753 (105) | 1,742 (12) | 1,829 (7) |
| | Aldrich Rd WB | 1,709 (128) | 1,682 (3) | 1,721 (25) |
| Robertsville Rd NB | US 9 NB | 1,768 (405) | 1,835 (30) | 1,822 (30) |
| | US 9 SB (lanes pooled) | 1,988 (212) | 2,025 (18) | 2,205 (18) |
| | Robertsville Rd EB left turn | 1,974 (13) | – | 1,892 (4) |
| | Robertsville Rd WB | 1,868 (171) | 2,153 (2) | 1,772 (28) |
| Elton-Adelphia SB | US 9 SB | 1,717 (234) | 1,729 (8) | 1,759 (28) |
| | Elton-Adelphia Rd EB | 1,875 (374) | 1,949 (30) | 1,784 (33) |
| | Elton-Adelphia Rd WB | 1,982 (167) | 1,875 (12) | 1,945 (21) |
| Georgia Tavern Rd | US 9 NB | 1,979 (144) | 1,971 (37) | 2,045 (35) |
| | US 9 SB | 1,874 (54) | 1,848 (8) | 2,012 (18) |
| | Georgia Tavern Rd WB | 1,638 (20) | – | 1,607 (9) |
| Salem Hill Rd | US 9 SB | 1,848 (121) | 1,818 (29) | 1,907 (39) |
| | US 9 NB | 1,827 (58) | 1,838 (18) | 1,832 (17) |
| | Salem Hill Rd EB | 1,683 (72) | 1,711 (7) | 1,681 (29) |
| Schanck Rd 2 | US 9 NB | 1,839 (96) | 1,782 (23) | 1,889 (24) |
| | US 9 SB | 1,796 (32) | 1,495 (2) | 1,876 (11) |
| | Schanck Rd EB through | 1,951 (48) | 1,992 (8) | 1,912 (16) |
| | South St WB | 1,802 (51) | 1,911 (4) | 1,759 (19) |

Read a figure from fewer than about 15 cycles as a rough value; Aldrich Rd US 9 SB in the PM peak (2,253) is probably too high. The lines for US 9 SB on Aldrich Rd and Robertsville Rd NB (far side), Elton-Adelphia Rd WB (lanes 1–2 px apart in the picture) and the Robertsville Rd EB left turn are the least certain. After about 17:00 the Aldrich Rd camera has panned the east exit out of view, so eastbound vehicles get the wrong turn label on the map and time-space diagram; saturation flow is not affected.

Approaches without a figure, and why:

- Hulses Corner Rd EB (Georgia Tavern Rd) and Salem Hill Rd WB: too little traffic to form queues, 0–1 usable cycles.
- Schanck Rd EB left and right turns: no queued cycles.
- Robertsville Rd EB through and right: the two lanes overlap in the picture, which gives impossibly short gaps.
- US 9 NB on Elton-Adelphia SB: the line is on the far carriageway away from the intersection and the result swings with the cutoff; the 511NJ camera measures that approach.

### Robertsville Rd NB: what is weaker in the count-line and `tmc.py` results

The camera looks along the main road at a shallow angle, so the far side of the intersection is squeezed into a few pixels. The points below are about the first results (built-in tracker, `tmc.py`); the entry and exit gates further down split southbound through from eastbound right in a different way.

- **Southbound through and eastbound right turns cannot be separated reliably.** Vehicles from the north leg and from the west leg first appear at the right edge of the view only a few pixels apart. Signal timing suggests that roughly 4 in 10 of the vehicles counted as eastbound right turns arrived while southbound traffic was flowing, so some of them are probably southbound through vehicles. The two movements added together are sound.
- **Both count lines include traffic that turned in from the side street**, so they are higher than the main-road through volumes.
- **Southbound saturation flow is unreliable**: lanes are pooled and the line also catches traffic from the west leg. Northbound lanes 1 and 2 sit close together in the view and are partly mixed.
- **About 1,700 southbound and 2,200 northbound "U-turns"** are tracking artefacts, not real U-turns. The adjusted table treats them as lost vehicles.

### Aldrich Rd: virtual counters and entry and exit gates

From the `link.py` tracks (`tracks_linked.csv.gz`). **Nothing here has been compared with another count**; the checks were clips, strips, and the counters against the gates. The camera stands beside the northbound lanes just past the intersection and looks back across it, so northbound traffic comes towards it and the east leg is on the near side; US 9 left turns are made by jughandle. Virtual counter totals for 07:00–19:00:

| Counter | Vehicles | Movements it counts |
|---|---|---|
| US 9 NB through | 11,702 (to 16:45) | Northbound through |
| US 9 SB approach | 17,328 | Southbound through and right, counted ahead of the stop line |
| US 9 NB past the intersection | 18,805 | Northbound through, eastbound left, westbound right |
| Aldrich Rd EB approach | 6,732 | Eastbound left, through and right |
| Aldrich Rd WB approach | 3,867 (to 16:45) | Westbound left, through and right |
| Aldrich Rd leaving east | 2,763 (to 16:45) | Eastbound through and northbound right |
| Aldrich Rd WB through | 2,397 | Westbound through |
| US 9 SB right turn into Aldrich Rd | 916 | Southbound right |

Turning movements from the entry and exit gates, 07:00–09:00:

| Movement | 07:00 | 08:00 | Seen all the way |
|---|---|---|---|
| Southbound right | 58 | 51 | 56% |
| Southbound through | 1,015 | 1,238 | 43% |
| Westbound right | 33 | 38 | 87% |
| Westbound through | 120 | 122 | 88% |
| Westbound left | 103 | 157 | 17% |
| Northbound right | 83 | 80 | 95% |
| Northbound through | 1,316 | 1,215 | 94% |
| Eastbound right | 63 | 93 | 44% |
| Eastbound through | 176 | 197 | 52% |
| Eastbound left | 430 | 416 | 77% |

- **The camera turns during the day.** From 16:45 the east leg is at the edge of the picture and then outside it, so the three counters that need it are blank from then on and their totals stop there. The movements were only worked out for 07:00–09:00; run for later hours they are good until 16:45.
- **Northbound through, the northbound exit, the east-leg exit and westbound through agree between counters and gates to within 1%** in the two hours (for example 2,529 and 2,531 northbound through).
- **The eastbound approach counter runs low**: 1,157 in the two hours against 1,375 from the gates. Vehicles come out from behind a signal pole and trees right at its line and some are first seen only after it; the gates pick those up at the exits. Use the gates for eastbound traffic. A third of eastbound through and an eighth of eastbound left were only seen leaving, and their approach comes from the path they took or from the signal.
- **Southbound right is the least certain number.** The turn disappears behind the pole and trees a few pixels after the corner. The gates find 109 in the two hours and the counter 64; the first `tmc.py` results had about 170 an hour, from zones on the built-in tracker's tracks. Ten turns that one track followed round the corner were all real, but how many are missed is not known. Count a few signal cycles in the clip before using it.
- **Westbound left and southbound through lean on prediction**: 80% and 57% of their vehicles were seen coming in and never seen leaving, and are taken to have left southbound, the exit that is far away and small. A westbound through or right-turning vehicle lost in the middle of the intersection is counted as a left turn by this rule, so westbound left is more likely high than low.

### Robertsville Rd NB: virtual counters and entry and exit gates

From the `link.py` tracks. **Nothing here has been compared with another count.** The camera stands beside the northbound lanes just past the intersection and looks back along US 9, so northbound traffic comes towards it and southbound traffic runs away into the distance. Virtual counter totals for 07:00–19:00:

| Counter | Vehicles | Movements it counts |
|---|---|---|
| US 9 NB through | 20,239 | Northbound through |
| US 9 SB | 22,714 | Southbound through and eastbound right |
| US 9 NB past the intersection | 23,825 | Northbound through, eastbound left, westbound right |
| Robertsville Rd WB approach | 9,411 | Westbound left, through and right |
| Robertsville Rd EB approach | 7,147 | Eastbound left, through and right |
| Robertsville Rd leaving east | 3,995 | Eastbound through (northbound right turns are not seen) |
| Robertsville Rd leaving west | 3,641 | Westbound through |

Turning movements from the entry and exit gates, 07:00–09:00:

| Movement | 07:00 | 08:00 | Seen all the way |
|---|---|---|---|
| Southbound through | 1,346 | 1,546 | 50% |
| Westbound right | 137 | 175 | 98% |
| Westbound through | 145 | 227 | 87% |
| Westbound left | 98 | 179 | 34% |
| Northbound right | not seen | not seen | |
| Northbound through | 1,943 | 1,853 | 92% |
| Eastbound right | 118 | 135 | 32% |
| Eastbound through | 174 | 261 | 58% |
| Eastbound left | 82 | 95 | 66% |

- **Counters and gates agree to within 1%** in the two hours on northbound through (3,773 and 3,796), on southbound through plus eastbound right (3,169 and 3,145), on the northbound exit and on both side-street exits. The westbound approach counter is 6% under the gates.
- **Southbound through and eastbound right are still hard to tell apart**, as in the first results. Both come in at the far right edge a few pixels apart; a vehicle from the west leg that is first seen late is taken for southbound through. Their sum is sound. Compared with the first `tmc.py` results the split has moved a long way: southbound through was 572 in the 07:00 hour there and is 1,346 here, eastbound right was 277 and is 118. The built-in tracker lost much of the far side, and the zones took southbound vehicles for eastbound ones.
- **Northbound right turns are made before the vehicles come into view** and are not counted anywhere.
- **Southbound through, eastbound right and westbound left lean on prediction**: 42%, 53% and 47% of their vehicles were seen coming in and never seen leaving, and are taken to have left southbound, where the road runs into the distance.
- The signal runs US 9, then westbound, then eastbound. The movements were worked out for 07:00–09:00 only.

### Schanck Rd 2: US 9 at Schanck Rd and South St, four hours

Only 07:00–09:00 and 16:00–18:00 were tracked. **Nothing here has been compared with another count**; the checks were clips, strips, and the counters against the gates. The camera stands low on the north corner of the intersection and looks south-east down US 9. Northbound traffic comes towards it, the South St approach is on the left of the picture, and US 9 southbound and the Schanck Rd connector both come in at the right edge. US 9 has no left turns at this signal: drivers use the jughandles and come back through on the side street. Virtual counter totals for the four hours:

| Counter | Vehicles | Movements it counts |
|---|---|---|
| US 9 NB through at the stop line | 4,874 | Northbound through |
| US 9 NB right turn into South St | 1,914 | Northbound right (about a tenth low) |
| US 9 NB leaving the intersection | 5,282 | Northbound through, eastbound left, westbound right |
| South St WB approach | 2,489 | Westbound left, through and right |
| Schanck Rd leaving west | 995 | Westbound through |
| South St leaving east | 3,621 | Eastbound through and northbound right |
| US 9 SB through | 4,512 | Southbound through and eastbound right |

Turning movements from the entry and exit gates (`tmc.html` shows these for this street):

| Movement | 07:00 | 08:00 | 16:00 | 17:00 | Seen all the way |
|---|---|---|---|---|---|
| Northbound through | 1,269 | 1,410 | 1,090 | 1,109 | 85% |
| Northbound right | 517 | 560 | 488 | 562 | 84% |
| Southbound through | 707 | 757 | 1,445 | 1,394 | 64% |
| Southbound right | not seen | not seen | not seen | not seen | |
| Eastbound left | 87 | 82 | 112 | 102 | 79% |
| Eastbound through | 329 | 321 | 435 | 408 | 86% |
| Eastbound right | not a count | not a count | not a count | not a count | |
| Westbound left | 246 | 262 | 400 | 381 | 25% |
| Westbound through | 156 | 240 | 317 | 282 | 94% |
| Westbound right | 32 | 55 | 89 | 71 | 86% |

- **Counters and gates agree to within 1%** over the four hours on northbound through, on the northbound exit, on westbound through, on the east-leg exit and on everything leaving southbound. The westbound approach counter is 2% over the gates.
- **Eastbound right turns cannot be told from US 9 southbound through.** Both come in at the right edge on the same piece of road. Right turns made on red are inside southbound through; about 50 an hour that could be picked out are left out of the table, and their number is not a count. Southbound through plus eastbound right is the sound number (the "US 9 SB through" counter).
- **Southbound right turns and the Schanck Rd approach itself are outside the picture.** Eastbound traffic is first seen in the middle of the intersection.
- **The northbound right-turn counter is about a tenth low** (1,914 against 2,127 from the gates): many of these tracks begin after its line, in the turn. Use the gates.
- **Westbound left leans on prediction**: two thirds of its vehicles were seen coming in and never seen leaving, and are taken to have left southbound, which is far away and small. A westbound vehicle lost in the middle of the intersection is counted as a left turn by this rule, so westbound left is more likely high than low. Of southbound through, a fifth is predicted in the same way.
- **A signal pole stands in front of the east side.** Tracks break there, and the westbound queue hides the lanes beyond it, so departures to the east are counted before the pole. The lines in the middle of the intersection do not pair loose track ends, after a first try counted a truck with a trailer five times.
- Two one-minute clips (07:33 and 17:10) were watched with every vehicle labelled: the labels matched what the vehicles did, except one truck with an equipment trailer that the detector boxed as several vehicles. A strip of the east-leg exit at 17:10 had 24 marks on 24 vehicles.
- **Positions on the map are rough here.** The camera is about 3.4 m up, so a pixel on the far side covers many metres; the animation only shows vehicles within 60 m of the middle of the intersection, and the control points come from fitting the vehicles' lanes to the satellite picture, not from marked points.
- The names of the roads and directions were worked out from the picture, the shadows and a map, not supplied with the video. As everywhere here, "truck" is over-reported.

### Georgia Tavern Rd: US 9 at Georgia Tavern Rd and Hulses Corner Rd, four hours

Only 07:00–09:00 and 16:00–18:00 were tracked. **Nothing here has been compared with another count**; the checks were clips, strips, and the counters against the gates. The camera stands on the north-east corner, beside the northbound lanes just past the intersection, and looks south. Northbound traffic comes towards it, Georgia Tavern Rd comes in at the left edge, and US 9 southbound and Hulses Corner Rd are on the far side, behind the median barrier. US 9 has no left turns at this signal: drivers use the jughandles and come back through on the side street. Virtual counter totals for the four hours:

| Counter | Vehicles | Movements it counts |
|---|---|---|
| US 9 NB through | 5,467 | Northbound through |
| US 9 NB right turn into Georgia Tavern Rd | 707 | Northbound right (about a tenth low) |
| US 9 NB past the intersection | 6,086 | Northbound through, eastbound left, westbound right |
| US 9 SB approach | 4,942 | Southbound through and right |
| Georgia Tavern Rd WB approach | 1,727 | Westbound left, through and right |
| Hulses Corner Rd EB approach | 1,372 | Eastbound left, through and right (about a tenth low) |
| Georgia Tavern Rd leaving east | 1,362 | Northbound right and eastbound through |
| Hulses Corner Rd leaving west | 702 | Westbound through and southbound right |

Turning movements from the entry and exit gates (`tmc.html` shows these for this street):

| Movement | 07:00 | 08:00 | 16:00 | 17:00 | Seen all the way |
|---|---|---|---|---|---|
| Northbound through | 1,374 | 1,271 | 1,387 | 1,438 | 99% |
| Northbound right | 186 | 150 | 200 | 253 | 81% |
| Southbound through | 976 | 1,147 | 1,406 | 1,407 | 76% |
| Southbound right | 2 | 4 | 9 | 6 | 24% |
| Eastbound left | 121 | 101 | 74 | 80 | 90% |
| Eastbound through | 130 | 121 | 168 | 154 | 38% |
| Eastbound right | 146 | 185 | 131 | 105 | 68% |
| Westbound left | 201 | 204 | 227 | 191 | 13% |
| Westbound through | 75 | 94 | 267 | 245 | 96% |
| Westbound right | 65 | 63 | 53 | 58 | 98% |

- **Counters and gates agree to within 1%** over the four hours on northbound through, on the northbound exit, on the southbound and westbound approaches and on both side-street exits.
- **Two counters read about a tenth low; use the gates there.** The northbound right-turn counter has 707 against 789 from the gates, because some turning vehicles are first detected past its line. The Hulses Corner Rd approach counter has 1,372 against 1,516: that approach is far away, behind the barrier and behind southbound traffic.
- **Westbound left leans on prediction.** Southbound traffic leaves at the far top of the picture, where it is small. Three quarters of the westbound left turns were seen coming in and never seen leaving, and are taken to have left southbound. A westbound vehicle lost in the middle of the intersection is counted as a left turn by this rule, so westbound left is more likely high than low. Of southbound through, 15% is predicted in the same way.
- **Eastbound through and right are the least sure movements.** Tracks on the Hulses Corner Rd approach often break while vehicles wait. Under half of eastbound through was followed all the way; the rest was paired by travel time or placed by the signal. The eastbound gate is marked `front_of_queue`; before that, vehicles whose track broke in the queue were counted twice and eastbound right was 15% higher.
- **Southbound right turns are few and not reliable**: 21 in four hours, most of them placed by the signal.
- Frames from two labelled one-minute clips (07:33 and 17:10) were looked at: the labels matched what the vehicles did.
- **Positions on the map**: the control points are road markings and kerb corners read off a satellite picture, with a lens correction; `georef.html` shows a mean error of 1.4 m. The animation shows vehicles within 90 m of the middle of the intersection. There is no control point on the southbound approach, which is a thin strip behind the barrier at the right edge of the picture: vehicles there are drawn on the right carriageway but bunched together along the road.
- **Saturation flow**: see [Saturation flow on every street](#saturation-flow-on-every-street).
- The names of the roads and directions were worked out from the picture and a map, not supplied with the video. As everywhere here, "truck" is over-reported.

### Salem Hill Rd: US 9 at Salem Hill Rd, four hours

Only 07:00–09:00 and 16:00–18:00 were tracked. **Nothing here has been compared with another count**; the checks were clips, strips, and the counters against the gates. The camera stands on the west side of US 9, south of the intersection, and looks north. Southbound traffic comes towards it, the west leg of Salem Hill Rd is on the left, and the east leg and US 9 northbound are on the far side, behind the median barrier. US 9 has no left turns at this signal: drivers use the ramps and come back through on the side street. Virtual counter totals for the four hours:

| Counter | Vehicles | Movements it counts |
|---|---|---|
| US 9 SB through | 4,552 | Southbound through |
| US 9 SB at the stop line | 4,770 | Southbound through, and westbound left turns that swing wide over the line |
| US 9 SB past the intersection | 5,284 | Southbound through, eastbound right, westbound left |
| US 9 NB approach | 5,036 | Northbound through and right |
| Salem Hill Rd EB approach | 1,644 | Eastbound left, through and right |
| Salem Hill Rd WB approach | 1,183 | Westbound left, through and right |
| Salem Hill Rd leaving west | 171 | Westbound through |
| Salem Hill Rd leaving east | 1,100 | Eastbound through and northbound right |

Turning movements from the entry and exit gates (`tmc.html` shows these for this street):

| Movement | 07:00 | 08:00 | 16:00 | 17:00 | Seen all the way |
|---|---|---|---|---|---|
| Northbound through | 1,010 | 965 | 1,287 | 1,363 | 32% |
| Northbound right | 44 | 64 | 153 | 147 | 81% |
| Southbound through | 851 | 1,019 | 1,337 | 1,345 | 98% |
| Southbound right | not counted | not counted | not counted | not counted | |
| Eastbound left | 224 | 214 | 200 | 225 | 35% |
| Eastbound through | 85 | 175 | 238 | 194 | 85% |
| Eastbound right | 21 | 40 | 39 | 39 | 98% |
| Westbound left | 110 | 147 | 166 | 170 | 88% |
| Westbound through | 23 | 37 | 60 | 48 | 72% |
| Westbound right | 164 | 159 | 84 | 56 | 37% |

- **Counters and gates agree to within 1%** over the four hours on southbound through, on the southbound exit, on the northbound approach and on the east-leg exit. The two side-street approach counters are 3% under the gates.
- **Northbound through, eastbound left and westbound right lean on prediction.** Northbound traffic leaves at the far top of the picture, where it is small. Two thirds of northbound through, six in ten eastbound left turns and half of the westbound right turns were seen coming in and never seen leaving, and are taken to have left northbound. Northbound through plus right is the sound number (the "US 9 NB approach" counter). A side-street vehicle lost in the middle of the intersection is counted as a turn towards the north by this rule, so eastbound left and westbound right are more likely high than low.
- **Southbound right turns are not counted.** They leave by a slip lane ahead of the lines.
- **Westbound left is a double turn.** Its outer lane swings wide over the southbound stop line, so the counter there reads about 5% over southbound through. "US 9 SB through" leaves out vehicles that came from the side street.
- **The side street runs split**, eastbound first and then westbound about 20 seconds later (seen in when the vehicles of the two approaches come in), so each side-street approach is its own phase in the counters file.
- Frames from two labelled one-minute clips (07:33 and 17:10) were looked at: the labels matched what the vehicles did.
- **Positions on the map**: the control points are road markings and kerb corners read off a satellite picture, with a lens correction; `georef.html` shows a mean error of 1.1 m. The animation shows vehicles within 90 m of the middle of the intersection.
- **Saturation flow**: see [Saturation flow on every street](#saturation-flow-on-every-street).
- The names of the roads and directions were worked out from the picture and a map, not supplied with the video. The street-name sign in the picture reads differently from the map, which names both legs Salem Hill Rd. As everywhere here, "truck" is over-reported.

### 511NJ camera at US 9 and Elton-Adelphia Rd: a test on low-quality footage

Two one-hour clips recorded from the 511NJ public traffic camera at this intersection, 07:45–08:45 (daylight) and 16:45–17:45 (after dark), were put through every step to see whether the method holds on footage of this kind: 768×432, about 500 kbit/s, no clock in the picture. The camera is on the south-east corner and looks north-west across the whole intersection. The recording date is not known; the clock was set to 2026-12-18 so that the times of day are right. **Nothing here has been compared with another count.**

What had to be done differently:

- **Every third frame of the stream is a repeat.** The files say 15 frames a second, but only 10 a second are new pictures, so a vehicle stands still for a frame and then jumps. The tracker loses vehicles on that. A copy with the repeats removed was made first and everything was run on the copy:
  `ffmpeg -i "511NJVideo.mkv" -vf decimate=cycle=3 -c:v libx264 -crf 14 -an "511NJ Elton-Adelphia AM.mp4"` (exactly 36,000 frames at 10 a second for the hour).
- **Looser linking.** The detector is unsure of the small, blurred vehicles (far-side detections score about 0.2 on average), so the tracks were built with `link.py "<street>" --high 0.12 --new 0.2 --max-lost 30` from detections kept down to 0.1 (`track.py --detect-only --conf 0.1`). Even so a track lasts about 3.4 s here against 5.3 s at Salem Hill Rd, and half of the tracks end in the middle of the picture.
- **Gates where vehicles are tracked, not at the stop lines.** Vehicles at the far stop lines (southbound and eastbound) are about 15 pixels long and are mostly not detected: a counter on the southbound stop line saw 113 vehicles in the hour, one in the middle of the intersection 608. So southbound through, eastbound through and eastbound left are counted mid-intersection, each on a line that only that movement crosses in its direction; northbound and westbound are counted where they come into the picture.
- The side street runs split (eastbound, then westbound), which the crossing times show clearly, so each approach is its own phase in the counters file.

What came out, daylight hour (07:45–08:45):

| Counter | Vehicles | Movements it counts |
|---|---|---|
| US 9 NB approach | 1,361 | Northbound through |
| US 9 NB leaving the intersection | 1,440 | Northbound through, eastbound left, westbound right |
| US 9 SB through, mid-intersection | 608 | Southbound through |
| US 9 SB leaving the intersection | 611 | Southbound through, eastbound right, westbound left |
| Elton-Adelphia Rd WB approach | 580 | Westbound left, through and right |
| Elton-Adelphia Rd EB left turn, mid-intersection | 505 | Eastbound left |
| Elton-Adelphia Rd EB through, mid-intersection | 410 | Eastbound through |
| Elton-Adelphia Rd leaving west | 314 | Westbound through |

| Movement | NBT | SBT | EBL | EBT | EBR | WBL | WBT | WBR |
|---|---|---|---|---|---|---|---|---|
| Gates, 07:45–08:45 | 1,403 | 644 | 519 | 410 | 63 | 49 | 438 | 106 |

- **Near half of the picture: usable.** On the check strips (one-minute pictures of each counter line, every vehicle visible) the northbound approach counted 43 of about 43 and the westbound approach 19 of about 20.
- **Middle of the intersection: about 15% low.** Southbound through counted 21 of about 25 and 18 of about 21 in two minutes looked at. Eastbound left and through are counted at the same distance and should be read the same way.
- **Far side: not usable.** The counter where northbound traffic leaves saw 20 of about 33. Southbound and northbound right turns cannot be counted at all (far side, and under the camera). Westbound left and right turns leave on the far side; the ones not seen leaving are counted as through, so westbound through is too high and the two turns too low. Only 59% of the vehicles were seen at both an entry and an exit gate (88% at Georgia Tavern Rd).
- **Saturation flow** (`satflow.html`, default settings): 1,790, 1,980 and 2,160 veh/h/lane on the three northbound through lanes (11 to 15 cycles each), 1,950 and 2,270 southbound, 1,750 and 1,860 westbound, 2,160 on the inner eastbound left-turn lane. The values are in a believable range but scatter more than on the other streets: one hour gives few cycles, a missed vehicle lengthens a gap, and a vehicle the detector boxes twice shortens one. Read them as "the method runs", not as measurements.
- **Positions on the map**: eleven control points clicked by hand in `georef.html`, mean error 0.9 m. The animation shows northbound and southbound traffic on the right carriageways; far-side positions scatter by several metres.

After dark (16:45–17:45) the same settings run without error, but the detector finds far fewer vehicles in the glare of the headlights: in a minute at dusk the northbound approach counted 25 of about 35 and southbound through 22 of about 45. The counts of that hour (northbound through 798, southbound through 447, 2,471 vehicles in all) are therefore well under the real traffic and the saturation flow values are not meaningful. **Night footage from this camera cannot be counted with this detector.**

### Elton-Adelphia SB: US 9 at Elton-Adelphia Rd, counts only

The camera stands on the southbound side of US 9 just south of the intersection and looks north across it. US 9 left turns here are made through jughandles, so they do not appear as turns inside the intersection. Virtual counter totals for 07:00–19:00:

| Movement | Vehicles | Where it is counted |
|---|---|---|
| US 9 southbound through | 11,535 | The three through lanes leaving the intersection, without vehicles that turned in from Elton-Adelphia Rd |
| US 9 southbound into the jughandle lane | 1,958 | The lane that peels off to the right after the intersection |
| US 9 northbound through | 11,321 | Far side, just past the side-street stop line, without vehicles that came out of the westbound queue |
| Elton-Adelphia Rd eastbound through | 5,040 | Far side of the intersection, heading east |
| Elton-Adelphia Rd westbound through | 5,082 | Leaving by the west leg |
| Eastbound right turn onto US 9 south | 824 | Southbound lanes, vehicles that entered from the west leg |
| Westbound left turn onto US 9 south | 1,188 | Southbound lanes, vehicles that had just crossed from the east leg |

A data collection company counted this intersection on the same day. Its count is not published here; what follows is how far the counts made here are from it over the four intervals 07:45–08:45. How the company made its count is not known here, so where the two disagree that alone does not say which one is wrong. `movements.py` was run for 07:00–09:00; for that hour:

| Movement | Entry and exit gates (against the company's count) | Virtual counter (against the company's count) |
|---|---|---|
| Southbound through | 746 (+1%) | 783 (+6%) |
| Southbound into the ramp (jughandle) lane | 101 (+3%) | 101 (+3%) |
| Southbound right | not visible (11) | not counted |
| Northbound through | 1,310 (−2%) | 1,187 (−12%) |
| Northbound right | not visible (8) | not counted |
| Eastbound left | 590 (+4%) | not counted |
| Eastbound through | 414 (+3%) | 422 (+5%) |
| Eastbound right | 64 (+5%) | 54 (−11%) |
| Westbound left | 94 (−1%) | 66 (−31%) |
| Westbound through | 393 (+12%) | 400 (+14%) |
| Westbound right | 133 (−4%) | not counted |

What this does and does not show:

- **The gates were placed while looking at this same hour**, so the agreement is not an independent test. The other hours of the company's count have not been compared yet; they would show whether it holds at lower volumes.
- **Where the two methods differ, use the entry and exit gates.** The virtual counters put a third of the westbound left turns into southbound through (everything leaving southbound together was within 1% of the company's count), and dropped real northbound vehicles as westbound ones.
- **Westbound through is 7 to 14 vehicles high in every one of the four intervals, and this is not explained.** Nine in ten of them were followed on one track from the east side to the west leg, so they are vehicles that did cross westbound. The company's count may book some of them differently (for example vehicles that reach the east leg by the northbound jughandle), or there is a double count here that has not been found. Watch a westbound phase in the check clip before using this number.
- **Southbound and northbound right turns happen outside the picture** and cannot be counted from this camera.
- **Eastbound left and northbound through lean on prediction**: 61% and 46% of their vehicles were seen coming in and never seen leaving, and are taken to have left northbound because every other exit is seen well. The northbound exit is far away and hidden behind nearer traffic.
- The signal runs eastbound, then westbound, then US 9, with nothing shared, which is what lets the phase settle the open cases.

How far to trust the virtual counters over the day:

- **The southbound counts are the solid ones.** The southbound lanes are next to the camera and nothing passes in front of them. In five one-minute check strips spread over the day (81 through vehicles, plus 6 in the jughandle lane in one of them), every vehicle had exactly one count; one had been labelled a turn by mistake, which led to a tighter rule. Counting at three different places along the lanes gave day totals within 1% of each other.
- **Northbound through runs low: 12% under the company's count in the one hour compared.** It is on the far side and southbound traffic passes in front of it; about 1 count in 9 had to bridge a gap where the vehicle was hidden. A frame-by-frame check of ten northbound vehicles found one missed, which led to a fix; it has not been repeated on a larger sample. Northbound and westbound traffic use the same piece of road at the counter and are told apart by which lanes a vehicle came out of; 6% of the northbound count was first seen too late to tell, and some of those are westbound vehicles.
- **Westbound through was 14% over the company's count in the one hour compared** (see above; the entry and exit gates give the same excess, so it is not a quirk of this counter). About 4% of its counts are bridged or paired, and some of those are northbound trucks whose track broke near the line.
- **Vehicles that enter US 9 northbound from the side street (eastbound left, westbound right) are not counted by the virtual counters** (the entry and exit gates do count them), and neither are right turns from US 9, which happen outside the view. Northbound left turns pass the northbound counter as through traffic, loop round the far-side jughandle out of view, and come back counted as westbound through. Southbound left turns are the jughandle-lane count, and return counted as eastbound through.
- The names of the roads and directions were worked out from the picture and a map, not supplied with the video, and the "jughandle lane" in particular should be confirmed by someone who knows the site.
- As everywhere here, "truck" is over-reported.

## Licence

Copyright (C) 2026 ak4728

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License, version 3, as published by the Free Software Foundation. It is distributed without any warranty. See [LICENSE](LICENSE) for the full text.
