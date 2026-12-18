# traffic-video-analytics

Vehicle counts, trajectories, saturation flow estimates and turning movement counts from fixed traffic-camera video, with browser tools to georeference the camera view and inspect the results.

The repository includes the code, the tools, and the results for three 12-hour recordings (640×480, 10 fps). The videos themselves are not included.

| Street | Recorded | Status |
|---|---|---|
| Aldrich Rd | 2025-04-22, 07:00–19:00 | Fully processed and georeferenced. Tracked a second time with `link.py` for virtual counters (whole day) and turning movements from entry and exit gates (07:00–09:00); not compared with another count |
| Robertsville Rd NB | 2025-04-29, 07:00–19:00 | Fully processed and georeferenced; settings are a first draft (see below). Tracked a second time with `link.py` for virtual counters (whole day) and turning movements from entry and exit gates (07:00–09:00); not compared with another count |
| Elton-Adelphia SB | 2025-04-24, 07:00–19:00 | Not georeferenced. Counts from virtual counters for the whole day, and turning movements from entry and exit gates for 07:00–09:00, checked against a data collection company's count for one hour (see below) |

## Read this before using the numbers

Only Elton-Adelphia SB has been compared with another count, a data collection company's, and only for one hour (see below). Treat every figure as an estimate.

- **Counts on the far carriageway run low.** Vehicles there are small and partly hidden by the median barrier and by trucks on the near side. On Elton-Adelphia SB a second cause was found: the built-in tracker (ByteTrack) never starts a track for a vehicle that moves about half its own length between frames, which at 10 fps is ordinary highway speed, and it missed about 30% of the far-side vehicles in a 10-minute test. That street was processed with `link.py` instead. Aldrich Rd and Robertsville Rd NB have since been tracked a second time with `link.py`, and the built-in tracker had indeed missed many far-side vehicles there: in the same 55 minutes it followed 872 vehicles into the intersection on the far side at Robertsville Rd where the `link.py` tracks have 1,532, and 761 southbound against 1,008 at Aldrich Rd. **The count lines, trajectories, map animation, saturation flow and `tmc.py` tables of those two streets still come from the built-in tracker and are that much too low on the far side.** Their virtual counters and entry/exit-gate movements use the `link.py` tracks (`tracks_linked.csv.gz`).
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
- Two exit lines may share a name where the vehicles using one way out do not all pass the same spot (through traffic from the far side, and right turns that come round the corner). A vehicle that crosses both is counted once.

Each movement is counted at the end where it is seen best: at the exit gate, or at the entry gate if the exit is `hard_to_see`. `--check` writes a clip with every vehicle boxed and labelled with its movement. If there is a `My Street reference count.csv` (somebody else's count of the same day: a column `interval_start` and one column per movement), the script prints the two side by side. Such a count belongs to whoever made it, so `.gitignore` keeps the file out of the repository, and the copy the page reads (`movement_reference.js`) with it; only the differences are written up here.

Before anything is paired, each track is checked against the way vehicles can travel in the picture (`"path_check": false` under `"movements"` switches this off):

- **One vehicle, one entry.** A vehicle that crosses a second entry gate on the same unbroken piece of track, without having left, is the same vehicle; a wide left turn can carry it over another approach's line. It came in where it first crossed and is not counted again.
- **Not in two places at once.** A lost vehicle is not paired with an exit track that was in the picture at the same moment somewhere else.
- **Not the wrong way.** Each movement goes only so far right, left, down and up in the picture; the limits are learned from the vehicles followed all the way. A pairing whose joined path breaks them is refused (a westbound through vehicle does not run right to left), and a vehicle seen only leaving cannot have come from an approach whose movement its own track could not have made.

One chain of track can hold more than one vehicle: far away, a track is sometimes taken over by a vehicle coming the other way. Each of the two is still counted at its own gates, so the counts are not affected, but `movements.png` and the check clips show each vehicle's own stretch between its gates and not the whole chain.

**Counters and gates side by side.** A counter can list the movements it is meant to count, `"movements": ["NBT"]` or `["SBT", "EBR"]`. `movements.py` then prints the counter's count beside the gates' count of those movements, writes both per 15 minutes to `movement_vs_counters.csv`, and reports every vehicle whose own track was counted by a counter not meant to count its movement. The two methods read the same tracks and reason differently, so where they agree the number is safer and where they part one of them is wrong. At Aldrich Rd this showed that the northbound through counter was also catching wide eastbound left turns (fixed with a `skip_if_came_from` rule) and that the eastbound approach counter misses vehicles first seen behind its line.

## Browser tools

Open these from the project folder. Each has a street selector.

| Page | Shows |
|---|---|
| `georef.html` | Camera view beside a satellite map for placing control points, with per-point error in metres. Run it through `georef_tool.py` so it can save. |
| `animate.html` | Vehicles moving over the satellite map by time of day, coloured by direction. |
| `tmc.html` | Turning movement diagram, hourly or 15-minute table, time slicer, vehicle classification shares, and a bus log with timestamps and snapshots. |
| `satflow.html` | Saturation flow per approach and lane, with adjustable settings and a chart of how sensitive the estimate is. |
| `counters.html` | Virtual counter volumes: a line per counter, hourly or 15-minute table, time slicer, vehicle classes, how many counts were recovered from broken tracks, and the check strips and clips. Where `movements.py` was run it adds the turning movements, a reference count beside them on a computer that holds one (it is not published), the paths coloured by movement and the labelled clip. |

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
| `tracks_linked.csv.gz` | Tracks from `link.py`, kept beside `tracks_raw.csv.gz` (Aldrich Rd and Robertsville Rd NB; on Elton-Adelphia SB `tracks_raw.csv.gz` is already the `link.py` output). The counters and the entry/exit-gate movements read this |
| `counter_total.csv`, `counter_hourly.csv`, `counter_15min.csv`, `counter_events.csv` | Virtual counter volumes by class, by hour and by 15 minutes, and one row per counted vehicle. A blank cell means the counter's line was not in the picture then |
| `counter_not_in_view.csv` | Only where the camera turned a counter's line out of the picture: which counter, from when to when (Aldrich Rd) |
| `counters.png`, `counter_15min.png` | The counters drawn over the reference view, and volumes through the day |
| `movement_events.csv`, `movement_15min.csv`, `movement_hourly.csv`, `movements.png` | Turning movements from entry and exit gates: one row per vehicle with how its movement was settled, counts by interval, and paths coloured by movement (all three streets, 07:00–09:00) |
| `movement_vs_counters.csv` | Per 15 minutes, each virtual counter beside the gates' count of the movements it is meant to count |

Count-line totals for the 12 hours, from the built-in tracker (low on the far side, see above):

| Street | Northbound | Southbound |
|---|---|---|
| Aldrich Rd | 18,454 | 14,388 |
| Robertsville Rd NB | 24,428 | 19,073 |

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
