# Monocular driving perception, checked against a laser

Turkish version: [README.tr.md](README.tr.md)

[![tests](https://github.com/Byomer1021/otonomarac/actions/workflows/test.yml/badge.svg)](https://github.com/Byomer1021/otonomarac/actions/workflows/test.yml)

One forward-facing camera goes in. Out comes a video that marks every vehicle and
pedestrian with **how many metres away** it is and **how many seconds are left**
before a collision, next to a bird's-eye map with the drivable area. No GPU needed.

In version 1 the metres and the seconds were my own estimates, with nothing to compare
them to. Version 2 compares both with the laser scanner of the KITTI data set, on drives
that were kept aside until the method was finished.

![Vehicles with distance and time to collision, and the bird's-eye map, on dashcam footage from Maltepe, Istanbul](docs/assets/demo.gif)

*Dashcam footage, Maltepe/Istanbul. **Left:** each vehicle with its track number and
distance. The box turns amber when less than four seconds are left and red below two.
**Right:** the same vehicles on the road plane, over the drivable area and the lane paint.
Gaps in the map are directions the camera could not see.*

**[▶ Try it in the browser](https://huggingface.co/spaces/byomer1021/otonomarac)**: upload
a clip, get the annotated video and a measurement report. No install.

---

## How good is it?

Ten KITTI drives with 348 cars. None of them was used while the method was being chosen.

| | Version 1 | Version 2 |
|---|---|---|
| Distance, median error | 9.5% [8.4, 10.3] | **6.8%** [6.1, 7.7] |
| Time to collision within 20% of the truth | 24% [21, 27] | **69%** [67, 71] |
| Observations of a closing car that get a time | 20% | **69%** |
| Times given to cars that are not closing in | 118 | **25** |
| Warning below 4 s, precision and recall | 0.28 and 0.19 | **0.72 and 0.74** |
| Cars warned about, of the 23 that called for it | 9 | **20** |
| Cars warned about without need | **5** | 10 |

The brackets cover 90% of the results when the cars are drawn again at random. Version 1 is
its original formula with its original thresholds, run on the same boxes. It is also given
KITTI's exact camera, which flatters it: the camera it really worked with was wrong
([below](#the-camera-is-measured-from-the-footage)).

![How far the time to collision is off, version 1 and version 2](docs/assets/ttc-error.png)

The method and all thresholds were chosen on six other drives. The distance error there was
7.6% and 70% of the times were within 20%, so nothing was lost on the way to the test drives.
Most of the needless warnings sit just beyond the line. If six seconds and 2.5 m to the side
also count as a justified warning, precision rises from 0.72 to 0.95.

**Would a depth network do better?** Version 1 promised that comparison and never made it. The
metric version of Depth Anything is off by 34% on the same cars, nearly all of it one constant
factor. Rescaled to the road ahead it reaches 7.9% [7.4, 8.5]. That is no better than the ruler
described below, costs a second network on every few frames, and does not help with the time.
Depth is therefore an optional layer now, off by default.

---

## How it measures

**Distance comes from the height of the vehicle.** A car that is `H` metres tall and `h` pixels
tall in the picture is `f · H / h` metres away. `H` is unknown, but it does not change while the
car is being followed. The pipeline learns it from the row where the wheels meet the road, mostly
while the car is close, because there one pixel of error is worth a few centimetres. After that
the car is its own ruler. Version 1 read the distance from the contact row in every frame, and
every time our own car dipped its nose the distance jumped.

**Time comes from how fast the box grows.** When a car closes in at a steady speed, `1 / h` falls
along a straight line that reaches zero at the moment of contact. A line fitted to the last 1.2
seconds gives the time. The car's height and the focal length both cancel out, so this also works
on footage from an unknown camera. The fit reports its own standard error, and if that is more
than a fifth of the value no time is shown.

### The camera is measured from the footage

Metres need a focal length, a horizon and a mounting height. Version 1 picked four points on the
road by hand and *assumed* that the patch between them was 12 metres long.
[`scripts/calibrate_camera.py`](scripts/calibrate_camera.py) needs no points and no assumption
about the road. It reads the horizon and the height from hundreds of car boxes and the focal
length from the lean of walls and poles.

| 1920×1080 | Maltepe camera | Istanbul camera |
|---|---|---|
| Horizon, from car boxes | row 750 [747, 754] | row 721 [718, 723] |
| Horizon again, from lane lines | row 758 | row 732 |
| Focal length | 816 px [792, 840] | 1176 px [1128, 1202] |
| Mounting height | 0.97 m | 1.35 m |
| Version 1's "12 m" patch is really | **17.3 m** | **3.7 m** |

On KITTI, where the answer is known, the same script puts the horizon at row 176.5 (truth 172.9)
and the camera 1.63 m above the road (truth 1.65 m).

---

## Rain, mist and night

KITTI is dry daylight. Rain and darkness exist only in the six dashcam clips, and those have no laser.
The times can still be checked in hindsight. At moment *t* the system looks only at the past. The
recording also holds the next second, so how fast the car really grew around *t* can be read
afterwards and compared. On KITTI this check says 64% within 20% where the laser says 66%, so it
is a fair judge and slightly strict.

| Clip | Brightness | Version 1 within 20% | Version 2 within 20% | within 30% | Checks |
|---|---|---|---|---|---|
| Dry, city | 114 | 17% | **50%** | 69% | 4,794 |
| Dry, rural | 132 | gave no time | **71%** | 79% | 24 |
| Rain, open road | 129 | 0% | **45%** | 51% | 207 |
| Rain, mist | 128 | too few | **48%** | 61% | 98 |
| Night, motorway | 28 | too few | **32%** | 43% | 143 |
| Night, city | 16 | 7% | **20%** | 46% | 308 |

Version 1 fell silent in rain and darkness and called that a scope boundary. The weather was not the
cause, the contact row was. Rain now costs little. **Night is still not usable:** in the dark city
four times out of five are off by more than a fifth.

---

## What version 1 got wrong

| Version 1 said | Measured | Why |
|---|---|---|
| Time to collision escapes the scale problem | Its times were 28% too short in the middle case | It measured from a line on the road 6 m ahead of the camera. Distance over speed only cancels the scale when both start at the camera |
| Map distances are uncertain by one factor | 1.4 times too short on one camera, 3.2 times too long on the other | The length of the calibration patch was assumed |
| No times in rain and at night, a scope boundary | 45% to 48% within a fifth in rain | The ground contact jittered, not the detector |
| The live demo shows the map for the example clip | It never did | Gradio copies the example to a new path and the code compared paths. It compares the content now |
| "Method B follows, and the two are compared" | Written up above | It had not been built |

---

## Limits

- **Night.** See the table above.
- **Dense traffic warns too often.** In one minute of city driving 26 cars dropped below four
  seconds, most of them queues we were rolling up to. That is no alarm a driver would keep on.
- **Only vehicles were checked.** Pedestrians and cyclists go through the same code with a typical
  height of 1.70 m, and nobody measured how well that works.
- **The time ends at the camera, not at the bumper.** The bumper is 1.5 to 2 m further ahead.
- **It looks back 1.2 seconds.** If the car ahead brakes hard, the time follows with a delay.
- **Cars beside us are cut by the edge of the picture** and their times come out too long. Cars in
  our own path are not affected until they fill the frame.
- **A flat, level road is assumed.** Our cameras are tilted by one to two degrees, which is not
  modelled, and no clip has a steep slope.
- **Metres on the dashcam clips rest on a typical car being 1.50 m tall.** No laser checks them there.
  If the traffic is 5% taller on average, every distance is 5% short.

---

## Install

Python 3.10+. Install PyTorch for your hardware first, then the rest:

```bash
git clone https://github.com/Byomer1021/otonomarac && cd otonomarac
python -m venv .venv                  # activate: .venv\Scripts\activate or source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
python scripts/smoke_test.py          # every layer once, on a synthetic frame
```

Pascal cards (GTX 10xx) need the `cu118` build of PyTorch. Model weights download on the first run.

## Use

```bash
python -m perception.cli --input drive.mp4                                # any video: boxes, tracks, times
python scripts/calibrate_camera.py drive.mp4 --hood 0.85                  # measure your camera once
python -m perception.cli --input drive.mp4 --config configs/maltepe.yaml  # with a camera: metres and map
python app.py                                                             # the web demo (requirements-app.txt)
```

`--hood` is where the bonnet starts, as a share of the picture height. The calibration script prints the
four numbers that go into the `camera:` section of a config file. Without them the pipeline shows no metres
and no map, because made-up values would look measured.

Two settings behave differently from what their names suggest. `detection.conf` has to stay low (0.05),
because ByteTrack recovers lost tracks from weak detections and a higher value throws those away first.
And a higher `match_thresh` makes matching looser, since it limits `1 - IoU`.

## Speed

On a laptop CPU (Core i7-8750H, graphics card unused), averaged over 150 frames of the clip in
[`examples/`](examples). Each cell is the range of two runs, on a machine doing nothing else.

| Milliseconds per frame | Full profile ([maltepe.yaml](configs/maltepe.yaml)) | Light profile ([spaces.yaml](configs/spaces.yaml)) |
|---|---:|---:|
| Detection | 113 to 133 | 40 to 46 |
| Segmentation, averaged over the frames it skips | 54 to 61 | 16 to 18 |
| Drawing | 10 to 12 | 3 to 4 |
| Tracking | 3 to 4 | 3 |
| Distance, time to collision and warnings together | 0.6 | 0.6 |
| **Whole frame** | **197 to 226** (4 to 5 fps) | **68 to 78** (13 to 15 fps) |

So the full profile is not real time on this machine, and the light one covers about half of a 30 fps
stream. What v2 added costs well under a millisecond.

The free CPU tier runs a lighter profile ([configs/spaces.yaml](configs/spaces.yaml)): the smallest
detector at 480 px and segmentation every tenth frame. The app processes the first 15 seconds offline.

## Reproduce the numbers

The boxes, tracks and laser distances are in [`results/`](results), so scoring needs neither the videos nor
a model. The tests recompute every number in the tables above.

```bash
pip install pytest && python -m pytest       # recomputes results/*.json from the stored boxes
python scripts/kitti_score.py                # distance, time, warnings on KITTI
python scripts/failure_analysis.py           # the six dashcam clips
python scripts/fetch_kitti.py                # ~5 GB, only the left camera and the 3D boxes
python scripts/kitti_run.py --part test      # detection, tracking and depth again, hours on a CPU
```

## Layout

```
src/perception/   detection, tracking, ranging, risk, bev, segmentation, depth, visualize, pipeline
scripts/          calibrate_camera, kitti_*, failure_analysis, tracking_sweep, make_demo, smoke_test, deploy_space
configs/          one file per camera
results/          stored boxes, tracks and laser distances, and the scores computed from them
docs/             failure analysis and engineering log (Turkish)
tests/            the measurement code and every published number
```

## Data and licence

The code is MIT. The detector (Ultralytics YOLOv8) is AGPL-3.0 and downloads separately.

The tables in `results/kitti_*` are derived from the [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php)
(Geiger, Lenz, Stiller and Urtasun, *Vision meets Robotics: The KITTI Dataset*, 2013), which is distributed under
CC BY-NC-SA 3.0. The same terms apply to them. No KITTI image is in this repository.

Number plates are blurred in the example clip `examples/maltepe.mp4` and in the demo made from it.
