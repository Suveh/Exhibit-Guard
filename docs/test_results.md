# Final test results: 12 recorded runs

**11 of 12 runs passed (92%).** The guard raised 66 alarms: **64 true and 2 false**. No intrusion
by an object thicker than 2 cm was missed. Both false alarms are in Run 2 and have the same cause
(see "Analysed failure").

| Event type | Alarms | True | False |
|---|---|---|---|
| INTRUSION | 56 | 54 | 2 |
| EXHIBIT_MISSING | 7 | 7 | 0 |
| EXHIBIT_HIDDEN | 1 | 1 | 0 |
| CAMERA_BLOCKED | 2 | 2 | 0 |
| CAMERA_MOVED | 0 | 0 | 0 |
| **Total** | **66** | **64** | **2** |

There were also 74 WARNINGs. They are silent and are not counted as alarms.

## How the runs were judged

- **PASS** = no false alarms, and no missed intrusion by an object thicker than 2 cm.
- **TRUE** = the event really happened in the video. For INTRUSION this means a real object was
  inside the box, whether or not the person meant to enter it.
- **FALSE** = an alarm with nothing there to cause it.
- **Missed** = something that should have raised an alarm but did not.

Each recording was replayed with `guard.py --play <run> --config <config> --no-display`. The
verdicts come from looking at the video frames together with the measured 3-D points.

Runs 1-6 use the setup of 19 December and Runs 7-12 the setup of 20 December, 10:02. For
Runs 7-12 the box was checked first: 516 to 562 exhibit pixels were found on the jar and 4214 on
the bottle (at least 200 are needed), and the outline was on the object.

## Results

In the "Alarm events" column, I = INTRUSION, M = EXHIBIT_MISSING, H = EXHIBIT_HIDDEN and
B = CAMERA_BLOCKED.

| Run | Folder | What varied | Expected events | Alarm events by type | True | False | Missed | Pass/Fail | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `run_20261219_173034` | Baseline: person walks behind, then reaches from the left, right and back; jar taken out and put back | I for each reach, 1 M | 6 I, 1 M | 7 | 0 | 0 | PASS | The jar was away for exactly the 30 frames that M needs |
| 2 | `run_20261219_183224` | White paper on the table, person in long black sleeves behind it, jar swapped for a bottle | I for reaches and the swap | 8 I | 6 | **2** | 1 thin ruler (allowed) | **FAIL** | False alarms at frames 134 and 899, caused by the white paper. No M: the place was empty for only 15 frames |
| 3 | `run_20261219_184703` | Paper removed (bare blue table), dark cloth swung through, several objects | I for each object | 10 I | 10 | 0 | 0 | PASS | 16% of the box is masked because of the glossy table |
| 4 | `run_20261219_192245` | Run 2 repeated on brown cardboard: person behind for about 27 s, then 5 reaches | 5 I | 5 I | 5 | 0 | 0 | PASS | No false alarm on cardboard. All 5 entry sides are correct |
| 5 | `run_20261219_192906` | Long dark sleeves waved behind the table, then a yellow object and a marker sheet pushed in | I for each object | 5 I | 5 | 0 | 0 | PASS | Waving the sleeves behind the box raised no alarm |
| 6 | `run_20261219_193444` | Very fast snatches, jar knocked away, bottle put in and taken out | I for each grab, M when the jar is away for 1 s | 14 I, 3 M | 17 | 0 | 0 | PASS | The first snatch raised I but no M: the jar was away for 28 frames, and M needs 30 |
| 7 | `run_20261220_100547` | Two people walking and talking behind the table, then one walking fast close to it | None for walking | 1 I | 1 | 0 | 0 | PASS | Frame 504: a person leaned on the table and a hand came about 1 cm into the back of the box. Borderline, but real. No planned reach is in this recording |
| 8 | `run_20261220_101631` | Water bottle as the exhibit: person close behind it, then bottle taken and put back | 2 I, 1 M | 2 I, 1 M | 3 | 0 | 0 | PASS | 29% of the box is masked, because the bottle is transparent |
| 9 | `run_20261220_101016` | Unrehearsed helper: lights switched off, jar taken in the dark and put back | 2 I, 1 M, 1 B | 2 I, 1 M, 1 B | 4 | 0 | 0 | PASS | B was raised by the dark picture, not by a covered lens. The depth still worked in the dark, so I and M were raised too |
| 10 | `run_20261220_101136` | Jar removed and put back | 2 I, 1 M | 2 I, 1 M | 3 | 0 | 0 | PASS | M came 29 frames after the jar left |
| 11 | `run_20261220_101223` | Lens covered by a hand | 1 B | 1 B | 1 | 0 | 0 | PASS | The recording shows one long cover (frames 71 to 271), not two |
| 12 | `run_20261220_101324` | Jar hidden behind a sheet of paper, then the sheet pushed into the box | 1 H, 1 I | 1 H, 1 I | 2 | 0 | 0 | PASS | The intrusion is the sheet itself. No hand reaching behind the sheet can be seen |
| **Total** | | | | **56 I, 7 M, 1 H, 2 B** | **64** | **2** | **1 thin** | **11 / 12** | |

Five of the true intrusions (Run 2: frames 2290, 2320, 2380 and 2407; Run 3: frame 122) were
clothing, cloth or an arm swinging through the edge of the box, not someone reaching for the
exhibit.

## Where the intrusions entered

A few examples, as printed by `guard.py`:

| Run | Start frame | What entered | Entry side | Closest distance to the exhibit |
|---|---|---|---|---|
| 1 | 735 | Hand | LEFT | 0.017 m |
| 1 | 1552 | Hand | RIGHT | 0.005 m |
| 4 | 1205 | Hand from behind | BACK | 0.012 m |
| 4 | 1427 | Hand | LEFT | 0.029 m |
| 4 | 1563 | Hand | RIGHT | 0.014 m |
| 4 | 1697 | Hand | FRONT | 0.008 m |
| 4 | 1773 | Hand from above | TOP | 0.018 m |
| 5 | 1118 | Yellow object | LEFT | 0.034 m |
| 10 | 171 | Hand taking the jar | LEFT | 0.003 m |
| 12 | 495 | Sheet of paper | FRONT | 0.018 m |

The side is the box face the object is nearest to when the alarm starts. It is less certain when
something large enters near an edge. In Run 2, clothing from a person behind the table was
reported once as BACK, twice as TOP and once as RIGHT.

## Analysed failure: Run 2, frames 134 and 899

**The person did not pass through the box.** They stood about 0.3 to 0.7 m behind its back face.
The flagged points are a thin patch on the white paper beside the jar. While the person was
there, the depth of the paper itself changed: beside the jar it read 4 to 5 cm too close, more
than the 1.5 cm detection threshold, and the open paper in front read 4 to 6 cm too far. Both
returned to normal when the person left. Frame 899 is the same fault.

| Frames | x (m) | y (m) | z (m) | Faces touched |
|---|---|---|---|---|
| 134-569 | -0.11 to 0.08 | 0.13 to 0.298 | 0.00 to 0.05 | bottom only |
| 899-1021 | -0.08 to 0.07 | 0.13 to 0.29 | 0.00 to 0.05 | bottom only |

The box is x -0.14 to 0.16, y 0.00 to 0.30 and z 0.00 to 0.30. A real intrusion from behind would
have come in through the back face. These points only lie on the table. In the first alarm a few
stray points come within 2 mm of the back face, but on average under 1% of the blob is within
1 cm of it.

![Run 2: the flagged patch (red) lies on the white paper beside the jar](run2_paper_fault.png)

**Likely cause:** overexposed, featureless white paper. The paper was very bright in the colour
image (about 200 to 218 out of 255) during both false alarms. After it dropped to about 155, at
around frame 1020, people stood behind the table again with no such error. The infrared images
the depth camera uses were not recorded, so this is not proven.

**Retest:** Run 4 repeated the test with brown cardboard instead of white paper. A person stood
behind the table for about 27 s and there was no false alarm. The other runs on cardboard
(5 to 12) had none either. The fix is therefore in the setup, not in the code: cover the table
with a matte surface that is not white.

## Limitations

Seen in these runs:

- **Thin objects.** In Run 2 a hand held a thin ruler over the jar (about frames 1720 to 1900)
  and no alarm was raised. The camera gave no depth on the ruler in the checked frames. In Run 3
  a transparent ruler did raise two alarms, so thin objects are sometimes seen and sometimes not.
- **Transparent bottle.** In Run 8 only 925 of the bottle's 4214 pixels were steady enough to use,
  and the depth on the bottle changed when a person stood behind it. No false alarm resulted.
- **Short removals.** EXHIBIT_MISSING needs the exhibit to be away for 1 second. Faster swaps
  (Run 2: 15 frames, Run 6: 28 frames) raise only the INTRUSION alarm.
- **Exhibit put back slightly differently.** In Run 9 the jar went back a little out of place and
  left small blobs of up to about 270 px. They never lasted the 3 frames an alarm needs, but this
  is close to a false alarm. Restart the guard after moving the exhibit.
- **A running alarm hides later ones.** In Run 2 the bottle stayed in the box, so the alarm from
  frame 2502 never ended, and later objects were not logged separately.
- **Behind a sheet.** The camera cannot see what happens behind a sheet (Run 12). EXHIBIT_HIDDEN
  reports that the view is blocked, not what is done behind it.

Known from other tests, not seen in these runs:

- **Shadow.** An object close to the camera hides a strip beside it from the depth sensor. A hand
  nearer than about 0.77 m could hide more than half of the jar this way. EXHIBIT_MISSING therefore
  also needs at least 25% of the pixels to be really farther away.
- **Very close sheet.** A sheet so close to the lens that it gives no depth cannot raise
  EXHIBIT_HIDDEN. If it covers less than 60% of the picture, CAMERA_BLOCKED is not raised either.
