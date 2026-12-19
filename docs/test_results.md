# Test results: three recorded runs, 19 December 2026

**24 alarms: 22 true, 2 false.** Five of the 22 true alarms were clothing or an arm swinging
through the edge of the box, not someone reaching for the exhibit. One test object, a thin
ruler, was probably missed.

## Summary

| Run | Folder | Alarms | True | False | What triggered each (start frame) | Notes |
|---|---|---|---|---|---|---|
| 1 | `run_20261219_173034` | 6 | 6 | 0 | 735 hand; 818 hand takes the jar; 884 hand returns the jar; 1304, 1552, 1680 the three planned reaches | The first three reaches were not in the script |
| 2 | `run_20261219_183224` | 8 | 6 | 2 | **134, 899 depth error on the white paper (false)**; 2066 hand-held dark object; 2290, 2320, 2380, 2407 dark clothing or arm of a person behind the table; 2502 hand takes the jar and leaves a bottle | The last alarm never ends. Thin ruler probably missed at about frames 1720-1900 |
| 3 | `run_20261219_184703` | 10 | 10 | 0 | 122 swinging dark cloth; 845 bottle; 1045, 1085 transparent ruler; 1164 yellow object; 1255 hand with a thin stick; 1307 dark flat object; 1438, 1515 yellow object; 1673 sheet of paper | 16% of the box is masked |
| **Total** | | **24** | **22** | **2** | | |

TRUE means a real object was inside the box, whether or not the person meant to enter it.
All runs used the same `config.json`, with the depth filters off.

## Where each alarm was in the box

Positions are in the marker frame, in metres. The box is x -0.14 to 0.16 (left to right),
y 0.00 to 0.30 (front to back) and z 0.00 to 0.30 (up). Ranges cover every blob frame of the
alarm. Only points inside the box are counted, so a value equal to a limit means the object
crossed, or reached, that face.

### Run 2 (`run_20261219_183224`)

| Frames | x | y | z | Faces touched | Verdict |
|---|---|---|---|---|---|
| 134-569 | -0.11 to 0.08 | 0.13 to 0.298 | 0.00 to 0.05 | bottom only (1) | **FALSE** |
| 899-1021 | -0.08 to 0.07 | 0.13 to 0.29 | 0.00 to 0.05 | bottom only | **FALSE** |
| 2066-2120 | -0.14 to 0.02 | 0.00 to 0.30 | 0.06 to 0.22 | left, front, back | TRUE |
| 2290-2313 | -0.14 to 0.16 | 0.02 to 0.30 | 0.20 to 0.30 | **back**, top, left, right | TRUE, clothing |
| 2320-2348 | -0.14 to 0.16 | 0.10 to 0.30 | 0.17 to 0.30 | **back**, top, left, right | TRUE, clothing |
| 2380-2403 | -0.11 to 0.16 | 0.15 to 0.30 | 0.24 to 0.30 | **back**, top, right | TRUE, clothing |
| 2407-2427 | 0.08 to 0.16 | 0.19 to 0.30 | 0.09 to 0.30 | **back**, right, top | TRUE, clothing |
| 2502-end | -0.14 to 0.16 | 0.00 to 0.30 | 0.00 to 0.30 | all (2) | TRUE |

(1) A few stray points come within 2 mm of the back face, but on average under 1% of the blob
is within 1 cm of it.
(2) Includes a sheet of paper pushed in at about frame 3007. The bottle alone is about
x -0.04 to 0.05, y 0.15 to 0.25.

### Run 3 (`run_20261219_184703`)

| Frames | x | y | z | Faces touched | Verdict |
|---|---|---|---|---|---|
| 122-144 | -0.14 to 0.05 | 0.00 to 0.30 | 0.11 to 0.30 | left, front, **back**, top | TRUE, clothing |
| 845-999 | -0.14 to 0.05 | 0.00 to 0.30 | 0.00 to 0.27 | left, front | TRUE |
| 1045-1069 | -0.12 to -0.05 | 0.13 to 0.28 | 0.00 to 0.05 | bottom only | TRUE, indirect (3) |
| 1085-1107 | -0.08 to 0.00 | 0.06 to 0.11 | 0.09 to 0.14 | none | TRUE |
| 1164-1216 | -0.14 to 0.03 | 0.00 to 0.26 | 0.00 to 0.20 | left, front | TRUE |
| 1255-1275 | -0.14 to -0.09 | 0.02 to 0.17 | 0.08 to 0.17 | left | TRUE |
| 1307-1394 | -0.14 to 0.02 | 0.01 to 0.30 | 0.06 to 0.20 | left, back | TRUE |
| 1438-1487 | -0.14 to -0.02 | 0.00 to 0.22 | 0.08 to 0.16 | left, front | TRUE |
| 1515-1562 | -0.14 to -0.09 | 0.04 to 0.17 | 0.07 to 0.21 | left | TRUE |
| 1673-1789 | -0.14 to 0.09 | 0.00 to 0.30 | 0.07 to 0.30 | left, front, back, top | TRUE |

(3) The ruler reaches the jar in the colour image, but the flagged points are on the table
next to it. The real object caused the alarm through a depth error, not a direct measurement.

### Run 1 (`run_20261219_173034`)

| Frames | x | y | z | Verdict |
|---|---|---|---|---|
| 735-798 | -0.14 to -0.04 | 0.08 to 0.26 | 0.00 to 0.09 | TRUE |
| 818-879 | -0.14 to 0.01 | 0.12 to 0.26 | 0.00 to 0.13 | TRUE |
| 884-933 | -0.14 to 0.00 | 0.08 to 0.26 | 0.00 to 0.13 | TRUE |
| 1304-1394 | -0.14 to 0.07 | 0.00 to 0.23 | 0.00 to 0.16 | TRUE |
| 1552-1642 | -0.03 to 0.16 | 0.09 to 0.30 | 0.00 to 0.12 | TRUE |
| 1680-1760 | -0.08 to 0.04 | 0.16 to 0.30 | 0.00 to 0.11 | TRUE |

## Findings

### 1. The alarms about 4 s into Runs 2 and 3 have different causes

**Run 2, frame 134: false. The person did not pass through the box.** They stood about 0.3 to
0.7 m behind its back face. The flagged points are a thin patch on the white paper beside the
jar. While the person was there, the depth of the paper itself changed: beside the jar it read
4 to 5 cm too close, more than the 1.5 cm detection threshold, and the open paper in front read
4 to 6 cm too far. Both returned to normal when the person left. Frame 899 is the same fault.

The likely cause is overexposed, featureless white paper. The paper was very bright in the
colour image (about 200 to 218 out of 255) during both false alarms. After it dropped to about
155, at around frame 1020, people stood behind the table again with no such error. The
infrared images the depth camera uses were not recorded, so this is not proven.

**Run 3, frame 122: true, but not a person walking through.** A person at the left of the table
swung a dark cloth, which entered at the front left and left through the back of the box.

![Run 2, frame 134](alarm_run183224_frame134.png)
![Run 2, frame 899](alarm_run183224_frame899.png)
![Run 3, frame 122](alarm_run184703_frame122.png)

### 2. Clothing crossed the back of the box four times in Run 2

At frames 2290, 2320, 2380 and 2407 a person stood close behind the table, and their dark
clothing or arm swung over it. The first two went well inside (up to 28 cm and 20 cm past the
back face). The last two are borderline: most of the points are within about 5 cm of the back
face.

![Run 2, frame 2290](alarm_run183224_frame2290.png)
![Run 2, frame 2320](alarm_run183224_frame2320.png)
![Run 2, frame 2380](alarm_run183224_frame2380.png)
![Run 2, frame 2407](alarm_run183224_frame2407.png)

### 3. The alarm from frame 2502 never ends because the exhibit was swapped

A hand took the jar (about frame 2515) and put a water bottle in its place (about frame 2530).
The bottle stayed until the recording ended. It was not there when the background was learned,
so the alarm correctly stays on. The camera was not bumped: the door lock is at the same pixel
in the first and last frames. While this alarm is on, later intrusions, such as the sheet of
paper at frame 3007, are not logged separately.

![Run 2, frame 2502](alarm_run183224_frame2502.png)

### 4. Run 3 masks 16% of the box because of the bare table, not a person

Nobody was in view while the background was learned. In this run the white paper had been
removed, leaving the bare blue table, and the image was darker (mean brightness 57, against 93
and 99 in Runs 1 and 2). Many table pixels had no depth reading in more than 10% of the learning
frames. As a result 36% of the table part of the box is masked, against 19% in Run 1 and 6% in
Run 2. The glossy surface and low light are the likely reason.

![Run 3 mask](masked_run184703.png)

### 5. The camera moved slightly between runs

| Compared with Run 1 | Shift of the door lock and door mark |
|---|---|
| Run 2 | 3 px left, 2 px up |
| Run 3 | 4 px left, 1 px up |

This is about 0.3 to 0.4 degrees, or 6 to 7 mm at the exhibit, so the box is still usable. The
camera did not move during any of the runs.

![Door lock in the three runs](camera_shift_runs.png)

### 6. The back of the box does not reach past the table

| Run | Back edge of the table (y) | Table beyond the box (box ends at y = 0.30) |
|---|---|---|
| 1 | 0.35 m | 5 cm |
| 2 | 0.37 m | 7 cm |
| 3 | 0.36 m (0.34 to 0.38) | 6 cm |

These are accurate to about 2 cm. A person standing upright behind the table is therefore
outside the box. They enter it only by leaning or swinging something over the table.

### 7. Probable missed intrusion: a thin ruler

In Run 2, at about frames 1720 to 1900, a hand held a thin ruler over the jar and no alarm was
raised. The hand was outside the box, level with it from front to back, so the ruler was almost
certainly inside. In the checked frames 1720, 1740 and 1880 the camera gave no depth points on
it at all. One frame (1783) did show a 201 px blob, but an alarm needs three frames in a row.

## Suggested next steps

1. Cover the table with a matte, patterned, non-white surface. This should help with both the
   false alarms and the masked area.
2. Keep loose clothing away from the table in the scripted "walk behind" part.
3. Restart `guard.py` after the exhibit has been moved or replaced.

## Method

Each recording was replayed through the unchanged detection code, which gave the same alarms as
the images saved in `logs/`. Verdicts come from the colour video and the 3-D points together.
The annotated images show the box, the flagged pixels (red) and the ignored pixels (blue tint).
Most show the alarm at its largest blob, so the frame number printed on an image can be later
than the start frame in its file name.
