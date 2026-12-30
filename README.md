# Exhibit-Guard
CO4204 Mini Project (Category A3), group NeuroSense.

## Project summary
An Intel RealSense depth camera watches an exhibit on a table. A 3-D box
(the "guard volume") is defined around the exhibit. Anything that enters the
box raises an alarm. Because the system uses depth, people walking behind or
beside the box are ignored even when they overlap the exhibit in the 2-D
image. A plain 2-D (colour-only) baseline is included for comparison.

## Project layout
| File / folder     | Purpose                                                    | Phase |
|-------------------|------------------------------------------------------------|-------|
| `camera.py`       | Live RealSense camera + playback of recordings; viewer/recorder | 1 |
| `calibrate.py`    | Chessboard calibration, compared with the factory intrinsics (`calib.json`) | 2 |
| `calib_images/`   | Chessboard photos (not in git) and `factory.json` (in git)  | 2 |
| `setup_volume.py` | Locate the table with ArUco + solvePnP, define the 3-D guard box (saved to `config.json`) | 3 |
| `make_targets.py` | Generates the printable marker and chessboard in `docs/`   | 2-3 |
| `guard.py`        | Main guard loop and alarm                                  | 4-6 |
| `dashboard.py`    | Web page for `guard.py --dashboard` (display only) | 4-6 |
| `baseline_2d.py`  | 2-D colour-only baseline for comparison                    | 7 |
| `config.json`     | Saved settings (guard box etc.)                            | 3 |
| `logs/`           | Alarm logs                                                 | 4-6 |
| `recordings/`     | Recordings made with `camera.py` (one folder per run)      | 1 |

## Setup (Windows, PowerShell)
1. Install **Python 3.13** (64-bit) from python.org.
2. Install the **Intel RealSense SDK 2.0** (v2.59 or later) from
   <https://github.com/IntelRealSense/librealsense/releases>
   (`Intel.RealSense.SDK-WIN10-<version>.exe`). This also installs
   **Intel RealSense Viewer**.
3. Plug the camera into a **USB 3** port and open **RealSense Viewer**.
   Turn on the *Stereo Module* (depth) and *RGB Camera* and check both
   images appear. Close RealSense Viewer afterwards - only one program can
   use the camera at a time.
4. In the project folder, create the virtual environment and install the
   libraries:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   If PowerShell refuses to run `Activate.ps1`, run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

## Running camera.py
With the venv active:
```powershell
python camera.py
```
- A window shows the colour image (left) and depth (right, 0-3 m:
  blue = near, red = far, black = no reading).
- The distance at the centre cross is shown in the top-left corner.
- The camera matrix `K`, distortion coefficients and depth scale are printed
  in the terminal.
- Depth is streamed at 848x480 and aligned to the 640x480 colour image. `--filters` (also in `guard.py`)
  smooths it (spatial + temporal filter, no hole filling): less noise, but a lower frame rate.
- **r** starts/stops recording (no length limit). Each recording is a folder
  `recordings/run_<date>_<time>/` containing:
  - `meta.npz` - K, dist, depth scale, fps, total frame count and whether the filters were on
  - `colour.mp4` - the colour frames (MPEG-4 video, slightly lossy)
  - `chunk_000.npz`, `chunk_001.npz`, ... - depth, 300 frames (10 s) each,
    exact raw values compressed with zlib, plus the camera timestamp (ms)
    of every frame, so dropped frames and real elapsed time can be measured

  Frames are written to disk every 10 s in the background while recording,
  so memory use stays low. A two-minute run takes about 1-1.3 GB.
- **Esc** quits (a recording in progress is saved first).

To play back a recording without the camera, pass the run folder:
```powershell
python camera.py --play recordings\run_20261216_143000
```

## Lab procedure (Phases 2-6)
Before the lab, print `docs/chessboard_9x6.png` and `docs/aruco_4x4_50_id0.png`
at 100 % scale (no "fit to page"). Tape the chessboard to something flat and stiff
(clipboard, cardboard). Measure with a ruler:
- the side of **one chessboard square**, in metres (e.g. `0.025`)
- the side of the marker's **black square** (not the white margin), in metres (e.g. `0.098`)

**1. Capture calibration images** (about 10 minutes)
```powershell
python calibrate.py --capture
```
Hold the board in front of the camera. When it is found, coloured corners are drawn;
press **SPACE** to save. Take 15-25 images: tilt the board in different directions
(up to ~45 deg), near and far, and move it so that, over all the images, it has
covered the image corners and edges, not just the middle. Keep it still when you
press SPACE (blur ruins images). **Esc** quits. The camera's factory K and dist are
saved to `calib_images/factory.json`.

**2. Compute the calibration**
```powershell
python calibrate.py --compute --square 0.025
```
Prints the overall RMS reprojection error (below ~0.5 px is good), the error of each
image, K, dist, and a comparison with the factory values. Images marked
`<-- CHECK` have more than twice the median error: look at them, delete the bad ones
and run `--compute` again. Results go to `calib.json`. Note the comparison table for
the report.

**3. Set up the guard volume**
Put the exhibit on the table and the marker flat on the table in front of it, with
the marker's top edge towards the exhibit. Fix the camera where it will stay.
```powershell
python setup_volume.py --marker 0.098                      # factory intrinsics
python setup_volume.py --marker 0.098 --intrinsics calib   # or: calib.json
```
- Check the axes on the marker: red = x along the table, green = y towards the
  exhibit, blue = z up.
- Press **p** with everything still: the pose is averaged over 30 frames
  (outlier frames are rejected) and the marker reprojection error is shown.
- Move/resize the box (1 cm per key): **a/d** x, **w/s** y, **r/f** up/down,
  **+/-** height, **[ ]** width, **; '** depth. The limits are shown on screen.
- **S** (capital) saves `config.json`; **Esc** quits without saving.

Do not move the camera or the table after this; if you do, run step 3 again.
You may remove the marker once `config.json` is saved.

**4. Run the guard**
```powershell
python guard.py
```
Keep the box empty for the first 2 seconds while the background is learned.
A siren sounds while the alarm is on; `--mute` turns it off, and `--sound` turns it on for `--play` recordings.

What each state on the screen means:

| State | Meaning | Siren | What to do |
|---|---|---|---|
| CLEAR | Nothing near the exhibit | no | - |
| WARNING | Something is within 10 cm of the box (sides, front, back or top), but not inside it | no | Watch |
| ALARM | Something is inside the box | yes | Check the exhibit |
| EXHIBIT MISSING | For 1 second, more than half of the exhibit's pixels were farther away than before or had no depth, and at least a quarter were really farther (a hand's shadow only removes depth). It clears when the exhibit is back in its place | yes | Check the exhibit |
| EXHIBIT HIDDEN | For 2 seconds, something in front of the box (for example a sheet of paper, or a person) covered more than half of the exhibit. It clears after 1 second with a free view | yes | Look at the exhibit, clear the view |
| CAMERA BLOCKED | For 1 second the lens was covered, or the picture was almost black | yes | Uncover the camera, check the lights |
| CAMERA MOVED | The picture has shifted by more than 6 px or turned by more than 1 degree. It stays on | yes | Run `setup_volume.py` again, then restart the guard |

The green outline is the exhibit, the yellow box is the warning zone, and the thicker box is the
guard box. An object put in the exhibit's place is not reported as EXHIBIT MISSING if it is as
close to the camera as the exhibit was, but taking the exhibit still raises the ALARM.
CAMERA BLOCKED has priority over EXHIBIT HIDDEN: only one of them is shown when both are true.
Something too close to the camera to be measured gives no depth, so it cannot raise EXHIBIT HIDDEN;
it raises CAMERA BLOCKED if it covers most of the picture.

When an ALARM ends, the guard prints where the object entered and how close it came, for example
`entered from LEFT, closest 0.032 m from exhibit`. The closest point is a dot on the alarm image.
Every event is written to `logs/events.csv`, with an image from its start. If `events.csv` still
has the old columns, it is renamed to `events_old_<time>.csv` and a new file is started.

| Flag | Effect |
|---|---|
| `--warn-margin 0.15` | Warning zone of 15 cm instead of 10 cm; `0` turns it off |
| `--no-exhibit-check` | No EXHIBIT MISSING alarm |
| `--no-hidden-check` | No EXHIBIT HIDDEN alarm |
| `--no-camera-check` | No CAMERA BLOCKED and CAMERA MOVED alarms |
| `--debug` | Print the measured camera shift at every check |
| `--dashboard` | Dashboard in the web browser instead of the plain window (see below) |

To test EXHIBIT MISSING without a camera, use a synthetic run where the exhibit disappears halfway:
```powershell
python make_fake_run.py --remove-exhibit
python guard.py --play recordings/fake_run_removed --config recordings/fake_run_removed/config.json
```

### Dashboard
`--dashboard` shows the guard in the web browser: the camera view, the status, details of the last
intrusion, counters, system health, a chart of events per minute, and a list of events with their
saved images. It only changes the display; detection, siren, logs and saved images stay the same.
It uses Python's own web server, so nothing extra has to be installed.
```powershell
python guard.py --dashboard
python guard.py --play recordings/fake_run --config recordings/fake_run/config.json --dashboard
```
The second command needs no camera (create the recording first with `python make_fake_run.py`).

- The page opens by itself. Its address is printed in the terminal, normally <http://127.0.0.1:8000/>
  (the next free port up to 8009 is used if 8000 is busy). Only this computer can open it.
- During any alarm the whole page blinks red, once per second. It is never faster, because fast red
  flashing can trigger seizures. If Windows is set to show no animations, the page is steady red
  instead. A WARNING only gives an amber edge.
- **Stop guard** on the page ends the guard like Esc does in the plain window. The results stay
  visible until **Close program** (or **Ctrl+C** in the terminal). The same happens when a recording ends.
- **Ctrl+C** while guarding ends everything at once. Closing the browser tab does not stop the guard.
- **Show ignored pixels** shows the unstable pixels that the detection leaves out. If more than 25 %
  of the box is masked, the page says "Check setup".
- With `--play`, the event times are those of the recording.
- `--dashboard` cannot be used together with `--no-display`.

### Rehearsing at home with a webcam
To rehearse the calibration (steps 1-2), use the laptop webcam. Its images go to
`calib_images/webcam/` and its result to `calib_webcam.json`, so they never mix with
the RealSense files. A webcam has no factory values, so there is no comparison table.
```powershell
python calibrate.py --capture --webcam 0
python calibrate.py --compute --square 0.025 --source webcam
```
If webcam `0` does not open, try `--webcam 1`.

To test setup_volume.py (step 3):
```powershell
python setup_volume.py --marker 0.098 --webcam 0
```
This uses an approximate camera matrix (fx = fy = 0.9 x image width), so the
distances are only roughly right. It is for checking the program, not for real use.
Save with `--out config_webcam.json` so the real `config.json` is not overwritten.

## Libraries and versions
Only these libraries are used (see `requirements.txt`):

| Library        | Version      | Used for                          |
|----------------|--------------|-----------------------------------|
| Python         | 3.13         |                                   |
| opencv-python  | 4.14.0.94    | image processing, display, ArUco  |
| numpy          | 2.5.5        | arrays and maths                  |
| pyrealsense2   | 2.59.2       | Intel RealSense camera access     |

Note: this is `opencv-python`, **not** `opencv-contrib-python`. ArUco
detection uses `cv2.aruco.ArucoDetector` and `cv2.solvePnP`.
