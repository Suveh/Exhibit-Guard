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
| `calibrate.py`    | Camera calibration check                                   | 2 |
| `setup_volume.py` | Locate the table with ArUco + solvePnP, define the 3-D guard box (saved to `config.json`) | 3 |
| `guard.py`        | Main guard loop and alarm                                  | 4-6 |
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
- **r** starts/stops recording (no length limit). Each recording is a folder
  `recordings/run_<date>_<time>/` containing:
  - `meta.npz` - K, dist, depth scale, fps and total frame count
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
