"""Phase 3: find the table with an ArUco marker and define the 3-D guard box.

What this does:
  1. Finds ArUco marker id 0 (dictionary DICT_4X4_50) lying flat on the table.
  2. cv2.solvePnP gives the marker's pose: rvec, tvec such that
         P_camera = R(rvec) @ P_marker + tvec
     The marker frame ("world" for guard.py) is centred on the marker:
         x = to the right along the marker's top edge (red axis)
         y = towards the marker's top edge             (green axis)
         z = up, out of the table, towards the camera  (blue axis)
     Lay the marker with its top edge pointing at the exhibit, so +y points from the
     marker to the exhibit.
  3. Press 'p' to average the pose over 30 frames (a single frame is a bit noisy).
  4. Move and resize the box with the keys until it surrounds the exhibit.
  5. Press 'S' (capital) to save config.json, which guard.py reads.

Usage:
    python setup_volume.py --marker 0.098                         RealSense, factory K
    python setup_volume.py --marker 0.098 --intrinsics calib      RealSense, K from calib.json
    python setup_volume.py --marker 0.098 --webcam 0              laptop webcam (testing only)

--marker is the side of the BLACK square of the printed marker, in metres, measured with
a ruler (not including the white margin).
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from guard import BOX_EDGES, project_box   # the same box geometry guard.py uses

MARKER_ID = 0
AVERAGE_FRAMES = 30         # frames averaged when 'p' is pressed
# A frame is rejected from the average if its marker position is more than 1 cm from the
# median position, or its rotation is more than 5 degrees from the average rotation.
# At ~1 m a good marker detection jitters by a few mm and well under a degree, so only
# real glitches (a mis-detected corner, the pose "flipping") exceed these limits.
REJECT_DISTANCE = 0.01      # metres
REJECT_ANGLE = 5.0          # degrees
STEP = 0.01                 # box adjustment per key press: 1 cm
MIN_SIZE = 0.02             # the box is never made smaller than 2 cm in any direction
DEFAULT_BOX = {"x": [-0.15, 0.15], "y": [0.05, 0.35], "z": [0.0, 0.30]}
CALIB_JSON = "calib.json"

INSTRUCTIONS = """
==================== setup_volume.py ====================
1. Lay the marker flat on the table in front of the exhibit, top edge towards the exhibit.
2. Check the axes drawn on the marker:
     red = x (along the table), green = y (towards the exhibit), blue = z (up).
3. Keep the camera and marker still and press  p  to average the pose over 30 frames.
   Check the marker reprojection error shown (below ~1 px is good).
4. Adjust the box (1 cm per press) until it surrounds the exhibit:
     a / d   move left / right      (x)
     w / s   move away / closer     (y)
     r / f   move up / down         (z; the bottom moves, the height stays)
     + / -   taller / shorter       (the top moves)
     ] / [   wider / narrower       (x size)
     ' / ;   deeper / shallower     (y size)
5. Press  S  (capital, Shift+s) to save config.json.   Esc quits without saving.
=========================================================
"""


# ---------------------------------------------------------------------------------------
# Image sources
# ---------------------------------------------------------------------------------------

class RealSenseSource:
    """Colour frames from the RealSense (camera.py's Camera); K and dist are the factory values."""

    def __init__(self):
        """Open the RealSense camera."""
        from camera import Camera   # imported here so --webcam works without a RealSense
        self.cam = Camera()
        self.K, self.dist = self.cam.K, self.cam.dist

    def read(self):
        """Return the next colour frame (BGR uint8)."""
        colour, _ = self.cam.read()
        return colour

    def stop(self):
        """Stop the camera."""
        self.cam.stop()


class WebcamSource:
    """Colour frames from an ordinary webcam, with an APPROXIMATE K (for testing at home only)."""

    def __init__(self, index):
        """Open webcam number `index` and make up a rough camera matrix for it."""
        # CAP_DSHOW opens webcams much faster than the default backend on Windows.
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.video = cv2.VideoCapture(index, backend)
        if not self.video.isOpened():
            raise RuntimeError(f"Could not open webcam {index}.")
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        height, width = self.read().shape[:2]
        self.K = approximate_K(width, height)
        self.dist = np.zeros(5)   # assume no lens distortion
        print("WARNING: webcam mode uses an APPROXIMATE camera matrix "
              f"(fx = fy = 0.9 * {width} = {self.K[0, 0]:.0f} px, centre = image centre).")
        print("         Distances will be off by maybe 10-30 %. Use this only for testing the program.")

    def read(self):
        """Return the next colour frame (BGR uint8)."""
        ok, frame = self.video.read()
        if not ok:
            raise RuntimeError("Could not read from the webcam.")
        return frame

    def stop(self):
        """Release the webcam."""
        self.video.release()


def approximate_K(width, height):
    """A rough camera matrix for an unknown webcam: fx = fy = 0.9 * width, centre = image centre.

    0.9 * width corresponds to a horizontal field of view of about 58 degrees, which is
    typical for laptop webcams.
    """
    f = 0.9 * width
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


def load_calib(path=CALIB_JSON):
    """Load K, dist and the image size from calib.json (written by calibrate.py --compute)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found. Run calibrate.py --compute first, "
                                "or use --intrinsics factory.")
    with open(path) as f:
        calib = json.load(f)
    return np.array(calib["K"], dtype=np.float64), np.array(calib["dist"], dtype=np.float64), calib["image_size"]


# ---------------------------------------------------------------------------------------
# Marker detection and pose
# ---------------------------------------------------------------------------------------

def make_detector():
    """An ArUco detector for the DICT_4X4_50 dictionary.

    cornerRefinementMethod = SUBPIX refines each detected corner to sub-pixel accuracy,
    which makes the pose noticeably steadier.
    """
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, params)


def find_marker(detector, image):
    """Return the 4x2 pixel corners of marker MARKER_ID (order TL, TR, BR, BL), or None."""
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return None
    for marker_corners, marker_id in zip(corners, ids.ravel()):
        if marker_id == MARKER_ID:
            return marker_corners.reshape(4, 2)
    return None


def marker_object_points(size):
    """The 4 marker corners in the marker frame (metres), order TL, TR, BR, BL.

    The marker centre is the origin and the marker lies in the z = 0 plane. This order
    is the one SOLVEPNP_IPPE_SQUARE requires, and the one ArucoDetector returns.
    """
    h = size / 2.0
    return np.array([[-h, h, 0.0],    # top-left
                     [h, h, 0.0],     # top-right
                     [h, -h, 0.0],    # bottom-right
                     [-h, -h, 0.0]])  # bottom-left


def marker_pose(corners, size, K, dist):
    """Pose of the marker from its 4 pixel corners: (rvec, tvec) as 3-vectors, or None.

    SOLVEPNP_IPPE_SQUARE is a solver made specially for a flat square seen by a camera,
    which is exactly an ArUco marker.
    """
    ok, rvec, tvec = cv2.solvePnP(marker_object_points(size), corners.astype(np.float64),
                                  K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    return rvec.ravel(), tvec.ravel()


def reprojection_error(corners, size, rvec, tvec, K, dist):
    """RMS distance (pixels) between the detected corners and the corners projected with the pose."""
    projected, _ = cv2.projectPoints(marker_object_points(size), rvec, tvec, K, dist)
    return float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - corners) ** 2, axis=1))))


def mean_rotation(rvecs):
    """Average of several rotations (given as rvecs), returned as a 3x3 matrix.

    Rotation vectors cannot simply be averaged in general, so we average the 3x3 rotation
    matrices instead. The average of rotation matrices is no longer exactly a rotation, so
    the SVD finds the closest true rotation matrix to it.
    """
    mean = np.mean([cv2.Rodrigues(r)[0] for r in rvecs], axis=0)
    U, _, Vt = np.linalg.svd(mean)
    R = U @ Vt
    if np.linalg.det(R) < 0:      # a reflection, not a rotation: flip the last axis
        U[:, -1] *= -1
        R = U @ Vt
    return R


def rotation_angle(R1, R2):
    """Angle in degrees of the rotation that turns R1 into R2."""
    cos = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def average_poses(rvecs, tvecs):
    """Average several marker poses, ignoring outliers.

    Step 1: reject frames whose translation is more than REJECT_DISTANCE from the median
            translation (the median is not pulled around by a few bad frames).
    Step 2: average the rotations of the remaining frames, then also reject frames whose
            rotation is more than REJECT_ANGLE from that average (e.g. a pose "flip").
    Returns (rvec, tvec, keep): the averaged pose and a boolean array of the frames kept.
    """
    rvecs, tvecs = np.array(rvecs), np.array(tvecs)
    median_t = np.median(tvecs, axis=0)
    keep = np.linalg.norm(tvecs - median_t, axis=1) <= REJECT_DISTANCE

    if keep.any():
        R_first = mean_rotation(rvecs[keep])
        angles = np.array([rotation_angle(R_first, cv2.Rodrigues(r)[0]) for r in rvecs])
        keep &= angles <= REJECT_ANGLE
    if not keep.any():
        return None, None, keep

    R = mean_rotation(rvecs[keep])
    rvec = cv2.Rodrigues(R)[0].ravel()
    tvec = np.mean(tvecs[keep], axis=0)
    return rvec, tvec, keep


# ---------------------------------------------------------------------------------------
# The guard box
# ---------------------------------------------------------------------------------------

def adjust_box(box, key):
    """Return a new box changed by one key press (STEP = 1 cm). Unknown keys change nothing.

    The box is a dict {"x": [min, max], "y": [min, max], "z": [min, max]} in metres,
    in the marker frame - the same format guard.py reads.
    """
    (x0, x1), (y0, y1), (z0, z1) = box["x"], box["y"], box["z"]
    k = chr(key) if 0 <= key < 256 else ""
    if k == "a":   x0, x1 = x0 - STEP, x1 - STEP          # move left
    elif k == "d": x0, x1 = x0 + STEP, x1 + STEP          # move right
    elif k == "w": y0, y1 = y0 + STEP, y1 + STEP          # move away (towards +y)
    elif k == "s": y0, y1 = y0 - STEP, y1 - STEP          # move closer
    elif k == "r": z0, z1 = z0 + STEP, z1 + STEP          # move up
    elif k == "f": z0, z1 = z0 - STEP, z1 - STEP          # move down
    elif k in ("+", "="): z1 += STEP                         # taller ('=' is '+' without Shift)
    elif k in ("-", "_"): z1 = max(z1 - STEP, z0 + MIN_SIZE)    # shorter
    elif k == "]": x0, x1 = x0 - STEP / 2, x1 + STEP / 2  # wider, about the centre
    elif k == "[":
        if x1 - x0 - STEP >= MIN_SIZE: x0, x1 = x0 + STEP / 2, x1 - STEP / 2
    elif k == "'": y0, y1 = y0 - STEP / 2, y1 + STEP / 2  # deeper, about the centre
    elif k == ";":
        if y1 - y0 - STEP >= MIN_SIZE: y0, y1 = y0 + STEP / 2, y1 - STEP / 2
    # Round to 0.1 mm so repeated +0.01 steps do not pile up tiny float errors (0.30000000004).
    return {"x": [round(x0, 4), round(x1, 4)],
            "y": [round(y0, 4), round(y1, 4)],
            "z": [round(z0, 4), round(z1, 4)]}


def draw_box(view, box, rvec, tvec, K, dist, colour):
    """Draw the 12 edges of the 3-D box on the image."""
    pts = np.round(project_box(box, rvec, tvec, K, dist)).astype(int)
    for i, j in BOX_EDGES:
        cv2.line(view, tuple(pts[i]), tuple(pts[j]), colour, 2)


def build_config(K, dist, rvec, tvec, box, marker_size, intrinsics, image_size, marker_error):
    """The config.json contents: the keys guard.py reads (K, dist, rvec, tvec, box) plus extras."""
    return {"K": np.asarray(K, dtype=float).tolist(),
            "dist": np.ravel(dist).astype(float).tolist(),
            "rvec": np.ravel(rvec).astype(float).tolist(),
            "tvec": np.ravel(tvec).astype(float).tolist(),
            "box": box,
            "marker_size": marker_size,
            "intrinsics": intrinsics,
            "image_size": list(image_size),
            "marker_reprojection_error_px": round(float(marker_error), 4),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_config(config, path):
    """Write the config dict to a JSON file."""
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


# ---------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------

def put_lines(image, lines, y=22, colour=(255, 255, 255)):
    """Write several lines of text, with a dark outline so they show on any background."""
    for line in lines:
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        y += 20


def main():
    """Open the source, then show the marker pose and box until 'S' saves or Esc quits."""
    parser = argparse.ArgumentParser(description="Exhibit Guard: define the 3-D guard box (Phase 3)")
    parser.add_argument("--marker", type=float, required=True,
                        help="measured side of the marker's black square, in metres (e.g. 0.098)")
    parser.add_argument("--webcam", type=int, metavar="INDEX",
                        help="use webcam INDEX instead of the RealSense (approximate K; testing only)")
    parser.add_argument("--intrinsics", choices=["factory", "calib"], default="factory",
                        help="RealSense K and dist: the camera's factory values or calib.json (default factory)")
    parser.add_argument("--out", default="config.json", help="file to save (default config.json)")
    args = parser.parse_args()
    if args.webcam is not None and args.intrinsics == "calib":
        parser.error("--intrinsics calib is for the RealSense; calib.json does not describe your webcam.")

    try:
        source = WebcamSource(args.webcam) if args.webcam is not None else RealSenseSource()
    except RuntimeError as e:
        print(f"Could not open camera: {e}")
        return

    K, dist = source.K, source.dist
    intrinsics = "webcam-approx" if args.webcam is not None else "factory"
    frame = source.read()
    height, width = frame.shape[:2]
    if args.intrinsics == "calib":
        K, dist, calib_size = load_calib()
        intrinsics = "calib"
        if list(calib_size) != [width, height]:
            print(f"WARNING: calib.json is for {calib_size[0]}x{calib_size[1]} images "
                  f"but the camera gives {width}x{height}; K will be wrong.")

    np.set_printoptions(precision=4, suppress=True)
    print(INSTRUCTIONS)
    print(f"Intrinsics: {intrinsics}   image {width}x{height}   marker {args.marker * 1000:.1f} mm")
    print("K =\n", K, "\ndist =", np.ravel(dist))

    detector = make_detector()
    box = dict(DEFAULT_BOX)
    collecting = False                 # True while gathering the 30 frames after 'p'
    rvecs, tvecs, corner_list = [], [], []
    pose = None                        # averaged (rvec, tvec) once 'p' has finished
    pose_error = 0.0                   # marker reprojection error of the averaged pose
    message, message_until = "", 0.0
    window = "setup_volume (S = save, Esc = quit)"

    try:
        while True:
            frame = source.read()
            view = frame.copy()
            corners = find_marker(detector, frame)
            live = marker_pose(corners, args.marker, K, dist) if corners is not None else None

            if corners is not None:
                cv2.polylines(view, [np.round(corners).astype(int)], True, (255, 255, 0), 1)
            if live is not None:
                # Axes as long as the marker: red = x, green = y, blue = z.
                cv2.drawFrameAxes(view, K, dist, live[0], live[1], args.marker * 0.5)

            # Gather frames for the average after 'p'.
            if collecting and live is not None:
                rvecs.append(live[0])
                tvecs.append(live[1])
                corner_list.append(corners)
                if len(rvecs) >= AVERAGE_FRAMES:
                    collecting = False
                    rvec, tvec, keep = average_poses(rvecs, tvecs)
                    if rvec is None:
                        message = "pose average failed (too much movement) - press p again"
                    else:
                        errors = [reprojection_error(c, args.marker, rvec, tvec, K, dist)
                                  for c, k in zip(corner_list, keep) if k]
                        pose, pose_error = (rvec, tvec), float(np.mean(errors))
                        message = f"pose averaged: kept {keep.sum()}/{len(keep)} frames"
                        print(f"Averaged pose from {keep.sum()} of {len(keep)} frames "
                              f"({len(keep) - keep.sum()} rejected as outliers).")
                        print(f"  rvec = {rvec}\n  tvec = {tvec}  (marker {np.linalg.norm(tvec):.3f} m from camera)")
                        print(f"  marker reprojection error = {pose_error:.2f} px")
                    message_until = time.time() + 3

            # The box: green with the averaged pose (what gets saved), yellow preview with
            # the live pose before 'p' has been pressed.
            if pose is not None:
                draw_box(view, box, pose[0], pose[1], K, dist, (0, 255, 0))
            elif live is not None:
                draw_box(view, box, live[0], live[1], K, dist, (0, 255, 255))

            if collecting:
                status = f"averaging... {len(rvecs)}/{AVERAGE_FRAMES} - keep still"
            elif pose is not None:
                status = f"pose averaged (reprojection error {pose_error:.2f} px)  p = redo"
            elif corners is None:
                status = f"marker id {MARKER_ID} not found"
            else:
                status = "marker found - press p to average the pose (box preview in yellow)"
            put_lines(view, [status,
                             f"x {box['x'][0]:+.3f} .. {box['x'][1]:+.3f} m   width  {box['x'][1] - box['x'][0]:.2f}",
                             f"y {box['y'][0]:+.3f} .. {box['y'][1]:+.3f} m   depth  {box['y'][1] - box['y'][0]:.2f}",
                             f"z {box['z'][0]:+.3f} .. {box['z'][1]:+.3f} m   height {box['z'][1] - box['z'][0]:.2f}",
                             "a/d x  w/s y  r/f z  +/- height  [/] width  ;/' depth"])
            if time.time() < message_until:
                put_lines(view, [message], y=height - 15, colour=(0, 255, 255))
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:   # Esc
                print("Quit without saving.")
                break
            elif key == ord("p"):
                collecting = True
                rvecs, tvecs, corner_list = [], [], []
            elif key == ord("S"):
                if pose is None:
                    message = "press p first to average the pose"
                else:
                    config = build_config(K, dist, pose[0], pose[1], box, args.marker,
                                          intrinsics, (width, height), pose_error)
                    save_config(config, args.out)
                    message = f"saved {args.out}"
                    print(f"Saved {args.out}: box {box}")
                message_until = time.time() + 3
            elif key != 255:
                box = adjust_box(box, key)
    except RuntimeError as e:
        print(f"Camera error: {e}")
    finally:
        source.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
