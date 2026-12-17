"""Phase 2: calibrate the RealSense colour camera and compare with its factory values.

The camera already knows its own intrinsics (K, dist) from the factory. Calibrating it
ourselves with a chessboard checks those values, and gives us a second set to choose from
in setup_volume.py (--intrinsics factory|calib).

Two modes:

  python calibrate.py --capture
      Live view. The 9x6 chessboard is found and drawn in every frame. SPACE saves the
      frame to calib_images/img_XX.png, but only when the whole board was found.
      Also saves the camera's factory K and dist to calib_images/factory.json.
      Aim for 15-25 images. Esc quits.

  python calibrate.py --compute --square 0.025
      Calibrates from the saved images. --square is the measured side of ONE chessboard
      square in metres (measure the printout with a ruler; printers rescale).
      Prints the errors, K, dist and a comparison with the factory values, and saves
      calib.json.

Rehearsing at home with a laptop webcam (kept completely separate from the RealSense):

  python calibrate.py --capture --webcam 0                  images -> calib_images/webcam/
  python calibrate.py --compute --square 0.025 --source webcam    -> calib_webcam.json
      A webcam has no factory values, so there is no factory.json and no comparison table.

How calibration works, in short: we know where the chessboard corners are on the flat
board (a grid with spacing = square size, z = 0). In each image we find where those corners
appear in pixels. cv2.calibrateCamera searches for the K and dist (shared by all images)
and one board pose per image that best explain all the pixel positions at once.
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

PATTERN = (9, 6)            # inner corners per row, per column (a 10 x 7 square board)
IMAGE_DIR = "calib_images"
FACTORY_JSON = os.path.join(IMAGE_DIR, "factory.json")
CALIB_JSON = "calib.json"
# Webcam rehearsal: its own image folder and result file, so it never mixes with the RealSense.
WEBCAM_IMAGE_DIR = os.path.join(IMAGE_DIR, "webcam")
WEBCAM_CALIB_JSON = "calib_webcam.json"

# cornerSubPix refines each corner to a fraction of a pixel. It stops after 30 iterations
# or when a corner moves less than 0.001 px, whichever comes first.
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def find_corners(gray, fast=False):
    """Find the chessboard's inner corners in a grayscale image.

    Returns an Nx1x2 float32 array of corner pixel positions (row by row), or None if the
    whole board was not found. fast=True adds CALIB_CB_FAST_CHECK, which quickly gives up
    on frames with no board; that keeps the live view smooth.
    """
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags += cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, PATTERN, flags)
    if not found:
        return None
    # findChessboardCorners is only accurate to about 1 px; cornerSubPix looks at the
    # image gradients in an 11x11 window around each corner to find its exact position.
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)


def next_image_number(folder):
    """Number for the next img_XX.png in folder, so a second capture session adds to the first."""
    numbers = [int(os.path.basename(p)[4:-4]) for p in glob.glob(os.path.join(folder, "img_*.png"))
               if os.path.basename(p)[4:-4].isdigit()]
    return max(numbers) + 1 if numbers else 0


def save_factory(cam, width, height):
    """Save the camera's own (factory) K and dist to calib_images/factory.json."""
    data = {"K": cam.K.tolist(), "dist": np.ravel(cam.dist).tolist(),
            "image_size": [width, height],
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(FACTORY_JSON, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved the factory intrinsics to {FACTORY_JSON}")


def put_lines(image, lines, y=25, colour=(255, 255, 255)):
    """Write several lines of text on the image, with a dark outline so they show on any background."""
    for line in lines:
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)
        y += 22


class Webcam:
    """An ordinary webcam with the same read()/stop() as camera.py's Camera (no depth)."""

    def __init__(self, index):
        """Open webcam number `index` at 640x480."""
        # CAP_DSHOW opens webcams much faster than the default backend on Windows.
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.video = cv2.VideoCapture(index, backend)
        if not self.video.isOpened():
            raise RuntimeError(f"Could not open webcam {index}.")
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def read(self):
        """Return (colour, None): None stands in for the depth image a RealSense would give."""
        ok, frame = self.video.read()
        if not ok:
            raise RuntimeError("Could not read from the webcam.")
        return frame, None

    def stop(self):
        """Release the webcam."""
        self.video.release()


def capture(webcam=None):
    """Live view: show the detected board, save good frames with SPACE, Esc quits.

    webcam=None uses the RealSense (images in calib_images/, plus factory.json);
    a number uses that webcam instead (images in calib_images/webcam/, no factory.json).
    """
    try:
        if webcam is None:
            from camera import Camera   # imported here so --compute works on a PC without pyrealsense2
            cam = Camera()
        else:
            cam = Webcam(webcam)
    except RuntimeError as e:
        print(f"Could not open camera: {e}")
        return

    folder = IMAGE_DIR if webcam is None else WEBCAM_IMAGE_DIR
    os.makedirs(folder, exist_ok=True)
    colour, _ = cam.read()
    height, width = colour.shape[:2]
    if webcam is None:
        save_factory(cam, width, height)   # a webcam has no factory values to save
    print(f"Saving images to {folder}/ ({width}x{height})")

    number = next_image_number(folder)
    saved = 0
    message = ""        # short feedback shown after SPACE ("saved ..." or "board not found")
    message_until = 0.0

    print("Hold the printed 9x6 chessboard in front of the camera.")
    print("SPACE = save this frame (only when the board is found), Esc = quit.")
    print("Vary the angle (tilt up to ~45 deg), the distance and the position, and make sure")
    print("the board also covers the image corners and edges, not just the middle.")

    try:
        while True:
            colour, _ = cam.read()
            gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
            corners = find_corners(gray, fast=True)

            # Draw on a copy: the saved image must be the clean camera frame.
            view = colour.copy()
            if corners is not None:
                cv2.drawChessboardCorners(view, PATTERN, corners, True)
            status = "board FOUND - SPACE to save" if corners is not None else "board not found"
            put_lines(view, [f"saved this session: {saved}   (aim for 15-25 in total)",
                             status,
                             "vary angle, distance and position;",
                             "cover the image corners and edges too.  Esc = quit"])
            if time.time() < message_until:
                put_lines(view, [message], y=height - 15, colour=(0, 255, 255))
            cv2.imshow("calibrate - capture", view)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:   # Esc
                break
            if key == ord(" "):
                if corners is None:
                    message = "NOT saved: the whole board must be visible"
                else:
                    path = os.path.join(folder, f"img_{number:02d}.png")
                    cv2.imwrite(path, colour)
                    print(f"Saved {path}")
                    message = f"saved {path}"
                    number += 1
                    saved += 1
                message_until = time.time() + 1.5
    except RuntimeError as e:
        print(f"Camera error: {e}")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
    source_arg = "" if webcam is None else " --source webcam"
    print(f"{saved} image(s) saved this session. "
          f"Next: python calibrate.py --compute --square <metres>{source_arg}")


def board_points(square):
    """3-D positions of the inner corners on the flat board (metres, z = 0), in the same
    row-by-row order that findChessboardCorners returns them."""
    cols, rows = PATTERN
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return points


def compute(square, source="realsense"):
    """Run cv2.calibrateCamera on the saved images, print the results and save them.

    source="realsense": calib_images/img_*.png -> calib.json, compared with factory.json.
    source="webcam":    calib_images/webcam/img_*.png -> calib_webcam.json, no comparison.
    """
    folder = IMAGE_DIR if source == "realsense" else WEBCAM_IMAGE_DIR
    out_path = CALIB_JSON if source == "realsense" else WEBCAM_CALIB_JSON
    paths = sorted(glob.glob(os.path.join(folder, "img_*.png")))
    if not paths:
        capture_arg = "" if source == "realsense" else " --webcam 0"
        print(f"No images found in {folder}/. Run: python calibrate.py --capture{capture_arg}")
        return

    object_points, image_points, used = [], [], []
    image_size = None
    for path in paths:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        size = (gray.shape[1], gray.shape[0])        # (width, height)
        if image_size is None:
            image_size = size
        elif size != image_size:
            print(f"  skipped {path}: size {size} differs from {image_size}")
            continue
        corners = find_corners(gray)
        if corners is None:
            print(f"  skipped {path}: chessboard not found")
            continue
        object_points.append(board_points(square))
        image_points.append(corners)
        used.append(path)

    if len(used) < 5:
        print(f"Only {len(used)} usable image(s); capture at least 10 (15-25 is better).")
        return
    print(f"Calibrating from {len(used)} images of size {image_size[0]}x{image_size[1]} "
          f"(square = {square * 1000:.1f} mm) ...")

    # rms is the overall reprojection error in pixels: project the board corners back into
    # each image with the found K, dist and board pose, and measure how far they land from
    # the detected corners (root mean square over all corners of all images).
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points,
                                                     image_size, None, None)
    dist = dist.ravel()   # k1, k2, p1, p2, k3

    # Same error, but separately for each image, to find bad images (blurred, mis-detected).
    errors = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2)))))
    median = float(np.median(errors))

    np.set_printoptions(precision=4, suppress=True)
    print(f"\nOverall RMS reprojection error: {rms:.3f} px   (below ~0.5 px is good)")
    print(f"\nPer-image error (median {median:.3f} px; '<-- CHECK' = more than 2x the median):")
    bad = []
    for path, err in zip(used, errors):
        flag = ""
        if err > 2 * median:
            flag = "  <-- CHECK"
            bad.append(path)
        print(f"  {os.path.basename(path)}  {err:.3f} px{flag}")
    if bad:
        print("Look at the flagged images (blurred? board partly hidden?). Delete the bad ones and run --compute again.")
        print("(If a flagged image's error is still small, below ~0.5 px, it is fine to keep it.)")

    print("\nK =\n", K)
    print("dist (k1, k2, p1, p2, k3) =", dist)

    if source == "realsense":
        compare_with_factory(K, dist, image_size)
    else:
        print("\n(Webcam: there are no factory values, so no comparison table.)")

    result = {"K": K.tolist(), "dist": dist.tolist(), "rms": float(rms), "source": source,
              "image_size": list(image_size), "square": square, "pattern": list(PATTERN),
              "images": [os.path.basename(p) for p in used],
              "per_image_error": [round(e, 4) for e in errors],
              "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {out_path}")


def compare_with_factory(K, dist, image_size):
    """Print our calibration next to the factory values from calib_images/factory.json."""
    if not os.path.isfile(FACTORY_JSON):
        print(f"\n({FACTORY_JSON} not found, so no comparison with the factory values.)")
        return
    with open(FACTORY_JSON) as f:
        factory = json.load(f)
    Kf = np.array(factory["K"])
    if tuple(factory.get("image_size", image_size)) != tuple(image_size):
        print(f"\nWarning: factory values are for size {factory['image_size']}, images are {list(image_size)}.")

    print("\nComparison with the factory intrinsics:")
    print(f"  {'':4} {'calibrated':>11} {'factory':>11} {'difference':>11}")
    for name, (r, c) in [("fx", (0, 0)), ("fy", (1, 1)), ("cx", (0, 2)), ("cy", (1, 2))]:
        ours, theirs = K[r, c], Kf[r, c]
        percent = (ours - theirs) / theirs * 100.0
        print(f"  {name:4} {ours:11.2f} {theirs:11.2f} {percent:+10.2f}%")
    print("  dist calibrated:", np.round(dist, 4))
    print("  dist factory:   ", np.round(np.array(factory["dist"]), 4))
    print("A focal length within ~1-2% and a centre within a few pixels means they agree.")


def main():
    """Parse the arguments and run --capture or --compute."""
    parser = argparse.ArgumentParser(description="Exhibit Guard: camera calibration (Phase 2)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true", help="live view; SPACE saves chessboard images")
    mode.add_argument("--compute", action="store_true", help="calibrate from the saved images")
    parser.add_argument("--square", type=float, help="side of one chessboard square in metres (needed for --compute)")
    parser.add_argument("--webcam", type=int, metavar="INDEX",
                        help="--capture only: use webcam INDEX instead of the RealSense (home rehearsal)")
    parser.add_argument("--source", choices=["realsense", "webcam"], default="realsense",
                        help="--compute only: which images to calibrate from (default realsense)")
    args = parser.parse_args()

    if args.capture:
        if args.source != "realsense":
            parser.error("--source is for --compute; to capture from a webcam use --webcam <index>")
        capture(args.webcam)
    else:
        if args.webcam is not None:
            parser.error("--webcam is for --capture; to compute from webcam images use --source webcam")
        if args.square is None or args.square <= 0:
            parser.error("--compute needs --square <metres>, e.g. --square 0.025")
        compute(args.square, args.source)


if __name__ == "__main__":
    main()
