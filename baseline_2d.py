"""Phase 7: a naive 2-D (colour-only) baseline, to compare against guard.py.

This is what an ordinary camera system would do. It has no depth, so it cannot tell
"inside the box" from "behind the box" or "in front of it". It only knows which
pixels changed colour inside a rectangle on the image.

How it works, step by step:
  1. Load the same config.json as guard.py and project the 8 corners of the 3-D guard
     box into the image with cv2.projectPoints (guard.project_box). The ROI is the
     2-D bounding rectangle around those 8 points.
  2. Learn the background: feed the first BACKGROUND_FRAMES colour frames (the same
     60 frames guard.py uses for its depth background) into OpenCV's MOG2 background
     subtractor. After that the learning rate is 0, so a person who stands still is
     never absorbed into the background (guard.py's depth background is frozen too).
  3. For every new frame:
       - MOG2 marks the pixels whose colour no longer fits the background model
       - keep only those inside the ROI rectangle
       - then EXACTLY the same steps as guard.py, imported from it: clean_mask
         (opening + blobs of at least MIN_AREA px), the Alarm dwell timer
         (ON_FRAMES / OFF_FRAMES) and report_event for logging
  4. Log alarm START/END events to logs/baseline_events.csv.

So the only difference between the two systems is how the raw mask is made:
2-D colour change in a rectangle (here) vs 3-D depth inside a box (guard.py).

Usage:
    python baseline_2d.py                               live camera, config.json
    python baseline_2d.py --play recordings/fake_run --config recordings/fake_run/config.json
    python baseline_2d.py --play recordings/fake_run --config recordings/fake_run/config.json --no-display
"""

import argparse
import os
import time

import cv2
import numpy as np

from camera import Camera, FileCamera
from guard import (BACKGROUND_FRAMES, LOG_DIR, Alarm, clean_mask, load_config, log_event,
                   project_box, report_event)

# MOG2 decides "foreground" when a pixel's colour is more than sqrt(VAR_THRESHOLD)
# standard deviations from every background colour it has learned for that pixel.
# 16 (= 4 sigma) is OpenCV's default. We keep the default on purpose: this is
# meant to be a typical, untuned 2-D system, not a 2-D system tuned to win.
VAR_THRESHOLD = 16

BASELINE_CSV = os.path.join(LOG_DIR, "baseline_events.csv")


# ---------------------------------------------------------------------------------------
# ROI and background
# ---------------------------------------------------------------------------------------

def roi_rectangle(box, rvec, tvec, K, dist, width, height):
    """The 2-D bounding rectangle (x0, y0, x1, y1) of the projected 3-D box, clipped to the image.

    x1 and y1 are exclusive, so the ROI is image[y0:y1, x0:x1].
    """
    corners = project_box(box, rvec, tvec, K, dist)      # 8x2 pixel positions
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 1
    return int(max(x0, 0)), int(max(y0, 0)), int(min(x1, width)), int(min(y1, height))


def learn_background_2d(cam, n=BACKGROUND_FRAMES):
    """Train a MOG2 background model on the next n colour frames; return it.

    detectShadows=False: MOG2's shadow detection would mark shadows as grey (127);
    with it off, every pixel is either background (0) or foreground (255).
    learningRate=-1 lets OpenCV pick the rate automatically while learning
    (about 1/frames_seen, so every training frame counts roughly equally).
    """
    subtractor = cv2.createBackgroundSubtractorMOG2(history=n, varThreshold=VAR_THRESHOLD,
                                                    detectShadows=False)
    for _ in range(n):
        colour, _ = cam.read()
        if colour is None:
            raise RuntimeError(f"The source ended before {n} background frames were read.")
        subtractor.apply(colour, learningRate=-1)
    print(f"2-D background (MOG2) learned from {n} colour frames.")
    return subtractor


# ---------------------------------------------------------------------------------------
# Detection and display
# ---------------------------------------------------------------------------------------

def detect_2d(colour, subtractor, roi):
    """Find changed pixels inside the ROI rectangle in one colour frame.

    Returns (mask, area) just like guard.detect: mask is an HxW uint8 image
    (255 = foreground blob of at least MIN_AREA px), area is the largest blob's size.
    """
    # learningRate=0: compare against the frozen background, never update it.
    foreground = subtractor.apply(colour, learningRate=0)
    x0, y0, x1, y1 = roi
    raw = np.zeros_like(foreground)
    raw[y0:y1, x0:x1] = foreground[y0:y1, x0:x1]
    raw[raw < 255] = 0                 # only full foreground (no-op with shadows off)
    return clean_mask(raw)


def draw_2d(colour, mask, roi, alarm_on, frame_no):
    """Colour image with foreground pixels in red, the ROI rectangle and a state label."""
    view = colour.copy()
    view[mask > 0] = (0, 0, 255)
    roi_colour = (0, 0, 255) if alarm_on else (0, 255, 0)
    x0, y0, x1, y1 = roi
    cv2.rectangle(view, (x0, y0), (x1 - 1, y1 - 1), roi_colour, 2)
    label = "ALARM" if alarm_on else "clear"
    cv2.putText(view, f"2-D  {label}   frame {frame_no}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, roi_colour, 2)
    return view


# ---------------------------------------------------------------------------------------
# Main loop (same structure as guard.py's)
# ---------------------------------------------------------------------------------------

def main():
    """Learn the colour background, then watch the ROI and raise/log alarms until the source ends or Esc."""
    parser = argparse.ArgumentParser(description="Exhibit Guard 2-D baseline (colour only)")
    parser.add_argument("--config", default="config.json", help="config file (default config.json)")
    parser.add_argument("--play", metavar="FOLDER", help="play back a recording instead of the live camera")
    parser.add_argument("--no-display", action="store_true",
                        help="no window; run as fast as possible and just print events")
    args = parser.parse_args()

    K, dist, rvec, tvec, _, box = load_config(args.config)
    if args.play:
        cam = FileCamera(args.play, loop=False, realtime=not args.no_display)
    else:
        cam = Camera()
    os.makedirs(LOG_DIR, exist_ok=True)

    print(f"Learning background from {BACKGROUND_FRAMES} frames - keep the box empty...")
    subtractor = learn_background_2d(cam, BACKGROUND_FRAMES)
    frame_no = BACKGROUND_FRAMES      # frames 0..59 were the background
    alarm = Alarm()
    last_ts = None
    roi = None

    try:
        while True:
            colour, _, timestamp = cam.read_with_time()   # the depth image is ignored
            if colour is None:
                break
            if roi is None:                               # needs the image size
                height, width = colour.shape[:2]
                roi = roi_rectangle(box, rvec, tvec, K, dist, width, height)
                print(f"ROI rectangle (x0, y0, x1, y1) = {roi}")
            if not args.play:
                timestamp = time.time() * 1000.0
            last_ts = timestamp

            mask, area = detect_2d(colour, subtractor, roi)
            event = alarm.update(area > 0)

            view = None
            if event is not None or not args.no_display:
                view = draw_2d(colour, mask, roi, alarm.active, frame_no)
            report_event(event, timestamp, area, view, frame_no,
                         events_csv=BASELINE_CSV, image_prefix="baseline_alarm")

            if not args.no_display:
                cv2.imshow("Exhibit Guard - 2-D baseline", view)
                if cv2.waitKey(1) & 0xFF == 27:  # Esc
                    break
            frame_no += 1
    except RuntimeError as e:
        print(f"Camera error: {e}")
    finally:
        if alarm.active and last_ts is not None:  # source ended mid-alarm: close the event
            log_event(last_ts, "END", 0, "", frame_no, BASELINE_CSV)
            print(f"ALARM END    frame {frame_no}  (source ended)")
        cam.stop()
        cv2.destroyAllWindows()
    print(f"Done: {frame_no} frames processed.")


if __name__ == "__main__":
    main()
