"""Phases 4-6: the main guard loop for Exhibit Guard.

How it works, step by step:
  1. Load config.json: camera intrinsics K, dist, the marker pose (rvec, tvec) found by
     setup_volume.py, and the guard box (in metres, in the marker's frame).
  2. Learn the background: the per-pixel median depth of the first frames, while the
     scene is empty.
  3. For every new frame:
       - turn each depth pixel into a 3-D point in the marker frame (to_world)
       - a pixel is "intruding" if its point is inside the box AND it is clearly closer
         to the camera than the background at that pixel (so the exhibit itself, which
         is part of the background, never counts)
       - clean the mask (morphological opening) and keep only big blobs
       - feed "is there a blob?" into the Alarm, which waits ON_FRAMES before raising
         the alarm and OFF_FRAMES before clearing it
  4. Show the result, log alarm START/END events to logs/ and sound a siren while the
     alarm is on.

Usage:
    python guard.py                                     live camera, config.json
    python guard.py --mute                              the same without the siren
    python guard.py --play recordings/fake_run --config recordings/fake_run/config.json
    python guard.py --play recordings/fake_run --config recordings/fake_run/config.json --no-display
"""

import argparse
import csv
import json
import os
import time
import wave

import cv2
import numpy as np

from camera import Camera, FileCamera

try:
    import winsound
except ImportError:  # not Windows: Siren prints '\a' (the terminal bell) instead
    winsound = None

# ---------------------------------------------------------------------------------------
# Tuning constants. Each comment says how the value was chosen.
# ---------------------------------------------------------------------------------------

# How much closer than the background (metres) a pixel must be to count as "something new".
# At startup the depth noise (per-pixel std) is printed for the pixels whose background
# surface is in or near the box. On the synthetic run: median 2.4 mm, max 4.6 mm, at
# ~1.1 m. 3 cm is ~12x the median and >6x the worst pixel, so noise alone essentially
# never crosses it (measured: 0 raw pixels flagged in any empty frame). A hand or arm
# is 5-8 cm thick, so it still clears the threshold easily.
# Trade-off: anything flatter than 3 cm lying right ON the exhibit (e.g. a single finger
# resting on top) is missed. Re-check this value on the real camera.
CLOSER = 0.015

# Kernel size (pixels) for the morphological opening. Opening removes anything thinner
# than the kernel: single noisy pixels and the 1-2 px slivers at object edges. 5x5 is
# the smallest odd size that removes 2 px slivers, while a hand (~90x35 px at 1.2 m)
# passes through almost untouched.
KERNEL_SIZE = 5

# Smallest blob (pixels) that counts as an intrusion. Two fingers (~3x3 cm) at about
# 1.3 m from the camera cover roughly 14x14 = 200 px (size_px = 615 * 0.03 / 1.3).
# Anything smaller is treated as noise.
MIN_AREA = 200

# Dwell timer (frames at 30 fps). ON: a blob must be seen in 3 consecutive frames
# (100 ms) before the alarm starts. This ignores one- or two-frame glitches but
# adds only 67 ms of delay. OFF: the alarm clears only after 15 blob-free frames
# (0.5 s), so it does not flicker on and off when the hand is briefly hidden or
# loses a few pixels.
ON_FRAMES = 3
OFF_FRAMES = 15

# Unstable pixels: places where the depth cannot be trusted, so detect() ignores them.
# Seen on the real camera: a person walking BEHIND the exhibit made 200-430 px blobs at
# the exhibit's left edge. These are "flying pixels": at an object's edge, next to the
# stereo occlusion shadow (seen by only one of the two depth sensors), the camera invents
# depths between the near object and whatever is behind it, and some land inside the box.
# Trade-off: a hand is not seen where it covers only masked pixels.
UNSTABLE_MIN_VALID = 0.90   # valid in fewer than 90% of background frames = flickering pixel
UNSTABLE_STD_M = 0.2        # depth wobbles more than 20 cm = jumping between two surfaces.
                            # Not smaller: the wall ~2.9 m away normally wobbles by 3-10 cm, which
                            # never reaches the box. 0.015 masked that wall, 82-98% of the box's
                            # outline, so hands in front of it were missed.
EDGE_JUMP_M = 0.05          # >5 cm step to a neighbour pixel = object edge; flying pixels
                            # can appear there later even if the edge looked stable at first
UNSTABLE_DILATE_PX = 5      # grow the mask by this much: flying pixels spread a few px from the edge

BACKGROUND_FRAMES = 60      # frames used to learn the background (2 s at 30 fps)
LOG_DIR = "logs"
EVENTS_CSV = os.path.join(LOG_DIR, "events.csv")
ALARM_WAV = os.path.join("assets", "alarm.wav")   # siren sound, generated if missing


# ---------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------

def load_config(path):
    """Read config.json and return K, dist, R, t (marker -> camera) and the box dict."""
    with open(path) as f:
        cfg = json.load(f)
    K = np.array(cfg["K"], dtype=np.float64)
    dist = np.array(cfg["dist"], dtype=np.float64)
    rvec = np.array(cfg["rvec"], dtype=np.float64)
    tvec = np.array(cfg["tvec"], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)  # 3-vector -> 3x3 rotation matrix
    return K, dist, rvec, tvec, R, cfg["box"]


def make_rays(K, dist, width, height):
    """Per-pixel ray directions in camera coordinates, scaled so that z = 1.

    For pixel (u, v) the ray is (x, y, 1) where x = (u - cx) / fx and y = (v - cy) / fy.
    cv2.undistortPoints does exactly this and also removes lens distortion (for the D435
    colour camera dist is ~0, so the result barely changes).
    A 3-D point at depth d (the camera's z distance) is then simply d * ray.
    """
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    normalised = cv2.undistortPoints(pixels, K, dist).reshape(height, width, 2)
    rays = np.ones((height, width, 3), dtype=np.float32)
    rays[..., :2] = normalised
    return rays


def to_world(depth, rays, R, t):
    """Turn a depth image (metres) into an HxWx3 array of points in the marker frame.

    P_cam   = depth * ray                (deprojection)
    P_world = R^T (P_cam - t)            (undo the marker->camera transform)
    With points stored as rows, R^T @ p for every pixel is written as (P - t) @ R.
    Pixels with depth 0 (no reading) give the point R^T(-t), but they are masked out later.
    """
    p_cam = depth[..., None] * rays
    return (p_cam - t.astype(np.float32)) @ R.astype(np.float32)


def inside_box(points, box):
    """Boolean HxW mask: True where the 3-D point lies inside the guard box."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    return ((x >= box["x"][0]) & (x <= box["x"][1]) &
            (y >= box["y"][0]) & (y <= box["y"][1]) &
            (z >= box["z"][0]) & (z <= box["z"][1]))


def box_corners(box):
    """The 8 corners of the box (8x3 array). Corner i uses bit 0 for x, bit 1 for y, bit 2 for z."""
    return np.array([[box["x"][i & 1], box["y"][(i >> 1) & 1], box["z"][(i >> 2) & 1]]
                     for i in range(8)], dtype=np.float64)


# Two corners share an edge when their indices differ in exactly one bit (one coordinate).
BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def project_box(box, rvec, tvec, K, dist):
    """Project the 8 box corners into the image; returns an 8x2 array of pixel positions."""
    image_points, _ = cv2.projectPoints(box_corners(box), rvec, tvec, K, dist)
    return image_points.reshape(-1, 2)


# ---------------------------------------------------------------------------------------
# Background and detection
# ---------------------------------------------------------------------------------------

def learn_background(cam, n=BACKGROUND_FRAMES):
    """Per-pixel median depth of the next n frames, ignoring zeros (no reading).

    Pixels that never got a reading are set to infinity ("infinitely far"). Then
    anything that later shows up there counts as closer than the background.
    Returns (background, noise, unstable). background and noise are HxW float32 metres;
    noise is each pixel's standard deviation over the n frames (nan where there were too
    few readings), printed so CLOSER can be justified. unstable is an HxW boolean mask of
    pixels that detect() must ignore (see find_unstable).
    """
    frames = []
    for _ in range(n):
        _, depth = cam.read()
        if depth is None:
            raise RuntimeError(f"The source ended before {n} background frames were read.")
        frames.append(depth)
    stack = np.stack(frames)                       # n x H x W
    stack[stack == 0] = np.nan                     # nan = "ignore this sample"

    valid_count = np.sum(~np.isnan(stack), axis=0)
    never_valid = valid_count == 0
    stack[:, never_valid] = np.inf                 # so the median there comes out as inf
    background = np.nanmedian(stack, axis=0).astype(np.float32)

    # Noise = how much each pixel's depth wobbles over time (standard deviation).
    # Only pixels with at least half their readings valid give a meaningful std.
    enough = valid_count >= n // 2
    noise = np.full(background.shape, np.nan, dtype=np.float32)
    noise[enough] = np.nanstd(stack[:, enough], axis=0)
    print(f"Background learned from {n} frames. "
          f"{never_valid.sum()} pixels never had a reading (set to infinitely far).")
    print(f"Depth noise (per-pixel std), median over the whole image: "
          f"{np.nanmedian(noise) * 1000:.1f} mm")
    return background, noise, find_unstable(background, noise, valid_count / n)


def find_unstable(background, noise, valid_fraction):
    """Boolean HxW mask of pixels whose depth cannot be trusted (see the UNSTABLE_ constants)."""
    unstable = (valid_fraction < UNSTABLE_MIN_VALID) | (noise > UNSTABLE_STD_M)

    # Depth edges: compare each pixel with its right and lower neighbour, and mark both
    # pixels of a pair that differs too much. Never-valid pixels (inf) are already marked
    # above; they are set to 0 here only to avoid computing inf - inf.
    bg = np.where(np.isfinite(background), background, 0)
    jump_x = np.abs(np.diff(bg, axis=1)) > EDGE_JUMP_M
    jump_y = np.abs(np.diff(bg, axis=0)) > EDGE_JUMP_M
    unstable[:, :-1] |= jump_x
    unstable[:, 1:] |= jump_x
    unstable[:-1, :] |= jump_y
    unstable[1:, :] |= jump_y

    size = 2 * UNSTABLE_DILATE_PX + 1              # a square reaching that far on every side
    return cv2.dilate(unstable.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))


def detect(depth, background, unstable, rays, R, t, box):
    """Find intruding pixels in one depth frame, ignoring the unstable ones.

    Returns (mask, area): mask is an HxW uint8 image (255 = intruding, only blobs
    of at least MIN_AREA pixels kept), area is the size in pixels of the largest
    blob (0 = nothing found).
    """
    points = to_world(depth, rays, R, t)
    closer = (depth > 0) & (depth < background - CLOSER)
    raw = (inside_box(points, box) & closer & ~unstable).astype(np.uint8) * 255
    return clean_mask(raw)


def clean_mask(raw):
    """Clean a raw 0/255 foreground mask; shared by guard.py and baseline_2d.py.

    Returns (mask, area): mask keeps only blobs of at least MIN_AREA pixels after the
    opening, area is the size in pixels of the largest such blob (0 = nothing found).
    """
    # Opening = erode then dilate: removes specks and thin slivers, keeps solid shapes.
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, KERNEL)

    # Label each separate blob; stats[i, cv2.CC_STAT_AREA] is blob i's pixel count.
    # Label 0 is the empty background, so it is skipped.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    mask = np.zeros_like(opened)
    largest = 0
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= MIN_AREA:
            mask[labels == i] = 255
            largest = max(largest, area)
    return mask, largest


class Alarm:
    """Dwell timer with hysteresis: needs ON_FRAMES frames to start, OFF_FRAMES to stop."""

    def __init__(self, on_frames=ON_FRAMES, off_frames=OFF_FRAMES):
        """Start in the clear state with both counters at zero."""
        self.on_frames = on_frames
        self.off_frames = off_frames
        self.active = False
        self.seen = 0      # consecutive frames WITH a blob
        self.unseen = 0    # consecutive frames WITHOUT a blob

    def update(self, blob_present):
        """Feed one frame's result; returns "START", "END" or None."""
        if blob_present:
            self.seen += 1
            self.unseen = 0
        else:
            self.unseen += 1
            self.seen = 0
        if not self.active and self.seen >= self.on_frames:
            self.active = True
            return "START"
        if self.active and self.unseen >= self.off_frames:
            self.active = False
            return "END"
        return None


# ---------------------------------------------------------------------------------------
# Display and logging
# ---------------------------------------------------------------------------------------

def draw(colour, mask, unstable, box_pixels, alarm_on, frame_no):
    """Colour image with intruding pixels in red, ignored (unstable) pixels tinted dark
    blue, the box outline and a state label."""
    view = colour.copy()
    view[unstable] = (0.7 * view[unstable] + 0.3 * np.array([139, 0, 0])).astype(np.uint8)  # BGR
    view[mask > 0] = (0, 0, 255)
    box_colour = (0, 0, 255) if alarm_on else (0, 255, 0)
    pts = np.round(box_pixels).astype(int)
    for i, j in BOX_EDGES:
        cv2.line(view, tuple(pts[i]), tuple(pts[j]), box_colour, 2)
    label = "ALARM" if alarm_on else "clear"
    cv2.putText(view, f"{label}   frame {frame_no}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_colour, 2)
    return view


def format_time(timestamp_ms, fmt="%Y-%m-%d %H:%M:%S", ms_sep="."):
    """Turn a timestamp in ms since 1970 into local time text, e.g. '2026-12-16 14:30:05.123'."""
    text = time.strftime(fmt, time.localtime(timestamp_ms / 1000.0))
    return f"{text}{ms_sep}{int(timestamp_ms % 1000):03d}"


def log_event(timestamp_ms, event, area, image_path, frame_no, events_csv=EVENTS_CSV):
    """Append one row to the events CSV (the header is written when the file is new)."""
    new_file = not os.path.isfile(events_csv)
    with open(events_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "event", "blob_area", "image", "frame"])
        writer.writerow([format_time(timestamp_ms), event, area, image_path, frame_no])


def report_event(event, timestamp_ms, area, view, frame_no,
                 events_csv=EVENTS_CSV, image_prefix="alarm"):
    """Handle one Alarm result: on START save a snapshot and log it, on END just log it.

    event is what Alarm.update returned ("START", "END" or None; None does nothing).
    The snapshot is saved as logs/<image_prefix>_<time>.png.
    """
    if event == "START":
        stamp = format_time(timestamp_ms, "%Y%m%d_%H%M%S", "_")   # e.g. 20261216_143005_123
        image_path = os.path.join(LOG_DIR, f"{image_prefix}_{stamp}.png")
        cv2.imwrite(image_path, view)
        log_event(timestamp_ms, "START", area, image_path, frame_no, events_csv)
        print(f"ALARM START  frame {frame_no}  {format_time(timestamp_ms)}  blob {area} px  -> {image_path}")
    elif event == "END":
        log_event(timestamp_ms, "END", area, "", frame_no, events_csv)
        print(f"ALARM END    frame {frame_no}  {format_time(timestamp_ms)}")


# ---------------------------------------------------------------------------------------
# Sound
# ---------------------------------------------------------------------------------------

def make_siren_wav(path):
    """Write a 0.8 s two-tone siren (800 Hz, then 1000 Hz) as a 16-bit mono WAV file."""
    rate = 22050                                   # samples per second
    t = np.arange(int(rate * 0.4)) / rate          # 0.4 s per tone
    # Both tones fit a whole number of waves into 0.4 s, so the loop repeats without clicks.
    tones = np.concatenate([np.sin(2 * np.pi * f * t) for f in (800, 1000)])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)                          # 2 bytes = 16 bits per sample
        f.setframerate(rate)
        f.writeframes((tones * 0.8 * 32767).astype("<i2").tobytes())


class Siren:
    """Loops the siren sound between start() and stop(); does nothing if not enabled."""

    def __init__(self, enabled):
        """Make sure the WAV file exists, so start() has no work left to do."""
        self.enabled = enabled
        if enabled and winsound and not os.path.isfile(ALARM_WAV):
            make_siren_wav(ALARM_WAV)

    def start(self):
        """Start the siren. SND_ASYNC returns at once, so the frame loop is not held up."""
        if not self.enabled:
            return
        if winsound is None:
            print("\a", end="", flush=True)
            return
        try:
            winsound.PlaySound(ALARM_WAV, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
        except RuntimeError as e:   # e.g. no speakers: keep guarding without sound
            print(f"Could not play the siren: {e}")

    def stop(self):
        """Stop the siren (safe to call when it is not playing)."""
        if self.enabled and winsound:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except RuntimeError as e:
                print(f"Could not stop the siren: {e}")


# ---------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------

def main():
    """Learn the background, then watch the box and raise/log alarms until the source ends or Esc."""
    parser = argparse.ArgumentParser(description="Exhibit Guard: 3-D box intrusion alarm")
    parser.add_argument("--config", default="config.json", help="config file (default config.json)")
    parser.add_argument("--play", metavar="FOLDER", help="play back a recording instead of the live camera")
    parser.add_argument("--no-display", action="store_true",
                        help="no window; run as fast as possible and just print events")
    parser.add_argument("--filters", action="store_true",
                        help="live camera only: smooth the depth (less noise, but a lower frame rate)")
    sound = parser.add_mutually_exclusive_group()
    sound.add_argument("--mute", action="store_true", help="no siren")
    sound.add_argument("--sound", action="store_true",
                       help="siren also with --play (it is always off with --no-display)")
    args = parser.parse_args()
    if args.play and args.filters:
        parser.error("--filters is for the live camera; a recording keeps the depth it was saved with")
    siren = Siren(not args.mute and not args.no_display and (not args.play or args.sound))

    K, dist, rvec, tvec, R, box = load_config(args.config)
    if args.play:
        # With a window, play at the recorded speed; without one, as fast as possible.
        cam = FileCamera(args.play, loop=False, realtime=not args.no_display)
    else:
        cam = Camera(filters=args.filters)
    os.makedirs(LOG_DIR, exist_ok=True)

    print(f"Learning background from {BACKGROUND_FRAMES} frames - keep the box empty...")
    background, noise, unstable = learn_background(cam, BACKGROUND_FRAMES)
    height, width = background.shape
    rays = make_rays(K, dist, width, height)
    box_pixels = project_box(box, rvec, tvec, K, dist)

    # The noise that matters for CLOSER is at pixels whose background surface is in or
    # near (within 5 cm of) the box: only there can a noisy reading land inside the box.
    # A far-away wall is noisier, but a few cm of noise there never comes near the box.
    finite_bg = np.where(np.isfinite(background), background, 0).astype(np.float32)
    grown = {axis: [lo - 0.05, hi + 0.05] for axis, (lo, hi) in box.items()}
    near = inside_box(to_world(finite_bg, rays, R, tvec), grown) & (finite_bg > 0) & ~np.isnan(noise)
    print(f"Depth noise of pixels whose background is in/near the box: "
          f"median {np.median(noise[near]) * 1000:.1f} mm, max {noise[near].max() * 1000:.1f} mm "
          f"({near.sum()} px)  ->  CLOSER = {CLOSER * 1000:.0f} mm")

    # How much of the box's outline in the image is ignored? (High = the guard is partly blind.)
    outline = cv2.convexHull(np.round(box_pixels).astype(np.int32))
    in_box = cv2.fillConvexPoly(np.zeros((height, width), np.uint8), outline, 1) > 0
    masked = (unstable & in_box).sum()
    print(f"Unstable pixels ignored inside the projected box: {masked} of {in_box.sum()} "
          f"({100 * masked / max(in_box.sum(), 1):.0f}%)")

    frame_no = BACKGROUND_FRAMES      # frames 0..59 were the background
    alarm = Alarm()
    last_ts = None

    try:
        while True:
            colour, depth, timestamp = cam.read_with_time()
            if colour is None:
                break
            if not args.play:
                timestamp = time.time() * 1000.0  # live: wall-clock time, in ms
            last_ts = timestamp

            mask, area = detect(depth, background, unstable, rays, R, tvec, box)
            event = alarm.update(area > 0)
            if event == "START":
                siren.start()
            elif event == "END":
                siren.stop()

            view = None
            if event is not None or not args.no_display:
                view = draw(colour, mask, unstable, box_pixels, alarm.active, frame_no)
            report_event(event, timestamp, area, view, frame_no)

            if not args.no_display:
                cv2.imshow("Exhibit Guard", view)
                if cv2.waitKey(1) & 0xFF == 27:  # Esc
                    break
            frame_no += 1
    except RuntimeError as e:
        print(f"Camera error: {e}")
    finally:
        siren.stop()              # first, so it also goes quiet on Esc, Ctrl+C or an error
        if alarm.active and last_ts is not None:  # source ended mid-alarm: close the event
            log_event(last_ts, "END", 0, "", frame_no)
            print(f"ALARM END    frame {frame_no}  (source ended)")
        cam.stop()
        cv2.destroyAllWindows()
    print(f"Done: {frame_no} frames processed.")


if __name__ == "__main__":
    main()
