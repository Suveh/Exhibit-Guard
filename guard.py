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
  4. Extra checks, each with its own timer (see the classes below):
       - EXHIBIT MISSING: the exhibit's own pixels are now farther away than they were
       - EXHIBIT HIDDEN: something outside the box blocks the camera's view of the exhibit
       - CAMERA BLOCKED / CAMERA MOVED: the camera itself was covered, or knocked
       - WARNING: something is in the zone around the box, but not inside it yet
       - for every intrusion: the side it entered from, and how close it came
  5. Show the result, log START/END events to logs/ and sound a siren while an alarm is
     on (a WARNING is silent).

Usage:
    python guard.py                                     live camera, config.json
    python guard.py --mute                              the same without the siren
    python guard.py --play recordings/fake_run --config recordings/fake_run/config.json
    python guard.py --play recordings/fake_run --config recordings/fake_run/config.json --no-display
    python guard.py --warn-margin 0 --no-exhibit-check --no-hidden-check --no-camera-check
                                                        only the box alarm
    python guard.py --debug                             also print every camera-shift check
    python guard.py --dashboard                         dashboard in the web browser (dashboard.py)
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
# ~1.1 m. 1.5 cm is ~6x the median and >3x the worst pixel, so noise alone essentially
# never crosses it (measured: 0 raw pixels in the box in 110 empty frames). On the real
# camera the median is 3-4 mm, so 1.5 cm is still ~4x; the few much noisier pixels are
# left out by find_unstable(). A hand or arm is 5-8 cm thick, so it clears this easily.
# Trade-off: anything flatter than 1.5 cm lying right ON the exhibit is missed.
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

# Exhibit removed: pixels of the exhibit whose depth is now farther than it was (we see the
# table or wall behind), or has no reading.
EXHIBIT_MIN_Z = 0.02        # exhibit = background points in the box more than 2 cm above the table
EXHIBIT_MIN_PX = 200        # fewer pixels than this is too little to judge: the check turns off
EXHIBIT_MIN_INNER_PX = 100  # with at least this many stable pixels, only those are counted
REMOVED_FAR = 0.03          # 3 cm farther than the background = the exhibit is not there any more
REMOVED_ON = 0.50           # more than 50% of its pixels gone for CHECK_FRAMES -> EXHIBIT MISSING
REMOVED_MIN_FAR = 0.25      # ...but at least 25% must really be farther, not just without a reading:
                            # the shadow of a hand only removes readings. In the recorded removals
                            # at least 68% were farther.
REMOVED_OFF = 0.20          # under 20% gone for CHECK_FRAMES -> it is back
CHECK_FRAMES = 30           # 1 s at 30 fps; used for EXHIBIT MISSING and CAMERA BLOCKED

# Exhibit hidden: something between the camera and the box, for example a sheet of paper,
# covers the exhibit. Nothing is inside the box then, so the other checks stay quiet.
HIDDEN_CLOSER = 0.05        # 5 cm closer than the background = something is in front
HIDDEN_ON = 0.50            # more than 50% of the exhibit's pixels covered for HIDDEN_FRAMES
HIDDEN_OFF = 0.20           # under 20% covered for CHECK_FRAMES -> visible again
HIDDEN_FRAMES = 60          # 2 s at 30 fps: someone only walking past should not count

# Camera blocked. In the recorded runs, people standing close made at most 30% of the depth
# image invalid or near, and the darkest colour frame had a mean brightness of 30.
BLOCKED_NEAR = 0.25         # metres; closer than this is something right in front of the lens
BLOCKED_FRACTION = 0.60
DARK_BRIGHTNESS = 20        # mean of the colour image, 0-255

# Camera moved. In the recorded runs a single check was wrong now and then (up to 13 px, when
# the door in the background opened), but never two in a row. So three in a row are needed.
MOVED_EVERY = 15            # check every 15 frames (0.5 s)
MOVED_SHIFT_PX = 6.0
MOVED_ANGLE = 1.0           # degrees
MOVED_CHECKS = 3
MOVED_MIN_INLIERS = 15      # fewer agreeing points than this: do not decide

WARN_MARGIN = 0.10          # metres; how far the warning zone reaches around the box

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

def learn_background(cam, n=BACKGROUND_FRAMES, last_colour=None):
    """Per-pixel median depth of the next n frames, ignoring zeros (no reading).

    Pixels that never got a reading are set to infinity ("infinitely far"). Then
    anything that later shows up there counts as closer than the background.
    Returns (background, noise, unstable). background and noise are HxW float32 metres;
    noise is each pixel's standard deviation over the n frames (nan where there were too
    few readings), printed so CLOSER can be justified. unstable is an HxW boolean mask of
    pixels that detect() must ignore (see find_unstable).
    If last_colour is a list, the last colour frame is put in it (used by CameraCheck).
    """
    frames = []
    for _ in range(n):
        colour, depth = cam.read()
        if depth is None:
            raise RuntimeError(f"The source ended before {n} background frames were read.")
        frames.append(depth)
    if last_colour is not None:
        last_colour.append(colour)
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
    return clean_mask(to_mask(inside_box(points, box) & new_pixels(depth, background, unstable)))


def new_pixels(depth, background, unstable):
    """Boolean HxW mask: pixels clearly closer than the background (and not unstable)."""
    return (depth > 0) & (depth < background - CLOSER) & ~unstable


def to_mask(flags):
    """Boolean image -> uint8 image with 0 / 255, as the OpenCV functions need."""
    return flags.astype(np.uint8) * 255


def enlarge_box(box, margin):
    """The warning zone: the box grown by margin on every side and the top, not below the table."""
    (x0, x1), (y0, y1), (z0, z1) = box["x"], box["y"], box["z"]
    return {"x": [x0 - margin, x1 + margin], "y": [y0 - margin, y1 + margin], "z": [z0, z1 + margin]}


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

    def update(self, blob_present, clear=None):
        """Feed one frame's result; returns "START", "END" or None.

        clear: is this frame a sign that it is over? Normally simply "no blob". A check with
        two limits (on above 50%, off below 20%) passes it separately; a frame in between
        then counts for neither side.
        """
        if clear is None:
            clear = not blob_present
        self.seen = self.seen + 1 if blob_present else 0
        self.unseen = self.unseen + 1 if clear else 0
        if not self.active and self.seen >= self.on_frames:
            self.active = True
            return "START"
        if self.active and self.unseen >= self.off_frames:
            self.active = False
            return "END"
        return None


# ---------------------------------------------------------------------------------------
# Extra checks: exhibit removed, camera blocked / moved, where an intrusion entered
# ---------------------------------------------------------------------------------------

class ExhibitCheck:
    """Knows which pixels show the exhibit and measures how much of it is gone."""

    def __init__(self, background, unstable, rays, R, t, box):
        """Find the exhibit: background points inside the box, above the table surface."""
        self.background, self.box, self.R, self.t = background, box, R, t
        finite = np.isfinite(background)
        points = to_world(np.where(finite, background, 0).astype(np.float32), rays, R, t)
        self.mask = finite & inside_box(points, box) & (points[..., 2] > EXHIBIT_MIN_Z)
        self.points = points[self.mask]            # N x 3, used for the closest approach
        self.enabled = len(self.points) >= EXHIBIT_MIN_PX

        # Count only the inner pixels. The edge pixels are "unstable": they flicker, and the
        # occlusion shadow of a hand beside the exhibit falls on them first. A small exhibit
        # may have hardly any inner pixels; then all of them are used.
        inner = self.mask & ~unstable
        self.counted = inner if inner.sum() >= EXHIBIT_MIN_INNER_PX else self.mask
        self.rays = rays[self.counted]

    def fraction_gone(self, depth):
        """Returns two fractions (0-1) of the counted pixels: (now farther away, no reading).

        A hand in front of the exhibit makes its pixels closer, so it is in neither.
        """
        now, before = depth[self.counted], self.background[self.counted]
        return float(np.mean(now > before + REMOVED_FAR)), float(np.mean(now == 0))

    def fraction_hidden(self, depth):
        """Fraction (0-1) of the counted pixels covered by something in front of the box.

        A hand inside the box also covers the exhibit, but that is already an intrusion.
        """
        now, before = depth[self.counted], self.background[self.counted]
        in_front = (now > 0) & (now < before - HIDDEN_CLOSER)
        inside = inside_box(to_world(now, self.rays, self.R, self.t), self.box)
        return float(np.mean(in_front & ~inside))


def depth_blocked(depth):
    """True if most of the depth image has no reading (0) or is right in front of the lens."""
    return np.mean(depth < BLOCKED_NEAR) > BLOCKED_FRACTION


class CameraCheck:
    """Measures how far the picture has shifted since the background was learned.

    ORB finds corner-like points and describes each one; the same points are then found again
    in the current frame, and RANSAC finds the one movement most of them agree on. Points on
    a person do not match anything in the reference, so they drop out.
    The detect + match steps follow the OpenCV tutorials "ORB" and "Feature Matching":
        https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html
        https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html
    """

    SCALE = 2                                      # images are halved: faster, less noise

    def __init__(self, reference, box_pixels):
        """Find the reference points, using only the picture outside the projected box."""
        height, width = reference.shape[:2]
        self.centre = np.array([width / 2, height / 2])
        outline = cv2.convexHull(np.round(box_pixels).astype(np.int32))
        outside = cv2.fillConvexPoly(np.full((height, width), 255, np.uint8), outline, 0)
        self.outside = outside[::self.SCALE, ::self.SCALE].copy()
        self.orb = cv2.ORB_create(1000)
        # crossCheck keeps a pair only if each point is the other one's best match.
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_points, self.ref_descriptors = self._features(reference)

    def _features(self, colour):
        """ORB points (full-size pixel coordinates, N x 2) and their descriptors."""
        grey = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
        size = (grey.shape[1] // self.SCALE, grey.shape[0] // self.SCALE)
        grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        keypoints, descriptors = self.orb.detectAndCompute(grey, self.outside)
        return np.float32([k.pt for k in keypoints]).reshape(-1, 2) * self.SCALE, descriptors

    def measure(self, colour):
        """Returns (shift in px, rotation in degrees, inliers); inliers 0 = nothing matched."""
        points, descriptors = self._features(colour)
        if self.ref_descriptors is None or descriptors is None:
            return 0.0, 0.0, 0
        matches = self.matcher.match(self.ref_descriptors, descriptors)
        if len(matches) < 3:
            return 0.0, 0.0, 0
        before = self.ref_points[[m.queryIdx for m in matches]]
        after = points[[m.trainIdx for m in matches]]
        # M is 2x3: rotation + scale in the first two columns, translation in the last.
        M, inliers = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC)
        if M is None:
            return 0.0, 0.0, 0
        # Shift = how far the image CENTRE moved. (The translation column alone is the shift
        # of the top-left corner, which a small rotation also changes.)
        shift = np.linalg.norm(M @ [*self.centre, 1.0] - self.centre)
        angle = abs(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        return float(shift), float(angle), int(inliers.sum())


def entry_side(points, box):
    """Name of the box face that the blob's points (N x 3) are closest to.

    Uses the median distance to each face, so a few stray points do not decide.
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    distance = {"FRONT": y - box["y"][0], "BACK": box["y"][1] - y,
                "LEFT": x - box["x"][0], "RIGHT": box["x"][1] - x, "TOP": box["z"][1] - z}
    return min(distance, key=lambda side: np.median(distance[side]))


class Approach:
    """For one intrusion: the side it entered from and its closest point to the exhibit."""

    def __init__(self, points, box, target):
        """points: the blob on the first alarm frame. target: N x 3 exhibit points."""
        self.side = entry_side(points, box)
        # 1000 exhibit points are plenty; the step keeps them spread over the whole exhibit.
        self.target = target[::len(target) // 1000 + 1]
        self.low, self.high = target.min(axis=0), target.max(axis=0)
        self.distance, self.point = np.inf, None
        self.update(points)

    def update(self, points):
        """Keep the closest blob point seen so far."""
        if len(points) == 0:
            return
        # Comparing every blob point with every exhibit point is too slow. So first take the
        # 300 blob points nearest to the box around the exhibit, then measure those exactly.
        if len(points) > 300:
            outside = np.maximum(np.maximum(self.low - points, points - self.high), 0)
            rough = np.sum(outside ** 2, axis=1)
            points = points[np.argpartition(rough, 300)[:300]]
        distance = np.linalg.norm(points[:, None] - self.target[None], axis=2).min(axis=1)
        best = int(distance.argmin())
        if distance[best] < self.distance:
            self.distance, self.point = float(distance[best]), points[best].astype(np.float64)

    def text(self):
        """E.g. 'entered from LEFT, closest 0.032 m from exhibit'."""
        return f"entered from {self.side}, closest {self.distance:.3f} m from exhibit"


# ---------------------------------------------------------------------------------------
# Display and logging
# ---------------------------------------------------------------------------------------

# Event types: name in events.csv -> (name on screen, start of the image file name).
EVENT_TYPES = {"INTRUSION": ("ALARM", "alarm"), "WARNING": ("WARNING", "warning"),
               "EXHIBIT_MISSING": ("EXHIBIT MISSING", "missing"),
               "EXHIBIT_HIDDEN": ("EXHIBIT HIDDEN", "hidden"),
               "CAMERA_BLOCKED": ("CAMERA BLOCKED", "blocked"),
               "CAMERA_MOVED": ("CAMERA MOVED", "moved")}
CSV_HEADER = ["timestamp", "event", "blob_area", "image", "frame", "event_type", "entry_side",
              "closest_m", "closest_x", "closest_y", "closest_z"]
YELLOW = (0, 255, 255)


def draw(colour, mask, unstable, box_pixels, alarm_on, frame_no,
         status=None, outer_pixels=None, warn_mask=None, exhibit_mask=None):
    """Colour image with intruding pixels in red, ignored (unstable) pixels tinted dark
    blue, the box outline and a state label.

    Optional: status = list of text lines shown instead of the label; outer_pixels and
    warn_mask = warning zone and the pixels in it (yellow); exhibit_mask = green outline."""
    view = colour.copy()
    view[unstable] = (0.7 * view[unstable] + 0.3 * np.array([139, 0, 0])).astype(np.uint8)  # BGR
    if warn_mask is not None:
        view[warn_mask > 0] = YELLOW
    view[mask > 0] = (0, 0, 255)
    if exhibit_mask is not None:
        contours, _ = cv2.findContours(to_mask(exhibit_mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(view, contours, -1, (0, 255, 0), 1)
    if outer_pixels is not None:
        outer = np.round(outer_pixels).astype(int)
        for i, j in BOX_EDGES:
            cv2.line(view, tuple(outer[i]), tuple(outer[j]), YELLOW, 1)
    box_colour = (0, 0, 255) if alarm_on else (0, 255, 0)
    pts = np.round(box_pixels).astype(int)
    for i, j in BOX_EDGES:
        cv2.line(view, tuple(pts[i]), tuple(pts[j]), box_colour, 2)
    if status is not None:
        text_colour = {"CLEAR": (0, 255, 0), "WARNING": YELLOW}.get(status[0], (0, 0, 255))
        for row, (line, scale) in enumerate(zip(status, (0.7, 0.45, 0.45))):
            put_text(view, line, (10, 25 + 20 * row), scale, text_colour)
        return view
    label = "ALARM" if alarm_on else "clear"
    cv2.putText(view, f"{label}   frame {frame_no}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_colour, 2)
    return view


def put_text(view, text, place, scale, colour):
    """Write text with a black outline, so it shows on any background."""
    cv2.putText(view, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(view, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1)


def draw_closest(view, approach, rvec, tvec, K, dist):
    """Mark the closest approach on the image: a dot at that 3-D point, with the distance."""
    pixel, _ = cv2.projectPoints(approach.point.reshape(1, 3), rvec, tvec, K, dist)
    x, y = np.round(pixel.ravel()).astype(int).tolist()
    cv2.circle(view, (x, y), 6, (255, 255, 255), -1)
    cv2.circle(view, (x, y), 4, (255, 0, 255), -1)
    put_text(view, f"closest {approach.distance:.3f} m", (x + 10, y - 8), 0.5, (255, 255, 255))


def format_time(timestamp_ms, fmt="%Y-%m-%d %H:%M:%S", ms_sep="."):
    """Turn a timestamp in ms since 1970 into local time text, e.g. '2026-12-16 14:30:05.123'."""
    text = time.strftime(fmt, time.localtime(timestamp_ms / 1000.0))
    return f"{text}{ms_sep}{int(timestamp_ms % 1000):03d}"


def keep_old_csv(events_csv):
    """Rename an events CSV made before the new columns, so rows of two formats never mix."""
    if not os.path.isfile(events_csv):
        return
    with open(events_csv, newline="") as f:
        header = next(csv.reader(f), None)
    if header != CSV_HEADER:
        old_path = f"{events_csv[:-4]}_old_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        os.rename(events_csv, old_path)
        print(f"{events_csv} has the old columns; kept as {old_path}, starting a new file.")


def log_event(timestamp_ms, event, area, image_path, frame_no, events_csv=EVENTS_CSV,
              event_type="INTRUSION", approach=None):
    """Append one row to the events CSV (the header is written when the file is new).

    approach: the Approach of an intrusion. Its side is logged on both rows, its closest
    point only on END, when it is final.
    """
    keep_old_csv(events_csv)
    new_file = not os.path.isfile(events_csv)
    side = approach.side if approach else ""
    closest = ["", "", "", ""]
    if approach and event == "END":
        closest = [f"{value:.3f}" for value in (approach.distance, *approach.point)]
    with open(events_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_HEADER)
        writer.writerow([format_time(timestamp_ms), event, area, image_path, frame_no,
                         event_type, side, *closest])


def report_event(event, timestamp_ms, area, view, frame_no,
                 events_csv=EVENTS_CSV, image_prefix="alarm", event_type="INTRUSION", approach=None):
    """Handle one Alarm result: on START save a snapshot and log it, on END just log it.

    event is what Alarm.update returned ("START", "END" or None; None does nothing).
    The snapshot is saved as logs/<image_prefix>_<time>.png; its path is returned on START.
    """
    name = EVENT_TYPES[event_type][0]
    if event == "START":
        stamp = format_time(timestamp_ms, "%Y%m%d_%H%M%S", "_")   # e.g. 20261216_143005_123
        image_path = os.path.join(LOG_DIR, f"{image_prefix}_{stamp}.png")
        cv2.imwrite(image_path, view)
        log_event(timestamp_ms, "START", area, image_path, frame_no, events_csv, event_type, approach)
        print(f"{name} START  frame {frame_no}  {format_time(timestamp_ms)}  blob {area} px  -> {image_path}")
        return image_path
    if event == "END":
        log_event(timestamp_ms, "END", area, "", frame_no, events_csv, event_type, approach)
        print(f"{name} END    frame {frame_no}  {format_time(timestamp_ms)}"
              + (f"  {approach.text()}" if approach else ""))
    return None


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
    parser.add_argument("--no-exhibit-check", action="store_true", help="no EXHIBIT MISSING alarm")
    parser.add_argument("--no-hidden-check", action="store_true", help="no EXHIBIT HIDDEN alarm")
    parser.add_argument("--no-camera-check", action="store_true",
                        help="no CAMERA BLOCKED / CAMERA MOVED alarms")
    parser.add_argument("--warn-margin", type=float, default=WARN_MARGIN, metavar="METRES",
                        help=f"size of the warning zone around the box (default {WARN_MARGIN}; 0 = off)")
    parser.add_argument("--debug", action="store_true", help="print every camera-shift check")
    parser.add_argument("--dashboard", action="store_true",
                        help="show a dashboard in the web browser instead of the plain window")
    sound = parser.add_mutually_exclusive_group()
    sound.add_argument("--mute", action="store_true", help="no siren")
    sound.add_argument("--sound", action="store_true",
                       help="siren also with --play (it is always off with --no-display)")
    args = parser.parse_args()
    if args.play and args.filters:
        parser.error("--filters is for the live camera; a recording keeps the depth it was saved with")
    if args.warn_margin < 0:
        parser.error("--warn-margin cannot be negative")
    if args.dashboard and args.no_display:
        parser.error("--dashboard is a display, so it cannot be used with --no-display")
    siren = Siren(not args.mute and not args.no_display and (not args.play or args.sound))

    K, dist, rvec, tvec, R, box = load_config(args.config)
    if args.play:
        # With a window, play at the recorded speed; without one, as fast as possible.
        cam = FileCamera(args.play, loop=False, realtime=not args.no_display)
    else:
        cam = Camera(filters=args.filters)
    os.makedirs(LOG_DIR, exist_ok=True)
    dashboard = None
    if args.dashboard:
        from dashboard import Dashboard   # only loaded when it is used
        dashboard = Dashboard(bool(args.play), {name: names[0] for name, names in EVENT_TYPES.items()})

    print(f"Learning background from {BACKGROUND_FRAMES} frames - keep the box empty...")
    reference = []                    # gets the last colour frame, for the camera-moved check
    background, noise, unstable = learn_background(
        dashboard.watch(cam, BACKGROUND_FRAMES) if dashboard else cam, BACKGROUND_FRAMES, reference)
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
    masked_percent = 100 * masked / max(in_box.sum(), 1)
    print(f"Unstable pixels ignored inside the projected box: {masked} of {in_box.sum()} "
          f"({masked_percent:.0f}%)")

    # Warning zone around the box.
    outer_box = enlarge_box(box, args.warn_margin) if args.warn_margin > 0 else None
    outer_pixels = project_box(outer_box, rvec, tvec, K, dist) if outer_box else None

    # Exhibit removed / hidden. Its points are also the target for "how close did it come".
    check_missing, check_hidden = not args.no_exhibit_check, not args.no_hidden_check
    exhibit = None
    if check_missing or check_hidden:
        exhibit = ExhibitCheck(background, unstable, rays, R, tvec, box)
        print(f"Exhibit: {len(exhibit.points)} pixels found, {exhibit.counted.sum()} of them used "
              "for the EXHIBIT MISSING / HIDDEN checks")
        if not exhibit.enabled:
            print(f"WARNING: fewer than {EXHIBIT_MIN_PX} exhibit pixels - "
                  "EXHIBIT MISSING / HIDDEN checks are OFF")
            exhibit = None
    target = exhibit.points if exhibit else np.array([[np.mean(box[axis]) for axis in "xyz"]])

    # Camera blocked / moved.
    camera_check = None if args.no_camera_check else CameraCheck(reference[-1], box_pixels)
    if camera_check and len(camera_check.ref_points) < MOVED_MIN_INLIERS:
        print(f"WARNING: only {len(camera_check.ref_points)} reference points in the picture - "
              "CAMERA MOVED cannot work in this scene")

    # One dwell timer per event type.
    alarms = {"INTRUSION": Alarm(), "WARNING": Alarm(),
              "EXHIBIT_MISSING": Alarm(CHECK_FRAMES, CHECK_FRAMES),
              "EXHIBIT_HIDDEN": Alarm(HIDDEN_FRAMES, CHECK_FRAMES),
              "CAMERA_BLOCKED": Alarm(CHECK_FRAMES, CHECK_FRAMES),
              "CAMERA_MOVED": Alarm(MOVED_CHECKS, np.inf)}      # never clears: redo the setup
    counts = dict.fromkeys(alarms, 0)
    alarm = alarms["INTRUSION"]
    approach = None                      # Approach of the running intrusion
    alarm_view, alarm_path = None, None  # its start image; the closest point is added at the end
    siren_on = False
    images = {}                          # event type -> image of its latest START, for the dashboard

    frame_no = BACKGROUND_FRAMES      # frames 0..59 were the background
    last_ts = None
    fps, last_clock = 0.0, time.perf_counter()

    try:
        while True:
            colour, depth, timestamp = cam.read_with_time()
            if colour is None:
                break
            if not args.play:
                timestamp = time.time() * 1000.0  # live: wall-clock time, in ms
            last_ts = timestamp
            events = []                           # (event type, "START" / "END" / None, area)

            # Intrusion: new things inside the box. Same test as detect(), but only the new
            # pixels get a 3-D point: converting the whole image costs about 10 ms a frame.
            new = new_pixels(depth, background, unstable)
            points = to_world(depth[new], rays[new], R, tvec)      # N x 3
            inside = np.zeros_like(new)
            inside[new] = inside_box(points, box)
            mask, area = clean_mask(to_mask(inside))
            event = alarm.update(area > 0)
            blob_points = to_world(depth[mask > 0], rays[mask > 0], R, tvec)
            if event == "START":
                approach = Approach(blob_points, box, target)
            elif alarm.active:
                approach.update(blob_points)
            events.append(("INTRUSION", event, area))

            # Warning: new things in the zone around the box. An intrusion wins: it ends a
            # running warning, and while something is inside the box no warning is counted.
            warn_mask = None
            if outer_box:
                around = np.zeros_like(new)
                around[new] = inside_box(points, outer_box)
                warn_mask, warn_area = clean_mask(to_mask(around & ~inside))
                if alarm.active:
                    if alarms["WARNING"].active:
                        events.append(("WARNING", "END", 0))
                    alarms["WARNING"] = Alarm()
                elif area == 0:
                    events.append(("WARNING", alarms["WARNING"].update(warn_area > 0), warn_area))

            # Camera blocked (covered lens, or too dark), and camera moved.
            no_depth = depth_blocked(depth)
            blocked = False
            if camera_check:
                blocked = no_depth or colour.mean() < DARK_BRIGHTNESS
                events.append(("CAMERA_BLOCKED", alarms["CAMERA_BLOCKED"].update(blocked), 0))
                if frame_no % MOVED_EVERY == 0 and not blocked:
                    shift, angle, inliers = camera_check.measure(colour)
                    decided = inliers >= MOVED_MIN_INLIERS   # else people may be in front
                    if args.debug:
                        print(f"frame {frame_no}  camera shift {shift:.2f} px, rotation {angle:.2f} deg, "
                              f"{inliers} inliers" + ("" if decided else "  (too few, not used)"))
                    if decided:
                        moved = shift > MOVED_SHIFT_PX or angle > MOVED_ANGLE
                        events.append(("CAMERA_MOVED", alarms["CAMERA_MOVED"].update(moved), 0))

            # Exhibit removed. Skipped while there is no depth at all: that says nothing
            # about the exhibit, only about the camera.
            if exhibit and check_missing and not no_depth:
                farther, no_reading = exhibit.fraction_gone(depth)
                gone = farther + no_reading
                missing = gone > REMOVED_ON and farther >= REMOVED_MIN_FAR
                events.append(("EXHIBIT_MISSING",
                               alarms["EXHIBIT_MISSING"].update(missing, gone < REMOVED_OFF),
                               round(gone * int(exhibit.counted.sum()))))

            # Exhibit hidden. CAMERA BLOCKED has priority: while the camera is covered nothing
            # is counted here, and a running EXHIBIT HIDDEN ends when CAMERA BLOCKED starts.
            if exhibit and check_hidden and not blocked:
                hidden = exhibit.fraction_hidden(depth)
                events.append(("EXHIBIT_HIDDEN",
                               alarms["EXHIBIT_HIDDEN"].update(hidden > HIDDEN_ON, hidden < HIDDEN_OFF),
                               round(hidden * int(exhibit.counted.sum()))))
            elif blocked and alarms["CAMERA_BLOCKED"].active:
                if alarms["EXHIBIT_HIDDEN"].active:
                    events.append(("EXHIBIT_HIDDEN", "END", 0))
                alarms["EXHIBIT_HIDDEN"] = Alarm(HIDDEN_FRAMES, CHECK_FRAMES)

            # Siren: on while anything except a WARNING is active.
            want_siren = any(a.active for name, a in alarms.items() if name != "WARNING")
            if want_siren and not siren_on:
                siren.start()
            elif siren_on and not want_siren:
                siren.stop()
            siren_on = want_siren

            events = [e for e in events if e[1] is not None]
            for event_type, event, _ in events:
                counts[event_type] += event == "START"
            now = time.perf_counter()             # smoothed frames per second
            fps += 0.1 * (1.0 / max(now - last_clock, 1e-6) - fps)
            last_clock = now

            view = None
            if events or not (args.no_display or dashboard):
                active = [EVENT_TYPES[name][0] for name, a in alarms.items() if a.active]
                status = [" + ".join(active) or "CLEAR",
                          f"{fps:.0f} fps   masked {masked_percent:.0f}%   frame {frame_no}",
                          "   ".join(f"{EVENT_TYPES[name][1]} {n}" for name, n in counts.items())]
                view = draw(colour, mask, unstable, box_pixels, alarm.active, frame_no, status,
                            outer_pixels, warn_mask, exhibit.mask if exhibit else None)
            for event_type, event, event_area in events:
                path = report_event(event, timestamp, event_area, view, frame_no,
                                    image_prefix=EVENT_TYPES[event_type][1], event_type=event_type,
                                    approach=approach if event_type == "INTRUSION" else None)
                images[event_type] = path or images.get(event_type)
                if event_type == "INTRUSION" and event == "START":
                    alarm_view, alarm_path = view.copy(), path
                elif event_type == "INTRUSION":   # END: now the closest point is known
                    draw_closest(alarm_view, approach, rvec, tvec, K, dist)
                    cv2.imwrite(alarm_path, alarm_view)

            if dashboard:             # the same picture, but without the text lines on it
                view = draw(colour, mask, unstable, box_pixels, alarm.active, frame_no, [""],
                            outer_pixels, warn_mask, exhibit.mask if exhibit else None)
                if alarm.active:
                    draw_closest(view, approach, rvec, tvec, K, dist)
                if dashboard.update(view, [name for name, a in alarms.items() if a.active], counts,
                                    events, timestamp, approach, fps, frame_no, images):
                    break
            elif not args.no_display:
                if alarm.active:
                    draw_closest(view, approach, rvec, tvec, K, dist)
                cv2.imshow("Exhibit Guard", view)
                if cv2.waitKey(1) & 0xFF == 27:  # Esc
                    break
            frame_no += 1
    except RuntimeError as e:
        print(f"Camera error: {e}")
    finally:
        siren.stop()              # first, so it also goes quiet on Esc, Ctrl+C or an error
        for event_type, a in alarms.items():      # source ended mid-event: close the event
            if not a.active or last_ts is None:
                continue
            ended = approach if event_type == "INTRUSION" else None
            log_event(last_ts, "END", 0, "", frame_no, event_type=event_type, approach=ended)
            print(f"{EVENT_TYPES[event_type][0]} END    frame {frame_no}  (source ended)"
                  + (f"  {ended.text()}" if ended else ""))
            if ended and alarm_path:
                draw_closest(alarm_view, ended, rvec, tvec, K, dist)
                cv2.imwrite(alarm_path, alarm_view)
        cam.stop()
        cv2.destroyAllWindows()
    print("Events: " + ", ".join(f"{name} {n}" for name, n in counts.items()))
    print(f"Done: {frame_no} frames processed.")
    if dashboard:
        dashboard.finish()        # keeps the page open until Ctrl+C


if __name__ == "__main__":
    main()
