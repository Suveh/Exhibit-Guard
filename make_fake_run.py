"""Make a synthetic test recording, so the pipeline can be tested without a camera.

Writes recordings/fake_run/ in exactly the format camera.py's Recorder uses
(meta.npz, colour.mp4, chunk_000.npz, chunk_001.npz), so it plays back with
    python camera.py --play recordings/fake_run
or FileCamera("recordings/fake_run").

The scene is ray-cast from a camera 1.3 m up, tilted 20 degrees down:
    - a floor, and a wall 2.6 m away
    - a table (top 0.75 m high) with a box-shaped "exhibit" on it
    - frames  60-330: a "person" walks left to right between the exhibit and the wall
    - frames 450-585: a "hand" reaches in from the right into the space above
                      the exhibit, holds there, then pulls back
Depth gets D435-like noise (grows with distance squared), a few fixed
zero-depth holes, random dropouts, and missing pixels along object edges.

It also writes recordings/fake_run/config.json with the ground-truth values that
setup_volume.py will measure on the real setup: K, dist, the pose (rvec, tvec) of a
virtual 10 cm ArUco marker lying on the table in front of the exhibit, and the guard
box in that marker's frame. Test guard.py with
    python guard.py --play recordings/fake_run --config recordings/fake_run/config.json

Usage:
    python make_fake_run.py
    python make_fake_run.py --remove-exhibit    writes recordings/fake_run_removed/ instead:
                                                the same run, but the exhibit disappears at
                                                frame 300 (tests guard.py's EXHIBIT MISSING)
"""

import argparse
import os
import glob
import json
import time

import cv2
import numpy as np

from camera import CHUNK_FRAMES, FPS, HEIGHT, RECORDINGS_DIR, WIDTH, save_depth_chunk

OUT_DIR = os.path.join(RECORDINGS_DIR, "fake_run")
REMOVED_OUT_DIR = os.path.join(RECORDINGS_DIR, "fake_run_removed")   # --remove-exhibit
N_FRAMES = 600                     # 20 s at 30 fps
REMOVE_FRAME = N_FRAMES // 2       # --remove-exhibit: first frame without the exhibit
SCALE = 0.001                      # depth units: 1 raw unit = 1 mm, as on a D435

# Typical D435 colour-camera intrinsics at 640x480. The D435 colour stream reports
# zero distortion coefficients, so dist is all zeros.
K = np.array([[615.3, 0.0, 323.9],
              [0.0, 615.5, 238.4],
              [0.0, 0.0, 1.0]])
DIST = np.zeros(5)

# Camera pose in the world (world: x right, y up, z forward along the floor; metres).
CAM_POS = np.array([0.0, 1.3, 0.0])
CAM_PITCH = np.radians(20.0)       # tilted down

# Scene layout (metres).
WALL_Z = 2.6
TABLE_TOP = 0.75
TABLE = ((-0.7, TABLE_TOP - 0.04, 0.75), (0.7, TABLE_TOP, 1.55))           # top slab
EXHIBIT = ((-0.12, TABLE_TOP, 1.05), (0.12, TABLE_TOP + 0.25, 1.25))
PERSON_Z = 1.95                    # centre of the person's path (between exhibit and wall)

# Virtual ArUco marker lying flat on the table, centred 7 cm in front of the exhibit's
# front face (the marker covers z = 0.88..0.98, the exhibit starts at z = 1.05).
MARKER_SIZE = 0.10
MARKER_CENTRE = np.array([0.0, TABLE_TOP, 0.93])

# Guard box in the MARKER frame (metres): x along the table, y away from the camera, z up.
# In that frame the exhibit fills x -0.12..0.12, y 0.12..0.32, z 0..0.25.
# Sides, front and back get a 10 cm margin. The top gets 20 cm: the hand hovers 12 cm
# above the exhibit and is ~7 cm thick, so its top surface is ~19.5 cm above the exhibit.
# A 10 cm top margin would leave the hand outside the box.
GUARD_BOX = {"x": [-0.22, 0.22], "y": [0.02, 0.42], "z": [0.0, 0.45]}

# Object ids, used to pick a colour for each pixel.
FLOOR, WALL, TABLE_ID, EXHIBIT_ID, LEGS, TORSO, HEAD, SLEEVE, HAND = range(1, 10)
COLOURS = {                        # BGR
    FLOOR: (90, 105, 120), WALL: (200, 205, 210), TABLE_ID: (40, 75, 120),
    EXHIBIT_ID: (60, 160, 200), LEGS: (90, 50, 30), TORSO: (40, 40, 170),
    HEAD: (140, 170, 210), SLEEVE: (70, 120, 60), HAND: (130, 160, 205),
}
LIGHT = np.array([0.3, 0.8, -0.5]) / np.linalg.norm([0.3, 0.8, -0.5])  # points towards the light


def camera_rays():
    """World-space ray direction per pixel, scaled so ray parameter t = camera z-depth."""
    u, v = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    xc = (u - K[0, 2]) / K[0, 0]   # camera coordinates: x right, y down, z forward (z = 1)
    yc = (v - K[1, 2]) / K[1, 1]
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, np.cos(CAM_PITCH), np.sin(CAM_PITCH)])
    forward = np.array([0.0, -np.sin(CAM_PITCH), np.cos(CAM_PITCH)])
    rays = xc[..., None] * right - yc[..., None] * up + forward
    rays[np.abs(rays) < 1e-12] = 1e-12  # avoid dividing by exactly zero in the slab test
    return rays


def hit_plane(rays, axis, value, normal):
    """Ray parameter where each ray meets the plane world[axis] = value (inf if behind)."""
    t = (value - CAM_POS[axis]) / rays[..., axis]
    t[t <= 0] = np.inf
    return t, np.broadcast_to(np.array(normal, dtype=np.float64), rays.shape)


def hit_box(rays, bmin, bmax):
    """Slab test against an axis-aligned box: returns entry t (inf = miss) and surface normal."""
    bmin, bmax = np.asarray(bmin, dtype=np.float64), np.asarray(bmax, dtype=np.float64)
    t1 = (bmin - CAM_POS) / rays
    t2 = (bmax - CAM_POS) / rays
    tnear = np.minimum(t1, t2)
    t_in = tnear.max(axis=-1)
    t_out = np.maximum(t1, t2).min(axis=-1)
    t = np.where((t_out >= t_in) & (t_in > 0), t_in, np.inf)
    axis = tnear.argmax(axis=-1)                 # the face the ray enters through
    normal = np.zeros(rays.shape)
    sign = -np.sign(np.take_along_axis(rays, axis[..., None], axis=-1))[..., 0]
    np.put_along_axis(normal, axis[..., None], sign[..., None], axis=-1)
    return t, normal


def hit_sphere(rays, centre, radius):
    """Ray-sphere intersection: returns nearest positive t (inf = miss) and surface normal."""
    oc = CAM_POS - np.asarray(centre)
    a = np.einsum("hwc,hwc->hw", rays, rays)
    b = 2.0 * np.einsum("hwc,c->hw", rays, oc)
    c = oc @ oc - radius * radius
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        t = (-b - np.sqrt(disc)) / (2 * a)
    t = np.where((disc >= 0) & (t > 0), t, np.inf)
    points = CAM_POS + rays * np.where(np.isfinite(t), t, 0)[..., None]
    normal = (points - centre) / radius
    return t, normal


def merge(scene, t, normal, obj_id):
    """Keep the new surface wherever it is nearer than what the scene already has."""
    depth, ids, normals = scene
    nearer = t < depth
    depth[nearer] = t[nearer]
    ids[nearer] = obj_id
    normals[nearer] = normal[nearer]


def static_scene(rays, exhibit=True):
    """Ray-cast the parts that never move: floor, wall, table, exhibit (unless exhibit=False)."""
    scene = (np.full((HEIGHT, WIDTH), np.inf), np.zeros((HEIGHT, WIDTH), np.int32),
             np.zeros((HEIGHT, WIDTH, 3)))
    merge(scene, *hit_plane(rays, 1, 0.0, (0, 1, 0)), FLOOR)
    merge(scene, *hit_plane(rays, 2, WALL_Z, (0, 0, -1)), WALL)
    merge(scene, *hit_box(rays, *TABLE), TABLE_ID)
    for lx in (-0.65, 0.61):                     # two visible table legs at the front
        merge(scene, *hit_box(rays, (lx, 0.0, 0.78), (lx + 0.04, TABLE[0][1], 0.82)), TABLE_ID)
    if exhibit:
        merge(scene, *hit_box(rays, *EXHIBIT), EXHIBIT_ID)
    return scene


def person_x(frame):
    """Person's x position (metres) or None when not in the scene."""
    start, end = 60, 330
    if not start <= frame <= end:
        return None
    return -1.7 + 3.4 * (frame - start) / (end - start)   # well outside the view at both ends


def hand_tip_x(frame):
    """x of the hand's fingertips (metres) or None. Reaches in, holds, retracts."""
    if 450 <= frame < 500:
        s = (frame - 450) / 50
        s = s * s * (3 - 2 * s)                  # smooth start and stop
        return 1.2 + (-0.06 - 1.2) * s
    if 500 <= frame < 540:
        return -0.06 + 0.015 * np.sin((frame - 500) / 6.0)   # small hover movement
    if 540 <= frame < 585:
        s = (frame - 540) / 45
        s = s * s * (3 - 2 * s)
        return -0.06 + (1.2 + 0.06) * s
    return None


def add_moving_objects(scene, rays, frame):
    """Ray-cast the person and the hand for this frame into a copy of the static scene."""
    scene = tuple(a.copy() for a in scene)
    px = person_x(frame)
    if px is not None:
        bob = 0.02 * abs(np.sin(frame * np.pi / 15))       # head bob, one step per 0.5 s
        z0, z1 = PERSON_Z - 0.12, PERSON_Z + 0.12
        merge(scene, *hit_box(rays, (px - 0.16, 0.0, z0), (px + 0.16, 0.85, z1)), LEGS)
        merge(scene, *hit_box(rays, (px - 0.22, 0.85 + bob, z0), (px + 0.22, 1.45 + bob, z1)), TORSO)
        merge(scene, *hit_sphere(rays, (px, 1.58 + bob, PERSON_Z), 0.11), HEAD)
    tip = hand_tip_x(frame)
    if tip is not None:
        y, z = TABLE_TOP + 0.25 + 0.12, 1.15          # 12 cm above the exhibit's top
        merge(scene, *hit_box(rays, (tip + 0.17, y - 0.04, z - 0.04), (tip + 1.5, y + 0.04, z + 0.04)),
              SLEEVE)
        merge(scene, *hit_box(rays, (tip, y - 0.045, z - 0.05), (tip + 0.18, y + 0.02, z + 0.05)), HAND)
    return scene


def render_colour(scene, texture, rng):
    """Shade each pixel: base colour x (ambient + diffuse light), plus texture and sensor noise."""
    depth, ids, normals = scene
    lut = np.zeros((len(COLOURS) + 1, 3))
    for obj_id, bgr in COLOURS.items():
        lut[obj_id] = bgr
    base = lut[ids]
    diffuse = np.clip(normals @ LIGHT, 0, 1)
    shade = 0.55 + 0.45 * diffuse
    falloff = 1.0 / (1.0 + 0.08 * np.where(np.isfinite(depth), depth, 5.0))
    img = base * (shade * falloff * 1.08)[..., None] + texture
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_static_holes(rng):
    """A few fixed elliptical patches where the sensor never gets a reading."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for (cx, cy), (ax, ay) in [((70, 60), (14, 9)), ((560, 110), (10, 16)),
                               ((420, 40), (7, 5)), ((150, 430), (12, 6)), ((600, 400), (8, 8))]:
        cv2.ellipse(mask, (cx, cy), (ax, ay), rng.uniform(0, 180), 0, 360, 1, -1)
    return mask.astype(bool)


def noisy_depth(depth_true, static_holes, rng):
    """Add D435-like errors to the true depth (metres); 0 means no reading."""
    depth = np.where(np.isfinite(depth_true), depth_true, 0.0)
    depth = depth + rng.normal(0, 1, depth.shape) * (0.0008 + 0.0012 * depth ** 2)
    # Pixels at depth jumps (object edges) often fail stereo matching.
    jump = np.zeros(depth.shape, bool)
    jump[:, 1:] |= np.abs(np.diff(depth_true, axis=1)) > 0.05
    jump[1:, :] |= np.abs(np.diff(depth_true, axis=0)) > 0.05
    depth[jump & (rng.random(depth.shape) < 0.4)] = 0.0
    depth[static_holes] = 0.0
    depth[rng.random(depth.shape) < 0.002] = 0.0  # scattered single-pixel dropouts
    return np.clip(depth, 0.0, None).astype(np.float32)


def marker_pose():
    """Pose of the virtual marker as cv2.solvePnP would return it: (rvec, tvec).

    solvePnP gives R, t such that  P_cam = R @ P_marker + t.
    So the columns of R are the marker's x, y, z axes written in camera coordinates,
    and t is the marker centre written in camera coordinates.
    """
    # Camera axes in world coordinates (OpenCV camera: x right, y down, z forward).
    right = np.array([1.0, 0.0, 0.0])
    down = -np.array([0.0, np.cos(CAM_PITCH), np.sin(CAM_PITCH)])
    forward = np.array([0.0, -np.sin(CAM_PITCH), np.cos(CAM_PITCH)])
    world_to_cam = np.array([right, down, forward])   # rows: P_cam = world_to_cam @ (P - CAM_POS)

    # Marker axes in world coordinates: x along the table, y away from the camera, z up.
    marker_axes_world = np.column_stack([[1.0, 0.0, 0.0],    # marker x = world +x
                                         [0.0, 0.0, 1.0],    # marker y = world +z (forward)
                                         [0.0, 1.0, 0.0]])   # marker z = world +y (up)

    R = world_to_cam @ marker_axes_world
    assert np.isclose(np.linalg.det(R), 1.0), "marker frame must be a proper rotation"
    t = world_to_cam @ (MARKER_CENTRE - CAM_POS)
    rvec, _ = cv2.Rodrigues(R)                        # 3x3 matrix -> 3-vector, like solvePnP
    return rvec.ravel(), t


def write_config(out_dir):
    """Save the ground-truth config.json (same keys setup_volume.py will write)."""
    rvec, tvec = marker_pose()
    config = {"K": K.tolist(), "dist": DIST.tolist(),
              "marker_size": MARKER_SIZE,
              "rvec": rvec.tolist(), "tvec": tvec.tolist(),
              "box": GUARD_BOX}
    path = os.path.join(out_dir, "config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved ground-truth config to {os.path.abspath(path)}")


def main():
    """Render all frames and write them in the Recorder's format."""
    parser = argparse.ArgumentParser(description="Make a synthetic test recording")
    parser.add_argument("--remove-exhibit", action="store_true",
                        help=f"the exhibit disappears at frame {REMOVE_FRAME}; "
                             f"saved to {REMOVED_OUT_DIR}")
    args = parser.parse_args()
    out_dir = REMOVED_OUT_DIR if args.remove_exhibit else OUT_DIR

    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "chunk_*.npz")):  # don't mix with an older run
        os.remove(old)

    rng = np.random.default_rng(0)
    rays = camera_rays()
    background = static_scene(rays)
    without_exhibit = static_scene(rays, exhibit=False)
    texture = cv2.GaussianBlur(rng.normal(0, 6, (HEIGHT, WIDTH, 3)), (0, 0), 1.5)  # surface grain
    static_holes = make_static_holes(rng)

    video = cv2.VideoWriter(os.path.join(out_dir, "colour.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not video.isOpened():
        raise RuntimeError("Could not open colour.mp4 for writing.")

    # Timestamps like the RealSense gives: milliseconds, ~33.3 ms apart, slight jitter.
    t0 = time.time() * 1000.0
    depth_frames, timestamps, chunk_index = [], [], 0
    for frame in range(N_FRAMES):
        removed = args.remove_exhibit and frame >= REMOVE_FRAME
        scene = add_moving_objects(without_exhibit if removed else background, rays, frame)
        video.write(render_colour(scene, texture, rng))
        depth = noisy_depth(scene[0], static_holes, rng)
        depth_frames.append(np.round(depth / SCALE).astype(np.uint16))  # same as Recorder.add
        timestamps.append(t0 + frame * 1000.0 / FPS + rng.normal(0, 0.2))
        if len(depth_frames) >= CHUNK_FRAMES or frame == N_FRAMES - 1:
            save_depth_chunk(os.path.join(out_dir, f"chunk_{chunk_index:03d}.npz"),
                             depth_frames, timestamps)
            depth_frames, timestamps, chunk_index = [], [], chunk_index + 1
        if frame % 100 == 0:
            print(f"  frame {frame}/{N_FRAMES}")
    video.release()

    np.savez(os.path.join(out_dir, "meta.npz"), K=K, dist=DIST, scale=SCALE, fps=FPS,
             frames=N_FRAMES)
    write_config(out_dir)
    print(f"Saved {N_FRAMES} frames in {chunk_index} chunk(s) to {os.path.abspath(out_dir)}")
    print("Events: person walks behind exhibit frames 60-330, "
          "hand above exhibit frames 450-585 (fully in 500-540)."
          + (f" Exhibit removed at frame {REMOVE_FRAME}." if args.remove_exhibit else ""))


if __name__ == "__main__":
    main()
