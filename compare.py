"""Phase 7: run guard.py (3-D depth) and baseline_2d.py (2-D colour) on the same recording.

Both detectors are run frame by frame on the same frames, with the same constants and the
same Alarm dwell timer, so any difference comes from 3-D depth vs 2-D colour alone.
Nothing is written to the event logs; this script only measures.

Ground truth (synthetic run only): make_fake_run.py's own ray-caster renders each frame
again WITHOUT noise. A frame counts as "intruded" when at least one pixel of a moving
object (person or hand) has its true 3-D point inside the guard box. The box test uses
guard.py's to_world / inside_box, so it is the same box both detectors use.

Prints:
  - a per-frame table (truth, blob size and alarm state of each system)
  - a summary: alarm START/END frames, false alarms, missed intrusions, delay to alarm
Saves:
  - docs/compare_<frame>.png: depth version (left) and 2-D version (right) side by side,
    at the frame where the two disagree most (see disagreement() below)

Usage:
    python compare.py --play recordings/fake_run --config recordings/fake_run/config.json
    python compare.py ... --changes-only     only print frames where something changed
    python compare.py ... --no-truth         a real recording: skip the ground-truth columns
"""

import argparse
import os

import cv2
import numpy as np

import baseline_2d
import guard
from camera import FileCamera

DOCS_DIR = "docs"


# ---------------------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------------------

def ground_truth(n_frames, rays, R, tvec, box):
    """For each frame of the synthetic run: how many true person/hand pixels are inside the box.

    Returns an int array of length n_frames (0 = nothing inside the box).
    """
    import make_fake_run as fake   # only needed here, and only for the synthetic run

    fake_rays = fake.camera_rays()
    static = fake.static_scene(fake_rays)
    moving_ids = [fake.LEGS, fake.TORSO, fake.HEAD, fake.SLEEVE, fake.HAND]
    counts = np.zeros(n_frames, dtype=int)
    for frame in range(n_frames):
        if fake.person_x(frame) is None and fake.hand_tip_x(frame) is None:
            continue                                   # nothing moving: nothing to check
        depth, ids, _ = fake.add_moving_objects(static, fake_rays, frame)
        depth = np.where(np.isfinite(depth), depth, 0).astype(np.float32)  # ray t = camera z
        inside = guard.inside_box(guard.to_world(depth, rays, R, tvec), box)
        counts[frame] = int(np.sum(inside & np.isin(ids, moving_ids)))
    return counts


def runs(flags, first_frame):
    """Turn a per-frame boolean array into a list of (start, end) frame runs, end exclusive."""
    result, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            result.append((first_frame + start, first_frame + i))
            start = None
    if start is not None:
        result.append((first_frame + start, first_frame + len(flags)))
    return result


# ---------------------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------------------

def disagreement(alarm_3d, alarm_2d, area_3d, area_2d):
    """How strongly the two systems disagree on one frame, as a sortable tuple.

    First priority: the alarm states differ (one says ALARM, the other clear).
    Then: the difference in detected blob size, in pixels.
    """
    return (alarm_3d != alarm_2d, abs(area_3d - area_2d))


def side_by_side(view_3d, view_2d):
    """Put the two views next to each other, each with a title bar on top."""
    tiles = []
    for view, title in ((view_3d, "3-D depth (guard.py)"), (view_2d, "2-D colour (baseline_2d.py)")):
        bar = np.full((36, view.shape[1], 3), 40, dtype=np.uint8)
        cv2.putText(bar, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(np.vstack([bar, view]))
    gap = np.full((tiles[0].shape[0], 6, 3), 255, dtype=np.uint8)
    return np.hstack([tiles[0], gap, tiles[1]])


def summarise(name, events, active, truth_runs, truth, timestamps, first_frame):
    """Work out the summary numbers for one system; returns a dict of printable strings."""
    alarm_runs = runs(active, first_frame)
    starts = [f for f, e in events if e == "START"]
    ends = [f for f, e in events if e == "END"]
    row = {"system": name,
           "START frames": ", ".join(map(str, starts)) or "-",
           "END frames": ", ".join(map(str, ends)) or "-"}
    if truth is None:
        return row

    # False alarm: an alarm event during which nothing was ever inside the box.
    false_alarms = [r for r in alarm_runs if not truth[r[0] - first_frame:r[1] - first_frame].any()]
    row["false alarms"] = f"{len(false_alarms)}" + (
        "  (" + ", ".join(f"{a}-{b - 1}" for a, b in false_alarms) + ")" if false_alarms else "")
    # Also count every alarm frame with an empty box. This includes the OFF_FRAMES
    # tail after a real intrusion ends, so it is never 0 for a correct alarm either.
    row["alarm frames, box empty"] = str(int(np.sum(active & ~truth)))

    missed, delays = [], []
    for start, end in truth_runs:
        hit = np.flatnonzero(active[start - first_frame:end - first_frame])
        if len(hit) == 0:
            missed.append(f"{start}-{end - 1}")
        else:
            alarm_frame = start + int(hit[0])
            ms = timestamps[alarm_frame - first_frame] - timestamps[start - first_frame]
            delays.append(f"{alarm_frame - start} fr / {ms:.0f} ms")
    row["missed intrusions"] = f"{len(missed)}" + (f"  ({', '.join(missed)})" if missed else "")
    row["delay to alarm"] = ", ".join(delays) or "-"
    return row


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------

def main():
    """Run both detectors in lockstep, print the comparison and save the side-by-side image."""
    parser = argparse.ArgumentParser(description="Compare guard.py (3-D) with baseline_2d.py (2-D)")
    parser.add_argument("--play", metavar="FOLDER", required=True, help="recording folder")
    parser.add_argument("--config", default="config.json", help="config file (default config.json)")
    parser.add_argument("--changes-only", action="store_true",
                        help="print only frames where the truth, a blob or an alarm changes")
    parser.add_argument("--no-truth", action="store_true",
                        help="not the synthetic run: skip ground truth (no false/missed counts)")
    args = parser.parse_args()

    K, dist, rvec, tvec, R, box = guard.load_config(args.config)

    # Each system gets its own player, so each learns its background exactly as it does
    # when run on its own. Both read the same frames in the same order.
    cam_3d = FileCamera(args.play, loop=False, realtime=False)
    cam_2d = FileCamera(args.play, loop=False, realtime=False)
    n_total = cam_3d.frames
    first = guard.BACKGROUND_FRAMES

    background, _, unstable = guard.learn_background(cam_3d, first)
    subtractor = baseline_2d.learn_background_2d(cam_2d, first)
    height, width = background.shape
    rays = guard.make_rays(K, dist, width, height)
    box_pixels = guard.project_box(box, rvec, tvec, K, dist)
    roi = baseline_2d.roi_rectangle(box, rvec, tvec, K, dist, width, height)

    truth = None
    if not args.no_truth:
        print("Rendering noise-free ground truth from make_fake_run.py ...")
        truth_px = ground_truth(n_total, rays, R, tvec, box)[first:]
        truth = truth_px > 0

    alarm_3d, alarm_2d = guard.Alarm(), baseline_2d.Alarm()
    events_3d, events_2d = [], []
    rows, timestamps = [], []
    best_score, best_frame, best_views = None, None, None

    print()
    print(" frame  truth_px | 3D blob  3D alarm | 2D blob  2D alarm | note")
    frame_no = first
    previous = None
    while True:
        colour, depth, ts = cam_3d.read_with_time()
        colour_2d, _, _ = cam_2d.read_with_time()
        if colour is None or colour_2d is None:
            break
        mask_3d, area_3d = guard.detect(depth, background, unstable, rays, R, tvec, box)
        mask_2d, area_2d = baseline_2d.detect_2d(colour_2d, subtractor, roi)
        ev_3d = alarm_3d.update(area_3d > 0)
        ev_2d = alarm_2d.update(area_2d > 0)
        if ev_3d:
            events_3d.append((frame_no, ev_3d))
        if ev_2d:
            events_2d.append((frame_no, ev_2d))
        timestamps.append(ts)
        rows.append((alarm_3d.active, alarm_2d.active))

        # Keep the views of the frame where the systems disagree most so far.
        score = disagreement(alarm_3d.active, alarm_2d.active, area_3d, area_2d)
        if best_score is None or score > best_score:
            best_score, best_frame = score, frame_no
            best_views = (guard.draw(colour, mask_3d, unstable, box_pixels, alarm_3d.active, frame_no),
                          baseline_2d.draw_2d(colour_2d, mask_2d, roi, alarm_2d.active, frame_no))

        tp = int(truth_px[frame_no - first]) if truth is not None else -1
        notes = []
        if ev_3d:
            notes.append(f"3D {ev_3d}")
        if ev_2d:
            notes.append(f"2D {ev_2d}")
        if alarm_3d.active != alarm_2d.active:
            notes.append("DISAGREE")
        state = (tp > 0, area_3d > 0, alarm_3d.active, area_2d > 0, alarm_2d.active)
        if not args.changes_only or state != previous or ev_3d or ev_2d:
            truth_text = f"{tp:8d}" if truth is not None else "     n/a"
            print(f" {frame_no:5d}  {truth_text} | {area_3d:7d}  {'ALARM' if alarm_3d.active else '-':>8} "
                  f"| {area_2d:7d}  {'ALARM' if alarm_2d.active else '-':>8} | {' '.join(notes)}")
        previous = state
        frame_no += 1
    cam_3d.stop()
    cam_2d.stop()

    # Close alarms still running when the recording ends (as guard.py's finally block does).
    for alarm, events in ((alarm_3d, events_3d), (alarm_2d, events_2d)):
        if alarm.active:
            events.append((frame_no, "END"))

    active = np.array(rows, dtype=bool).reshape(-1, 2)
    if truth is not None:
        truth = truth[:len(active)]
    truth_runs = runs(truth, first) if truth is not None else []

    # ---- summary table ----
    print()
    if truth is not None:
        print("Ground truth: something inside the 3-D box in frames "
              + (", ".join(f"{a}-{b - 1}" for a, b in truth_runs) or "none"))
    table = [summarise("3-D depth (guard)", events_3d, active[:, 0], truth_runs, truth, timestamps, first),
             summarise("2-D colour (baseline)", events_2d, active[:, 1], truth_runs, truth, timestamps, first)]
    keys = list(table[0].keys())
    key_w = max(len(k) for k in keys)
    col_w = [max(len(r[k]) for k in keys) for r in table]
    print()
    for k in keys:
        print(f"  {k:<{key_w}}  |  " + "  |  ".join(f"{r[k]:<{w}}" for r, w in zip(table, col_w)))

    # ---- side-by-side image ----
    os.makedirs(DOCS_DIR, exist_ok=True)
    path = os.path.join(DOCS_DIR, f"compare_{best_frame}.png")
    cv2.imwrite(path, side_by_side(*best_views))
    reason = "alarm states differ" if best_score[0] else "alarm states agree everywhere"
    print(f"\nMost disagreement at frame {best_frame} ({reason}, blob sizes differ by "
          f"{best_score[1]} px) -> {path}")


if __name__ == "__main__":
    main()
