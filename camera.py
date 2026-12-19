"""Phase 1: camera access for Exhibit Guard.

Two classes share the same interface, so the rest of the project does not
care where frames come from:

    Camera      - a live Intel RealSense depth camera
    FileCamera  - plays back a recording folder saved by this script

Both provide:
    read()  -> (colour, depth)   colour: HxWx3 uint8 BGR image
                                 depth:  HxW float32, metres, 0 = no reading
    read_with_time() -> (colour, depth, timestamp)   timestamp: camera time in ms
    stop()  -> release the camera / file
    K       -> 3x3 camera intrinsic matrix (of the colour camera)
    dist    -> distortion coefficients (of the colour camera)
    scale   -> depth scale (metres per raw depth unit)

A recording is a folder recordings/run_<timestamp>/ containing:
    meta.npz                         K, dist, scale, fps, frames (total count),
                                     filters (True if the depth filters were on)
    colour.mp4                       all colour frames (mp4v video, lossy)
    chunk_000.npz, chunk_001.npz ... depth, up to CHUNK_FRAMES frames each,
                                     exact raw uint16 values compressed with zlib,
                                     plus each frame's camera timestamp (ms)
Frame i of colour.mp4 belongs with depth frame i (counting through the chunks).

Run this file directly to see a live view and record test runs:
    python camera.py                                live camera
    python camera.py --filters                      live camera, smoothed depth
    python camera.py --play recordings/run_<time>   play back a recording
"""

import argparse
import glob
import os
import threading
import time
import zlib

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # lets FileCamera work on a PC without the RealSense SDK
    rs = None


WIDTH, HEIGHT, FPS = 640, 480, 30      # colour stream, and the size read() returns
DEPTH_WIDTH, DEPTH_HEIGHT = 848, 480   # depth stream: the size Intel recommends for D400 cameras

# Depth filters, off by default because they lower the frame rate (--filters turns them on).
# Intel's recommended order, applied in Camera.read_with_time. They work on
# disparity (the left/right pixel shift, proportional to 1/depth) because stereo noise is
# about the same size everywhere in disparity, while in metres it grows with distance.
# Alpha = weight of the new value (1 = no smoothing, smaller = smoother). Delta = step, in
# disparity units, above which a difference counts as a real edge and is not smoothed.
SPATIAL_MAGNITUDE = 2       # number of smoothing passes over the image
SPATIAL_ALPHA = 0.5
SPATIAL_DELTA = 20
TEMPORAL_ALPHA = 0.4        # smooths over roughly the last few frames
TEMPORAL_DELTA = 20
NO_HOLE_FILLING = 0         # spatial filter: leave pixels without a reading empty, because
                            # filling them would invent depth
NO_PERSISTENCY = 0          # temporal filter: do not repeat old values in missing pixels

MAX_DEPTH_VIEW = 3.0        # metres; depth beyond this is shown as the "far" colour
CHUNK_FRAMES = 300          # frames per depth chunk file (10 s at 30 fps)
DEPTH_ZLIB_LEVEL = 1        # 1 = fastest zlib compression (9 = smallest but slow)
RECORDINGS_DIR = "recordings"


class Camera:
    """Live Intel RealSense camera giving aligned colour + depth frames."""

    def __init__(self, width=WIDTH, height=HEIGHT, fps=FPS, filters=False):
        """Start the RealSense pipeline and read the camera's calibration.

        width, height: colour size (depth is aligned to it). filters: smooth the depth.
        """
        if rs is None:
            raise RuntimeError("pyrealsense2 is not installed (pip install -r requirements.txt).")
        if len(rs.context().query_devices()) == 0:
            raise RuntimeError(
                "No RealSense camera found. Check the USB cable (use a USB 3 port) "
                "and confirm the camera shows up in RealSense Viewer.")

        # Ask for a depth stream (16-bit raw values) and a colour stream (BGR, OpenCV's order).
        config = rs.config()
        config.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)

        # The depth and colour sensors sit a few cm apart, so their pixels do not line up.
        # rs.align re-projects each depth frame into the colour camera's view, so that
        # depth[y, x] is the distance of the thing seen at colour[y, x].
        self.align = rs.align(rs.stream.color)

        self.filters = filters
        self.filter_chain = [
            rs.disparity_transform(True),          # depth -> disparity
            rs.spatial_filter(SPATIAL_ALPHA, SPATIAL_DELTA, SPATIAL_MAGNITUDE, NO_HOLE_FILLING),
            rs.temporal_filter(TEMPORAL_ALPHA, TEMPORAL_DELTA, NO_PERSISTENCY),
            rs.disparity_transform(False),         # disparity -> depth
        ] if filters else []
        mode = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        print(f"Depth stream {mode.width()}x{mode.height()} @ {mode.fps()} fps, "
              f"aligned to colour {width}x{height}. Filters: "
              + ("disparity + spatial + temporal (no hole filling)" if filters else "OFF"))

        # Raw depth values are integers; multiply by the scale to get metres
        # (usually 0.001, i.e. 1 unit = 1 mm).
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()

        # Intrinsics of the COLOUR camera. Because depth is aligned to colour, these
        # describe both images. K is the standard pinhole camera matrix:
        #     [fx  0 cx]     fx, fy = focal length in pixels
        #     [ 0 fy cy]     cx, cy = principal point (optical centre) in pixels
        #     [ 0  0  1]
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0.0, intr.ppx],
                           [0.0, intr.fy, intr.ppy],
                           [0.0, 0.0, 1.0]])
        self.dist = np.array(intr.coeffs, dtype=np.float64)  # k1, k2, p1, p2, k3

    def read(self):
        """Wait for the next frame pair and return (colour BGR uint8, depth metres float32)."""
        colour, depth, _ = self.read_with_time()
        return colour, depth

    def read_with_time(self):
        """Like read(), but also returns the camera timestamp of the frame in milliseconds."""
        while True:
            frames = self.pipeline.wait_for_frames(5000)  # raises RuntimeError after 5 s
            # Filter BEFORE aligning: aligning moves pixels around and leaves gaps, which
            # would disturb the filters. Each filter changes only the depth frame in the set.
            for depth_filter in self.filter_chain:
                frames = depth_filter.process(frames).as_frameset()
            frames = self.align.process(frames)
            colour_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if colour_frame and depth_frame:  # occasionally one is missing; just try again
                break

        # np.asanyarray views the SDK's memory; .copy() so the data stays valid after
        # the SDK reuses that buffer for the next frame.
        colour = np.asanyarray(colour_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.scale
        # Time the camera captured this frame (ms). Gaps between consecutive timestamps
        # show dropped frames (normally ~33.3 ms apart at 30 fps).
        timestamp = frames.get_timestamp()
        return colour, depth, timestamp

    def stop(self):
        """Stop the camera pipeline."""
        self.pipeline.stop()


class FileCamera:
    """Plays back a recording folder (meta.npz, colour.mp4, chunk_*.npz) like a Camera."""

    def __init__(self, folder, loop=True, realtime=True):
        """Open a recording folder. loop: restart at the end. realtime: play at recorded fps."""
        if os.path.isfile(folder):  # also accept a file inside the folder, e.g. meta.npz
            folder = os.path.dirname(folder)
        self.chunk_paths = sorted(glob.glob(os.path.join(folder, "chunk_*.npz")))
        if not self.chunk_paths:
            raise FileNotFoundError(f"No chunk_*.npz files found in '{folder}'.")
        self.video_path = os.path.join(folder, "colour.mp4")
        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(f"No colour.mp4 found in '{folder}'.")

        meta = np.load(os.path.join(folder, "meta.npz"))
        self.K = meta["K"]
        self.dist = meta["dist"]
        self.scale = float(meta["scale"])
        self.fps = float(meta["fps"])
        self.frames = int(meta["frames"])

        self.loop = loop
        self.realtime = realtime
        self.last_time = 0.0
        self.video = None
        self._rewind()

    def _rewind(self):
        """Go back to frame 0: reopen the video and forget the loaded depth chunk."""
        if self.video is not None:
            self.video.release()
        self.video = cv2.VideoCapture(self.video_path)
        self.chunk_index = -1
        self.depth_raw = np.empty((0,))  # only one depth chunk is held in memory at a time
        self.timestamps = np.empty((0,)) # camera timestamps (ms) for the current chunk
        self.frame_index = 0             # position inside the current depth chunk

    def _load_next_chunk(self):
        """Load and decompress the next depth chunk; return False if there are no more."""
        self.chunk_index += 1
        if self.chunk_index >= len(self.chunk_paths):
            return False
        self.depth_raw, self.timestamps = load_depth_chunk(self.chunk_paths[self.chunk_index])
        self.frame_index = 0
        return True

    def read(self):
        """Return the next (colour, depth) pair, or (None, None) when the recording ends."""
        colour, depth, _ = self.read_with_time()
        return colour, depth

    def read_with_time(self):
        """Like read(), but also returns the recorded camera timestamp (ms); Nones at the end."""
        # Colour and depth both move forward exactly one frame per read, so
        # video frame i always comes back together with depth frame i.
        while self.frame_index >= len(self.depth_raw):
            if not self._load_next_chunk():
                if not self.loop:
                    return None, None, None
                self._rewind()
        ok, colour = self.video.read()
        if not ok:  # video shorter than the depth data - should not happen
            return None, None, None

        # Wait so playback runs at the original speed instead of as fast as possible.
        if self.realtime:
            wait = 1.0 / self.fps - (time.time() - self.last_time)
            if wait > 0:
                time.sleep(wait)
            self.last_time = time.time()

        depth = self.depth_raw[self.frame_index].astype(np.float32) * self.scale
        timestamp = float(self.timestamps[self.frame_index])
        self.frame_index += 1
        return colour, depth, timestamp

    def stop(self):
        """Close the video file."""
        self.video.release()


def save_depth_chunk(path, depth_frames, timestamps):
    """Compress raw uint16 depth frames with zlib and save them, with their timestamps (ms)."""
    depth = np.stack(depth_frames)                     # N x H x W, uint16
    packed = zlib.compress(depth, DEPTH_ZLIB_LEVEL)    # zlib reads the array's bytes directly
    # Store the compressed bytes plus the array shape, needed to rebuild the array.
    np.savez(path, depth_zlib=np.frombuffer(packed, dtype=np.uint8), shape=np.array(depth.shape),
             timestamps=np.array(timestamps, dtype=np.float64))


def load_depth_chunk(path):
    """Load a chunk saved by save_depth_chunk; returns (N x H x W uint16 depth, N timestamps ms)."""
    with np.load(path) as chunk:
        raw = zlib.decompress(chunk["depth_zlib"].tobytes())
        depth = np.frombuffer(raw, dtype=np.uint16).reshape(chunk["shape"])
        return depth, chunk["timestamps"]


def write_chunk(video, colour_frames, depth_path, depth_frames, timestamps):
    """Background job: append colour frames to the video, then save the depth chunk."""
    for colour in colour_frames:
        video.write(colour)
    save_depth_chunk(depth_path, depth_frames, timestamps)


class Recorder:
    """Saves a run to recordings/run_<timestamp>/ in chunks, so RAM use stays small."""

    def __init__(self, cam, chunk_frames=CHUNK_FRAMES):
        """Create the run folder, open colour.mp4 and write meta.npz."""
        self.folder = os.path.join(RECORDINGS_DIR, time.strftime("run_%Y%m%d_%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.cam = cam
        self.scale = cam.scale
        self.chunk_frames = chunk_frames
        self.colour_frames, self.depth_frames, self.timestamps = [], [], []
        self.chunk_index = 0
        self.frame_count = 0
        self.saver = None  # background thread writing the previous chunk

        # mp4v is an MPEG-4 codec built into opencv-python, so no extra install is needed.
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video = cv2.VideoWriter(os.path.join(self.folder, "colour.mp4"),
                                     fourcc, FPS, (WIDTH, HEIGHT))
        if not self.video.isOpened():
            raise RuntimeError("Could not open colour.mp4 for writing.")
        self._write_meta()  # written now (frames=0) so even an interrupted run has it

    def _write_meta(self):
        """Save calibration, fps and the number of frames recorded so far to meta.npz."""
        np.savez(os.path.join(self.folder, "meta.npz"), K=self.cam.K, dist=self.cam.dist,
                 scale=self.cam.scale, fps=FPS, frames=self.frame_count,
                 filters=self.cam.filters)

    def add(self, colour, depth, timestamp):
        """Add one frame (depth in metres, camera timestamp in ms); writes a chunk when full."""
        self.colour_frames.append(colour)
        # Convert metres back to the camera's raw integer units (uint16 = 2 bytes/pixel).
        self.depth_frames.append(np.round(depth / self.scale).astype(np.uint16))
        self.timestamps.append(timestamp)
        self.frame_count += 1
        if len(self.colour_frames) >= self.chunk_frames:
            self._save_chunk()

    def _save_chunk(self):
        """Hand the buffered frames to a background thread that writes them to disk."""
        if not self.colour_frames:
            return
        path = os.path.join(self.folder, f"chunk_{self.chunk_index:03d}.npz")
        if self.saver is not None:
            # Wait for the previous chunk (normally finished long ago). This also keeps
            # the video frames in order, because only one thread writes at a time.
            self.saver.join()
        # Encoding and compressing take a few seconds; doing it in a thread means the
        # camera loop keeps running and no frames are dropped meanwhile.
        self.saver = threading.Thread(target=write_chunk,
                                      args=(self.video, self.colour_frames,
                                            path, self.depth_frames, self.timestamps))
        self.saver.start()
        self.colour_frames, self.depth_frames, self.timestamps = [], [], []  # fresh buffers
        self.chunk_index += 1

    def close(self):
        """Write any remaining frames and wait until everything is on disk."""
        self._save_chunk()
        if self.saver is not None:
            self.saver.join()
        self.video.release()  # finishes the .mp4 file; it is unplayable without this
        self._write_meta()    # now with the final frame count
        print(f"Saved {self.frame_count} frames in {self.chunk_index} chunk(s) to {self.folder}")


def depth_to_colour(depth, max_depth=MAX_DEPTH_VIEW):
    """Turn a depth image (metres) into a colour picture for display; no reading = black."""
    scaled = np.clip(depth / max_depth * 255.0, 0, 255).astype(np.uint8)
    view = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)  # near = blue, far = red
    view[depth == 0] = 0
    return view


def main():
    """Show colour + depth side by side; Esc quits, 'r' starts/stops recording."""
    parser = argparse.ArgumentParser(description="Exhibit Guard camera viewer / recorder")
    parser.add_argument("--play", metavar="FOLDER",
                        help="play back a recording folder instead of the live camera")
    parser.add_argument("--filters", action="store_true",
                        help="live camera only: smooth the depth (less noise, but a lower frame rate)")
    args = parser.parse_args()
    if args.play and args.filters:
        parser.error("--filters is for the live camera; a recording keeps the depth it was saved with")

    try:
        cam = FileCamera(args.play) if args.play else Camera(filters=args.filters)
    except (RuntimeError, OSError) as e:
        print(f"Could not open camera: {e}")
        return

    np.set_printoptions(precision=4, suppress=True)
    print("K (intrinsic matrix):\n", cam.K)
    print("dist (distortion coefficients):", cam.dist)
    print("depth scale (m per unit):", cam.scale)
    print("Keys: Esc = quit" + ("" if args.play else ", r = start/stop recording"))

    recorder = None  # a Recorder while recording, otherwise None

    try:
        while True:
            colour, depth, timestamp = cam.read_with_time()
            if colour is None:
                break
            if recorder is not None:
                recorder.add(colour, depth, timestamp)

            # Distance at the image centre - handy for checking depth is sensible.
            cy, cx = depth.shape[0] // 2, depth.shape[1] // 2
            display = np.hstack([colour, depth_to_colour(depth)])
            cv2.drawMarker(display, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(display, f"centre: {depth[cy, cx]:.3f} m", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if recorder is not None:
                cv2.circle(display, (WIDTH - 30, 25), 10, (0, 0, 255), -1)
                cv2.putText(display, f"REC {recorder.frame_count}", (WIDTH - 170, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Exhibit Guard - colour | depth (0-3 m)", display)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # Esc
                break
            if key == ord("r") and not args.play:
                if recorder is None:
                    recorder = Recorder(cam)
                    print(f"Recording to {recorder.folder} ... press 'r' again to stop.")
                else:
                    recorder.close()
                    recorder = None
    except RuntimeError as e:
        print(f"Camera error: {e}")
    finally:
        if recorder is not None:  # don't lose a recording if Esc was pressed mid-way
            recorder.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
