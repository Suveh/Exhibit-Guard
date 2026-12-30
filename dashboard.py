"""Web dashboard for guard.py (python guard.py --dashboard), shown in the browser.

This file only DISPLAYS values that guard.py has already worked out. It makes no decisions
and changes nothing in the detection, the alarms or the logs.

How it works:
  - guard.py calls setup() once and update() once per frame. update() only stores the newest
    picture and values, so the detection loop never waits for a browser.
  - A small web server (Python's own http.server) runs in background threads. The page asks it
    for the newest picture and values again and again.
  - The guard box, warning zone and exhibit outline are sent once, as shapes. The page draws
    them on top of the picture, so they stay sharp at every size.
  - The page (PAGE, at the end of this file) does the layout and all the animations.
  - After a recording ends, or after "Stop guard", finish() keeps the server running, so the
    results stay visible until "Close program" or Ctrl+C.

Security: the server listens on 127.0.0.1, so only this computer can open the page. The page can
do exactly two things, "stop" and "close". Both need a POST request with the right Host, the right
Origin and a secret token that is new at every start, so another website cannot send them.
No extra libraries are needed.
"""

import hmac
import json
import secrets
import signal
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HOST = "127.0.0.1"          # this computer only
PORTS = range(8000, 8010)   # the first free one is used
JPEG_QUALITY = 88
MAX_EVENTS = 100            # events kept for the page (logs/events.csv always has all of them)
MAX_MINUTES = 60            # length of the activity chart
WAIT = 1.0                  # seconds a request for the next picture waits before it gives up
INTRUDING = (70, 50, 255)   # colours painted over the picture (blue, green, red)
NEARBY = (40, 170, 255)

# Most serious first: this one is shown large when several are active.
SERIOUS = ["EXHIBIT_MISSING", "INTRUSION", "CAMERA_BLOCKED", "EXHIBIT_HIDDEN", "CAMERA_MOVED", "WARNING"]


def outline(mask):
    """The outlines of a boolean mask as an SVG path."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shapes = [cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2) for c in contours]
    return " ".join("M" + "L".join(f"{x} {y}" for x, y in shape) + "Z" for shape in shapes if len(shape) > 2)


def paint(picture, mask, colour, strength):
    """Tint the pixels of picture (in place) where mask is set."""
    where = mask > 0
    picture[where] = (picture[where] * (1 - strength) + np.array(colour) * strength).astype(np.uint8)


class Server(ThreadingHTTPServer):
    """One thread per connection; all of them end together with the program."""

    daemon_threads = True
    allow_reuse_address = False   # on Windows, True would let two programs share one port

    def handle_error(self, request, client_address):
        """A browser tab that was closed in the middle of an answer is not an error."""


class LearningCamera:
    """Passes read() on to the real camera and shows the progress of the learning phase."""

    def __init__(self, cam, dashboard, total):
        """total: the number of background frames, for the progress bar."""
        self.cam, self.dashboard, self.total = cam, dashboard, total
        self.done = 0

    def read(self):
        """The camera's own (colour, depth), unchanged."""
        colour, depth = self.cam.read()
        if colour is not None:
            self.done += 1
            self.dashboard.publish((colour, None, None), learned=[self.done, self.total])
        return colour, depth


class Dashboard:
    """Holds the newest picture and values, and serves them to the browser."""

    def __init__(self, playback, types):
        """playback: a recording is played. types: the event types of guard.py."""
        self.changed = threading.Condition()     # protects everything below
        self.frame, self.frame_no = None, 0      # newest (colour, mask, warn_mask), running number
        self.frame_clock = time.perf_counter()   # when it came
        self.jpeg, self.jpeg_no = b"", 0         # the last picture that was compressed
        self.events, self.images = [], {}        # newest first; event id -> image file
        self.open = {}                           # event type -> its event that is still running
        self.events_no = 1                       # goes up when events, chart or shapes change
        self.event_id = 0
        self.activity = []                       # per minute: [intrusions, warnings]
        self.shapes = None                       # see setup()
        self.first_time = self.last_time = self.clear_since = None   # timestamps in ms
        self.state = {"run": secrets.token_hex(8), "phase": "learning", "reason": None,
                      "playback": playback, "learned": [0, 1], "active": [], "elapsed": 0,
                      "session": 0, "counts": dict.fromkeys(types, 0), "intrusion": None,
                      "fps": None, "frame": None, "masked": None}
        self.encoding = threading.Lock()         # so two tabs do not compress the same picture twice

        self.token = secrets.token_urlsafe(32)   # the page needs it for "stop" and "close"
        self.stop_flag = threading.Event()       # "Stop guard"; read once per frame by update()
        self.close_flag = threading.Event()      # "Close program"
        self.interrupted = False                 # Ctrl+C

        self.server = self._start_server()
        self.url = f"http://{HOST}:{self.server.server_port}/"
        print(f"Dashboard: {self.url}  (this computer only; Ctrl+C here or 'Stop guard' on the page stops it)")
        webbrowser.open(self.url)

    def _start_server(self):
        """Start the web server on the first free port."""
        handler = type("Handler", (PageHandler,), {"dashboard": self})
        for port in PORTS:
            try:
                server = Server((HOST, port), handler)
            except OSError:                      # the port is already in use
                continue
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return server
        raise SystemExit(f"Dashboard: ports {PORTS[0]}-{PORTS[-1]} are all in use. Close the other programs.")

    # ----- called by guard.py -----

    def watch(self, cam, total):
        """Wrap the camera, so the page shows the progress while the background is learned."""
        return LearningCamera(cam, self, total)

    def setup(self, box_pixels, outer_pixels, exhibit_mask, unstable, masked_percent, camera):
        """Take over what stays the same for the whole run, before the first update().

        box_pixels, outer_pixels: the 8 corners of the guard box and of the warning zone (or None).
        exhibit_mask, unstable: boolean images. camera: (rvec, tvec, K, dist).
        """
        height, width = unstable.shape
        self.camera = camera
        # From now on Ctrl+C ends the loop in guard.py normally instead of breaking it off.
        signal.signal(signal.SIGINT, self._interrupt)
        with self.changed:
            self.shapes = {"size": [width, height], "box": np.round(box_pixels, 1).tolist(),
                           "zone": None if outer_pixels is None else np.round(outer_pixels, 1).tolist(),
                           "exhibit": "" if exhibit_mask is None else outline(exhibit_mask),
                           "ignored": outline(unstable)}
            self.state["masked"] = float(masked_percent)
            self.events_no += 1

    def publish(self, picture, **values):
        """Store a new (colour, mask, warn_mask) and new values for the page."""
        with self.changed:
            self.frame = picture
            self.frame_no += 1
            self.frame_clock = time.perf_counter()
            self.state.update(values)
            self.changed.notify_all()

    def update(self, colour, mask, warn_mask, active, counts, events, timestamp, approach, fps,
               frame_no, images):
        """Take over one frame. Returns True when the guard should stop.

        active: event types that are on now. counts: event type -> number so far.
        events: (event type, "START" / "END", area) of this frame, at timestamp (ms).
        approach: Approach of the latest intrusion, or None. images: event type -> image file
        of its latest START.
        """
        active = sorted(active, key=SERIOUS.index)
        intrusion = None
        if approach:
            running = "INTRUSION" in active
            intrusion = {"side": approach.side, "closest": approach.distance, "running": running}
            if running:                          # where the closest point is in the picture
                pixel, _ = cv2.projectPoints(approach.point.reshape(1, 3), *self.camera)
                intrusion["pixel"] = np.round(pixel.ravel(), 1).tolist()
        with self.changed:
            if self.first_time is None:
                self.first_time = self.clear_since = timestamp
            self.last_time = timestamp
            minute = max(int((timestamp - self.first_time) // 60000), 0)
            while len(self.activity) <= minute:
                self.activity.append([0, 0])
                self.events_no += 1
            for name, event, _ in events:
                if event == "START":
                    self._start_event(name, images.get(name), minute)
                else:
                    self._end_event(name, approach)
            if "INTRUSION" in self.open:         # its side is known from the start
                self.open["INTRUSION"]["side"] = approach.side
            if self.state["active"] and not active:
                self.clear_since = timestamp
            since = self.open[active[0]]["start"] if active else self.clear_since
            self.publish((colour, mask, warn_mask), phase="running", active=active, counts=dict(counts),
                         intrusion=intrusion, fps=fps, frame=frame_no,
                         elapsed=(timestamp - since) / 1000, session=(timestamp - self.first_time) / 1000)
        return self.interrupted or self.stop_flag.is_set()

    def finish(self, approach):
        """The guard has ended and the logs are written: show the results until the user closes them."""
        if self.interrupted:                     # stopped by Ctrl+C: back to the terminal at once
            self._close_server()
            return
        playback = self.state["playback"]
        stopped = self.stop_flag.is_set()
        reason = "stopped" if stopped else "ended" if playback else "failed"
        with self.changed:
            for name in list(self.open):         # guard.py has just ended these in the log
                self._end_event(name, approach, cut=True)
            if self.state["intrusion"]:
                self.state["intrusion"] = {**self.state["intrusion"], "running": False}
            self.state.update(phase="finished", reason=reason, active=[], fps=None)
            self.changed.notify_all()
        print()
        print({"stopped": "Guard stopped from the dashboard: the exhibit is NOT protected.",
               "ended": "Playback finished.",
               "failed": "The camera stopped: the exhibit is NOT protected."}[reason])
        print(f"The dashboard stays open with the results: {self.url}")
        print("Press Ctrl+C in this terminal, or 'Close program' on the page, to end the program.")
        try:
            while not self.interrupted and not self.close_flag.wait(0.3):
                pass
        except KeyboardInterrupt:
            pass
        time.sleep(0.3)                          # let the answer to "Close program" go out first
        self._close_server()
        print("Dashboard closed.")

    def _close_server(self):
        """Stop the web server and free its port."""
        self.server.shutdown()
        self.server.server_close()

    def _interrupt(self, *_):
        """First Ctrl+C: ask the loop to end. A second one breaks off at once."""
        self.interrupted = True
        signal.signal(signal.SIGINT, signal.default_int_handler)

    # ----- events (self.changed must be held) -----

    def _start_event(self, name, image, minute):
        """Put a new event at the top of the list and count it for the chart."""
        self.event_id += 1
        self.events_no += 1
        if image:
            self.images[self.event_id] = image
        event = {"id": self.event_id, "type": name, "start": self.last_time, "end": None,
                 "time": time.strftime("%H:%M:%S", time.localtime(self.last_time / 1000)),
                 "side": None, "closest": None, "image": bool(image), "cut": False}
        self.events.insert(0, event)
        self.open[name] = event
        if name in ("INTRUSION", "WARNING"):
            self.activity[minute][name == "WARNING"] += 1
        for old in self.events[MAX_EVENTS:]:
            self.images.pop(old["id"], None)
        del self.events[MAX_EVENTS:]

    def _end_event(self, name, approach, cut=False):
        """Complete a running event. cut: it only ended because the guard ended."""
        event = self.open.pop(name)
        event.update(end=self.last_time, cut=cut)
        if name == "INTRUSION":
            event.update(side=approach.side, closest=approach.distance)
        self.events_no += 1

    # ----- called by the web server threads -----

    def state_json(self, known):
        """The values for the page as JSON; events, chart and shapes only if the page has old ones."""
        with self.changed:
            state = {**self.state, "stopping": self.stop_flag.is_set(), "events_no": self.events_no,
                     "age": time.perf_counter() - self.frame_clock}
            if known != self.events_no:
                first = max(len(self.activity) - MAX_MINUTES, 0)
                state.update(events=self.events, shapes=self.shapes,
                             activity={"first": first, "minutes": self.activity[first:]})
            return json.dumps(state).encode()

    def next_jpeg(self, after):
        """Wait for a picture newer than number `after`. Returns (number, JPEG), or None if none came."""
        with self.changed:
            if not self.changed.wait_for(lambda: self.frame_no > after, timeout=WAIT):
                return None
        with self.encoding:
            with self.changed:
                (colour, mask, warn_mask), number = self.frame, self.frame_no
            if number != self.jpeg_no:           # painted and compressed here, not in the detection loop
                picture = colour.copy()
                if warn_mask is not None:
                    paint(picture, warn_mask, NEARBY, 0.35)
                if mask is not None:
                    paint(picture, mask, INTRUDING, 0.55)
                _, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                self.jpeg, self.jpeg_no = data.tobytes(), number
            return self.jpeg_no, self.jpeg

    def request(self, action):
        """Carry out "stop" or "close". Returns False if it is not possible now."""
        with self.changed:
            finished = self.state["phase"] == "finished"
        if finished != (action == "close"):      # stop only while guarding, close only afterwards
            return False
        (self.close_flag if finished else self.stop_flag).set()
        return True


class PageHandler(BaseHTTPRequestHandler):
    """Answers the browser: the page, the values, the pictures and the two buttons."""

    protocol_version = "HTTP/1.1"                # keeps the connection open between requests
    dashboard = None                             # set by Dashboard._start_server

    def _host_ok(self):
        """Another website could point its own name at 127.0.0.1 to read this page. Refuse that."""
        port = self.server.server_port
        return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")

    def do_GET(self):
        """Send what was asked for. Only the addresses below exist; no file name is ever accepted."""
        if not self._host_ok():
            return self._send(403, "text/plain", b"Forbidden")
        path, _, query = self.path.partition("?")
        query = query.partition("&")[0]          # the page adds something behind & against old copies
        number = int(query) if query.isascii() and query.isdigit() and len(query) < 12 else 0
        if path == "/":
            page = PAGE.replace("{{TOKEN}}", self.dashboard.token)
            return self._send(200, "text/html; charset=utf-8", page.encode())
        if path == "/state":                     # /state?5 = the page already has events number 5
            return self._send(200, "application/json", self.dashboard.state_json(number))
        if path == "/frame":                     # /frame?12 = a picture newer than number 12
            result = self.dashboard.next_jpeg(number)
            if result is None:
                return self._send(204, None, b"")
            return self._send(200, "image/jpeg", result[1], {"X-Frame": str(result[0])})
        if path == "/image":                     # /image?3 = the image saved for event 3
            with self.dashboard.changed:
                file = self.dashboard.images.get(number)
            try:
                with open(file or "", "rb") as f:
                    return self._send(200, "image/png", f.read())
            except OSError:
                pass
        return self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        """The two buttons. Everything about the request must be right, or nothing happens."""
        self.close_connection = True             # a body, if any, is never read
        token = self.headers.get("X-Token", "").encode()
        allowed = (self._host_ok() and self.headers.get("Origin") == f"http://{self.headers['Host']}"
                   and hmac.compare_digest(token, self.dashboard.token.encode()))
        if not allowed:
            return self._send(403, "text/plain", b"Forbidden", {"Connection": "close"})
        if self.path not in ("/stop", "/close"):
            return self._send(404, "text/plain", b"Not found", {"Connection": "close"})
        done = self.dashboard.request(self.path[1:])
        return self._send(200 if done else 409, "text/plain", b"OK" if done else b"Not possible now",
                          {"Connection": "close"})

    def _send(self, status, kind, body, extra=None):
        """Send one complete answer."""
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                   "X-Frame-Options": "DENY", "Cross-Origin-Resource-Policy": "same-origin",
                   "Referrer-Policy": "same-origin",
                   "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                   "script-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
                   "base-uri 'none'; form-action 'none'; frame-ancestors 'none'", **(extra or {})}
        if kind:
            headers.update({"Content-Type": kind, "Content-Length": str(len(body))})
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self._headers_buffer.append(b"\r\n" + body)   # headers and body in one packet: no delay
        self.flush_headers()

    def log_message(self, *args):
        """Do not print every request in the terminal."""


# ---------------------------------------------------------------------------------------
# The page. Animations are CSS, so they depend on time and not on the frame rate.
# ---------------------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Exhibit Guard</title>
<link rel="icon" href="data:,">
<style>
:root {
  color-scheme: dark;
  --text: #eef2ff; --soft: #aeb9d9; --line: rgb(160 180 255 / .16);
  --green: #35d58a; --amber: #ffb02e; --red: #ff4d63; --violet: #a77bff; --blue: #4d9fff; --teal: #22cdc2;
  --pink: #ff6fb7; --grey: #98a3bd;
  --state: var(--blue); --gap: 14px; --edge: 18px;
}
body[data-level="clear"] { --state: var(--green); }
body[data-level="warning"] { --state: var(--amber); }
body[data-level="alarm"], body[data-level="fault"] { --state: var(--red); }
body[data-level="off"] { --state: var(--grey); }
* { box-sizing: border-box; margin: 0; }
[hidden] { display: none !important; }
html, body { height: 100%; overflow: hidden; }
body { color: var(--text); background: #070b1c; font: 15px/1.4 "Segoe UI Variable", "Segoe UI", sans-serif;
  font-variant-numeric: tabular-nums; }
svg.icon { width: 1.25em; height: 1.25em; flex: none; fill: none; stroke: currentColor; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round; }
button { font: inherit; color: inherit; cursor: pointer; border: 1px solid var(--line); border-radius: 10px;
  background: rgb(150 170 255 / .1); padding: 6px 14px; display: inline-flex; align-items: center; gap: 8px;
  transition: background-color .2s, border-color .2s; }
button:hover { background: rgb(150 170 255 / .22); }
button:disabled { opacity: .6; cursor: default; }
:focus-visible { outline: 3px solid #fff; outline-offset: 2px; }

/* ---------- Background layers. They all lie BEHIND the page content and never take clicks. ---------- */
.layer { position: fixed; inset: 0; pointer-events: none; }
#backdrop { background: radial-gradient(900px 600px at 12% -5%, rgb(73 92 255 / .30), transparent 70%),
  radial-gradient(900px 700px at 95% 8%, rgb(148 70 255 / .24), transparent 70%),
  radial-gradient(1000px 600px at 60% 110%, rgb(20 120 200 / .20), transparent 70%), #070b1c; }
#amber, #red { opacity: 0; visibility: hidden; transition: opacity .4s ease, visibility 0s .4s; }
body[data-level="warning"] #amber, body[data-level="alarm"] #red { opacity: 1; visibility: visible; transition: opacity .25s ease; }
#amber { box-shadow: inset 0 0 46px rgb(255 176 46 / .5), inset 0 0 0 2px rgb(255 176 46 / .5); }
#red { background: #4a0410; }
/* One full dark - bright - dark cycle takes exactly 1 second. Do NOT make this faster:
   red flashing above about 3 times a second can trigger seizures. */
#bright { position: absolute; inset: 0; opacity: 0; background: #d3122a; animation: blink 1s ease-in-out infinite;
  box-shadow: inset 0 0 110px 26px #ff3b50, inset 0 0 0 8px #ff6474; will-change: opacity; }
@keyframes blink { 50% { opacity: 1; } }

/* ---------- Frame: the edges stay free, so the glow is always visible around the page. ---------- */
#app { position: fixed; inset: 0; display: flex; flex-direction: column; padding: 12px var(--edge) 0; }
#scroll { flex: 1; min-height: 0; overflow-y: auto; margin-bottom: 14px; padding: 2px; border-radius: 18px;
  scrollbar-width: thin; scrollbar-color: rgb(160 180 255 / .35) transparent; }
.card { position: relative; border: 1px solid var(--line); border-radius: 18px; min-width: 0;
  background: linear-gradient(160deg, rgb(34 46 92 / .94), rgb(14 20 46 / .95));
  box-shadow: inset 0 1px 0 rgb(255 255 255 / .08), 0 2px 5px rgb(0 0 0 / .3), 0 14px 34px rgb(0 0 0 / .32); }
.tint { --c: var(--blue); border-color: color-mix(in srgb, var(--c) 34%, transparent);
  background: linear-gradient(155deg, color-mix(in srgb, var(--c) 20%, #18224a), #0f1634 72%); }
h2 { font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 9px; }
h2 .icon { color: var(--c, var(--blue)); font-size: 17px; }
.small { font-size: 13px; color: var(--soft); }

header { display: flex; align-items: center; gap: 12px; height: 50px; margin-bottom: 10px; flex: none; }
.logo { display: grid; place-items: center; width: 38px; height: 38px; border-radius: 12px; font-size: 19px;
  background: linear-gradient(145deg, #5d7bff, #8b4dff); box-shadow: 0 5px 16px rgb(93 100 255 / .4); }
h1 { font-size: 19px; font-weight: 650; line-height: 1.15; }
#clock { margin-left: auto; font-size: 20px; font-weight: 600; text-shadow: 0 1px 4px rgb(0 0 0 / .6); }
#stop, #close { font-weight: 650; padding: 9px 18px; background: #fff; color: #a10d22; border: 2px solid #fff;
  box-shadow: 0 3px 14px rgb(0 0 0 / .4); }
#stop:hover:enabled, #close:hover:enabled { background: #ffe3e7; }
#close { color: #1b2547; }

/* ---------- Banner ---------- */
#bannerbox { flex: none; display: grid; grid-template-rows: 0fr; transition: grid-template-rows .3s ease, opacity .3s; opacity: 0; }
#bannerbox > div { overflow: hidden; min-height: 0; }
body[data-level="alarm"] #bannerbox { grid-template-rows: 1fr; opacity: 1; }
#banner { display: flex; align-items: center; gap: 18px; margin-bottom: 12px; padding: 10px 22px; border-radius: 16px;
  background: linear-gradient(100deg, #7d0719, #a80f25); border: 2px solid rgb(255 255 255 / .75); }
#banner .icon { font-size: 36px; }
#banner strong { display: block; font-size: 26px; line-height: 1.15; font-weight: 750; }
#banner .side { margin-left: auto; text-align: right; font-weight: 600; }
#bannertime { font-size: 30px; font-weight: 700; min-width: 3.2em; text-align: right; }
#lost { flex: none; margin-bottom: 12px; padding: 10px 20px; border-radius: 14px; font-weight: 600; background: #39415a; border: 1px solid var(--grey); }

/* ---------- Main area ---------- */
main { display: grid; grid-template-columns: minmax(0, 62fr) minmax(0, 38fr); gap: var(--gap); }
#side { display: grid; gap: var(--gap); grid-template-rows: minmax(auto, 1.1fr) auto auto; min-width: 0; }
#camera { padding: 10px 12px 12px; display: flex; flex-direction: column; }
#camera .bar { display: flex; align-items: center; gap: 10px; min-height: 36px; margin-bottom: 9px; flex-wrap: wrap; }
#mode { display: inline-flex; align-items: center; gap: 7px; padding: 2px 11px; border-radius: 99px; font-size: 12px; font-weight: 700;
  border: 1px solid currentColor; }
#mode::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
#camera .tools { margin-left: auto; display: flex; gap: 8px; }
#camera .tools button { font-size: 13px; padding: 5px 12px; }
button[aria-pressed="true"] { background: rgb(167 123 255 / .35); border-color: var(--violet); }
#stage { position: relative; aspect-ratio: 4 / 3; width: min(100%, (100vh - 160px) * 4 / 3); margin: auto; border-radius: 12px;
  overflow: hidden; background: #000; box-shadow: 0 0 0 2px var(--state); transition: box-shadow .35s; }
#picture, #overlay { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
#overlay * { vector-effect: non-scaling-stroke; stroke-linejoin: round; stroke-linecap: round; }
#overlay .face { fill: #46e39b; fill-opacity: .045; transition: fill .3s, fill-opacity .3s; }
#overlay .edges { fill: none; stroke: #5df0ab; stroke-width: 1.6; transition: stroke .3s; filter: drop-shadow(0 0 3px rgb(0 0 0 / .7)); }
#overlay.hit .face { fill: #ff4d63; }
#overlay.hit .face.entry { fill-opacity: .24; }
#overlay.hit .edges { stroke: #ff6a7c; }
#overlay .zone { fill: none; stroke: #ffc861; stroke-opacity: .55; stroke-width: 1.2; stroke-dasharray: 5 6; }
#overlay .exhibit { fill: rgb(120 200 255 / .06); stroke: #a8dcff; stroke-opacity: .85; stroke-width: 1.4; filter: drop-shadow(0 0 4px rgb(90 180 255 / .9)); }
#overlay .ignored { fill: rgb(150 100 255 / .42); stroke: none; }
#overlay .closest { fill: #fff; stroke: #ff3b8d; stroke-width: 3; }
#scan { position: absolute; inset: 0; opacity: 0; transition: opacity .4s; pointer-events: none; }
#scan::after { content: ""; position: absolute; inset: 0; border-bottom: 1px solid rgb(93 240 171 / .4);
  background: linear-gradient(to top, rgb(93 240 171 / .10), transparent 30px); animation: scan 5s linear infinite; }
body[data-level="clear"] #scan { opacity: 1; }
@keyframes scan { from { transform: translateY(-100%); } }
#learning { position: absolute; inset: 0; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; gap: 6px;
  padding: 0 14% 9%; background: linear-gradient(to top, rgb(7 11 28 / .95) 20%, rgb(7 11 28 / .4)); text-align: center; }
#learning strong { font-size: 24px; }
progress { width: 100%; height: 8px; margin-top: 8px; appearance: none; border: 0; border-radius: 4px; background: rgb(255 255 255 / .15); }
progress::-webkit-progress-bar { background: transparent; }
progress::-webkit-progress-value { background: linear-gradient(90deg, var(--blue), var(--violet)); border-radius: 4px; }
progress::-moz-progress-bar { background: var(--blue); border-radius: 4px; }

#status { --c: var(--state); padding: 16px 22px; display: flex; flex-direction: column; justify-content: center;
  border: 2px solid color-mix(in srgb, var(--state) 75%, transparent);
  background: linear-gradient(150deg, color-mix(in srgb, var(--state) 46%, #101836), color-mix(in srgb, var(--state) 14%, #0e1532) 80%);
  box-shadow: inset 0 1px 0 rgb(255 255 255 / .14), 0 10px 34px color-mix(in srgb, var(--state) 26%, transparent);
  transition: border-color .35s, box-shadow .35s; }
body[data-level="alarm"] #status { background: linear-gradient(150deg, #b3142c, #5c0c22 85%); }
#status .head { display: flex; align-items: center; gap: 14px; }
#status .head .icon { font-size: clamp(30px, 3.6vw, 60px); color: color-mix(in srgb, var(--state) 70%, #fff); }
#state { font-size: clamp(25px, 3vw, 50px); font-weight: 720; line-height: 1.12; }
#detail { font-size: clamp(15px, 1.35vw, 21px); margin-top: 8px; }
body[data-level="off"] #state, body[data-level="fault"] #state { font-size: clamp(22px, 2.1vw, 34px); }
#lasted { margin-top: 3px; color: #dde4fa; }
#also { margin-top: 6px; font-weight: 600; }

#intrusion { --c: var(--red); padding: 13px 18px; }
#intrusion .body { display: grid; grid-template-columns: minmax(0, 1fr) 158px; gap: 14px; align-items: center; }
#closest { font-size: 30px; font-weight: 700; line-height: 1.2; }
.gauge { position: relative; height: 9px; margin: 8px 0 5px; border-radius: 5px; background: linear-gradient(90deg, #ff4d63, #ffb02e 45%, #4d9fff); }
.gauge i { position: absolute; top: -4px; width: 7px; height: 17px; margin-left: -3px; border-radius: 4px; background: #fff; box-shadow: 0 0 0 2px #0f1634;
  transition: left .25s ease; }
.ends { display: flex; justify-content: space-between; }
#cube { width: 100%; display: block; }
#cube polygon { fill: rgb(140 165 255 / .07); stroke: #8ea4e8; stroke-width: 1.3; stroke-linejoin: round; transition: fill .3s; }
#cube .on { fill: rgb(255 77 99 / .6); stroke: #ff97a4; }
#cube .arrow { fill: none; stroke: #fff; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }
#cube .item { fill: rgb(168 220 255 / .35); stroke: #a8dcff; }
.blank { opacity: .55; }

#health { --c: var(--teal); padding: 13px 18px; }
#health dl { display: grid; grid-template-columns: 1fr 1fr; gap: 9px 18px; margin-top: 9px; }
#health dt { font-size: 13px; color: var(--soft); }
#health dd { margin: 0; font-weight: 600; font-size: 16px; }
.good { color: #6fe7ae; } .bad { color: #ffc35c; }

#counters { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: var(--gap); margin-top: var(--gap); }
.counter { padding: 12px 15px; display: grid; grid-template-columns: auto 1fr; column-gap: 11px; align-items: center; transition: opacity .4s, box-shadow .4s; }
.counter .icon { font-size: 25px; color: var(--c); }
.counter b { font-size: 27px; line-height: 1.1; text-align: right; }
.counter span { grid-column: 1 / 3; font-size: 14px; margin-top: 3px; }
.counter.zero > * { opacity: .62; }
.counter:not(.zero) { box-shadow: inset 0 1px 0 rgb(255 255 255 / .1), 0 8px 26px color-mix(in srgb, var(--c) 28%, transparent); }
.counter.hit { animation: hit 1.4s ease-out; }
@keyframes hit { 0%, 25% { background-color: var(--c); filter: brightness(1.75); } }

#lower { display: grid; grid-template-columns: minmax(0, 38fr) minmax(0, 62fr); gap: var(--gap); margin-top: var(--gap); }
#activity, #timeline { padding: 14px 18px; }
.legend { display: flex; gap: 16px; margin: 5px 0; font-size: 13px; color: var(--soft); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; }
#chart { position: relative; height: 210px; }
#chart svg { width: 100%; height: 100%; display: block; }
#chart text { fill: var(--soft); font-size: 12px; }
#chart .slot { fill: transparent; } #chart .slot:hover { fill: rgb(160 180 255 / .1); }
#tip { position: absolute; top: 4px; pointer-events: none; padding: 6px 10px; border-radius: 9px; font-size: 13px; white-space: pre-line;
  background: #0a1029; border: 1px solid var(--line); }
#timeline .top { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
#timeline h2 { margin-right: auto; }
#filters { display: flex; gap: 6px; }
#filters button { font-size: 13px; padding: 4px 12px; border-radius: 99px; }
#filters button[aria-pressed="true"] { background: rgb(77 159 255 / .32); border-color: var(--blue); }
#list { list-style: none; padding: 0; display: grid; gap: 7px; }
#list li { display: grid; grid-template-columns: 36px minmax(0, 1.25fr) minmax(0, .8fr) minmax(0, 1fr) 76px; gap: 12px; align-items: center;
  min-height: 62px; padding: 6px 8px 6px 12px; border-radius: 13px; background: rgb(150 170 255 / .06); border: 1px solid rgb(160 180 255 / .1); }
#list .badge { display: grid; place-items: center; width: 36px; height: 36px; border-radius: 11px; font-size: 17px; color: var(--c);
  background: color-mix(in srgb, var(--c) 20%, transparent); }
#list b { font-weight: 600; display: block; }
#list .now { color: var(--c); font-weight: 650; }
#list .new { animation: slide .45s cubic-bezier(.2, .8, .3, 1); }
@keyframes slide { from { opacity: 0; transform: translateX(-26px); } }
.thumb { padding: 0; width: 76px; height: 50px; overflow: hidden; border-radius: 9px; }
.thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
#none { padding: 14px 4px; color: var(--soft); }

/* ---------- Camera on the whole screen ---------- */
body.cinema #side, body.cinema #counters, body.cinema #lower { display: none; }
body.cinema main { grid-template-columns: minmax(0, 1fr); justify-items: center; }
body.cinema #stage { width: min(100vw - 100px, (100vh - 252px) * 4 / 3); }

dialog { margin: auto; padding: 22px; color: var(--text); border-radius: 18px; border: 1px solid var(--line); background: #141d40;
  box-shadow: 0 30px 80px rgb(0 0 0 / .6); }
dialog::backdrop { background: rgb(4 7 18 / .6); }
#confirm { width: min(430px, 90vw); }
#confirm h2 { font-size: 20px; }
#confirm p { margin: 8px 0 20px; font-size: 16px; }
#confirm .row, #viewer .row { display: flex; gap: 10px; justify-content: flex-end; align-items: center; }
#yes { background: #c5152c; border-color: #ff6a7c; font-weight: 600; }
#yes:hover:enabled { background: #e0213a; }
#viewer .row { justify-content: space-between; margin-bottom: 12px; font-weight: 600; }
#viewer img { display: block; max-width: 86vw; max-height: 74vh; min-width: min(640px, 80vw); border-radius: 10px; }

@media (max-height: 760px) and (min-width: 1001px) {
  #status { padding-block: 10px; } #intrusion, #health { padding-block: 10px; }
  #closest { font-size: 25px; } #health dl { gap: 5px 18px; margin-top: 6px; }
  #detail { font-size: 15px; margin-top: 3px; } #state { font-size: 28px; } #status .head .icon { font-size: 30px; }
}
@media (max-width: 1000px) {
  main, #lower { grid-template-columns: minmax(0, 1fr); }
  #counters { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  :root { --edge: 12px; }
  #counters { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  #clock, .sub { display: none; } #stop, #close { margin-left: auto; }
  #banner { flex-wrap: wrap; gap: 4px 14px; padding: 10px 14px; } #banner strong { font-size: 20px; } #banner .side { margin-left: 0; text-align: left; }
  #list li { grid-template-columns: 36px 1fr 76px; } #list .when, #list .where { grid-column: 2; } #list .pic { grid-column: 3; grid-row: 1 / 4; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  #bright { opacity: .6; }
  #scan { display: none; }
}
</style>
</head>
<body data-level="idle">
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
  <symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z"/><path d="M9 12l2 2 4-4"/></symbol>
  <symbol id="i-warning" viewBox="0 0 24 24"><path d="M12 4L2.8 19.5h18.4z"/><path d="M12 10v4.5M12 17v.1"/></symbol>
  <symbol id="i-intrusion" viewBox="0 0 24 24"><path d="M14 4h5a1 1 0 011 1v14a1 1 0 01-1 1h-5"/><path d="M4 12h11M11 8l4 4-4 4"/></symbol>
  <symbol id="i-missing" viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" stroke-dasharray="3 3"/><path d="M9.5 9.5l5 5M14.5 9.5l-5 5"/></symbol>
  <symbol id="i-hidden" viewBox="0 0 24 24"><path d="M3 12s3.500-6 9-6 9 6 9 6-3.500 6-9 6-9-6-9-6z"/><circle cx="12" cy="12" r="2.500"/><path d="M4 4l16 16"/></symbol>
  <symbol id="i-blocked" viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="12" rx="2"/><path d="M8 7l1.500-2.500h5L16 7"/><path d="M8 17l8-8"/></symbol>
  <symbol id="i-moved" viewBox="0 0 24 24"><path d="M12 3v18M3 12h18M9.500 5.500L12 3l2.500 2.500M9.500 18.500L12 21l2.500-2.500M5.500 9.500L3 12l2.500 2.500M18.500 9.500L21 12l-2.500 2.500"/></symbol>
  <symbol id="i-camera" viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="12" rx="2"/><path d="M8 7l1.500-2.500h5L16 7"/><circle cx="12" cy="13" r="3.200"/></symbol>
  <symbol id="i-pulse" viewBox="0 0 24 24"><path d="M3 12h4l2.500-6 4.500 12 2.500-6H21"/></symbol>
  <symbol id="i-chart" viewBox="0 0 24 24"><path d="M4 20V4M4 20h16M9 16v-5M13.500 16V8M18 16v-3"/></symbol>
  <symbol id="i-list" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.500 2"/></symbol>
  <symbol id="i-full" viewBox="0 0 24 24"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></symbol>
  <symbol id="i-stop" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/></symbol>
  <symbol id="i-power" viewBox="0 0 24 24"><path d="M12 3v8M7 6.500a8 8 0 1010 0"/></symbol>
  <symbol id="i-wait" viewBox="0 0 24 24"><path d="M7 3h10M7 21h10M8 3c0 5 8 5 8 9s-8 4-8 9M16 3c0 5-8 5-8 9s8 4 8 9"/></symbol>
</defs></svg>

<div class="layer" id="backdrop"></div>
<div class="layer" id="amber"></div>
<div class="layer" id="red"><div id="bright"></div></div>

<div id="app">
<header>
  <div class="logo"><svg class="icon"><use href="#i-shield"/></svg></div>
  <div><h1>Exhibit Guard</h1><div class="small sub">NeuroSense</div></div>
  <div id="clock"></div>
  <button id="stop" hidden><svg class="icon"><use href="#i-stop"/></svg><span id="stoptext">Stop guard</span></button>
  <button id="close" hidden><svg class="icon"><use href="#i-power"/></svg>Close program</button>
</header>
<div id="bannerbox"><div><div id="banner" role="alert">
  <svg class="icon"><use href="#i-warning"/></svg>
  <div><strong id="bannername"></strong><span id="bannertext"></span></div>
  <div class="side" id="bannerside"></div>
  <div id="bannertime"></div>
</div></div></div>
<div id="lost" role="alert" hidden></div>

<div id="scroll">
<main>
  <section class="card" id="camera">
    <div class="bar">
      <h2><svg class="icon"><use href="#i-camera"/></svg>Camera</h2><span id="mode"></span>
      <div class="tools">
        <button id="ignored" aria-pressed="false">Show ignored pixels</button>
        <button id="full"><svg class="icon"><use href="#i-full"/></svg><span id="fulltext">Full screen</span></button>
      </div>
    </div>
    <div id="stage">
      <canvas id="picture" width="640" height="480" role="img" aria-label="Camera picture"></canvas>
      <svg id="overlay" viewBox="0 0 640 480" aria-hidden="true"></svg>
      <div id="scan"></div>
      <div id="learning" hidden><strong>Learning background</strong><span id="learntext"></span><progress id="bar" aria-label="Progress"></progress></div>
    </div>
  </section>
  <div id="side">
    <section class="card tint" id="status">
      <div class="head"><svg class="icon"><use id="stateicon" href="#i-wait"/></svg><div id="state" role="status">Connecting</div></div>
      <div id="detail"></div><div id="lasted"></div><div id="also"></div>
    </section>
    <section class="card tint" id="intrusion">
      <h2><svg class="icon"><use href="#i-intrusion"/></svg><span id="intrusiontitle">No intrusions yet</span></h2>
      <div class="body">
        <div id="distance"><div class="small" id="closestlabel">Closest distance to the exhibit</div><div id="closest">--</div>
          <div class="gauge"><i id="needle" hidden></i></div><div class="ends small"><span>0 cm</span><span>30 cm or more</span></div></div>
        <svg id="cube" viewBox="0 0 180 132" role="img" aria-label="Guard box"></svg>
      </div>
    </section>
    <section class="card tint" id="health">
      <h2><svg class="icon"><use href="#i-pulse"/></svg>System health</h2>
      <dl>
        <div><dt>Camera</dt><dd id="link">--</dd></div><div><dt>Speed</dt><dd id="fps">--</dd></div>
        <div><dt>Masked pixels in the box</dt><dd id="masked">--</dd></div><div><dt>Session time</dt><dd id="session">--</dd></div>
      </dl>
    </section>
  </div>
</main>
<section id="counters" aria-label="Number of events"></section>
<div id="lower">
  <section class="card" id="activity">
    <h2><svg class="icon"><use href="#i-chart"/></svg>Activity per minute</h2>
    <div class="legend"><span><i style="background:#f0475a"></i>Intrusions</span><span><i style="background:#e79a1c"></i>Warnings</span></div>
    <div id="chart"></div>
  </section>
  <section class="card" id="timeline">
    <div class="top"><h2><svg class="icon"><use href="#i-list"/></svg>Events <span class="small" id="clocknote"></span></h2><div id="filters"></div></div>
    <div id="none">No events yet</div>
    <ul id="list"></ul>
  </section>
</div>
</div>
</div>

<dialog id="confirm" aria-labelledby="ask"><h2 id="ask">Stop the guard?</h2><p>The exhibit will not be protected.</p>
  <p id="problem" role="alert" hidden></p>
  <div class="row"><button id="cancel" autofocus>Cancel</button><button id="yes">Stop guard</button></div></dialog>
<dialog id="viewer"><div class="row"><span id="caption"></span><button id="shut">Close</button></div><img id="photo" alt="Image saved at the start of the event"></dialog>

<script>
"use strict";
const TOKEN = "{{TOKEN}}";
const $ = id => document.getElementById(id);
const sleep = ms => new Promise(done => setTimeout(done, ms));
const TYPES = {
  INTRUSION: {name: "Intrusion", many: "Intrusions", icon: "intrusion", colour: "red", text: "Something is inside the guard box. Check the exhibit."},
  WARNING: {name: "Warning", many: "Warnings", icon: "warning", colour: "amber", text: "Someone is close to the exhibit."},
  EXHIBIT_MISSING: {name: "Exhibit missing", many: "Exhibit missing", icon: "missing", colour: "violet", text: "The exhibit is not in its place. Check it now."},
  EXHIBIT_HIDDEN: {name: "Exhibit hidden", many: "Exhibit hidden", icon: "hidden", colour: "blue", text: "Something is blocking the view of the exhibit."},
  CAMERA_BLOCKED: {name: "Camera blocked", many: "Camera blocked", icon: "blocked", colour: "teal", text: "The camera is covered, or the room is too dark."},
  CAMERA_MOVED: {name: "Camera moved", many: "Camera moved", icon: "moved", colour: "pink", text: "The camera has moved. Run setup_volume.py again, then restart the guard."}};
const FILTERS = {
  All: () => true,
  Alarms: type => type !== "WARNING",
  Warnings: type => type === "WARNING",
  Camera: type => type.startsWith("CAMERA")};
const FACES = {FRONT: [0, 1, 5, 4], BACK: [2, 3, 7, 6], LEFT: [0, 2, 6, 4], RIGHT: [1, 3, 7, 5], TOP: [4, 5, 7, 6], BOTTOM: [0, 1, 3, 2]};
const GAUGE_CM = 30;
let run = null, eventsNo = 0, counts = null, filter = "All", phase = "", closing = false, gone = false, chart = null;

// ----- small helpers -----
function text(id, value) { if ($(id).textContent !== value) $(id).textContent = value; }
function make(tag, className = "", value = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = value;
  return element;
}
function svg(tag, attributes, parent) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (parent) parent.append(element);
  return element;
}
function icon(name) {
  const element = svg("svg", {class: "icon", "aria-hidden": "true"});
  svg("use", {href: "#i-" + name}, element);
  return element;
}
function clockTime(seconds) {                                  // 75 -> 1:15
  const s = Math.max(0, Math.floor(seconds)), two = n => String(n).padStart(2, "0");
  return s >= 3600 ? `${Math.floor(s / 3600)}:${two(Math.floor(s / 60) % 60)}:${two(s % 60)}` : `${Math.floor(s / 60)}:${two(s % 60)}`;
}
const lasting = seconds => seconds < 60 ? `${seconds.toFixed(1)} s` : `${clockTime(seconds)} min`;
const cm = metres => (metres * 100).toFixed(1) + " cm";
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

// ----- status, banner and the red screen -----
function setLevel(level, title) {
  if (document.body.dataset.level !== level) document.body.dataset.level = level;   // CSS does the rest
  const tab = level === "alarm" ? "ALARM - Exhibit Guard" : title + " - Exhibit Guard";
  if (document.title !== tab) document.title = tab;
}
function showStatus(s) {
  const top = s.active[0], type = TYPES[top];
  let level, title, detail, picture = "shield", lasted = "";
  if (s.phase === "learning") {
    level = "idle"; title = "Starting"; picture = "wait"; detail = "Learning the empty scene. Not guarding yet.";
  } else if (s.phase === "finished") {
    const n = s.counts, others = n.EXHIBIT_MISSING + n.EXHIBIT_HIDDEN + n.CAMERA_BLOCKED + n.CAMERA_MOVED;
    [level, title, picture] = {
      stopped: ["off", "Guard stopped - exhibit is not protected", "power"],
      ended: ["off", "Playback finished", "power"],
      failed: ["fault", "Camera stopped - exhibit is not protected", "warning"]}[s.reason];
    detail = `Session summary: ${clockTime(s.session)}, ${plural(n.INTRUSION, "intrusion", "intrusions")}, ` +
      `${plural(n.WARNING, "warning", "warnings")}, ${plural(others, "other alarm", "other alarms")}.`;
    lasted = "Results and event images stay available until you close the program.";
  } else if (type) {
    level = top === "WARNING" ? "warning" : "alarm"; title = type.name; detail = type.text; picture = type.icon;
    lasted = `Active for ${clockTime(s.elapsed)}`;
  } else {
    level = "clear"; title = "Clear"; detail = "Exhibit is safe"; lasted = `Clear for ${clockTime(s.elapsed)}`;
  }
  setLevel(level, title);
  text("state", title); text("detail", detail); text("lasted", lasted);
  if ($("stateicon").getAttribute("href") !== "#i-" + picture) $("stateicon").setAttribute("href", "#i-" + picture);
  text("also", s.active.length > 1 ? "Also active: " + s.active.slice(1).map(t => TYPES[t].name).join(", ") : "");
  if (level === "alarm") {                                       // otherwise the old text stays while it fades out
    text("bannername", type.name); text("bannertext", type.text);
    text("bannerside", s.active.includes("INTRUSION") ? "Entered from " + s.intrusion.side.toLowerCase() : "");
    text("bannertime", clockTime(s.elapsed));
  }
}

// ----- intrusion card -----
const cube = {};
function buildCube() {
  const at = [[28, 58], [104, 58], [64, 34], [140, 34], [28, 122], [104, 122], [64, 98], [140, 98]];   // top 4, then bottom 4
  const sides = {BACK: [2, 3, 7, 6], LEFT: [0, 2, 6, 4], ITEM: null, RIGHT: [1, 3, 7, 5], FRONT: [0, 1, 5, 4], TOP: [0, 1, 3, 2]};
  for (const [side, corners] of Object.entries(sides)) {
    if (!corners) { svg("polygon", {class: "item", points: "72,84 92,84 92,106 72,106"}, $("cube")); continue; }
    cube[side] = svg("polygon", {points: corners.map(i => at[i].join()).join(" ")}, $("cube"));
  }
  cube.arrow = svg("path", {class: "arrow", d: ""}, $("cube"));
}
const ARROWS = {RIGHT: "M176 78H132M142 69l-10 9 10 9", LEFT: "M2 78H46M36 69l10 9-10 9", TOP: "M84 4V44M75 34l9 10 9-10",
  FRONT: "M44 130L66 94M53 99l13-5 2 14", BACK: "M132 10L108 50M121 44l-13 6-2-14"};
function showIntrusion(s) {
  const i = s.intrusion;
  text("intrusiontitle", !i ? "No intrusions yet" : i.running ? "Intrusion now" : "Last intrusion");
  $("distance").classList.toggle("blank", !i);
  text("closestlabel", i && i.running ? "Closest so far to the exhibit" : "Closest distance to the exhibit");
  text("closest", i ? cm(i.closest) : "--");
  $("needle").hidden = !i;
  if (i) $("needle").style.left = Math.min(i.closest * 100 / GAUGE_CM, 1) * 100 + "%";
  for (const side of ["FRONT", "BACK", "LEFT", "RIGHT", "TOP"]) cube[side].setAttribute("class", i && i.side === side ? "on" : "");
  cube.arrow.setAttribute("d", i ? ARROWS[i.side] : "");
  $("cube").setAttribute("aria-label", i ? "Entered from " + i.side.toLowerCase() : "Guard box");
  $("cube").classList.toggle("blank", !i);
}

// ----- health and counters -----
function showHealth(s) {
  const late = s.phase !== "finished" && s.age > 2;
  text("link", s.phase === "finished" ? "Closed" : late ? "No new picture" : s.playback ? "Recording" : "Connected");
  $("link").className = s.phase === "finished" ? "" : late ? "bad" : "good";
  text("fps", s.fps === null ? "--" : Math.round(s.fps) + " FPS");
  const bad = s.masked !== null && s.masked > 25;
  text("masked", s.masked === null ? "--" : `${Math.round(s.masked)}%, ${bad ? "Check setup" : "good"}`);
  $("masked").className = s.masked === null ? "" : bad ? "bad" : "good";
  text("session", clockTime(s.session));
}
function showCounts(s) {
  for (const [name, type] of Object.entries(TYPES)) {
    let card = $("count-" + name);
    if (!card) {
      card = make("div", "card tint counter");
      card.id = "count-" + name;
      card.style.setProperty("--c", `var(--${type.colour})`);
      card.append(icon(type.icon), make("b"), make("span", "", type.many));
      card.addEventListener("animationend", () => card.classList.remove("hit"));
      $("counters").append(card);
    }
    card.children[1].textContent = s.counts[name];
    card.classList.toggle("zero", s.counts[name] === 0);
    if (counts && s.counts[name] > counts[name]) card.classList.add("hit");
  }
  counts = s.counts;
}

// ----- shapes on the camera picture -----
let closestDot = null;
function buildOverlay(shapes) {
  const layer = $("overlay"), points = (corners, box) => corners.map(i => box[i].join()).join(" ");
  const edges = box => {                                          // corners that differ in one bit share an edge
    let d = "";
    for (let a = 0; a < 8; a++) for (const bit of [1, 2, 4]) if (!(a & bit)) d += `M${box[a].join(" ")}L${box[a | bit].join(" ")}`;
    return d;
  };
  layer.replaceChildren();
  layer.setAttribute("viewBox", `0 0 ${shapes.size.join(" ")}`);
  $("stage").style.aspectRatio = shapes.size.join(" / ");
  svg("path", {class: "ignored", d: shapes.ignored}, layer);
  if (shapes.zone) svg("path", {class: "zone", d: edges(shapes.zone)}, layer);
  svg("path", {class: "exhibit", d: shapes.exhibit}, layer);
  for (const [side, corners] of Object.entries(FACES)) svg("polygon", {class: "face", "data-side": side, points: points(corners, shapes.box)}, layer);
  svg("path", {class: "edges", d: edges(shapes.box)}, layer);
  closestDot = svg("circle", {class: "closest", r: 4.5, visibility: "hidden"}, layer);
  showIgnored();
}
function showIgnored() {
  const on = $("ignored").getAttribute("aria-pressed") === "true", area = document.querySelector("#overlay .ignored");
  if (area) area.style.display = on ? "" : "none";
}
function showOverlay(s) {
  if (!closestDot) return;
  const i = s.intrusion && s.intrusion.running ? s.intrusion : null;
  $("overlay").classList.toggle("hit", Boolean(i));
  for (const face of document.querySelectorAll("#overlay .face")) face.classList.toggle("entry", Boolean(i) && face.dataset.side === i.side);
  closestDot.setAttribute("visibility", i ? "visible" : "hidden");
  if (i) { closestDot.setAttribute("cx", i.pixel[0]); closestDot.setAttribute("cy", i.pixel[1]); }
}

// ----- activity chart: real events per minute -----
function drawChart() {
  if (!chart || !chart.minutes.length) return;
  const box = $("chart"), width = box.clientWidth, height = box.clientHeight;
  if (!width) return;
  const left = 26, bottom = 34, top = 10, high = height - bottom - top;
  const slots = Math.max(chart.minutes.length, 10), slot = (width - left) / slots;
  const most = Math.max(...chart.minutes.flat(), 1), step = Math.ceil(most / 4), max = Math.ceil(most / step) * step;
  const y = n => top + high * (1 - n / max), bar = Math.min(16, (slot - 6) / 2);
  const root = svg("svg", {role: "img", "aria-label": `Per minute: ${chart.minutes.map((m, i) =>
    `minute ${chart.first + i + 1}: ${m[0]} intrusions, ${m[1]} warnings`).join("; ")}`});
  for (let n = 0; n <= max; n += step) {
    svg("line", {x1: left, x2: width, y1: y(n), y2: y(n), stroke: "#a0b4ff", "stroke-opacity": n ? .12 : .4}, root);
    svg("text", {x: left - 9, y: y(n) + 4, "text-anchor": "end"}, root).textContent = n;
  }
  const every = Math.ceil(slots / 10);
  for (let i = 0; i < slots; i++) {
    const x = left + slot * i, middle = x + slot / 2;
    if (i % every === 0) svg("text", {x: middle, y: height - bottom + 16, "text-anchor": "middle"}, root).textContent = chart.first + i + 1;
    (chart.minutes[i] || []).forEach((n, k) => {
      if (!n) return;
      const bx = k ? middle + 1 : middle - 1 - bar, r = Math.min(4, bar / 2);
      svg("path", {fill: k ? "#e79a1c" : "#f0475a",
        d: `M${bx} ${y(0)}V${y(n) + r}q0 ${-r} ${r} ${-r}h${bar - 2 * r}q${r} 0 ${r} ${r}V${y(0)}z`}, root);
    });
    if (chart.minutes[i]) {
      const area = svg("rect", {class: "slot", x, y: top, width: slot, height: high}, root);
      area.onmouseenter = () => {
        const [a, b] = chart.minutes[i];
        const tip = make("div", "", `Minute ${chart.first + i + 1}\n${plural(a, "intrusion", "intrusions")}\n${plural(b, "warning", "warnings")}`);
        tip.id = "tip";
        tip.style.left = Math.min(middle + 12, width - 120) + "px";
        $("tip")?.remove();
        box.append(tip);
      };
      area.onmouseleave = () => $("tip")?.remove();
    }
  }
  svg("text", {x: left + (width - left) / 2, y: height - 3, "text-anchor": "middle"}, root).textContent = "Minute of this session";
  box.replaceChildren(root);
}

// ----- timeline: one row per event -----
function showEvents(events, animate) {
  const keep = new Set(events.map(e => "event-" + e.id));
  for (const row of [...$("list").children]) if (!keep.has(row.id)) row.remove();
  for (const e of [...events].reverse()) {
    const type = TYPES[e.type];
    let row = $("event-" + e.id);
    if (!row) {
      row = make("li", animate ? "new" : "");
      row.id = "event-" + e.id;
      row.dataset.type = e.type;
      row.style.setProperty("--c", `var(--${type.colour})`);
      const badge = make("span", "badge");
      badge.append(icon(type.icon));
      const name = make("div");
      name.append(make("b", "", type.name), make("span", "small", e.time));
      row.append(badge, name, make("div", "when"), make("div", "where small"), make("div", "pic"));
      if (e.image) {
        const button = make("button", "thumb"), image = make("img");
        image.loading = "lazy"; image.alt = "";
        button.setAttribute("aria-label", `Open the image of ${type.name} at ${e.time}`);
        button.onclick = () => { $("photo").src = image.src; text("caption", `${type.name} at ${e.time}`); $("viewer").showModal(); };
        button.append(image);
        row.lastChild.append(button);
      }
      $("list").prepend(row);
    }
    const [, , when, where] = row.children, over = e.end !== null;
    when.className = over ? "when" : "when now";
    when.textContent = over ? lasting((e.end - e.start) / 1000) : "Active now";
    where.textContent = [e.side ? "From " + e.side.toLowerCase() : "", e.closest !== null ? "closest " + cm(e.closest) : "",
                         e.cut ? "still active at the end" : ""].filter(Boolean).join(", ");
    // The image of an intrusion is saved again at its end, with the closest point on it.
    const image = row.querySelector("img"), address = `/image?${e.id}&${over ? "end" : "start"}`;
    if (image && image.getAttribute("src") !== address) image.src = address;
  }
  applyFilter();
}
function applyFilter() {
  let shown = 0;
  for (const row of $("list").children) { row.hidden = !FILTERS[filter](row.dataset.type); shown += !row.hidden; }
  $("none").hidden = shown > 0;
  text("none", $("list").children.length ? "No events of this kind" : "No events yet");
  for (const button of $("filters").children) button.setAttribute("aria-pressed", button.textContent === filter);
}

// ----- one answer of the server -----
function show(s) {
  if (run !== null && run !== s.run) return location.reload();   // guard.py was started again
  const first = run === null;
  run = s.run; phase = s.phase;
  text("mode", s.playback ? "PLAYBACK" : "LIVE");
  $("mode").style.color = s.playback ? "#a9b8ff" : "var(--green)";
  text("clocknote", s.playback ? "(time of the recording)" : "");
  $("learning").hidden = s.phase !== "learning";
  const [done, total] = s.learned;
  $("bar").max = total; $("bar").value = done;
  text("learntext", done < total ? `Keep the guard box empty. ${done} of ${total} frames` : "Calculating, almost ready");
  $("stop").hidden = s.phase === "finished"; $("close").hidden = s.phase !== "finished";
  $("stop").disabled = s.stopping; text("stoptext", s.stopping ? "Stopping" : "Stop guard");
  if (s.phase === "finished" && $("confirm").open) $("confirm").close();
  showStatus(s); showIntrusion(s); showHealth(s); showCounts(s);
  if (s.events) {
    if (s.shapes && !closestDot) buildOverlay(s.shapes);
    chart = s.activity; drawChart();
    showEvents(s.events, !first);
    eventsNo = s.events_no;
  }
  showOverlay(s);
}
function showGone(message, title) {
  setLevel("off", title);                                        // nothing is known now, so no alarm is shown
  text("state", title); text("detail", message); text("lasted", ""); text("also", "");
  text("link", "No connection"); $("link").className = "bad"; text("fps", "--");
  $("lost").hidden = false; text("lost", message);
  $("stop").hidden = $("close").hidden = true;
}

async function stateLoop() {
  let misses = 0;
  while (!gone) {
    let state = null;
    try { state = await (await fetch("/state?" + eventsNo, {signal: AbortSignal.timeout(3000)})).json(); } catch { misses++; }
    if (state) { misses = 0; $("lost").hidden = true; show(state); }
    else if (closing) { gone = true; showGone("The program is closed. You can close this tab.", "Program closed"); }
    else if (misses >= 2) showGone("No connection to guard.py. The program has probably ended; the values below are old.", "No connection");
    await sleep(misses || phase === "finished" ? 400 : 50);
  }
}
async function pictureLoop() {
  const paint = $("picture").getContext("2d");
  let number = 0;
  while (!gone) {
    try {
      const answer = await fetch("/frame?" + number, {signal: AbortSignal.timeout(5000)});
      if (answer.status === 200) {
        const picture = await createImageBitmap(await answer.blob());
        if ($("picture").width !== picture.width || $("picture").height !== picture.height) {
          $("picture").width = picture.width; $("picture").height = picture.height;
        }
        paint.drawImage(picture, 0, 0);
        picture.close();
        number = Number(answer.headers.get("X-Frame"));
      }
    } catch { await sleep(500); }
  }
}

// ----- buttons -----
const post = action => fetch("/" + action, {method: "POST", headers: {"X-Token": TOKEN}, signal: AbortSignal.timeout(5000)});
$("stop").onclick = () => { $("problem").hidden = true; $("confirm").showModal(); $("cancel").focus(); };
$("cancel").onclick = () => $("confirm").close();
$("yes").onclick = async () => {
  try {
    const answer = await post("stop");
    if (!answer.ok && answer.status !== 409) throw new Error();    // 409: it has already ended
    $("confirm").close();
  } catch { text("problem", "This did not work. Press Ctrl+C in the terminal instead."); $("problem").hidden = false; }
};
$("close").onclick = async () => {
  $("close").disabled = true;
  try { closing = (await post("close")).ok; } catch { closing = false; }
  $("close").disabled = closing;
};
$("shut").onclick = () => $("viewer").close();
$("viewer").onclick = e => { if (e.target === $("viewer")) $("viewer").close(); };
$("ignored").onclick = () => {
  const on = $("ignored").getAttribute("aria-pressed") !== "true";
  $("ignored").setAttribute("aria-pressed", on);
  $("ignored").textContent = on ? "Hide ignored pixels" : "Show ignored pixels";
  showIgnored();
};
// The whole page goes full screen, not only the picture: so the red screen, banner and Stop button stay.
function cinema(on) { document.body.classList.toggle("cinema", on); text("fulltext", on ? "Exit full screen" : "Full screen"); if (!on) drawChart(); }
$("full").onclick = async () => {
  const on = !document.body.classList.contains("cinema");
  cinema(on);
  try { await (on ? document.documentElement.requestFullscreen() : document.fullscreenElement && document.exitFullscreen()); } catch { }
};
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) cinema(false); });
for (const name of Object.keys(FILTERS)) {
  const button = make("button", "", name);
  button.onclick = () => { filter = name; applyFilter(); };
  $("filters").append(button);
}
new ResizeObserver(drawChart).observe($("chart"));
const clock = () => text("clock", new Date().toLocaleTimeString("en-GB"));
clock(); setInterval(clock, 250);
buildCube(); applyFilter(); stateLoop(); pictureLoop();
</script>
</body>
</html>
"""
