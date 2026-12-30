"""Web dashboard for guard.py (python guard.py --dashboard), shown in the browser.

This file only DISPLAYS values that guard.py has already worked out. It makes no decisions
and changes nothing in the detection, the alarms or the logs.

How it works:
  - guard.py calls update() once per frame. update() only stores the newest picture and values,
    so the detection loop never waits for a browser.
  - A small web server (Python's own http.server) runs in background threads. The page asks it
    for the newest picture and values again and again.
  - The page (PAGE, at the end of this file) does the layout and all the animations.
  - When the source ends, finish() keeps the server running until Ctrl+C.

The server listens on 127.0.0.1, so only this computer can open the page. It only answers GET
requests: the page cannot control the guard. No extra libraries are needed.
"""

import json
import signal
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

HOST = "127.0.0.1"          # this computer only
PORTS = range(8000, 8010)   # the first free one is used
JPEG_QUALITY = 85
MAX_EVENTS = 100            # events kept for the page (logs/events.csv always has all of them)
WAIT = 1.0                  # seconds a request for the next picture waits before it gives up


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
            self.dashboard.publish(colour, learned=[self.done, self.total])
        return colour, depth


class Dashboard:
    """Holds the newest picture and values, and serves them to the browser."""

    def __init__(self, playback, names):
        """playback: a recording is played. names: event type -> its name on screen."""
        self.changed = threading.Condition()     # protects everything below
        self.frame, self.frame_no = None, 0      # newest picture and its running number
        self.jpeg, self.jpeg_no = b"", 0         # the last picture that was compressed
        self.events, self.images = [], {}        # newest first; event id -> image file
        self.event_id, self.last_time, self.approach = 0, None, None
        self.state = {"run": time.time(), "phase": "learning", "playback": playback, "names": names,
                      "learned": [0, 1], "active": [], "counts": dict.fromkeys(names, 0),
                      "intrusion": None, "fps": None, "frame": None}
        self.encoding = threading.Lock()         # so two tabs do not compress the same picture twice
        self.stopping = False                    # Ctrl+C was pressed while guarding
        self.server = self._start_server()
        self.url = f"http://{HOST}:{self.server.server_port}/"
        print(f"Dashboard: {self.url}  (this computer only; press Ctrl+C here to stop)")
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

    def publish(self, picture, **values):
        """Store a new picture and new values for the page."""
        with self.changed:
            self.frame = picture
            self.frame_no += 1
            self.state.update(values)
            self.changed.notify_all()

    def update(self, view, active, counts, events, timestamp, approach, fps, frame_no, images):
        """Take over one frame. Returns True when Ctrl+C was pressed and the guard should stop.

        view: camera picture with the box etc. active: event types that are on now.
        counts: event type -> number so far. events: (event type, "START" / "END", area) of
        this frame, at timestamp (ms). approach: Approach of the latest intrusion, or None.
        images: event type -> image file of its latest START.
        """
        if self.state["phase"] == "learning":
            # From now on Ctrl+C ends the loop in guard.py normally instead of breaking it off.
            signal.signal(signal.SIGINT, self._stop)
        with self.changed:
            self.last_time, self.approach = timestamp, approach
            for name, event, _ in events:
                self._add_event(name, event, images.get(name) if event == "START" else None)
        intrusion = {"side": approach.side, "closest": approach.distance} if approach else None
        self.publish(view, phase="running", active=active, counts=dict(counts), intrusion=intrusion,
                     fps=fps, frame=frame_no)
        return self.stopping

    def finish(self):
        """The source has ended and the logs are written: show the final results until Ctrl+C."""
        if self.stopping:                        # stopped by Ctrl+C: nothing to wait for
            return
        signal.signal(signal.SIGINT, signal.default_int_handler)
        with self.changed:
            for name in self.state["active"]:    # guard.py has just ended these in the log
                self._add_event(name, "END", None, "still active when the source ended")
            self.state.update(phase="finished", active=[], fps=None)
            self.changed.notify_all()
        print()
        print("Playback finished." if self.state["playback"] else "The camera stopped: the exhibit is NOT guarded.")
        print(f"The dashboard stays open with the final results: {self.url}")
        print("Press Ctrl+C in this terminal to close it.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("Dashboard closed.")

    def _stop(self, *_):
        """First Ctrl+C: ask the loop to end. A second one breaks off at once."""
        self.stopping = True
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def _add_event(self, name, event, image, note=""):
        """Put one event at the top of the list (self.changed must be held)."""
        self.event_id += 1
        details = [note] if note else []
        if name == "INTRUSION" and self.approach:
            details.insert(0, self.approach.text() if event == "END" else f"entered from {self.approach.side}")
        if image:
            self.images[self.event_id] = image
        clock = time.strftime("%H:%M:%S", time.localtime(self.last_time / 1000))
        self.events.insert(0, {"id": self.event_id, "type": name, "event": event,
                               "time": f"{clock}.{int(self.last_time % 1000):03d}",
                               "detail": ", ".join(details), "image": bool(image)})
        for old in self.events[MAX_EVENTS:]:
            self.images.pop(old["id"], None)
        del self.events[MAX_EVENTS:]

    # ----- called by the web server threads -----

    def state_json(self):
        """All values for the page, as JSON."""
        with self.changed:
            return json.dumps({**self.state, "events": self.events}).encode()

    def next_jpeg(self, after):
        """Wait for a picture newer than number `after`. Returns (number, JPEG), or None if none came."""
        with self.changed:
            if not self.changed.wait_for(lambda: self.frame_no > after, timeout=WAIT):
                return None
        with self.encoding:
            with self.changed:
                frame, number = self.frame, self.frame_no
            if number != self.jpeg_no:           # compressed here, not in the detection loop
                _, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                self.jpeg, self.jpeg_no = data.tobytes(), number
            return self.jpeg_no, self.jpeg


class PageHandler(BaseHTTPRequestHandler):
    """Answers the browser: the page, the values, the camera picture and the event images."""

    protocol_version = "HTTP/1.1"                # keeps the connection open between requests
    dashboard = None                             # set by Dashboard._start_server

    def do_GET(self):
        """Send what was asked for. Only the addresses below exist; no file name is ever accepted."""
        # Another website could point its own name at 127.0.0.1 to read this page. Refuse that.
        port = self.server.server_port
        if self.headers.get("Host") not in (f"{HOST}:{port}", f"localhost:{port}"):
            return self._send(403, "text/plain", b"Forbidden")
        path, _, query = self.path.partition("?")
        query = query.partition("&")[0]              # the page adds the time, against old copies
        number = int(query) if query.isascii() and query.isdigit() and len(query) < 12 else 0
        if path == "/":
            return self._send(200, "text/html; charset=utf-8", PAGE.encode())
        if path == "/state":
            return self._send(200, "application/json", self.dashboard.state_json())
        if path == "/frame":                     # /frame?12 = a picture newer than number 12
            result = self.dashboard.next_jpeg(number)
            if result is None:
                return self._send(204, None, b"")
            return self._send(200, "image/jpeg", result[1], result[0])
        if path == "/image":                     # /image?3 = the image saved for event 3
            with self.dashboard.changed:
                file = self.dashboard.images.get(number)
            try:
                with open(file or "", "rb") as f:
                    return self._send(200, "image/png", f.read())
            except OSError:
                pass
        return self._send(404, "text/plain", b"Not found")

    def _send(self, status, kind, body, number=None):
        """Send one complete answer."""
        self.send_response(status)
        if kind:
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
        if number is not None:
            self.send_header("X-Frame", str(number))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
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
  --bg: #0f131a; --panel: #19202a; --line: #2d3746; --text: #e8eef5; --muted: #9aa6b6;
  --green: #2ecc71; --amber: #ffaa00; --red: #f03c3c; --blue: #5b9dff;
  --state: var(--green);
  --gap: 12px;
  --cam-h: max(340px, min(100vh - 312px, 43.5vw));
}
body[data-level="warning"] { --state: var(--amber); }
body[data-level="alarm"] { --state: var(--red); }
body[data-level="idle"] { --state: var(--blue); }
* { box-sizing: border-box; margin: 0; }
[hidden] { display: none !important; }
body { background: var(--bg); color: var(--text); padding: 0 16px 14px; min-height: 100vh;
  font: 15px/1.4 "Segoe UI", system-ui, sans-serif; font-variant-numeric: tabular-nums; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; }
.label { color: var(--muted); font-size: 13px; }

header { display: flex; align-items: center; gap: 16px; height: 56px; }
h1 { font-size: 20px; font-weight: 650; letter-spacing: .06em; }
#mode { border: 1px solid; border-radius: 99px; padding: 1px 11px; font-size: 12px; font-weight: 600; }
#fps { margin-left: auto; color: var(--muted); }
#clock { font-size: 21px; font-weight: 600; }

main { display: grid; gap: var(--gap); grid-template-columns: calc(var(--cam-h) * 4 / 3) minmax(0, 1fr); }
#camera { position: relative; height: var(--cam-h); border-radius: 10px; overflow: hidden; background: #000;
  outline: 2px solid var(--state); transition: outline-color .35s; }
#picture { display: block; width: 100%; height: 100%; object-fit: contain; }
#scan { position: absolute; inset: 0; opacity: 0; transition: opacity .35s; pointer-events: none; }
#scan::after { content: ""; position: absolute; inset: 0; transform: translateY(-100%);
  border-bottom: 1px solid rgb(46 204 113 / .55);
  background: linear-gradient(to top, rgb(46 204 113 / .16), transparent 26px);
  animation: scan 4s linear infinite; }
body[data-level="clear"] #scan { opacity: 1; }
@keyframes scan { to { transform: translateY(0); } }

#side { display: grid; gap: var(--gap); height: var(--cam-h); grid-template-rows: 1.7fr 1fr 1.75fr; min-width: 0; }
#status { position: relative; overflow: hidden; display: flex; flex-direction: column; justify-content: center;
  padding: 10px 22px; border-radius: 10px; border: 2px solid var(--state);
  background: color-mix(in srgb, var(--state) 24%, var(--panel));
  transition: background-color .35s, border-color .35s; }
#status > * { position: relative; }
#state { font-size: clamp(28px, 3.5vw, 52px); font-weight: 700; line-height: 1.12; }
#detail { font-size: 16px; }
#also { font-weight: 600; }
/* One slow pulse per second while an alarm is on; only the opacity of a red layer changes. */
#status::before, #camera::after { content: ""; position: absolute; inset: 0; opacity: 0; pointer-events: none; }
#status::before { background: rgb(240 60 60 / .42); }
#camera::after { border-radius: 10px; box-shadow: inset 0 0 0 3px var(--red), inset 0 0 14px rgb(240 60 60 / .6); }
body[data-level="alarm"] #status::before, body[data-level="alarm"] #camera::after { animation: pulse 1s ease-in-out infinite; }
@keyframes pulse { 50% { opacity: 1; } }

.two { display: grid; grid-template-columns: 1fr 1fr; gap: var(--gap); min-height: 0; }
.two .panel { padding: 4px 18px; display: flex; flex-direction: column; justify-content: center; min-width: 0; }
.value { font-size: clamp(20px, 2.1vw, 32px); font-weight: 600; line-height: 1.15; }
#counters { display: grid; grid-template-columns: repeat(3, 1fr); gap: var(--gap); min-height: 0; }
.counter { padding: 2px 14px; display: flex; flex-direction: column; justify-content: center; min-width: 0; --hit: var(--red); }
.counter[data-type="WARNING"] { --hit: var(--amber); }
.counter b { font-size: 24px; line-height: 1.15; color: var(--muted); }
.counter.some b { color: var(--text); }
.counter.hit { animation: hit 1.2s ease-out; }
@keyframes hit { from { background: color-mix(in srgb, var(--hit) 60%, var(--panel)); border-color: var(--hit); } }

#events { position: relative; margin-top: var(--gap); padding: 10px 0 8px; }
#events h2 { font-size: 13px; font-weight: 400; color: var(--muted); padding: 0 18px 4px; }
#list { list-style: none; padding: 0; height: 186px; overflow-y: auto; scrollbar-color: var(--line) transparent; }
#list li { display: grid; grid-template-columns: 110px 170px 70px minmax(0, 1fr) auto; gap: 14px; align-items: center;
  height: 31px; padding: 0 18px; }
#list .type::before { content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  background: var(--hit); margin-right: 9px; }
#list li { --hit: var(--red); }
#list li[data-type="WARNING"] { --hit: var(--amber); }
#list .type { font-weight: 600; white-space: nowrap; }
#list .START { color: var(--hit); font-weight: 600; }
#list .END, #list .time { color: var(--muted); }
#list .new { animation: slide .45s cubic-bezier(.2, .8, .3, 1); }
@keyframes slide { from { height: 0; opacity: 0; transform: translateX(-40px); } }
#none { position: absolute; padding: 4px 18px; color: var(--muted); }
button { font: inherit; font-size: 13px; color: var(--text); background: none; border: 1px solid var(--line);
  border-radius: 6px; padding: 1px 11px; cursor: pointer; }
button:hover { background: var(--line); }
:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }

#learning { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: flex-end; gap: 6px; padding: 0 12% 9%; text-align: center;
  background: linear-gradient(to top, rgb(15 19 26 / .95) 25%, rgb(15 19 26 / .45)); }
#learning strong { font-size: 24px; }
progress { width: 100%; height: 8px; margin-top: 8px; appearance: none; border: 0; }
progress::-webkit-progress-bar { background: var(--line); border-radius: 4px; }
progress::-webkit-progress-value { background: var(--blue); border-radius: 4px; }
progress::-moz-progress-bar { background: var(--blue); border-radius: 4px; }

#lost { margin-bottom: var(--gap); padding: 9px 18px; border-radius: 10px; background: #5d1f24; border: 1px solid var(--red); font-weight: 600; }
body.lost main, body.lost #events { opacity: .5; }
dialog { margin: auto; padding: 14px; color: var(--text); background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }
dialog::backdrop { background: rgb(0 0 0 / .7); }
dialog img { display: block; max-width: 88vw; max-height: 78vh; min-width: min(640px, 80vw); border-radius: 6px; }
dialog div { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }

@media (max-height: 700px) and (min-width: 901px) {
  #state { font-size: 34px; }
  .value { font-size: 21px; }
  .counter b { font-size: 20px; }
  .two .panel, .counter { line-height: 1.2; }
}
@media (max-width: 900px) {
  :root { --cam-h: calc((100vw - 32px) * .75); }
  main { grid-template-columns: minmax(0, 1fr); }
  #side { height: auto; grid-template-rows: none; }
  #side .panel, #status { padding-block: 12px; }
  #counters { grid-template-columns: 1fr 1fr; }
  #state { font-size: 34px; }
  #date { display: none; }
  #list li { grid-template-columns: auto auto auto 1fr; height: auto; padding-block: 5px; gap: 2px 12px; }
  #list .detail { grid-column: 1 / 4; }
  #list .detail:empty { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  body[data-level="alarm"] #camera::after { opacity: 1; }
  #scan { display: none; }
}
</style>
</head>
<body data-level="idle">
<header>
  <h1>EXHIBIT GUARD</h1><span id="mode"></span>
  <span id="fps"></span><span id="date" class="label"></span><span id="clock"></span>
</header>
<div id="lost" role="alert" hidden>No connection to guard.py. The values below are old; the program has probably been stopped.</div>
<main>
  <div id="camera">
    <canvas id="picture" width="640" height="480" role="img" aria-label="Camera view with the guard box"></canvas>
    <div id="scan"></div>
    <div id="learning" hidden><strong>Learning background</strong><span id="learntext"></span><progress id="bar"></progress></div>
  </div>
  <div id="side">
    <section id="status">
      <span class="label" style="color:inherit" id="frame">Status</span>
      <div id="state" role="status">Connecting</div>
      <div id="detail"></div>
      <div id="also"></div>
    </section>
    <div class="two">
      <section class="panel"><span class="label">Closest distance</span><span class="value" id="closest">--</span><span class="label" id="closestnote"></span></section>
      <section class="panel"><span class="label">Entry side</span><span class="value" id="entry">--</span><span class="label" id="entrynote"></span></section>
    </div>
    <div id="counters"></div>
  </div>
</main>
<section id="events" class="panel">
  <h2 id="eventstitle">Latest events</h2>
  <div id="none">No events yet</div>
  <ul id="list" tabindex="0" aria-label="Latest events"></ul>
</section>
<dialog id="viewer"><div><span id="caption"></span><button id="close">Close</button></div><img id="photo" alt="Image saved at the start of the event"></dialog>
<script>
"use strict";
const $ = id => document.getElementById(id);
const DETAILS = {
  INTRUSION: "Something is inside the guard box",
  WARNING: "Something is close to the guard box",
  EXHIBIT_MISSING: "The exhibit is not in its place",
  EXHIBIT_HIDDEN: "Something is covering the exhibit",
  CAMERA_BLOCKED: "The camera is covered or the picture is dark",
  CAMERA_MOVED: "Run setup_volume.py again, then restart the guard"};
const sleep = ms => new Promise(done => setTimeout(done, ms));
let run = null, lastEvent = 0, counts = null, finished = false;

// Only touch the page when a text really changes.
function text(id, value) { if ($(id).textContent !== value) $(id).textContent = value; }

function make(tag, className, value) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = value;
  return element;
}

function showStatus(s) {
  // Alarms come before a warning, so the most serious state is the large one.
  const active = [...s.active].sort((a, b) => (a === "WARNING") - (b === "WARNING"));
  let level = "clear", title = "CLEAR", detail = "No active warning or alarm";
  if (s.phase === "learning") {
    level = "idle"; title = "STARTING"; detail = "Learning the background. Not guarding yet.";
  } else if (s.phase === "finished" && s.playback) {
    level = "idle"; title = "Playback finished"; detail = "Final results. Press Ctrl+C in the terminal to close.";
  } else if (s.phase === "finished") {
    level = "alarm"; title = "CAMERA STOPPED"; detail = "The exhibit is not guarded. See the terminal.";
  } else if (active.length) {
    level = active[0] === "WARNING" ? "warning" : "alarm"; title = s.names[active[0]]; detail = DETAILS[active[0]];
  }
  document.body.dataset.level = level;
  text("state", title);
  text("detail", detail);
  text("also", active.length > 1 ? "Also active: " + active.slice(1).map(n => s.names[n]).join(", ") : "");
  text("frame", s.frame === null ? "Status" : "Status, frame " + s.frame);
  if (document.title !== title + " - Exhibit Guard") document.title = title + " - Exhibit Guard";
}

function showIntrusion(s) {
  const now = s.active.includes("INTRUSION"), last = s.phase === "finished";
  const values = (now || last) && s.intrusion;
  text("closest", values ? values.closest.toFixed(3) + " m" : "--");
  text("entry", values ? values.side : "--");
  text("closestnote", !values ? (last ? "no intrusion" : "no intrusion now") : now ? "closest so far" : "last intrusion");
  text("entrynote", !values ? (last ? "no intrusion" : "no intrusion now") : now ? "side of the guard box" : "last intrusion");
}

function showCounts(s) {
  for (const [type, count] of Object.entries(s.counts)) {
    let card = document.querySelector(`.counter[data-type="${type}"]`);
    if (!card) {
      card = make("section", "counter panel", "");
      card.dataset.type = type;
      card.append(make("span", "label", s.names[type]), make("b", "", ""));
      card.addEventListener("animationend", () => card.classList.remove("hit"));
      $("counters").append(card);
    }
    card.lastChild.textContent = count;
    card.classList.toggle("some", count > 0);
    if (counts && count > counts[type]) card.classList.add("hit");
  }
  counts = s.counts;
}

function showEvents(s) {
  const first = lastEvent === 0 && s.events.length > 1;     // page opened later: no animation
  for (const e of [...s.events].reverse()) {
    if (e.id <= lastEvent) continue;
    lastEvent = e.id;
    const row = document.createElement("li");
    row.dataset.type = e.type;
    if (!first) row.className = "new";
    row.append(make("span", "time", e.time), make("span", "type", s.names[e.type]),
               make("span", e.event, e.event), make("span", "detail", e.detail));
    if (e.image) {
      const button = make("button", "", "View image");
      button.onclick = () => {
        $("photo").src = "/image?" + e.id + "&" + Date.now();
        text("caption", `${s.names[e.type]} at ${e.time}`);
        $("viewer").showModal();
      };
      row.append(button);
    }
    $("list").prepend(row);
  }
  while ($("list").children.length > 100) $("list").lastChild.remove();
  $("none").hidden = lastEvent > 0;
}

function show(s) {
  if (run !== null && run !== s.run) return location.reload();   // guard.py was started again
  run = s.run;
  finished = s.phase === "finished";
  text("mode", s.playback ? "PLAYBACK" : "LIVE");
  $("mode").style.color = s.playback ? "var(--blue)" : "var(--green)";
  text("fps", s.fps === null ? "" : Math.round(s.fps) + " FPS");
  text("eventstitle", s.playback ? "Latest events (time of the recording)" : "Latest events");
  const [done, total] = s.learned;
  $("learning").hidden = s.phase !== "learning";
  $("bar").max = total; $("bar").value = done;
  text("learntext", done < total ? `Keep the guard box empty. ${done} of ${total} frames` : "Calculating, almost ready");
  showStatus(s); showIntrusion(s); showCounts(s); showEvents(s);
}

async function stateLoop() {
  let misses = 0;
  for (;;) {
    let state = null;
    try {
      const answer = await fetch("/state", {signal: AbortSignal.timeout(3000)});
      state = await answer.json();
    } catch { misses++; }
    if (state) { misses = 0; show(state); }
    $("lost").hidden = misses < 2;
    document.body.classList.toggle("lost", misses >= 2);
    await sleep(misses || finished ? 500 : 50);
  }
}

async function pictureLoop() {
  const paint = $("picture").getContext("2d");
  let number = 0;
  for (;;) {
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

function clock() {
  const now = new Date(), two = n => String(n).padStart(2, "0");
  text("clock", [now.getHours(), now.getMinutes(), now.getSeconds()].map(two).join(":"));
  text("date", `${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}`);
}
$("close").onclick = () => $("viewer").close();
$("viewer").onclick = e => { if (e.target === $("viewer")) $("viewer").close(); };
clock(); setInterval(clock, 250);
stateLoop(); pictureLoop();
</script>
</body>
</html>
"""
