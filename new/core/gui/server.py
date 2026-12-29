"""
gui/server.py
-------------
A tiny local web server (Python standard library only) that serves the page in
index.html and a handful of JSON endpoints that call engine.py. It also streams the
camera preview to the page as MJPEG. It listens on 127.0.0.1 only.
"""

import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import DemoError

PAGE = Path(__file__).resolve().parent / "index.html"
IMG_RE = re.compile(r"^/(probe|enroll)/(\d)\.png$")


def make_handler(engine, pin):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):    # keep the terminal quiet
            pass

        # -- helpers ---------------------------------------------------------- #
        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        # -- GET -------------------------------------------------------------- #
        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if path == "/api/state":
                    return self._json(engine.state())
                if path == "/stream.mjpg":
                    return self._stream()
                m = IMG_RE.match(path)
                if m:
                    get = engine.probe_image if m.group(1) == "probe" else engine.enroll_image
                    return self._send(200, get(int(m.group(2))), "image/png")
                self._send(404, b"not found", "text/plain")
            except DemoError as e:
                self._json({"error": str(e)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")   # unbounded body: the browser reads until we close
            self.end_headers()
            self.close_connection = True
            last, sent_at = -1, 0.0
            try:
                while True:
                    no, jpg = pin.latest_frame()
                    # Send each new frame; also repeat the current one every 0.4 s, because a browser only
                    # shows a multipart image part once the NEXT part starts (matters for the idle picture).
                    if no != last or time.monotonic() - sent_at > 0.4:
                        last, sent_at = no, time.monotonic()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                    else:
                        time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        # -- POST ------------------------------------------------------------- #
        def do_POST(self):
            try:
                b = self._body()
                p = self.path
                if p == "/api/level":
                    engine.set_level(b.get("key", ""))
                elif p == "/api/palm":
                    engine.palm_scan(amount=b.get("amount"))
                elif p == "/api/enroll/prepare":
                    engine.enroll_prepare(b.get("subject", ""), b.get("name", ""))
                elif p == "/api/pin/start":
                    engine.start_pin(b.get("purpose", ""))
                elif p == "/api/pin/cancel":
                    engine.cancel_pin()
                elif p == "/api/new-attempt":
                    engine.new_attempt()
                elif p == "/api/clear-lock":
                    engine.clear_lock(b.get("user", ""))
                elif p == "/api/delete-user":
                    engine.delete_user(b.get("user", ""))
                elif p == "/api/enroll/reset":
                    engine.reset_session()
                else:
                    return self._json({"error": "unknown endpoint"}, 404)
                self._json({"ok": True})
            except DemoError as e:
                self._json({"error": str(e)}, 400)
            except (json.JSONDecodeError, ValueError):
                self._json({"error": "bad request"}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(engine, pin, host, port):
    srv = ThreadingHTTPServer((host, port), make_handler(engine, pin))
    srv.daemon_threads = True
    return srv
