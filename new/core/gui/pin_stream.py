"""
gui/pin_stream.py
-----------------
Gesture-PIN capture for the GUI.

This is the SAME recognizer as core/Authentication/pin_entry.py: it uses the same
hand-landmark model, the same digit classifier (gesture.py) and the same timing
constants (imported from pin_entry, not copied). The only difference is where the
picture goes: pin_entry.py draws it in an OpenCV window, this module hands each
frame to the browser page instead. The original files are not modified.

Two backends with the same interface:

    PinCapture        embedded: live camera inside the GUI page (default)
    WindowPinCapture  fallback: runs the untouched original capture_pin() in its
                      own OpenCV window (use  --pin-backend window )

The PIN digits are never drawn or sent to the page, only how many were entered.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")   # Mac: avoids the Metal GPU crash

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

AUTH_DIR = Path(__file__).resolve().parents[1] / "Authentication"
if str(AUTH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTH_DIR))

import pin_entry as P                                    # constants + play()
from gesture import (ensure_model, make_landmarker_options, extract_features,
                     classify_digit, dist, draw_skeleton)

PIN_LENGTH = P.PIN_LENGTH
PREVIEW_WIDTH = 640


def placeholder_jpeg(text: str) -> bytes:
    img = np.full((480, 640, 3), 24, np.uint8)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.putText(img, text, ((640 - tw) // 2, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (170, 170, 170), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class _Base:
    """Shared plumbing: state snapshot + latest preview frame."""

    IDLE_TEXT = "Camera off"

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = placeholder_jpeg(self.IDLE_TEXT)
        self._frame_no = 1
        self._thread = None
        self._state = self._idle_state()

    @staticmethod
    def _idle_state():
        return {"active": False, "count": 0, "status": "", "progress": 0.0, "message": "", "backend": ""}

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def latest_frame(self):
        with self._lock:
            return self._frame_no, self._frame

    def _set(self, **kw):
        with self._lock:
            self._state.update(kw)

    def _put_jpeg(self, jpg: bytes):
        with self._lock:
            self._frame = jpg
            self._frame_no += 1

    @property
    def active(self) -> bool:
        return self.snapshot()["active"]


class PinCapture(_Base):
    """Live camera inside the page. start() returns at once; on_done(pin, error) runs in the worker thread."""

    backend = "embedded"

    def __init__(self, camera_index: int = 0):
        super().__init__()
        self.camera_index = camera_index
        self._stop = threading.Event()

    def start(self, on_done):
        if self.active:
            raise RuntimeError("PIN entry is already running")
        self._stop.clear()
        self._set(active=True, count=0, status="Starting camera...", progress=0.0, message="", backend=self.backend)
        self._thread = threading.Thread(target=self._run, args=(on_done,), daemon=True)
        self._thread.start()

    def cancel(self):
        self._stop.set()

    # -- worker ------------------------------------------------------------- #
    def _push(self, frame):
        h, w = frame.shape[:2]
        if w > PREVIEW_WIDTH:
            frame = cv2.resize(frame, (PREVIEW_WIDTH, int(h * PREVIEW_WIDTH / w)))
        self._put_jpeg(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())

    def _run(self, on_done):
        pin, err, cap = None, None, None
        try:
            ensure_model()
            cap = cv2.VideoCapture(self.camera_index, P.CAMERA_BACKEND)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera {self.camera_index}. Close other apps using it, "
                                   f"or try --camera 1.")
            pin = self._loop(cap)
        except Exception as e:  # noqa: BLE001 - shown to the user
            err = str(e)
        finally:
            if cap is not None:
                cap.release()
            self._put_jpeg(placeholder_jpeg(self.IDLE_TEXT))
            self._set(active=False, count=0, status="", progress=0.0, message="")
        on_done(pin, err)

    def _loop(self, cap):
        """Same state machine as pin_entry.capture_pin (see that file for comments)."""
        digits = []
        state = P.NEED_DIGIT
        cand_label, cand_start = None, None
        prev_P, prev_t = None, None
        last_hand_t = time.monotonic()
        last_ts = -1
        message, message_until = "", 0.0
        got_frame = False
        pin = None

        with vision.HandLandmarker.create_from_options(make_landmarker_options()) as landmarker:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if not got_frame:
                        raise RuntimeError(
                            "Camera opened but returned no frames. On a Mac, allow camera access for the app "
                            "running Python (System Settings > Privacy & Security > Camera) and make sure no "
                            "other app is using the camera.")
                    break
                got_frame = True
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now = time.monotonic()

                ts = int(now * 1000)
                if ts <= last_ts:
                    ts = last_ts + 1
                last_ts = ts
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

                progress = 0.0
                if result.hand_landmarks:
                    last_hand_t = now
                    lms = result.hand_landmarks[0]
                    W = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]])
                    Pp = np.array([[p.x * w, p.y * h] for p in lms])
                    draw_skeleton(frame, [(int(x), int(y)) for x, y in Pp])

                    F = extract_features(W, Pp)
                    label = classify_digit(F)

                    palm_px = dist(Pp, 0, 9) + 1e-9
                    if prev_P is not None and now > prev_t:
                        speed = float(np.mean(np.linalg.norm(Pp - prev_P, axis=1))) / palm_px / (now - prev_t)
                    else:
                        speed = float("inf")
                    prev_P, prev_t = Pp, now
                    still = speed < P.MOTION_MAX_PER_SEC

                    wanted = (label == "SEP") if state == P.NEED_SEP else (label in P.DIGITS)
                    if wanted and still:
                        if label != cand_label:
                            cand_label, cand_start = label, now
                        need = P.SEP_SETTLE_SEC if state == P.NEED_SEP else P.DIGIT_SETTLE_SEC
                        held = now - cand_start
                        progress = min(1.0, held / need)
                        if held >= need:
                            if state == P.NEED_DIGIT:
                                digits.append(label)
                                if len(digits) == PIN_LENGTH:
                                    pin = "".join(digits)
                                    P.play(P.SOUND_DONE)
                                    self._set(count=PIN_LENGTH, status="PIN captured", progress=1.0, message="")
                                    self._push(frame)
                                    time.sleep(0.7)
                                    break
                                P.play(P.SOUND_DIGIT)
                                state = P.NEED_SEP
                            else:
                                P.play(P.SOUND_SEP)
                                state = P.NEED_DIGIT
                            cand_label, cand_start = None, None
                            progress = 0.0
                    else:
                        cand_label, cand_start = None, None

                    if state == P.NEED_SEP:
                        status = "Close your hand"
                    else:
                        status = "Hold still..." if progress > 0 else "Show a digit"
                else:
                    prev_P, prev_t = None, None
                    cand_label, cand_start = None, None
                    gone = now - last_hand_t
                    if digits and gone >= P.RESTART_SEC:
                        digits.clear()
                        state = P.NEED_DIGIT
                        P.play(P.SOUND_RESTART)
                        message, message_until = "Hand lost - PIN restarted", now + 1.5
                    if digits:
                        status = f"No hand - restart in {max(0.0, P.RESTART_SEC - gone):.1f}s"
                    else:
                        status = "Show your hand"

                if now > message_until:
                    message = ""
                self._set(count=len(digits), status=status, progress=progress, message=message)
                self._push(frame)
        return pin


class WindowPinCapture(_Base):
    """Fallback: the original capture_pin() in its own OpenCV window, in a separate process."""

    backend = "window"
    IDLE_TEXT = "PIN window opens on your screen"

    def __init__(self, camera_index: int = 0):
        super().__init__()
        self.camera_index = camera_index
        self._proc = None

    def start(self, on_done):
        if self.active:
            raise RuntimeError("PIN entry is already running")
        self._set(active=True, count=0, backend=self.backend, progress=0.0,
                  status="PIN window is open (q or Esc there to cancel)", message="")
        self._thread = threading.Thread(target=self._run, args=(on_done,), daemon=True)
        self._thread.start()

    def cancel(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()

    def _run(self, on_done):
        code = (f"import sys; sys.path.insert(0, {str(AUTH_DIR)!r}); "
                f"from pin_entry import capture_pin; "
                f"pin = capture_pin(camera_index={self.camera_index}); print('PIN_RESULT:' + (pin or ''))")
        pin, err = None, None
        try:
            self._proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True)
            out, errtxt = self._proc.communicate()
            line = next((l for l in reversed(out.splitlines()) if l.startswith("PIN_RESULT:")), None)
            if line is not None:
                pin = line[len("PIN_RESULT:"):] or None
            elif self._proc.returncode not in (0, -15):
                err = (errtxt.strip().splitlines() or ["PIN window failed"])[-1]
        except Exception as e:  # noqa: BLE001
            err = str(e)
        finally:
            self._set(active=False, status="", message="")
        on_done(pin, err)
