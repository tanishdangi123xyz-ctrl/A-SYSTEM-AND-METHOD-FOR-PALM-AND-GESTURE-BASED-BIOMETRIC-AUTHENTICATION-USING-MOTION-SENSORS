import sys, time, threading
import os
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")   # before mediapipe is imported (Mac Metal GPU crash)
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

from gesture import (ensure_model, make_landmarker_options, extract_features,
                     classify_digit, dist, draw_skeleton)

try:
    import winsound
    HAVE_WINSOUND = True
except ImportError:
    HAVE_WINSOUND = False

# ---------------- PIN entry parameters (starting guesses, tune in debug mode) ----------------
PIN_LENGTH = 6
CAMERA_INDEX = 1   # 0 = laptop camera; for an external camera use the number find_camera.py showed
CAMERA_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY   # DirectShow is Windows-only
DIGIT_SETTLE_SEC = 0.25       # digit must be held still this long to be accepted
SEP_SETTLE_SEC = 0.15         # closed hand must be held still this long to count as separator
MOTION_MAX_PER_SEC = 0.8      # hand speed (palm lengths per second) above this = moving
RESTART_SEC = 2.0             # no hand for this long = clear entered digits

SOUND_DIGIT = [(1000, 120)]
SOUND_SEP = [(600, 60)]
SOUND_DONE = [(800, 100), (1000, 100), (1300, 200)]
SOUND_RESTART = [(400, 300)]

DIGITS = set("0123456789")
NEED_DIGIT, NEED_SEP = "NEED_DIGIT", "NEED_SEP"

# ---------------- sound ----------------
def play(seq):
    """Play a list of (frequency_hz, duration_ms) tones in a background thread."""
    if HAVE_WINSOUND:
        def run():
            for f, d in seq:
                winsound.Beep(f, d)
        threading.Thread(target=run, daemon=True).start()
    else:
        print("\a", end="", flush=True)

# ---------------- display ----------------
def draw_ui(frame, n_entered, status, progress, message):
    h, w = frame.shape[:2]
    spacing = 50
    start_x = w // 2 - spacing * (PIN_LENGTH - 1) // 2
    for i in range(PIN_LENGTH):
        c = (start_x + i * spacing, 50)
        if i < n_entered:
            cv2.circle(frame, c, 14, (0, 255, 255), -1)          # filled = entered
        else:
            cv2.circle(frame, c, 14, (200, 200, 200), 2)         # hollow = remaining
    bar_w, x0, y0 = 300, w // 2 - 150, 85
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + 10), (200, 200, 200), 1)
    if progress > 0:
        cv2.rectangle(frame, (x0, y0), (x0 + int(bar_w * progress), y0 + 10), (0, 255, 0), -1)
    cv2.putText(frame, status, (20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if message:
        cv2.putText(frame, message, (20, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

# ---------------- PIN capture ----------------
def capture_pin(camera_index=CAMERA_INDEX, show_debug=False):
    """Captures a PIN_LENGTH-digit PIN from ASL digits.
    Returns the PIN as a string, or None if the user quits (q / Esc)."""
    ensure_model()
    cap = cv2.VideoCapture(camera_index, CAMERA_BACKEND)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    digits = []
    state = NEED_DIGIT
    cand_label, cand_start = None, None       # label currently being held, and since when
    prev_P, prev_t = None, None               # previous frame's pixel landmarks, for speed
    last_hand_t = time.monotonic()
    last_ts = -1
    message, message_until = "", 0.0
    debug = show_debug
    pin = None
    got_frame = False

    try:
        with vision.HandLandmarker.create_from_options(make_landmarker_options()) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    if not got_frame:
                        raise RuntimeError(
                            "Camera opened but returned no frames. On a Mac this usually means camera "
                            "permission is denied for the app running Python (System Settings > Privacy & "
                            "Security > Camera), or another app is using the camera. Try camera_index 1 "
                            "if you have more than one camera.")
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
                debug_lines = []

                if result.hand_landmarks:
                    last_hand_t = now
                    lms = result.hand_landmarks[0]
                    W = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]])
                    P = np.array([[p.x * w, p.y * h] for p in lms])
                    draw_skeleton(frame, [(int(x), int(y)) for x, y in P])

                    F = extract_features(W, P)
                    label = classify_digit(F)

                    # hand speed in palm lengths per second (distance- and fps-independent)
                    palm_px = dist(P, 0, 9) + 1e-9
                    if prev_P is not None and now > prev_t:
                        speed = float(np.mean(np.linalg.norm(P - prev_P, axis=1))) / palm_px / (now - prev_t)
                    else:
                        speed = float("inf")
                    prev_P, prev_t = P, now
                    still = speed < MOTION_MAX_PER_SEC

                    wanted = (label == "SEP") if state == NEED_SEP else (label in DIGITS)
                    if wanted and still:
                        if label != cand_label:
                            cand_label, cand_start = label, now
                        need = SEP_SETTLE_SEC if state == NEED_SEP else DIGIT_SETTLE_SEC
                        held = now - cand_start
                        progress = min(1.0, held / need)
                        if held >= need:
                            if state == NEED_DIGIT:
                                digits.append(label)
                                if len(digits) == PIN_LENGTH:
                                    pin = "".join(digits)
                                    play(SOUND_DONE)
                                    draw_ui(frame, len(digits), "PIN captured", 1.0, "")
                                    cv2.imshow("PIN entry", frame)
                                    cv2.waitKey(800)
                                    break
                                play(SOUND_DIGIT)
                                state = NEED_SEP
                            else:
                                play(SOUND_SEP)
                                state = NEED_DIGIT
                            cand_label, cand_start = None, None
                            progress = 0.0
                    else:
                        cand_label, cand_start = None, None

                    if state == NEED_SEP:
                        status = "Close your hand"
                    else:
                        status = "Hold still..." if progress > 0 else "Show digit"

                    if debug:
                        debug_lines = [
                            f"DEBUG (shows digits!)  raw: {label}  state: {state}",
                            f"speed: {speed:.2f} (still < {MOTION_MAX_PER_SEC})  r2d: {F['r2d']:.2f}",
                            "straight I:{index:.2f} M:{middle:.2f} R:{ring:.2f} P:{pinky:.2f}".format(**F["s"]),
                            "touch    I:{index:.2f} M:{middle:.2f} R:{ring:.2f} P:{pinky:.2f}".format(**F["touch"]),
                        ]
                else:
                    prev_P, prev_t = None, None
                    cand_label, cand_start = None, None
                    gone = now - last_hand_t
                    if digits and gone >= RESTART_SEC:
                        digits.clear()
                        state = NEED_DIGIT
                        play(SOUND_RESTART)
                        message, message_until = "Restarted", now + 1.5
                    if digits:
                        status = f"No hand - restart in {max(0.0, RESTART_SEC - gone):.1f}s"
                    else:
                        status = "Show your hand"

                if now > message_until:
                    message = ""
                draw_ui(frame, len(digits), status, progress, message)
                for j, t in enumerate(debug_lines):
                    cv2.putText(frame, t, (20, 130 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

                cv2.imshow("PIN entry", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):          # q or Esc = cancel
                    pin = None
                    break
                if key == ord("d"):
                    debug = not debug
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return pin