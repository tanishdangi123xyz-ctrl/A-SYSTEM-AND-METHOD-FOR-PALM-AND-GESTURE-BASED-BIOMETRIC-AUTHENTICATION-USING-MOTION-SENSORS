import os, time, collections, urllib.request
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")   # must be set before mediapipe is imported
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- model ----------------
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def make_landmarker_options():
    return vision.HandLandmarkerOptions(
        # CPU delegate: the default Mac path tries a Metal GPU service and crashes ("Service is unavailable")
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH,
                                           delegate=mp_python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

# ---------------- recognition thresholds (single source of truth) ----------------
STRAIGHT_MIN = {"index": 0.88, "middle": 0.88, "ring": 0.86, "pinky": 0.82}  # strict, used for 1-5
LOOSE_STRAIGHT = 0.78         # 6-9: other three "mostly straight"; SEP: all four below this = bent
THUMB_OUT_MIN = 1.15          # thumb_spread above this = thumb out (3, 5)
TOUCH_MAX = 0.40              # 6-9: closest fingertip to thumb tip / palm size
TOUCH_MARGIN = 1.8            # 6-9: second-closest must be this many times farther than closest
SIDEWAYS_MAX_R2D = 0.45       # 0: on-screen palm width / length below this = sideways
ZERO_INDEX_TOUCH_MAX = 0.45   # 0: thumb tip to index tip / palm size
ZERO_MIDDLE_TOUCH_MAX = 0.65  # 0: thumb tip to middle tip / palm size (rules out 9)
FIST_MAX = 0.45               # 0: index straightness above this (curved O, not a fist)
SMOOTH_N, SMOOTH_K = 7, 5     # viewer display smoothing only

FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
TOUCH_DIGIT = {"pinky": "6", "ring": "7", "middle": "8", "index": "9"}
PATTERN_DIGIT = {  # (thumb_out, index, middle, ring, pinky) -> digit
    (False, True,  False, False, False): "1",
    (False, True,  True,  False, False): "2",
    (True,  True,  True,  False, False): "3",
    (False, True,  True,  True,  True):  "4",
    (True,  True,  True,  True,  True):  "5",
}
HAND_CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
                    (13,17),(17,18),(18,19),(19,20),(0,17)]

# ---------------- geometry (distances and ratios only, so either hand works) ----------------
def dist(A, i, j):
    return float(np.linalg.norm(A[i] - A[j]))

def straightness(W, mcp, pip, dip, tip):
    chain = dist(W, mcp, pip) + dist(W, pip, dip) + dist(W, dip, tip)
    return dist(W, mcp, tip) / (chain + 1e-9)

def extract_features(W, P):
    """W: (21,3) world landmarks in metres. P: (21,2) landmarks in pixels."""
    palm = dist(W, 0, 9) + 1e-9
    s = {f: straightness(W, *idx) for f, idx in FINGERS.items()}
    thumb_spread = dist(W, 4, 17) / (dist(W, 5, 17) + 1e-9)
    touch = {f: dist(W, 4, FINGERS[f][3]) / palm for f in FINGERS}
    ranked = sorted(touch, key=touch.get)
    f1, f2 = ranked[0], ranked[1]
    r2d = dist(P, 5, 17) / (dist(P, 0, 9) + 1e-9)   # on-screen width/length, no depth used
    return {
        "s": s,
        "straight": {f: s[f] > STRAIGHT_MIN[f] for f in s},
        "thumb_spread": thumb_spread,
        "thumb_out": thumb_spread > THUMB_OUT_MIN,
        "touch": touch,
        "closest": f1,
        "margin": touch[f2] / (touch[f1] + 1e-9),
        "r2d": r2d,
        "zero_checks": {
            "side":    r2d < SIDEWAYS_MAX_R2D,
            "idx":     touch["index"] < ZERO_INDEX_TOUCH_MAX,
            "mid":     touch["middle"] < ZERO_MIDDLE_TOUCH_MAX,
            "notfist": s["index"] > FIST_MAX,
        },
    }

def classify_digit(F):
    """Returns '0'-'9', 'SEP' (closed hand facing camera), or '?'."""
    s, touch, st = F["s"], F["touch"], F["straight"]

    # 0 first: sideways O (so a loose O is not taken by 9)
    if all(F["zero_checks"].values()):
        return "0"

    # 6-9: thumb clearly touching one fingertip, other three mostly straight
    f1 = F["closest"]
    others = [g for g in FINGERS if g != f1]
    if (touch[f1] < TOUCH_MAX and F["margin"] > TOUCH_MARGIN
            and all(s[g] > LOOSE_STRAIGHT for g in others)):
        return TOUCH_DIGIT[f1]

    # SEP: palm facing camera (not sideways) and all four fingers bent
    if F["r2d"] >= SIDEWAYS_MAX_R2D and all(s[f] < LOOSE_STRAIGHT for f in FINGERS):
        return "SEP"

    # 1-5: strict finger pattern lookup
    pattern = (F["thumb_out"], st["index"], st["middle"], st["ring"], st["pinky"])
    return PATTERN_DIGIT.get(pattern, "?")

# ---------------- drawing / debug helpers ----------------
def draw_skeleton(frame, pts):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)

def zero_check_text(F):
    return "0-checks: " + "  ".join(f"{k}:{'Y' if v else 'N'}" for k, v in F["zero_checks"].items())

def print_snapshot(raw, F):
    print("\n--- snapshot ---")
    print(f"predicted: {raw}")
    print("straightness: " + "  ".join(f"{f}={F['s'][f]:.3f}" for f in FINGERS))
    print("touch:        " + "  ".join(f"{f}={F['touch'][f]:.3f}" for f in FINGERS))
    print(f"closest: {F['closest']}  margin: {F['margin']:.2f}  "
          f"thumb_spread: {F['thumb_spread']:.3f}  r2d: {F['r2d']:.3f}")
    print(zero_check_text(F))

def smoothed(history, label):
    history.append(label)
    top, votes = collections.Counter(history).most_common(1)[0]
    return top if votes >= SMOOTH_K else "..."

# ---------------- standalone recognizer viewer (only runs with: python gesture.py) ----------------
def run_recognizer(camera_index=0):
    ensure_model()
    history = collections.deque(maxlen=SMOOTH_N)
    cap = cv2.VideoCapture(camera_index)
    last_ts = -1
    F, raw = None, None
    try:
        with vision.HandLandmarker.create_from_options(make_landmarker_options()) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                ts = int(time.monotonic() * 1000)
                if ts <= last_ts:
                    ts = last_ts + 1
                last_ts = ts

                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

                if result.hand_landmarks:
                    lms = result.hand_landmarks[0]
                    W = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]])
                    P = np.array([[p.x * w, p.y * h] for p in lms])
                    draw_skeleton(frame, [(int(x), int(y)) for x, y in P])

                    F = extract_features(W, P)
                    raw = classify_digit(F)
                    stable = smoothed(history, raw)

                    cv2.putText(frame, stable, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 255, 255), 6, cv2.LINE_AA)
                    debug = [
                        f"raw: {raw}   (s = snapshot, q = quit)",
                        "straight  I:{index:.2f} M:{middle:.2f} R:{ring:.2f} P:{pinky:.2f}".format(**F["s"]),
                        "touch     I:{index:.2f} M:{middle:.2f} R:{ring:.2f} P:{pinky:.2f}".format(**F["touch"]),
                        f"closest: {F['closest']}  margin: {F['margin']:.2f}  thumb_spread: {F['thumb_spread']:.2f}",
                        f"r2d: {F['r2d']:.2f} (sideways < {SIDEWAYS_MAX_R2D})",
                        zero_check_text(F),
                    ]
                    for j, t in enumerate(debug):
                        cv2.putText(frame, t, (20, 130 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
                else:
                    F, raw = None, None
                    history.clear()
                    cv2.putText(frame, "no hand", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2, cv2.LINE_AA)

                cv2.imshow("ASL digit recognizer", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and F is not None:
                    print_snapshot(raw, F)
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognizer()