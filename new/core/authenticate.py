"""
core/authenticate.py
--------------------
Two-factor authentication: palm vein (something you are) + PIN (something you know).

    enroll   register a user: palm template from several images + a PIN
    verify   check a live palm capture and a PIN against an enrolled user
    list     show enrolled users
    delete   remove a user

Examples (run from anywhere):
    python new/core/authenticate.py enroll --user alice \
        --palm-images a1.png a2.png a3.png --pin-source gesture
    python new/core/authenticate.py verify --user alice \
        --palm-images live1.png live2.png --pin-source gesture --verbose
    python new/core/authenticate.py list

Palm images are the same 224x224 grayscale images the dataset uses. For raw
camera captures add --raw and the same crop + CLAHE + resize used in data_prep
is applied first.

How the decision is made
------------------------
Access is granted only if BOTH the palm similarity is >= the threshold AND the
PIN matches. The PIN is always asked for, even when the palm already failed, and
the default message does not say which factor failed (use --verbose for tests).
After MAX_FAILED failed attempts the user is locked for LOCKOUT_SEC seconds.

The palm threshold is never guessed. It comes from cv_results/threshold.json,
written by cross_validate.py, where each entry lists the false-accept and
false-reject rates measured out of sample. Pick one with --target-far
(default 0.001), or override with --threshold.

Security notes (read these before calling it secure)
----------------------------------------------------
* A 6-digit PIN has only 1,000,000 values. It is stored as a salted scrypt hash,
  which hides it from casual reading but cannot stop someone who copies the
  store and brute-forces it offline. The lockout only protects the live prompt.
* Lockout state lives in the same local file, so anyone who can edit it can
  reset it. Fine for a demo, not for production.
* Signing digits with your hand is visible to anyone watching or recording.
* The palm template is biometric data and cannot be changed if it leaks. The
  store is written with owner-only permissions and must never be committed.
"""

import argparse
import csv
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CORE_DIR = Path(__file__).resolve().parent
NEW_DIR = CORE_DIR.parent
GESTURE_DIR = CORE_DIR / "Authentication"   # gesture / PIN-entry code (pin_entry.py, gesture.py)
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from Model import Model
from PalmVeinDataset import get_transforms

STORE_DIR = NEW_DIR / "auth_store"
USERS_FILE = STORE_DIR / "users.json"
AUDIT_FILE = STORE_DIR / "audit.csv"
DEFAULT_WEIGHTS = NEW_DIR / "training_metadata" / "model_weights_48.pth"
THRESHOLD_FILE = NEW_DIR / "cv_results" / "threshold.json"
CROP_COORDS_FILE = NEW_DIR / "configs" / "crop_coords.json"

PIN_LENGTH = 6
MAX_FAILED = 3
LOCKOUT_SEC = 300
MIN_ENROLL_IMAGES = 3
DEFAULT_TARGET_FAR = 0.001
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}

EXIT_OK, EXIT_DENIED, EXIT_LOCKED = 0, 1, 2


def die(msg: str, code: int = 1):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(code)


# --------------------------------------------------------------------------- #
# Palm: images -> embedding
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model(weights: Path) -> Model:
    if not weights.exists():
        die(f"weights not found: {weights}\nTrain them first:  python new/core/train.py --48-12-open-set")
    model = Model(pretrained=False)  # no ImageNet download: the checkpoint has every weight
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model  # CPU on purpose: deterministic, and only a few images per call


def preprocess_raw(path: Path) -> Image.Image:
    """Same steps as data_prep: crop with crop_coords.json, CLAHE, resize to 224."""
    try:
        import cv2
    except ImportError:
        die("--raw needs OpenCV (pip install opencv-python)")
    with open(CROP_COORDS_FILE, "r", encoding="utf-8") as f:
        c = json.load(f)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        die(f"could not read image: {path}")
    ih, iw = img.shape
    img = img[c["y"]:min(c["y"] + c["h"], ih), c["x"]:min(c["x"] + c["w"], iw)]
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    return Image.fromarray(img, mode="L")


def load_palm_image(path: str, raw: bool) -> Image.Image:
    p = Path(path)
    if not p.exists():
        die(f"image not found: {p}")
    if raw:
        return preprocess_raw(p)
    with Image.open(p) as im:
        im = im.convert("L")
        im.load()
    if im.size != (224, 224):
        die(f"{p.name} is {im.size[0]}x{im.size[1]}, expected a processed 224x224 image. "
            f"If this is a raw camera capture, add --raw.")
    return im


def embed_images(model: Model, paths, raw: bool) -> np.ndarray:
    """Returns an (N, D) array of L2-normalised embeddings, one row per image."""
    tf = get_transforms(is_train=False)
    batch = torch.stack([tf(load_palm_image(p, raw)) for p in paths])
    with torch.no_grad():
        emb = torch.nn.functional.normalize(model(batch), p=2, dim=1)
    return emb.numpy().astype(np.float64)


def make_template(emb: np.ndarray) -> np.ndarray:
    t = emb.mean(axis=0)
    return t / np.linalg.norm(t)


# --------------------------------------------------------------------------- #
# Palm threshold
# --------------------------------------------------------------------------- #
def resolve_threshold(args, required: bool):
    """Returns (threshold, description) or (None, reason) when not required."""
    if args.threshold is not None:
        return float(args.threshold), f"manual override {args.threshold:.4f} (not calibrated)"
    if not THRESHOLD_FILE.exists():
        if required:
            die(f"no calibrated threshold at {THRESHOLD_FILE}.\n"
                f"Run  python new/core/cross_validate.py  first, or pass --threshold explicitly.")
        return None, "no calibration file"
    with open(THRESHOLD_FILE, "r", encoding="utf-8") as f:
        cal = json.load(f)
    key = "0" if args.target_far == 0 else f"{args.target_far:g}"
    if key not in cal["thresholds"]:
        die(f"target FAR {args.target_far} not in calibration file; available: {sorted(cal['thresholds'])}")
    t = cal["thresholds"][key]
    desc = (f"{t['threshold']:.4f} (target FAR {args.target_far * 100:g}%; measured out of sample: "
            f"FAR {t['oos_far'] * 100:.3f}%, genuine rejected {t['oos_frr'] * 100:.1f}%)")
    return float(t["threshold"]), desc


# --------------------------------------------------------------------------- #
# PIN
# --------------------------------------------------------------------------- #
def read_pin(source: str, prompt: str, camera: int = 0):
    """Returns the PIN string, or None if the user cancelled."""
    if source == "gesture":
        if str(GESTURE_DIR) not in sys.path:
            sys.path.insert(0, str(GESTURE_DIR))
        try:
            from pin_entry import capture_pin
        except Exception as e:  # missing mediapipe/cv2, wrong platform, etc.
            die(f"could not load the gesture PIN module from {GESTURE_DIR}: {e}\n"
                f"Use --pin-source prompt to type the PIN instead.")
        print(prompt)
        return capture_pin(camera_index=camera)
    pin = getpass.getpass(prompt + " ")
    if not (pin.isdigit() and len(pin) == PIN_LENGTH):
        print(f"PIN must be exactly {PIN_LENGTH} digits.")
        return None
    return pin


def hash_pin(pin: str, salt: bytes) -> str:
    return hashlib.scrypt(pin.encode("utf-8"), salt=salt, **SCRYPT).hex()


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
def load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    with open(USERS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_users(users: dict) -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = USERS_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, USERS_FILE)


def audit(user: str, outcome: str, similarity=None, palm_ok=None, pin_ok=None) -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    new = not AUDIT_FILE.exists()
    with open(AUDIT_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "user", "outcome", "palm_similarity", "palm_ok", "pin_ok"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), user, outcome,
                    "" if similarity is None else f"{similarity:.4f}",
                    "" if palm_ok is None else int(palm_ok),
                    "" if pin_ok is None else int(pin_ok)])
    os.chmod(AUDIT_FILE, 0o600)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_enroll(args):
    users = load_users()
    if args.user in users and not args.overwrite:
        die(f"user '{args.user}' already exists (use --overwrite to replace)")
    if len(args.palm_images) < MIN_ENROLL_IMAGES:
        die(f"enroll with at least {MIN_ENROLL_IMAGES} palm images (more is better), got {len(args.palm_images)}")

    weights = Path(args.weights)
    model = load_model(weights)
    emb = embed_images(model, args.palm_images, args.raw)

    # Consistency check: each image should match the template built from the OTHERS.
    thr, thr_desc = resolve_threshold(args, required=False)
    if thr is not None:
        sims = []
        for i in range(len(emb)):
            sims.append(float(emb[i] @ make_template(np.delete(emb, i, axis=0))))
        print(f"Enrollment self-consistency: min {min(sims):.4f}, mean {np.mean(sims):.4f} "
              f"(verification threshold {thr:.4f})")
        if min(sims) < thr and not args.force:
            die("at least one enrollment image does not match the others at the verification "
                "threshold. Re-capture (same hand, flat, same position) or use --force to enroll anyway.")
    else:
        print(f"Skipping self-consistency check ({thr_desc}).")

    pin = read_pin(args.pin_source, f"Enter a {PIN_LENGTH}-digit PIN to enroll:", args.camera)
    if pin is None:
        die("PIN entry cancelled; nothing was saved")
    again = read_pin(args.pin_source, "Enter the same PIN again to confirm:", args.camera)
    if again is None or not hmac.compare_digest(pin, again):
        die("PINs did not match; nothing was saved")

    salt = secrets.token_bytes(16)
    users[args.user] = {
        "template": make_template(emb).tolist(),
        "n_images": len(emb),
        "weights_file": weights.name,
        "weights_sha256": sha256_file(weights),
        "pin_salt": salt.hex(),
        "pin_hash": hash_pin(pin, salt),
        "failed_attempts": 0,
        "locked_until": 0.0,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    save_users(users)
    audit(args.user, "enrolled")
    print(f"Enrolled '{args.user}' from {len(emb)} palm images.")


def cmd_verify(args):
    users = load_users()
    if args.user not in users:
        die(f"unknown user '{args.user}'")
    u = users[args.user]

    now = time.time()
    if u["locked_until"] > now:
        wait = int(u["locked_until"] - now)
        audit(args.user, "locked")
        print(f"ACCESS DENIED: '{args.user}' is locked for another {wait}s after too many failed attempts.")
        sys.exit(EXIT_LOCKED)

    weights = Path(args.weights)
    if sha256_file(weights) != u["weights_sha256"]:
        die(f"'{args.user}' was enrolled with a different model than '{weights.name}' "
            f"(enrolled with a checkpoint named '{u['weights_file']}', but its contents differ). "
            f"A template is only comparable with the exact weights that made it; re-enroll with these weights.")

    thr, thr_desc = resolve_threshold(args, required=True)
    print(f"Palm threshold: {thr_desc}")

    model = load_model(weights)
    live = make_template(embed_images(model, args.palm_images, args.raw))
    similarity = float(live @ np.array(u["template"]))
    palm_ok = similarity >= thr

    # Always ask for the PIN, even if the palm already failed.
    pin = read_pin(args.pin_source, f"Enter your {PIN_LENGTH}-digit PIN:", args.camera)
    pin_ok = False
    if pin is not None:
        pin_ok = hmac.compare_digest(hash_pin(pin, bytes.fromhex(u["pin_salt"])), u["pin_hash"])

    granted = palm_ok and pin_ok
    if granted:
        u["failed_attempts"] = 0
        save_users(users)
        audit(args.user, "granted", similarity, palm_ok, pin_ok)
        print(f"ACCESS GRANTED for '{args.user}'.")
        if args.verbose:
            print(f"  palm similarity {similarity:.4f} >= {thr:.4f}, PIN ok")
        sys.exit(EXIT_OK)

    u["failed_attempts"] += 1
    locked = u["failed_attempts"] >= MAX_FAILED
    if locked:
        u["locked_until"] = time.time() + LOCKOUT_SEC
        u["failed_attempts"] = 0
    save_users(users)
    audit(args.user, "denied+locked" if locked else "denied", similarity, palm_ok, pin_ok)

    print("ACCESS DENIED.")
    if locked:
        print(f"Too many failed attempts: locked for {LOCKOUT_SEC}s.")
    else:
        print(f"{MAX_FAILED - u['failed_attempts']} attempt(s) left before lockout.")
    if args.verbose:  # for testing only: reveals which factor failed
        print(f"  [verbose] palm similarity {similarity:.4f} (need >= {thr:.4f}) -> {'ok' if palm_ok else 'FAIL'}; "
              f"PIN -> {'ok' if pin_ok else 'FAIL'}")
    sys.exit(EXIT_LOCKED if locked else EXIT_DENIED)


def cmd_list(_args):
    users = load_users()
    if not users:
        print("No users enrolled.")
        return
    now = time.time()
    for name, u in sorted(users.items()):
        state = f"LOCKED {int(u['locked_until'] - now)}s" if u["locked_until"] > now else "active"
        print(f"{name:<20} {u['n_images']} palm images  weights={u['weights_file']}  "
              f"created {u['created']}  [{state}]")


def cmd_delete(args):
    users = load_users()
    if args.user not in users:
        die(f"unknown user '{args.user}'")
    if not args.yes:
        if input(f"Delete '{args.user}'? Type the user name to confirm: ").strip() != args.user:
            die("not confirmed; nothing deleted")
    del users[args.user]
    save_users(users)
    audit(args.user, "deleted")
    print(f"Deleted '{args.user}'.")


# --------------------------------------------------------------------------- #
def build_parser():
    ap = argparse.ArgumentParser(description="Palm vein + PIN authentication",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, palm=True):
        if palm:
            p.add_argument("--palm-images", nargs="+", required=True, metavar="IMG")
            p.add_argument("--raw", action="store_true", help="images are raw captures: crop + CLAHE + resize first")
            p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
            p.add_argument("--threshold", type=float, default=None, help="manual palm threshold (overrides calibration)")
            p.add_argument("--target-far", type=float, default=DEFAULT_TARGET_FAR,
                           help="calibrated operating point from cv_results/threshold.json: 0.01, 0.001 or 0")
            p.add_argument("--pin-source", choices=["gesture", "prompt"], default="gesture")
            p.add_argument("--camera", type=int, default=0,
                           help="camera index for gesture PIN entry (0 = laptop camera; try 1 or 2 for an external one)")

    e = sub.add_parser("enroll", help="register a user")
    e.add_argument("--user", required=True)
    common(e)
    e.add_argument("--overwrite", action="store_true")
    e.add_argument("--force", action="store_true", help="enroll even if the images are inconsistent")
    e.set_defaults(func=cmd_enroll)

    v = sub.add_parser("verify", help="check palm + PIN")
    v.add_argument("--user", required=True)
    common(v)
    v.add_argument("--verbose", action="store_true", help="show which factor failed (testing only)")
    v.set_defaults(func=cmd_verify)

    sub.add_parser("list", help="list users").set_defaults(func=cmd_list)

    d = sub.add_parser("delete", help="remove a user")
    d.add_argument("--user", required=True)
    d.add_argument("--yes", action="store_true")
    d.set_defaults(func=cmd_delete)
    return ap


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
