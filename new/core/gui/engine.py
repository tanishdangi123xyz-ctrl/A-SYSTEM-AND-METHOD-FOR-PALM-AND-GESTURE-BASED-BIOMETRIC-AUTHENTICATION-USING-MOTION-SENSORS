"""
gui/engine.py
-------------
The logic behind the demo GUI. No web code here (see server.py).

It reuses the real pipeline from core/authenticate.py, not a copy of it:
    * the same trained model, embeddings, template and cosine score
    * the same salted-scrypt PIN hash and constant-time comparison
    * the same calibrated thresholds (cv_results/threshold.json)
    * the same failed-attempt counter, lockout and audit log
GUI accounts live in their own folder (new/auth_store/gui/) so they never mix
with accounts made on the command line.

What is simulated: the palm "sensor". Instead of a live capture, the backend
picks stored 224x224 sample images and hands them to the model. Everything after
that (embedding, similarity, threshold, decision) is computed for real.
"""

import csv
import hmac
import json
import random
import re
import secrets
import sys
import threading
import time
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

CORE_DIR = Path(__file__).resolve().parents[1]
NEW_DIR = CORE_DIR.parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import authenticate as A  # noqa: E402  (the real pipeline)
from Model import Model  # noqa: E402
from PalmVeinDataset import PalmVeinDataset  # noqa: E402

LEVELS = [  # calibration keys, from the loosest to the strictest operating point
    ("0.01", "Standard", "1% false accepts"),
    ("0.001", "High", "0.1% false accepts"),
    ("0", "Strict", "no false accept seen"),
]
DEMO_PERSON = "subject002"   # the stored palm the demo always presents
DEMO_NAME = "Test1"         # the account name shown in the GUI
STARTING_BALANCE = Decimal("30000.00")   # demo account balance before any withdrawal
NAME_RE = re.compile(r"^[A-Za-z0-9 _.-]{1,32}$")
DEMO_ENROLL_IDX = (0, 2, 4)   # which of the 5 stored samples enroll Test1 (the rest, 1 and 3, are presented at login)
ENROLL_IMAGES = 3   # first 3 samples of a person are used to enroll; the rest are "live" probes
PROBE_IMAGES = 2    # a scan = 2 frames, averaged (same as passing 2 images to authenticate.py verify)


class DemoError(Exception):
    """A problem to show to the user (not a crash)."""


class Engine:
    def __init__(self, weights: Path, calibration: Path, data_dir: Path, store_dir: Path,
                 pin, all_subjects: bool = False):
        self.lock = threading.RLock()
        self.pin = pin
        self.data_dir = Path(data_dir)
        self.weights = Path(weights)
        self.calibration_path = Path(calibration)

        # Point authenticate.py's store at the GUI's own folder.
        store_dir = Path(store_dir)
        A.STORE_DIR = store_dir
        A.USERS_FILE = store_dir / "users.json"
        A.AUDIT_FILE = store_dir / "audit.csv"

        if not self.weights.exists():
            raise DemoError(f"weights not found: {self.weights}")
        if not self.calibration_path.exists():
            raise DemoError(f"calibration file not found: {self.calibration_path}\n"
                            f"Run  python new/core/cross_validate.py  first.")
        if not self.data_dir.is_dir():
            raise DemoError(f"sample images not found: {self.data_dir}")

        self.model = A.load_model(self.weights)
        self.weights_sha = A.sha256_file(self.weights)

        with open(self.calibration_path, "r", encoding="utf-8") as f:
            self.cal = json.load(f)
        self.levels = []
        for key, name, desc in LEVELS:
            t = self.cal["thresholds"].get(key)
            if t:
                self.levels.append({
                    "key": key, "name": name, "desc": desc, "threshold": float(t["threshold"]),
                    "oos_far": t["oos_far"], "genuine_accept": 1 - t["oos_frr"],
                    "false_accepts": t["false_accepts"], "impostor_pairs": t["impostor_pairs"],
                })
        if not self.levels:
            raise DemoError("calibration file has none of the expected operating points")
        self.level_key = "0.01" if any(l["key"] == "0.01" for l in self.levels) else self.levels[0]["key"]  # Standard

        self.pool = [p for p in self._load_pool(True) if p["name"] == DEMO_PERSON]
        if not self.pool:
            raise DemoError(f"sample images for {DEMO_PERSON} not found in {self.data_dir}")

        self.rng = random.SystemRandom()
        self.reset_session()

    # ------------------------------------------------------------------ setup #
    def _load_pool(self, all_subjects: bool):
        """People the demo can use. By default only people the model never saw in training."""
        present = sorted(d.name for d in self.data_dir.iterdir() if d.is_dir())
        unseen = []
        splits = NEW_DIR / "configs" / "splits.json"
        if splits.exists():
            with open(splits, "r", encoding="utf-8") as f:
                s = json.load(f)
            key = "split_55_5" if "55" in self.weights.name else "split_48_12"
            unseen = [x for x in s.get(key, {}).get("test_subjects", []) if x in present]
        if all_subjects or not unseen:
            return [{"name": n, "unseen": n in unseen} for n in present]
        return [{"name": n, "unseen": True} for n in unseen]

    def _pool_stats(self):
        """Score every sample of the demo people once (single-image pairs). Gives each person a consistency
        number and shows, per security level, how this exact model behaves on these people."""
        files, labels = [], []
        for i, p in enumerate(self.pool):
            for f in sorted((self.data_dir / p["name"]).glob("*.png")):
                files.append(f)
                labels.append(i)
        try:
            emb = self._embed(files)
        except DemoError:
            return
        lab = np.array(labels)
        sim = emb @ emb.T
        iu, ju = np.triu_indices(len(lab), k=1)
        same = lab[iu] == lab[ju]
        vals = sim[iu, ju]
        gen, imp = vals[same], vals[~same]
        for i, p in enumerate(self.pool):
            m = (lab[iu] == i) & same
            p["consistency"] = float(vals[m].mean()) if m.any() else None
        for l in self.levels:
            l["pool_gen_accept"] = float((gen >= l["threshold"]).mean())
            l["pool_imp_accept"] = float((imp >= l["threshold"]).mean())
        self.pool_info = {"people": len(self.pool), "genuine_pairs": int(len(gen)), "impostor_pairs": int(len(imp)),
                          "impostor_max": float(imp.max()) if len(imp) else None,
                          "genuine_median": float(np.median(gen)) if len(gen) else None}

    def reset_session(self):
        with self.lock:
            self.palm = None          # result of the palm step
            self.decision = None      # final result
            self.enroll = {"stage": "idle", "message": ""}
            self._pending = None
            self._pin1 = None
            self.pin_purpose = None
            self.pin_note = ""        # info/error shown under the camera
            self._probe_files = []
            self._enroll_files = []
            self._seq = 0

    # --------------------------------------------------------------- helpers #
    def _images(self, subject: str):
        if subject not in {p["name"] for p in self.pool}:
            raise DemoError(f"unknown person '{subject}'")
        files = sorted((self.data_dir / subject).glob("*.png"))
        if len(files) < ENROLL_IMAGES + 1:
            raise DemoError(f"{subject} has too few sample images")
        return files

    def _embed(self, files):
        try:
            return A.embed_images(self.model, [str(f) for f in files], raw=False)
        except SystemExit as e:   # authenticate.die() exits; turn that into a message
            raise DemoError("could not read the sample images") from e

    def _level(self):
        return next(l for l in self.levels if l["key"] == self.level_key)

    def _users(self):
        return {k: v for k, v in A.load_users().items() if "subject" in v}

    def _require_user(self, name):
        users = self._users()
        if name not in users:
            raise DemoError("pick an enrolled account first (use the Enroll tab)")
        return users, users[name]

    # ------------------------------------------------------------------ level #
    def set_level(self, key: str):
        with self.lock:
            if key not in {l["key"] for l in self.levels}:
                raise DemoError("unknown security level")
            if self.pin.active:
                raise DemoError("finish or cancel the PIN entry first")
            self.level_key = key
            self.palm = None
            self.decision = None

    # ------------------------------------------------------------------- palm #
    @staticmethod
    def _parse_amount(raw):
        """A withdrawal amount: positive, at most 2 decimals. Returns a string like '1500.00'."""
        try:
            d = Decimal(str(raw).replace(",", "").strip())
        except (InvalidOperation, ValueError):
            raise DemoError("enter a valid amount, for example 1500 or 1500.50")
        if not d.is_finite() or d <= 0:
            raise DemoError("the amount must be greater than 0")
        if d != d.quantize(Decimal("0.01")):
            raise DemoError("use at most 2 decimal places")
        return str(d.quantize(Decimal("0.01")))

    def palm_scan(self, user: str = DEMO_NAME, presenter: str = DEMO_PERSON, amount=None):
        """The backend 'sensor': picks stored samples of `presenter`, runs the real model, scores them."""
        user, presenter = DEMO_NAME, DEMO_PERSON   # fixed for the demo
        amount = None if amount in (None, "") else self._parse_amount(amount)   # fixed now, before authentication starts
        if amount is not None:
            bal = self.balance()
            if Decimal(amount) > bal:
                raise DemoError(f"Insufficient balance. You can withdraw up to \u20b9{bal:,.2f}.")
        with self.lock:
            if self.pin.active:
                raise DemoError("PIN entry is running")
            users, u = self._require_user(user)
            self._check_lock(u)
            if self.weights_sha != u["weights_sha256"]:
                raise DemoError("this account was enrolled with different model weights; re-enroll it")

            files = self._images(presenter)
            if presenter == u["subject"]:
                held_out = [f for f in files if f.name not in u["enrolled_files"]]
                probes = held_out[:PROBE_IMAGES]
            else:
                probes = self.rng.sample(files, PROBE_IMAGES)
            if len(probes) < PROBE_IMAGES:
                raise DemoError("not enough unused sample images for this person")

            live = A.make_template(self._embed(probes))
            sim = float(live @ np.array(u["template"]))
            lvl = self._level()
            self._seq += 1
            self._probe_files = probes
            self.palm = {
                "id": self._seq, "user": user, "presenter": presenter,
                "same_person": presenter == u["subject"],
                "files": [f.name for f in probes],
                "similarity": sim, "threshold": lvl["threshold"], "level": lvl["key"],
                "ok": sim >= lvl["threshold"], "amount": amount,
            }
            self.decision = None
            self.pin_note = ""

    def probe_image(self, i: int) -> bytes:
        with self.lock:
            if not (0 <= i < len(self._probe_files)):
                raise DemoError("no such image")
            return self._probe_files[i].read_bytes()

    # ----------------------------------------------------------------- enroll #
    def enroll_prepare(self, subject: str = DEMO_PERSON, name: str = DEMO_NAME):
        subject, name = DEMO_PERSON, DEMO_NAME   # fixed for the demo
        with self.lock:
            if self.pin.active:
                raise DemoError("PIN entry is running")
            name = (name or "").strip()
            if not NAME_RE.match(name):
                raise DemoError("account name: 1-32 letters, digits, space, _ . -")
            allf = self._images(subject)
            files = [allf[i] for i in DEMO_ENROLL_IDX]   # fixed enrollment images; the other samples are the live probes
            emb = self._embed(files)
            template = A.make_template(emb)
            sims = [float(emb[i] @ A.make_template(np.delete(emb, i, axis=0))) for i in range(len(emb))]
            thr = self._level()["threshold"]
            self._seq += 1
            self._enroll_files = files
            self._pending = {"name": name, "subject": subject, "template": template, "files": files}
            self._pin1 = None
            self.enroll = {
                "stage": "ready", "id": self._seq, "name": name, "subject": subject,
                "files": [f.name for f in files],
                "consistency_min": min(sims), "consistency_mean": float(np.mean(sims)),
                "consistent": min(sims) >= thr,
                "message": "Palm enrolled. Now choose a 6-digit PIN with your hand.",
            }
            self.pin_note = ""

    def enroll_image(self, i: int) -> bytes:
        with self.lock:
            if not (0 <= i < len(self._enroll_files)):
                raise DemoError("no such image")
            return self._enroll_files[i].read_bytes()

    # -------------------------------------------------------------------- PIN #
    def _check_lock(self, u):
        left = u["locked_until"] - time.time()
        if left > 0:
            raise DemoError(f"account is locked for another {int(left)}s after too many failed attempts")

    def start_pin(self, purpose: str):
        with self.lock:
            if self.pin.active:
                raise DemoError("PIN entry is already running")
            if purpose == "verify":
                if not self.palm:
                    raise DemoError("send the palm scan first")
                if self.decision:
                    raise DemoError("press 'New attempt' to start again")
                _, u = self._require_user(self.palm["user"])
                self._check_lock(u)
            elif purpose == "enroll1":
                if self.enroll.get("stage") not in ("ready",):
                    raise DemoError("enroll the palm first")
            elif purpose == "enroll2":
                if self.enroll.get("stage") != "need_confirm":
                    raise DemoError("enter the PIN once first")
            else:
                raise DemoError("unknown purpose")
            self.pin_purpose = purpose
            self.pin_note = ""
            self.pin.start(lambda pin, err: self._pin_done(purpose, pin, err))

    def cancel_pin(self):
        self.pin.cancel()

    def _pin_done(self, purpose, pin, err):
        with self.lock:
            self.pin_purpose = None
            if err:
                self.pin_note = f"Camera problem: {err}"
                return
            if pin is None:
                self.pin_note = "PIN entry cancelled."
                return
            try:
                if purpose == "verify":
                    self._decide(pin)
                elif purpose == "enroll1":
                    self._pin1 = pin
                    self.enroll["stage"] = "need_confirm"
                    self.enroll["message"] = "PIN captured. Enter the same PIN again to confirm."
                elif purpose == "enroll2":
                    self._finish_enroll(pin)
            finally:
                pin = None

    def _finish_enroll(self, pin2):
        pin1, self._pin1 = self._pin1, None
        if pin1 is None or not hmac.compare_digest(pin1, pin2):
            self.enroll["stage"] = "ready"
            self.enroll["message"] = "The two PINs did not match. Nothing was saved. Try again."
            return
        p = self._pending
        users = A.load_users()
        salt = secrets.token_bytes(16)
        users[p["name"]] = {
            "template": p["template"].tolist(), "n_images": len(p["files"]),
            "weights_file": self.weights.name, "weights_sha256": self.weights_sha,
            "pin_salt": salt.hex(), "pin_hash": A.hash_pin(pin2, salt),
            "failed_attempts": 0, "locked_until": 0.0,
            "created": datetime.now().isoformat(timespec="seconds"),
            "subject": p["subject"], "enrolled_files": [f.name for f in p["files"]], "source": "gui",
        }
        A.save_users(users)
        A.audit(p["name"], "enrolled")
        self.enroll["stage"] = "done"
        self.enroll["message"] = f"Account '{p['name']}' is enrolled. Switch to Verify to try it."

    # --------------------------------------------------------------- decision #
    def _decide(self, pin):
        palm = self.palm
        users = A.load_users()
        u = users[palm["user"]]
        pin_ok = hmac.compare_digest(A.hash_pin(pin, bytes.fromhex(u["pin_salt"])), u["pin_hash"])
        palm_ok = palm["ok"]
        granted = palm_ok and pin_ok
        if granted and palm.get("amount") and Decimal(palm["amount"]) > self.balance():
            granted = False   # never overdraw, even if the balance changed since the amount was locked in
        locked = False
        if granted:
            u["failed_attempts"] = 0
            outcome = "granted"
        else:
            u["failed_attempts"] += 1
            locked = u["failed_attempts"] >= A.MAX_FAILED
            if locked:
                u["locked_until"] = time.time() + A.LOCKOUT_SEC
                u["failed_attempts"] = 0
            outcome = "denied+locked" if locked else "denied"
        A.save_users(users)
        A.audit(palm["user"], outcome, palm["similarity"], palm_ok, pin_ok)
        self.decision = {
            "granted": granted, "palm_ok": palm_ok, "pin_ok": pin_ok,
            "similarity": palm["similarity"], "threshold": palm["threshold"],
            "locked": locked, "lock_seconds": A.LOCKOUT_SEC if locked else 0,
            "attempts_left": 0 if locked else max(0, A.MAX_FAILED - u["failed_attempts"]),
            "user": palm["user"], "amount": palm.get("amount"),
        }
        if palm.get("amount"):
            self._log_txn(palm["user"], palm["amount"], "approved" if granted else ("declined+locked" if locked else "declined"))

    def balance(self) -> Decimal:
        """Starting balance minus every approved withdrawal (the transaction log is the single source of truth)."""
        total = STARTING_BALANCE
        path = A.STORE_DIR / "transactions.csv"
        if path.exists():
            with open(path, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["outcome"] == "approved":
                        total -= Decimal(r["amount"])
        return total

    def _log_txn(self, user, amount, outcome):
        path = A.STORE_DIR / "transactions.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "user", "amount", "outcome"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), user, amount, outcome])

    def txns(self, n=6):
        path = A.STORE_DIR / "transactions.csv"
        if not path.exists():
            return []
        with open(path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return [{"time": r["time"][11:19], "user": r["user"], "amount": r["amount"], "outcome": r["outcome"]}
                for r in rows[-n:][::-1]]

    def new_attempt(self):
        with self.lock:
            if self.pin.active:
                raise DemoError("PIN entry is running")
            self.palm = None
            self.decision = None
            self.pin_note = ""

    def clear_lock(self, user: str):
        with self.lock:
            users = A.load_users()
            if user not in users:
                raise DemoError("unknown account")
            users[user]["failed_attempts"] = 0
            users[user]["locked_until"] = 0.0
            A.save_users(users)
            A.audit(user, "lock_cleared")

    def delete_user(self, user: str):
        with self.lock:
            users = A.load_users()
            if user not in users:
                raise DemoError("unknown account")
            del users[user]
            A.save_users(users)
            A.audit(user, "deleted")
            self.palm = self.decision = None

    # ------------------------------------------------------------------ state #
    def events(self, n=8):
        if not A.AUDIT_FILE.exists():
            return []
        with open(A.AUDIT_FILE, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        out = []
        for r in rows[-n:][::-1]:
            out.append({"time": r["time"][11:19], "user": r["user"], "outcome": r["outcome"],
                        "similarity": r["palm_similarity"],
                        "palm_ok": r["palm_ok"], "pin_ok": r["pin_ok"]})
        return out

    def state(self):
        with self.lock:
            now = time.time()
            users = [{"name": k, "subject": v["subject"], "n_images": v["n_images"],
                      "locked_for": max(0, int(v["locked_until"] - now)),
                      "failed": v["failed_attempts"]}
                     for k, v in sorted(self._users().items())]
            return {
                "config": {
                    "weights": self.weights.name, "weights_sha": self.weights_sha[:12],
                    "calibration": self.calibration_path.name,
                    "calibration_config": self.cal.get("config", {}),
                    "pin_length": A.PIN_LENGTH, "max_failed": A.MAX_FAILED, "lockout_sec": A.LOCKOUT_SEC,
                    "enroll_images": ENROLL_IMAGES, "probe_images": PROBE_IMAGES,
                    "pin_backend": getattr(self.pin, "backend", ""),
                    "pool_info": getattr(self, "pool_info", None),
                },
                "levels": self.levels, "level": self.level_key,
                "pool": self.pool, "users": users, "demo": {"name": DEMO_NAME, "subject": DEMO_PERSON},
                "palm": self.palm, "decision": self.decision, "enroll": self.enroll,
                "pin": {**self.pin.snapshot(), "purpose": self.pin_purpose, "note": self.pin_note},
                "events": self.events(), "txns": self.txns(), "balance": str(self.balance()),
            }
