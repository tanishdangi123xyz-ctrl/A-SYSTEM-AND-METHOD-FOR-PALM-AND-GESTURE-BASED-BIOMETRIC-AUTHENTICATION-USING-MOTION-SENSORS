"""
Try the gesture PIN entry with your own hand and see how often it gets it right.

    python new/core/Authentication/test_pin.py                 # 5 trials, laptop camera
    python new/core/Authentication/test_pin.py --trials 10 --camera 1
    python new/core/Authentication/test_pin.py --debug         # show the recognizer's live readout

Each trial prints a random PIN. Sign it with your hand (digit, closed fist,
digit, ...). The script compares what the camera read against what was asked
and keeps score. Press q or Esc in the camera window to skip/stop.
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pin_entry import capture_pin, PIN_LENGTH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--camera", type=int, default=0, help="0 = laptop camera")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    rng = random.SystemRandom()
    results = []
    for t in range(1, args.trials + 1):
        target = "".join(rng.choice("0123456789") for _ in range(PIN_LENGTH))
        input(f"\nTrial {t}/{args.trials}: sign  {' '.join(target)}   (press Enter, then show your hand)")
        t0 = time.time()
        got = capture_pin(camera_index=args.camera, show_debug=args.debug)
        secs = time.time() - t0
        if got is None:
            print("  cancelled")
            break
        ok = got == target
        wrong = [i + 1 for i, (a, b) in enumerate(zip(target, got)) if a != b]
        print(f"  asked {target}  read {got}  {'OK' if ok else 'WRONG at position(s) ' + str(wrong)}  ({secs:.1f}s)")
        results.append((ok, secs, target, got))

    if results:
        n_ok = sum(r[0] for r in results)
        digits = sum(sum(a == b for a, b in zip(r[2], r[3])) for r in results)
        print(f"\n{n_ok}/{len(results)} PINs fully correct; "
              f"{digits}/{len(results) * PIN_LENGTH} digits correct; "
              f"average {sum(r[1] for r in results) / len(results):.1f}s per PIN")


if __name__ == "__main__":
    main()
