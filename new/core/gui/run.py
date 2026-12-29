"""
gui/run.py
----------
Start the palm-vein + gesture-PIN demo GUI.

    python new/core/gui/run.py                  # laptop camera (index 0), opens your browser
    python new/core/gui/run.py --camera 1       # another camera
    python new/core/gui/run.py --pin-backend window    # use the original PIN window instead of the embedded camera
    python new/core/gui/run.py --no-browser     # just print the address

Then use the page at http://127.0.0.1:8765 . Press Ctrl+C here to stop.
"""

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE_DIR = HERE.parent
NEW_DIR = CORE_DIR.parent
for p in (str(HERE), str(CORE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser(description="Palm vein + gesture PIN demo GUI")
    ap.add_argument("--camera", type=int, default=0, help="camera index for the gesture PIN (0 = default camera)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="leave as 127.0.0.1: the page can enrol accounts")
    ap.add_argument("--pin-backend", choices=["embedded", "window"], default="embedded")
    ap.add_argument("--weights", default=str(NEW_DIR / "training_metadata" / "model_weights_48.pth"))
    ap.add_argument("--calibration", default=None,
                    help="threshold.json from cross_validate.py (default: new/cv_results_final if it exists, "
                         "else new/cv_results)")
    ap.add_argument("--data-dir", default=str(NEW_DIR / "data" / "processed"))
    ap.add_argument("--store-dir", default=str(NEW_DIR / "auth_store" / "gui"),
                    help="where GUI accounts are kept (inside the git-ignored auth_store)")
    ap.add_argument("--all-subjects", action="store_true",
                    help="allow people the model was trained on (scores will look better than they should)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if args.calibration is None:
        final = NEW_DIR / "cv_results_final" / "threshold.json"
        args.calibration = str(final if final.exists() else NEW_DIR / "cv_results" / "threshold.json")

    import pin_stream
    from engine import Engine, DemoError
    from server import serve

    pin = (pin_stream.PinCapture if args.pin_backend == "embedded" else pin_stream.WindowPinCapture)(args.camera)
    try:
        engine = Engine(Path(args.weights), Path(args.calibration), Path(args.data_dir),
                        Path(args.store_dir), pin, all_subjects=args.all_subjects)
    except DemoError as e:
        sys.exit(f"Error: {e}")

    srv = serve(engine, pin, args.host, args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Demo GUI running at {url}   (camera {args.camera}, PIN backend: {args.pin_backend})")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        pin.cancel()
        srv.server_close()


if __name__ == "__main__":
    main()
