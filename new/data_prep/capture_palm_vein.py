"""
data_prep/capture_palm_vein.py
------------------------------
Captures raw palm vein images from an Intel RealSense NIR camera (e.g. D435)
under fixed illumination settings and saves them with a manifest.

Controls:
  SPACE     : Capture palm sample
  D         : Discard / delete the last captured sample
  Q / ESC   : Exit capture session
"""

import sys
import csv
import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None


# --- Default Hardware Configurations (NIR Palm Vein Capture) ---
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 800
DEFAULT_FPS = 30
DEFAULT_EXPOSURE = 7500   # Microseconds
DEFAULT_GAIN = 19
EMITTER_ENABLED = False   # Emitter OFF to avoid dot projector interference


def parse_args():
    parser = argparse.ArgumentParser(description="RealSense NIR Palm Vein Capture")
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Subject identifier (e.g. subject001). Prompted if not provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory where raw dataset will be saved. Default: ../data/raw",
    )
    return parser.parse_args()


def setup_realsense_pipeline():
    """Initializes and configures the RealSense NIR camera stream."""
    if rs is None:
        raise RuntimeError("pyrealsense2 is not installed in the active environment.")

    pipeline = rs.pipeline()
    config = rs.config()

    # Stream 1 = Infrared 1 (Left NIR camera on D435)
    config.enable_stream(
        rs.stream.infrared, 1, DEFAULT_WIDTH, DEFAULT_HEIGHT, rs.format.y8, DEFAULT_FPS
    )

    try:
        profile = pipeline.start(config)
    except RuntimeError as e:
        raise RuntimeError(
            f"Could not connect to RealSense camera. Check USB connection. Details: {e}"
        )

    device = profile.get_device()
    depth_sensor = device.first_depth_sensor()

    # Disable IR dot projector
    if depth_sensor.supports(rs.option.emitter_enabled):
        depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if EMITTER_ENABLED else 0.0)

    # Disable auto exposure and set manual values
    if depth_sensor.supports(rs.option.enable_auto_exposure):
        depth_sensor.set_option(rs.option.enable_auto_exposure, 0.0)

    if depth_sensor.supports(rs.option.exposure):
        depth_sensor.set_option(rs.option.exposure, DEFAULT_EXPOSURE)

    if depth_sensor.supports(rs.option.gain):
        depth_sensor.set_option(rs.option.gain, DEFAULT_GAIN)

    return pipeline


def get_next_sample_index(subject_dir: Path) -> int:
    """Finds next sample index for current subject to prevent overwriting."""
    existing = list(subject_dir.glob("sample_*.png"))
    if not existing:
        return 0
    indices = []
    for f in existing:
        try:
            idx = int(f.stem.replace("sample_", ""))
            indices.append(idx)
        except ValueError:
            continue
    return max(indices) + 1 if indices else 0


def append_manifest_row(csv_path: Path, subject_id: str, filename: str, filepath: str):
    is_new = not csv_path.exists()
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["subject_id", "filename", "filepath", "timestamp"])
        writer.writerow([subject_id, filename, filepath, datetime.now().isoformat()])


def remove_last_manifest_row(csv_path: Path):
    if not csv_path.exists():
        return
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) > 1:
        rows.pop()
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(rows)


def main():
    args = parse_args()
    root_dir = Path(__file__).resolve().parent.parent

    # Resolve output directory: new/data/raw
    if args.output_dir:
        dataset_root = Path(args.output_dir).resolve()
    else:
        dataset_root = root_dir / "data" / "raw"

    # Get Subject ID
    subject_id = args.subject
    if not subject_id:
        try:
            subject_id = input("Enter Subject ID (e.g. subject001): ").strip()
        except EOFError:
            subject_id = "subject001"
        if not subject_id:
            print("Error: Subject ID cannot be empty.")
            sys.exit(1)

    subject_dir = dataset_root / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = dataset_root / "manifest.csv"

    print("\n--- Palm Vein Capture Session ---")
    print(f"Subject:    {subject_id}")
    print(f"Directory:  {subject_dir}")
    print(f"Manifest:   {manifest_csv}")
    print("---------------------------------")
    print("Controls:")
    print("  [SPACE]  : Capture sample")
    print("  [D]      : Discard last sample")
    print("  [Q/ESC]  : Quit\n")

    try:
        pipeline = setup_realsense_pipeline()
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print("Warming up camera sensor...")
    for _ in range(30):
        pipeline.wait_for_frames()

    sample_idx = get_next_sample_index(subject_dir)
    last_saved_file = None

    cv2.namedWindow("RealSense Palm Vein Capture", cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            ir_frame = frames.get_infrared_frame(1)
            if not ir_frame:
                continue

            frame_data = np.asanyarray(ir_frame.get_data())
            display_img = cv2.cvtColor(frame_data, cv2.COLOR_GRAY2BGR)

            cv2.putText(
                display_img,
                f"{subject_id} | Next: sample_{sample_idx:03d}.png",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_img,
                "SPACE=Capture  D=Discard  Q=Quit",
                (20, DEFAULT_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("RealSense Palm Vein Capture", display_img)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord(" "):  # Capture
                filename = f"sample_{sample_idx:03d}.png"
                filepath = subject_dir / filename
                cv2.imwrite(str(filepath), frame_data)
                append_manifest_row(manifest_csv, subject_id, filename, str(filepath))
                last_saved_file = filepath
                print(f"[SAVED] {filename}")
                sample_idx += 1

            elif key in (ord("d"), ord("D")):  # Discard
                if last_saved_file and last_saved_file.exists():
                    last_saved_file.unlink()
                    remove_last_manifest_row(manifest_csv)
                    print(f"[DISCARDED] {last_saved_file.name}")
                    sample_idx = max(0, sample_idx - 1)
                    last_saved_file = None
                else:
                    print("[INFO] Nothing to discard.")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"\nSession finished. Total samples for {subject_id}: {sample_idx}")


if __name__ == "__main__":
    main()
