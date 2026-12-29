"""
data_prep/crop_picker.py
------------------------
Interactive Region-of-Interest (ROI) picker for the palm vein dataset.
Allows visually browsing subject palm images, drawing a bounding box,
previewing the crop, and saving the coordinates.

Controls:
  SPACE               : Draw / redraw crop rectangle on the current image
  ENTER               : Confirm selection and preview the cropped image
  LEFT / RIGHT or A/D : Cycle through different subjects
  S                   : Save coordinates to config file
  Q / ESC             : Quit
"""

import sys
import json
import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Palm Vein ROI Crop Picker")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Path to raw dataset folder. Default: ../data/raw",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Path where crop coordinates will be saved. Default: ../configs/crop_coords.json",
    )
    return parser.parse_args()


def discover_sample_images(dataset_root: Path):
    """Finds one representative sample image from each subject directory."""
    if not dataset_root.exists():
        return [], []

    subjects = sorted([d.name for d in dataset_root.iterdir() if d.is_dir()])
    subject_list = []
    image_paths = []

    for subj in subjects:
        subj_dir = dataset_root / subj
        images = sorted(list(subj_dir.glob("*.png")))
        if images:
            pick_idx = len(images) // 2
            subject_list.append(subj)
            image_paths.append(images[pick_idx])

    return subject_list, image_paths


def draw_hud(img: np.ndarray, roi, label: str) -> np.ndarray:
    """Draws ROI rectangle and control guidance on image for display."""
    disp = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img.copy()

    if roi:
        x, y, w, h = roi
        cv2.rectangle(disp, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            disp,
            f"ROI: {w}x{h} at ({x}, {y})",
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        disp,
        label,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        disp,
        "SPACE=Pick ROI  ENTER=Preview  A/D or ARROWS=Browse  S=Save  Q=Quit",
        (12, img.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return disp


def main():
    args = parse_args()
    root_dir = Path(__file__).resolve().parent.parent

    input_dir = Path(args.input_dir).resolve() if args.input_dir else root_dir / "data" / "raw"
    config_path = (
        Path(args.config_path).resolve()
        if args.config_path
        else root_dir / "configs" / "crop_coords.json"
    )

    if not input_dir.exists():
        fallback = root_dir.parent / "data" / "raw"
        if fallback.exists():
            input_dir = fallback

    subjects, images = discover_sample_images(input_dir)
    if not images:
        print(f"[ERROR] No subject sample images found under: {input_dir}")
        sys.exit(1)

    print("\n--- Palm Vein ROI Picker ---")
    print(f"Dataset:       {input_dir} ({len(subjects)} subjects found)")
    print(f"Target Config: {config_path}")
    print("----------------------------\n")

    roi = None

    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                c = json.load(f)
                roi = (c["x"], c["y"], c["w"], c["h"])
                print(f"[INFO] Loaded existing coords: x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}")
        except Exception:
            pass

    idx = 0
    window_name = "Palm Vein Crop Picker"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 800)

    while True:
        path = images[idx]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] Failed to read {path}")
            idx = (idx + 1) % len(images)
            continue

        label = f"{subjects[idx]} | {path.name} | {img.shape[1]}x{img.shape[0]} px | [{idx + 1}/{len(images)}]"
        disp = draw_hud(img, roi, label)
        cv2.imshow(window_name, disp)

        key = cv2.waitKey(0) & 0xFF

        if key in (ord("q"), ord("Q"), 27):
            break

        elif key in (83, ord("d"), ord("D")):
            idx = (idx + 1) % len(images)

        elif key in (81, ord("a"), ord("A")):
            idx = (idx - 1) % len(images)

        elif key == ord(" "):
            r = cv2.selectROI(
                window_name,
                cv2.cvtColor(img, cv2.COLOR_GRAY2BGR),
                fromCenter=False,
                showCrosshair=True,
            )
            if r[2] > 10 and r[3] > 10:
                roi = r
                print(f"[SELECTED] x={r[0]}, y={r[1]}, w={r[2]}, h={r[3]}")

        elif key in (13, 10):
            if roi:
                x, y, w, h = roi
                cropped = img[y : y + h, x : x + w]
                cv2.imshow("Crop Preview (press any key)", cropped)
                cv2.waitKey(0)
                cv2.destroyWindow("Crop Preview (press any key)")
            else:
                print("[INFO] No ROI selected yet. Press SPACE to draw one.")

        elif key in (ord("s"), ord("S")):
            if roi:
                x, y, w, h = roi
                config_path.parent.mkdir(parents=True, exist_ok=True)
                data = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)

                txt_path = config_path.with_suffix(".txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(f"x={x}\ny={y}\nw={w}\nh={h}\n")

                print(f"[SAVED] Coordinates saved to {config_path} and {txt_path}")
                print(f"        x={x}, y={y}, w={w}, h={h}")
            else:
                print("[INFO] Nothing to save. Select an ROI first.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
