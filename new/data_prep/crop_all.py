"""
data_prep/crop_all.py
---------------------
Batch-crops all raw palm vein images using the coordinates defined
in the config file (crop_coords.json or crop_coords.txt).

Output directory structure mirrors the raw dataset:
  data/cropped/
    subject001/
      sample_000.png
      ...
"""

import sys
import json
import argparse
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Batch Palm Vein ROI Cropper")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input raw dataset directory. Default: ../data/raw",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output cropped dataset directory. Default: ../data/cropped",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Path to coordinates config (JSON or TXT). Default: ../configs/crop_coords.json",
    )
    return parser.parse_args()


def load_crop_coords(config_path: Path):
    """Loads (x, y, w, h) from JSON or legacy text file."""
    if not config_path.exists():
        txt_path = config_path.with_suffix(".txt")
        if txt_path.exists():
            config_path = txt_path
        else:
            raise FileNotFoundError(f"Config file not found at: {config_path}")

    if config_path.suffix.lower() == ".json":
        with open(config_path, "r", encoding="utf-8") as f:
            c = json.load(f)
            return int(c["x"]), int(c["y"]), int(c["w"]), int(c["h"])

    coords = {}
    with open(config_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                coords[k.strip()] = int(v.strip())
    return coords["x"], coords["y"], coords["w"], coords["h"]


def main():
    args = parse_args()
    root_dir = Path(__file__).resolve().parent.parent

    input_dir = Path(args.input_dir).resolve() if args.input_dir else root_dir / "data" / "raw"
    output_dir = Path(args.output_dir).resolve() if args.output_dir else root_dir / "data" / "cropped"
    config_path = (
        Path(args.config_path).resolve()
        if args.config_path
        else root_dir / "configs" / "crop_coords.json"
    )

    if not input_dir.exists():
        parent_raw = root_dir.parent / "data" / "raw"
        if parent_raw.exists():
            input_dir = parent_raw

    if not config_path.exists():
        parent_config = root_dir.parent / "configs" / "crop_coords.txt"
        if parent_config.exists():
            config_path = parent_config

    try:
        x, y, w, h = load_crop_coords(config_path)
    except Exception as e:
        print(f"[ERROR] Could not load crop coordinates: {e}")
        sys.exit(1)

    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        sys.exit(1)

    print("\n--- Batch Palm Vein Cropper ---")
    print(f"Input:   {input_dir}")
    print(f"Output:  {output_dir}")
    print(f"Config:  {config_path}")
    print(f"Region:  x={x}, y={y}, w={w}, h={h} -> {w}x{h} px")
    print("-------------------------------\n")

    subjects = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    if not subjects:
        print(f"[ERROR] No subject directories found inside {input_dir}")
        sys.exit(1)

    total_images = 0
    total_errors = 0

    for subj in subjects:
        dst_subj_dir = output_dir / subj.name
        dst_subj_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(list(subj.glob("*.png")))
        subj_count = 0

        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  [WARN] Failed to read: {img_path}")
                total_errors += 1
                continue

            ih, iw = img.shape
            x2 = min(x + w, iw)
            y2 = min(y + h, ih)
            cropped = img[y:y2, x:x2]

            out_path = dst_subj_dir / img_path.name
            cv2.imwrite(str(out_path), cropped)
            subj_count += 1
            total_images += 1

        print(f"  Processed {subj.name}: {subj_count} images")

    print(f"\n[DONE] Successfully cropped {total_images} images to: {output_dir}")
    if total_errors > 0:
        print(f"       Warning: {total_errors} images had read errors.")


if __name__ == "__main__":
    main()
