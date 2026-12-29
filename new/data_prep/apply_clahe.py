"""
data_prep/apply_clahe.py
------------------------
Applies OpenCV CLAHE (Contrast Limited Adaptive Histogram Equalization)
to cropped palm vein images and resizes them to 224x224 for ResNet-18 training.

Input:
  data/cropped/subjectXXX/sample_YYY.png
Output:
  data/processed/subjectXXX/sample_YYY.png  (224x224 px)
"""

import sys
import argparse
from pathlib import Path

import cv2


# Target resolution and CLAHE defaults
TARGET_SIZE = 224
CLIP_LIMIT = 2.0
TILE_GRID_SIZE = (8, 8)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply CLAHE & Resize to 224x224 for Palm Vein Images"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input cropped directory. Default: ../data/cropped",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output processed directory. Default: ../data/processed",
    )
    parser.add_argument(
        "--clip-limit",
        type=float,
        default=CLIP_LIMIT,
        help=f"CLAHE contrast clip limit. Default: {CLIP_LIMIT}",
    )
    parser.add_argument(
        "--tile-grid",
        type=int,
        nargs=2,
        default=list(TILE_GRID_SIZE),
        help=f"CLAHE tile grid dimensions (rows cols). Default: {TILE_GRID_SIZE}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root_dir = Path(__file__).resolve().parent.parent

    # Default paths: new/data/cropped -> new/data/processed
    input_dir = Path(args.input_dir).resolve() if args.input_dir else root_dir / "data" / "cropped"
    output_dir = Path(args.output_dir).resolve() if args.output_dir else root_dir / "data" / "processed"

    # Fallback to parent workspace cropped folder if new/data/cropped not yet created
    if not input_dir.exists():
        parent_cropped = root_dir.parent / "data" / "cropped"
        if parent_cropped.exists():
            input_dir = parent_cropped

    if not input_dir.exists():
        print(f"[ERROR] Input cropped directory not found: {input_dir}")
        print("Please ensure cropped palm images exist before applying CLAHE.")
        sys.exit(1)

    tile_grid = tuple(args.tile_grid)
    clahe = cv2.createCLAHE(clipLimit=args.clip_limit, tileGridSize=tile_grid)

    print("\n--- Palm Vein CLAHE Preprocessing (224x224) ---")
    print(f"Input:        {input_dir}")
    print(f"Output:       {output_dir}")
    print(f"Target Size:  {TARGET_SIZE}x{TARGET_SIZE} px")
    print(f"CLAHE Config: clipLimit={args.clip_limit}, tileGridSize={tile_grid}")
    print("------------------------------------------------\n")

    subjects = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    if not subjects:
        print(f"[ERROR] No subject directories found inside: {input_dir}")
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

            # 1. Apply CLAHE contrast enhancement
            enhanced = clahe.apply(img)

            # 2. Resize strictly to 224x224 using INTER_AREA interpolation
            resized = cv2.resize(
                enhanced, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA
            )

            # 3. Save
            out_file = dst_subj_dir / img_path.name
            cv2.imwrite(str(out_file), resized)

            subj_count += 1
            total_images += 1

        print(f"  Processed {subj.name}: {subj_count} images")

    print(f"\n[DONE] Successfully processed {total_images} images to: {output_dir}")
    if total_errors > 0:
        print(f"       Warning: {total_errors} images had read errors.")


if __name__ == "__main__":
    main()
