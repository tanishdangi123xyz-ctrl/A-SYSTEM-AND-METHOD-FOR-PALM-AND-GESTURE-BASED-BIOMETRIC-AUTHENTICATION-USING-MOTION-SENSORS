import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

THRESHOLD = 0.95  # Decision threshold for match prediction, easily configurable


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PalmVein Model Embeddings")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--48-12-open-set", dest="split_48_12", action="store_true", help="Evaluate 48/12 open-set split")
    group.add_argument("--55-5-open-set", dest="split_55_5", action="store_true", help="Evaluate 55/5 open-set split")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.split_48_12:
        suffix = "48"
        split_name = "48/12 Open-Set"
        expected_gen = 120
        expected_imp = 1650
    elif args.split_55_5:
        suffix = "55"
        split_name = "55/5 Open-Set"
        expected_gen = 50
        expected_imp = 250

    NEW_DIR = Path(__file__).resolve().parent.parent
    embeddings_file = NEW_DIR / "embeddings" / f"embeddings_{suffix}.json"

    if not embeddings_file.exists():
        print(f"Error: Embeddings file '{embeddings_file}' not found. Please run get_embeddings.py first.")
        sys.exit(1)

    with open(embeddings_file, "r") as f:
        data = json.load(f)

    test_data = data.get("test_subjects", {})

    # Flatten test images and L2-normalize embeddings upon loading
    test_images = []
    for subj in sorted(test_data.keys()):
        for fname in sorted(test_data[subj].keys()):
            raw_emb = np.array(test_data[subj][fname], dtype=np.float64)
            norm = np.linalg.norm(raw_emb)
            if norm > 0:
                norm_emb = raw_emb / norm
            else:
                norm_emb = raw_emb
            test_images.append((subj, fname, norm_emb))

    N = len(test_images)

    print("=" * 74)
    print(f" EVALUATION REPORT: {split_name}")
    print(f" Decision Threshold: {THRESHOLD}")
    print("=" * 74)

    # 1. Per-image counts
    #print("\n--- PER-IMAGE COMPARISON COUNTS ---")
    #print(f"{'Subject':<12} {'Image':<12} {'Gen Match':<10} {'Gen Non-Match':<14} {'Imp Match':<10} {'Imp Non-Match':<14}")
    #print("-" * 74)
    
    for i in range(N):
        subj_i, fname_i, emb_i = test_images[i]
        gen_match = 0
        gen_nonmatch = 0
        imp_match = 0
        imp_nonmatch = 0

        for j in range(N):
            if i == j:
                continue
            subj_j, fname_j, emb_j = test_images[j]
            sim = float(np.dot(emb_i, emb_j))
            is_genuine = (subj_i == subj_j)
            is_match = (sim >= THRESHOLD)

            if is_genuine:
                if is_match:
                    gen_match += 1
                else:
                    gen_nonmatch += 1
            else:
                if is_match:
                    imp_match += 1
                else:
                    imp_nonmatch += 1

        #print(f"{subj_i:<12} {fname_i:<12} {gen_match:<10} {gen_nonmatch:<14} {imp_match:<10} {imp_nonmatch:<14}")

    # 2. Global metrics using upper triangle of similarity matrix (unordered pairs)
    genuine_scores = []
    impostor_scores = []

    for i in range(N):
        subj_i, fname_i, emb_i = test_images[i]
        for j in range(i + 1, N):
            subj_j, fname_j, emb_j = test_images[j]
            sim = float(np.dot(emb_i, emb_j))
            if subj_i == subj_j:
                genuine_scores.append(sim)
            else:
                impostor_scores.append(sim)

    genuine_scores = np.array(genuine_scores, dtype=np.float64)
    impostor_scores = np.array(impostor_scores, dtype=np.float64)

    num_gen = len(genuine_scores)
    num_imp = len(impostor_scores)

    print("\n--- GLOBAL METRICS ---")
    print(f"Genuine Pairs Count:  {num_gen}")
    print(f"Impostor Pairs Count: {num_imp}")

    if num_gen == 0 or num_imp == 0:
        raise ValueError("Either genuine or impostor score list is empty!")

    if num_gen != expected_gen or num_imp != expected_imp:
        print(f"WARNING: Expected {expected_gen} genuine and {expected_imp} impostor pairs, but got {num_gen} genuine and {num_imp} impostor pairs.")

    # Metrics calculation
    far_at_thresh = float(np.mean(impostor_scores >= THRESHOLD))
    frr_at_thresh = float(np.mean(genuine_scores < THRESHOLD))
    num_false_positives = int(np.sum(impostor_scores >= THRESHOLD))

    # EER via 2001 threshold sweep
    sweep_thresholds = np.linspace(-1.0, 1.0, 2001)
    fars = np.mean(impostor_scores[:, None] >= sweep_thresholds, axis=0)
    frrs = np.mean(genuine_scores[:, None] < sweep_thresholds, axis=0)
    diffs = np.abs(fars - frrs)
    best_idx = int(np.argmin(diffs))
    eer_threshold = float(sweep_thresholds[best_idx])
    eer_val = float((fars[best_idx] + frrs[best_idx]) / 2.0)

    # d' (d-prime)
    mean_gen = float(np.mean(genuine_scores))
    mean_imp = float(np.mean(impostor_scores))
    var_gen = float(np.var(genuine_scores, ddof=1)) if num_gen > 1 else 0.0
    var_imp = float(np.var(impostor_scores, ddof=1)) if num_imp > 1 else 0.0

    denom = np.sqrt((var_gen + var_imp) / 2.0)
    d_prime = float(abs(mean_gen - mean_imp) / denom) if denom > 0 else 0.0

    # Genuine acceptance at 0 FAR
    max_imp_score = float(np.max(impostor_scores))
    gar_at_0far = float(np.mean(genuine_scores > max_imp_score))

    print(f"Total False Positives (at Threshold {THRESHOLD}): {num_false_positives} out of {num_imp} impostor pairs")
    print(f"FAR at Threshold {THRESHOLD}: {far_at_thresh:.6f} ({far_at_thresh * 100:.2f}%)")
    print(f"FRR at Threshold {THRESHOLD}: {frr_at_thresh:.6f} ({frr_at_thresh * 100:.2f}%)")
    print(f"EER: {eer_val:.6f} ({eer_val * 100:.2f}%) at Threshold: {eer_threshold:.4f}")
    print(f"d' (d-prime): {d_prime:.6f}")
    print(f"  Genuine Mean:  {mean_gen:.6f}")
    print(f"  Impostor Mean: {mean_imp:.6f}")
    print(f"Highest Impostor Score: {max_imp_score:.6f}")
    print(f"Genuine Acceptance Rate at 0 FAR: {gar_at_0far:.6f} ({gar_at_0far * 100:.2f}%)")
    print("=" * 74)

    # Log metrics to new/logs.csv if threshold is unique
    logs_csv_path = NEW_DIR / "logs.csv"
    existing_thresholds = set()

    if logs_csv_path.exists():
        try:
            with open(logs_csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if "threshold" in row and row["threshold"]:
                        try:
                            existing_thresholds.add(float(row["threshold"]))
                        except ValueError:
                            pass
        except Exception:
            pass

    current_t = float(THRESHOLD)
    already_logged = any(abs(current_t - t) < 1e-7 for t in existing_thresholds)

    if not already_logged:
        file_exists = logs_csv_path.exists()
        with open(logs_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "split",
                    "threshold",
                    "false_positives",
                    "total_impostor_pairs",
                    "far",
                    "frr",
                    "eer",
                    "eer_threshold",
                    "d_prime",
                    "genuine_mean",
                    "impostor_mean",
                    "highest_impostor_score",
                    "gar_at_0far",
                ])
            writer.writerow([
                split_name,
                f"{THRESHOLD:.4f}",
                num_false_positives,
                num_imp,
                f"{far_at_thresh:.6f}",
                f"{frr_at_thresh:.6f}",
                f"{eer_val:.6f}",
                f"{eer_threshold:.4f}",
                f"{d_prime:.6f}",
                f"{mean_gen:.6f}",
                f"{mean_imp:.6f}",
                f"{max_imp_score:.6f}",
                f"{gar_at_0far:.6f}",
            ])
        print(f"\n[INFO] Appended evaluation metrics to {logs_csv_path}")
    else:
        print(f"\n[INFO] Threshold {THRESHOLD} has already been logged in {logs_csv_path}. Skipping duplicate entry.")


if __name__ == "__main__":
    main()