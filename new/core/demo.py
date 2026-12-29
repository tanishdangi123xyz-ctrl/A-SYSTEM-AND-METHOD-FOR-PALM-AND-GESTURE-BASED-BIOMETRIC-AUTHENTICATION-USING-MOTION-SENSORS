import csv
import json
from pathlib import Path
import sys
from typing import List, Optional

import numpy as np

# Easily editable subject index at the start of the program
subj_idx = 0
transaction_amount = 100

CORE_DIR = Path(__file__).resolve().parent
NEW_DIR = CORE_DIR.parent
PROJECT_ROOT = NEW_DIR.parent

# Set up import paths
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

AUTH_DIR = CORE_DIR / "Authentication"
if str(AUTH_DIR) not in sys.path:
    sys.path.insert(0, str(AUTH_DIR))

GESTURE_DIR = PROJECT_ROOT / "gesture based authentication"
if str(GESTURE_DIR) not in sys.path:
    sys.path.insert(0, str(GESTURE_DIR))

from inference import run_inference

try:
    from Authentication.pin_entry import capture_pin
except ImportError:
    try:
        from Authentication.pin_entry import capture_pin
    except ImportError:
        capture_pin = None


def get_pin_from_user(attempt_num: int) -> int:
    """Captures PIN via camera/gesture if available, or falls back to manual entry."""
    print(f"\n--- PIN Capture (Attempt {attempt_num}/3) ---")
    pin = None

    if capture_pin is not None:
        try:
            print("Opening camera for PIN entry (ASL gestures)...")
            captured = capture_pin()
            if captured is not None:
                pin = int(captured)
                print(f"Captured PIN: {pin}")
        except Exception as e:
            print(f"Notice during gesture PIN entry: {e}")

    return pin


def evaluate_accounts(rows: List[dict], query_emb: np.ndarray, entered_pin: int):
    """
    Evaluates query embedding and entered PIN against registered accounts in demo.csv.
    Appends True/False to authenticate_list based on PIN match and similarity criteria.
    """
    authenticate_list = []
    account_evals = []
    auth_fail_flag = 0

    for idx, row in enumerate(rows):
        emb1 = np.array(json.loads(row["embedding_1"]), dtype=np.float64)
        emb2 = np.array(json.loads(row["embedding_2"]), dtype=np.float64)

        mean_emb = (emb1 + emb2) / 2.0
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm

        sim = float(np.dot(query_emb, mean_emb))
        reg_pin = int(row["pin"])
        pin_matches = (entered_pin == reg_pin)

        if pin_matches and sim > 0.75:
            authenticate_list.append(True)
            is_auth = True
        elif (not pin_matches) and sim > 0.90:
            auth_fail_flag = 1
            print(f"Authentication failed: Palm match detected (similarity: {sim:.4f}), but PIN does not match.")
            authenticate_list.append(True)
            is_auth = True
        else:
            authenticate_list.append(False)
            is_auth = False

        account_evals.append({
            "idx": idx,
            "row": row,
            "is_auth": is_auth,
            "pin_matches": pin_matches,
            "sim": sim,
            "reg_pin": reg_pin,
        })

    return authenticate_list, account_evals, auth_fail_flag


def select_best_candidate(account_evals: List[dict]) -> Optional[dict]:
    """
    Selection logic:
    If there are more than one True in authenticate_list:
    Select the True for which the PIN matches.
    If no example where PIN matches, select the True with highest similarity score.
    """
    true_candidates = [e for e in account_evals if e["is_auth"]]
    if not true_candidates:
        return None

    pin_matched = [c for c in true_candidates if c["pin_matches"]]
    if pin_matched:
        return max(pin_matched, key=lambda c: c["sim"])
    else:
        return max(true_candidates, key=lambda c: c["sim"])


def main():
    print("==========================================")
    print("          MODEL DEMO & TRANSACTION        ")
    print(f"Subject Index: {subj_idx} | Transaction Amount: ₹{transaction_amount}")
    print("==========================================")

    # 1. Get third image of subject at subj_idx from split_55_5 test_subjects
    splits_json_path = NEW_DIR / "configs" / "splits.json"
    if not splits_json_path.exists():
        raise FileNotFoundError(f"splits.json not found at {splits_json_path}")

    with open(splits_json_path, "r") as f:
        splits_config = json.load(f)

    test_subjects = splits_config.get("split_55_5", {}).get("test_subjects", [])
    if not test_subjects or subj_idx >= len(test_subjects):
        raise ValueError(f"Invalid subj_idx {subj_idx} for test_subjects list of length {len(test_subjects)}")

    subject_name = test_subjects[subj_idx]
    subj_dir = NEW_DIR / "data" / "processed" / subject_name

    if not subj_dir.exists():
        raise FileNotFoundError(f"Subject directory for {subject_name} not found at {subj_dir}")

    img_files = sorted(list(subj_dir.glob("*.png")))
    if len(img_files) < 3:
        raise ValueError(f"Subject {subject_name} has fewer than 3 images (found {len(img_files)}).")

    third_image = img_files[2]
    print(f"Selected subject: {subject_name} | Image: {third_image.name}")

    # 2. Pass 3rd image through inference.py and store output embedding
    embeddings_dict = run_inference(subject_name, image_files=[third_image])
    query_emb_list = embeddings_dict[third_image.name]
    query_emb = np.array(query_emb_list, dtype=np.float64)
    norm = np.linalg.norm(query_emb)
    if norm > 0:
        query_emb = query_emb / norm

    # Read demo.csv
    demo_csv = NEW_DIR / "demo" / "demo.csv"
    if not demo_csv.exists():
        print(f"Error: demo.csv not found at {demo_csv}. Please run register.py first.")
        sys.exit(1)

    with open(demo_csv, "r", newline="") as f:
        reader = list(csv.DictReader(f))
        fieldnames = reader[0].keys() if reader else ["user_name", "account_id", "balance", "pin", "subject", "embedding_1", "embedding_2"]

    if not reader:
        print("Error: demo.csv contains no registered accounts.")
        sys.exit(1)

    # 3. PIN Capture and Authentication with Retry Loop (Up to 3 Attempts)
    max_attempts = 3
    authenticated_candidate = None

    for attempt in range(1, max_attempts + 1):
        entered_pin = get_pin_from_user(attempt)
        authenticate_list, account_evals, auth_fail_flag = evaluate_accounts(reader, query_emb, entered_pin)
        candidate = select_best_candidate(account_evals)

        if candidate is not None:
            if candidate["pin_matches"]:
                authenticated_candidate = candidate
                break
            else:
                print(f"[RETRY NOTICE] Palm identified for User '{candidate['row']['user_name']}', but PIN incorrect.")
                if attempt < max_attempts:
                    print("Please try entering your PIN again.")
        else:
            print("[RETRY NOTICE] No matching palm account identified with this PIN.")
            if attempt < max_attempts:
                print("Please try entering your PIN again.")

    if authenticated_candidate is None:
        print("\n==========================================")
        print("Authentication failed")
        print("Exiting program without changing demo.csv.")
        print("==========================================")
        sys.exit(0)

    # 4. Success: Update Balance and Write to demo.csv
    selected_row_idx = authenticated_candidate["idx"]
    user_row = reader[selected_row_idx]
    old_balance = float(user_row["balance"])
    new_balance = old_balance - transaction_amount
    user_row["balance"] = f"{new_balance:.2f}"

    # Rewrite demo.csv with updated balance
    with open(demo_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(reader)

    print("\n==========================================")
    print("AUTHENTICATION SUCCESSFUL!")
    print(f"User Name:   {user_row['user_name']}")
    print(f"Account ID:  {user_row['account_id']}")
    print(f"Old Balance: ₹{old_balance:.2f}")
    print(f"New Balance: ₹{new_balance:.2f}")
    print("==========================================")


if __name__ == "__main__":
    main()
