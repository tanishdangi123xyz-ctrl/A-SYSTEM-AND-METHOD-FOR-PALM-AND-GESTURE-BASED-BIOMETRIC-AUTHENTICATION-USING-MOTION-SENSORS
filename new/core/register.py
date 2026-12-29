import csv
import json
from pathlib import Path
import sys

CORE_DIR = Path(__file__).resolve().parent
NEW_DIR = CORE_DIR.parent
PROJECT_ROOT = NEW_DIR.parent

GESTURE_DIR = CORE_DIR / "Authentication"
if str(GESTURE_DIR) not in sys.path:
    sys.path.insert(0, str(GESTURE_DIR))

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from inference import run_inference


def main():
    # 1. Ensure new/demo/ directory exists, locate demo.csv
    demo_dir = NEW_DIR / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_csv = demo_dir / "demo.csv"

    print("==========================================")
    print("        USER REGISTRATION SYSTEM          ")
    print("==========================================")

    # 2. Prompt user for User name, Account ID, Balance
    user_name = input("Enter User Name (string): ").strip()

    while True:
        account_id_str = input("Enter Account ID (int): ").strip()
        try:
            account_id = int(account_id_str)
            break
        except ValueError:
            print("Invalid Account ID. Please enter an integer.")

    while True:
        balance_str = input("Enter Balance (float): ").strip()
        try:
            balance = float(balance_str)
            break
        except ValueError:
            print("Invalid Balance. Please enter a float/number.")

    # 3. Call capture_pin from gesture based authentication/pin_entry.py
    print("\n--- Gesture PIN Entry ---")
    pin = None
    try:
        from Authentication.pin_entry import capture_pin
        print("Launching gesture PIN entry camera. Show PIN digits...")
        captured_pin = capture_pin()
        if captured_pin is not None:
            pin = str(captured_pin)   # keep as text: int() would drop leading zeros (012345 -> 12345)
            print(f"Captured PIN: {pin}")
    except Exception as e:
        print(f"Notice during gesture PIN entry: {e}")

    if pin is None:
        while True:
            manual_pin_str = input("Enter PIN manually (digits only): ").strip()
            if manual_pin_str.isdigit():
                pin = manual_pin_str   # text, so leading zeros survive
                break
            print("Invalid PIN. Please enter digits only.")

    # 4. Select first subject from split_55_5 > test_subjects in splits.json
    splits_json_path = NEW_DIR / "configs" / "splits.json"
    if not splits_json_path.exists():
        raise FileNotFoundError(f"Configuration file splits.json not found at {splits_json_path}")

    with open(splits_json_path, "r") as f:
        splits_config = json.load(f)

    if "split_55_5" not in splits_config or "test_subjects" not in splits_config["split_55_5"]:
        raise KeyError("split_55_5 > test_subjects not found in splits.json")

    test_subjects = splits_config["split_55_5"]["test_subjects"]
    if not test_subjects:
        raise ValueError("split_55_5 > test_subjects list is empty.")


    #CHANGE INDEX HERE
    subj_idx = 1
    first_subject = test_subjects[subj_idx]
    subj_dir = NEW_DIR / "data" / "processed" / first_subject
    if not subj_dir.exists():
        raise FileNotFoundError(f"Subject directory for {first_subject} not found at {subj_dir}")

    # Select first two images of this subject
    img_files = sorted(list(subj_dir.glob("*.png")))
    if len(img_files) < 2:
        raise ValueError(f"Subject {first_subject} has fewer than 2 images.")

    first_two_images = img_files[:2]

    # 5. Pass first two images through inference.py's function
    embeddings_dict = run_inference(first_subject, image_files=first_two_images)

    # 6. Extract embedding_1 and embedding_2
    emb_keys = list(embeddings_dict.keys())
    emb1 = embeddings_dict[emb_keys[0]]
    emb2 = embeddings_dict[emb_keys[1]]

    # 7. Save entry to demo.csv
    file_exists = demo_csv.exists()
    fieldnames = ["user_name", "account_id", "balance", "pin", "subject", "embedding_1", "embedding_2"]

    with open(demo_csv, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(fieldnames)
        writer.writerow([
            user_name,
            account_id,
            balance,
            pin,
            first_subject,
            json.dumps(emb1),
            json.dumps(emb2)
        ])

    print("==========================================")
    print(f"SUCCESS: User '{user_name}' registered successfully.")
    print(f"Saved entry to {demo_csv}")
    print("==========================================")

    print("FOR TESTING ONLY DELETE LATER\nTEST SUBJECT IDX: ", subj_idx)


if __name__ == "__main__":
    main()
