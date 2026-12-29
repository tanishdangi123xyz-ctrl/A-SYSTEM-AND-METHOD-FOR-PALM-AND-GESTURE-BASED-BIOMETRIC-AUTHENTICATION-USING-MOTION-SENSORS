"""
core/split_utils.py
-------------------
Defines and persists the 3 distinct experimental splits for the dataset (60 subjects):

1. Split 1 (48 / 12 Open-Set):
   - 48 train subjects (all 5 images each = 240 images)
   - 12 test subjects (unseen during training, all 5 images each = 60 images)

2. Split 2 (55 / 5 Open-Set):
   - 55 train subjects (all 5 images each = 275 images)
   - 5 test subjects (unseen during training, all 5 images each = 25 images)

3. Split 3 (Closed-Set on all 60 subjects):
   - All 60 subjects present in both train and test
   - 4 train images per subject (240 images total)
   - 1 test image per subject (60 images total)

Usage:
  python new/core/split_utils.py
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_SEED = 42
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
DEFAULT_SPLITS_FILE = Path(__file__).resolve().parent.parent / "configs" / "splits.json"


def get_all_subjects(data_dir: Path = DEFAULT_DATA_DIR) -> List[str]:
    """Returns sorted list of all available subject folder names."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Processed dataset directory not found at: {data_dir}")
    subjects = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if not subjects:
        raise RuntimeError(f"No subject folders found in {data_dir}")
    return subjects


def make_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    seed: int = DEFAULT_SEED,
) -> Dict:
    """
    Generates all 3 splits deterministically using the specified seed.
    """
    subjects = get_all_subjects(data_dir)
    num_subjects = len(subjects)

    if num_subjects < 60:
        print(f"[WARN] Expected 60 subjects, found {num_subjects}.")

    # Deterministic shuffle of subjects for identity-disjoint splits
    rng = random.Random(seed)
    shuffled_subjects = list(subjects)
    rng.shuffle(shuffled_subjects)

    # 1. Split 1: 48 Train / 12 Test (Open-Set)
    split_48_12 = {
        "description": "Open-Set 48/12: 48 training subjects, 12 unseen testing subjects",
        "train_subjects": sorted(shuffled_subjects[:48]),
        "test_subjects": sorted(shuffled_subjects[48:60]),
    }

    # 2. Split 2: 55 Train / 5 Test (Open-Set)
    # Uses first 55 from same shuffled order for consistency
    split_55_5 = {
        "description": "Open-Set 55/5: 55 training subjects, 5 unseen testing subjects",
        "train_subjects": sorted(shuffled_subjects[:55]),
        "test_subjects": sorted(shuffled_subjects[55:60]),
    }

    # 3. Split 3: Closed-Set across all 60 subjects (4 train / 1 test per subject)
    closed_set_train = {}
    closed_set_test = {}

    for subj in sorted(subjects):
        subj_dir = data_dir / subj
        images = sorted([f.name for f in subj_dir.glob("*.png")])
        if len(images) < 2:
            raise ValueError(f"Subject {subj} has fewer than 2 images ({len(images)} found).")

        # Pick 1 test image deterministically per subject
        # Using a per-subject seeded choice so it is consistent
        subj_rng = random.Random(f"{seed}_{subj}")
        test_img = subj_rng.choice(images)
        train_imgs = [img for img in images if img != test_img]

        closed_set_train[subj] = train_imgs
        closed_set_test[subj] = test_img

    split_closed_set = {
        "description": "Closed-Set: All 60 subjects, 4 train images and 1 held-out test image per subject",
        "train": closed_set_train,
        "test": closed_set_test,
    }

    return {
        "seed": seed,
        "total_subjects": num_subjects,
        "split_48_12": split_48_12,
        "split_55_5": split_55_5,
        "split_closed_set_60": split_closed_set,
    }


def save_splits(
    output_path: Path = DEFAULT_SPLITS_FILE,
    data_dir: Path = DEFAULT_DATA_DIR,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Generates and writes splits to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits = make_splits(data_dir=data_dir, seed=seed)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    return output_path


def load_splits(splits_path: Path = DEFAULT_SPLITS_FILE) -> Dict:
    """Loads splits dictionary from JSON file (generates if missing)."""
    if not splits_path.exists():
        save_splits(output_path=splits_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_split_48_12(splits_path: Path = DEFAULT_SPLITS_FILE) -> Tuple[List[str], List[str]]:
    """Returns (train_subjects, test_subjects) for the 48/12 open-set experiment."""
    data = load_splits(splits_path)
    s = data["split_48_12"]
    return s["train_subjects"], s["test_subjects"]


def get_split_55_5(splits_path: Path = DEFAULT_SPLITS_FILE) -> Tuple[List[str], List[str]]:
    """Returns (train_subjects, test_subjects) for the 55/5 open-set experiment."""
    data = load_splits(splits_path)
    s = data["split_55_5"]
    return s["train_subjects"], s["test_subjects"]


def get_split_closed_set_60(splits_path: Path = DEFAULT_SPLITS_FILE) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Returns (train_dict, test_dict) mapping subject -> filenames for closed-set experiment."""
    data = load_splits(splits_path)
    s = data["split_closed_set_60"]
    return s["train"], s["test"]


def make_kfold_splits(
    k: int = 5,
    seed: int = DEFAULT_SEED,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> List[Dict]:
    """
    Subject-disjoint k-fold split (every subject folder is treated as its own
    person, so a person's left and right palm are independent subjects).

    Uses the SAME seeded shuffle as make_splits(), so for k=5 the test set of
    fold 4 is exactly split_48_12's test set. This function only returns the
    folds; it does not touch splits.json.

    Returns a list of k dicts: {"fold", "train_subjects", "test_subjects"}.
    """
    subjects = get_all_subjects(Path(data_dir))
    n = len(subjects)
    if k < 2 or k > n:
        raise ValueError(f"k must be between 2 and the number of subjects ({n}), got {k}")

    rng = random.Random(seed)
    shuffled = list(subjects)
    rng.shuffle(shuffled)

    group_size = n // k
    groups = [shuffled[i * group_size:(i + 1) * group_size] for i in range(k)]
    groups[-1].extend(shuffled[k * group_size:])  # remainder, if n is not divisible by k

    folds = []
    for i in range(k):
        train = [s for j, g in enumerate(groups) if j != i for s in g]
        folds.append({
            "fold": i,
            "train_subjects": sorted(train),
            "test_subjects": sorted(groups[i]),
        })
    return folds
