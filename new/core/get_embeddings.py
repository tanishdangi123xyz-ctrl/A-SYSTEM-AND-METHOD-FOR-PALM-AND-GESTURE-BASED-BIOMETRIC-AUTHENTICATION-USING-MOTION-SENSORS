import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

NEW_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = NEW_DIR / "core"

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from Model import Model
from PalmVeinDataset import PalmVeinDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Extract PalmVein Embeddings")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--48-12-open-set", dest="split_48_12", action="store_true", help="Extract for 48/12 open-set split")
    group.add_argument("--55-5-open-set", dest="split_55_5", action="store_true", help="Extract for 55/5 open-set split")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.split_48_12:
        suffix = "48"
        split_key = "split_48_12"
        split_name = "48/12 Open-Set"
    elif args.split_55_5:
        suffix = "55"
        split_key = "split_55_5"
        split_name = "55/5 Open-Set"

    # 1. Load trained weights
    weights_path = NEW_DIR / "training_metadata" / f"model_weights_{suffix}.pth"
    if not weights_path.exists():
        print(f"Error: Weights file '{weights_path}' does not exist.")
        sys.exit(1)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = Model()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # 2. Read splits.json
    splits_json_path = NEW_DIR / "configs" / "splits.json"
    if not splits_json_path.exists():
        print(f"Error: Configuration file '{splits_json_path}' does not exist.")
        sys.exit(1)

    with open(splits_json_path, "r") as f:
        splits_data = json.load(f)

    if split_key not in splits_data:
        print(f"Error: Key '{split_key}' not found in '{splits_json_path}'.")
        sys.exit(1)

    split_info = splits_data[split_key]
    train_subjects = split_info.get("train_subjects", [])
    test_subjects = split_info.get("test_subjects", [])

    # 3. Check output file target
    embeddings_dir = NEW_DIR / "embeddings"
    embeddings_path = embeddings_dir / f"embeddings_{suffix}.json"

    if embeddings_path.exists():
        print(f"Embeddings file '{embeddings_path}' already exists. Overwriting Embeddings.")

    output_data = {"train_subjects": {}, "test_subjects": {}}
    stats = {}

    for section_name, subj_list in [("train_subjects", train_subjects), ("test_subjects", test_subjects)]:
        if not subj_list:
            stats[section_name] = {"subjects": 0, "images": 0}
            continue

        dataset = PalmVeinDataset(subjects=subj_list, is_train=False)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

        all_embeddings = []
        with torch.no_grad():
            for images, labels, subject_names in dataloader:
                images = images.to(device)
                emb = model(images)
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                all_embeddings.append(emb.cpu())

        if all_embeddings:
            all_embeddings = torch.cat(all_embeddings, dim=0)

        img_count = 0
        for (img_path, label, subj_name), emb_vec in zip(dataset.samples, all_embeddings):
            fname = Path(img_path).name
            if subj_name not in output_data[section_name]:
                output_data[section_name][subj_name] = {}
            output_data[section_name][subj_name][fname] = emb_vec.numpy().tolist()
            img_count += 1

        stats[section_name] = {"subjects": len(output_data[section_name]), "images": img_count}

    # 4. Save to embeddings JSON
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    with open(embeddings_path, "w") as f:
        json.dump(output_data, f, indent=2)

    # 5. Print summary
    print(f"=== Embeddings Extraction Summary ({split_name}) ===")
    print(f"Train subjects: {stats['train_subjects']['subjects']} subjects, {stats['train_subjects']['images']} images")
    print(f"Test subjects:  {stats['test_subjects']['subjects']} subjects, {stats['test_subjects']['images']} images")
    print(f"Saved embeddings to: {embeddings_path}")


if __name__ == "__main__":
    main()
