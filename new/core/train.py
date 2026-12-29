#from new.core import SupervisedContrastiveLoss
import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

# Build paths relative to the location of train.py
TRAIN_PY_PATH = Path(__file__).resolve()
CORE_DIR = TRAIN_PY_PATH.parent
NEW_DIR = CORE_DIR.parent

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from Model import Model
from PalmVeinDataset import PalmVeinDataset
from PKSampler import PKSampler
from SupervisedContrastiveLoss import SupervisedContrastiveLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Train PalmVein Model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--48-12-open-set", dest="split_48_12", action="store_true", help="Train on 48/12 open-set split")
    group.add_argument("--55-5-open-set", dest="split_55_5", action="store_true", help="Train on 55/5 open-set split")
    group.add_argument("--closed-set", dest="split_closed", action="store_true", help="Train on closed-set split")
    group.add_argument("--dummy", dest="dummy", action="store_true", help="Run dummy test mode")
    return parser.parse_args()


def run_dummy_mode():
    try:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        # 1. Instantiate Model, Loss, Optimizer over trainable parameters
        model = Model().to(device)
        criterion = SupervisedContrastiveLoss(temperature=0.05)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=1e-4)

        # 2. Create random input tensor and labels
        x = torch.randn(48, 3, 224, 224, device=device)
        labels = torch.arange(12, device=device).repeat_interleave(4)

        # 3. Forward pass & Loss
        model.train()
        out = model(x)
        loss = criterion(out, labels)

        if not torch.isfinite(loss):
            raise ValueError("Computed loss is not finite")

        # 4. Backward pass
        optimizer.zero_grad()
        loss.backward()

        # 5. Check gradients for layer4/head vs frozen layers
        for name, param in model.named_parameters():
            if name.startswith(("layer4", "head")):
                if param.requires_grad and param.grad is None:
                    raise ValueError(f"Gradient is None for trainable parameter: {name}")
            elif name.startswith(("conv1", "bn1", "layer1", "layer2", "layer3")):
                if param.grad is not None:
                    raise ValueError(f"Gradient is not None for frozen parameter: {name}")

        # 6. Copy parameter snapshots before optimizer step
        frozen_param_before = model.conv1.weight.clone().detach()
        layer4_param_before = model.layer4[0].conv1.weight.clone().detach()

        bn_stats_before = {}
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                bn_stats_before[name] = {
                    "running_mean": module.running_mean.clone().detach() if module.running_mean is not None else None,
                    "running_var": module.running_var.clone().detach() if module.running_var is not None else None,
                    "num_batches_tracked": module.num_batches_tracked.clone().detach() if module.num_batches_tracked is not None else None,
                }

        # 7. Optimizer step
        optimizer.step()

        # 8. Check frozen parameter and BatchNorm stats are unchanged, and layer4 changed
        if not torch.equal(frozen_param_before, model.conv1.weight):
            raise ValueError("Frozen parameter conv1.weight changed after optimizer step")

        if torch.equal(layer4_param_before, model.layer4[0].conv1.weight):
            raise ValueError("Trainable parameter layer4[0].conv1.weight did not change after optimizer step")

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                stats = bn_stats_before[name]
                if stats["running_mean"] is not None:
                    if not torch.equal(stats["running_mean"], module.running_mean):
                        raise ValueError(f"BatchNorm running_mean changed for {name}")
                if stats["running_var"] is not None:
                    if not torch.equal(stats["running_var"], module.running_var):
                        raise ValueError(f"BatchNorm running_var changed for {name}")
                if stats["num_batches_tracked"] is not None:
                    if not torch.equal(stats["num_batches_tracked"], module.num_batches_tracked):
                        raise ValueError(f"BatchNorm num_batches_tracked changed for {name}")

        print("DUMMY RUN PASSED")
        sys.exit(0)
    except Exception as e:
        print(f"DUMMY RUN FAILED: {e}")
        sys.exit(1)


def main():
    args = parse_args()

    if args.dummy:
        run_dummy_mode()
        return

    if args.split_48_12:
        split_key = "split_48_12"
        weights_name = "model_weights_48.pth"
        split_title = "48/12 Open-Set Split"
        is_open_set = True
    elif args.split_55_5:
        split_key = "split_55_5"
        weights_name = "model_weights_55.pth"
        split_title = "55/5 Open-Set Split"
        is_open_set = True
    elif args.split_closed:
        split_key = "split_closed_set_60"
        weights_name = "model_weights_closed.pth"
        split_title = "Closed-Set Split"
        is_open_set = False

    # Read splits.json
    splits_json_path = NEW_DIR / "configs" / "splits.json"
    if not splits_json_path.exists():
        print(f"Error: Configuration file '{splits_json_path}' does not exist.")
        sys.exit(1)

    with open(splits_json_path, "r") as f:
        splits_config = json.load(f)

    if split_key not in splits_config:
        print(f"Error: Key '{split_key}' not found in '{splits_json_path}'.")
        sys.exit(1)

    split_data = splits_config[split_key]

    # Target weights path check
    metadata_dir = NEW_DIR / "training_metadata"
    weights_file = metadata_dir / weights_name
    if weights_file.exists():
        print(f"Target weights file '{weights_file}' already exists. Overwriting weights")

    # Seed random number generators
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Create dataset based on split type
    if is_open_set:
        dataset = PalmVeinDataset(subjects=split_data["train_subjects"], is_train=True)
    else:
        dataset = PalmVeinDataset(sample_filter=split_data["train"], is_train=True)

    # DataLoader setup with P-K Sampler
    sampler = PKSampler(dataset.labels, P=12, K=4, batches_per_epoch=30)
    dataloader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    # Device & Model Setup
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = Model().to(device)
    criterion = SupervisedContrastiveLoss(temperature=0.1)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=1e-4)

    # Ensure training_metadata directory exists
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # 15 Epochs Training Loop
    num_epochs = 15
    epoch_losses = []
    model.train()

    for epoch in range(1, num_epochs + 1):
        batch_losses = []
        for images, labels, subject_names in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            embeddings = model(images)
            loss = criterion(embeddings, labels)

            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss encountered at epoch {epoch}: {loss.item()}")

            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())

        mean_loss = float(np.mean(batch_losses))
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch}/{num_epochs} completed - loss: {mean_loss:.4f}")

    # Save model weights
    torch.save(model.state_dict(), weights_file)

    # Determine iteration index for plots and CSV logs
    existing_pngs = list(metadata_dir.glob("loss_iter_*.png"))
    indices = []
    for f in existing_pngs:
        stem = f.stem
        if stem.startswith("loss_iter_"):
            idx_str = stem[len("loss_iter_"):]
            if idx_str.isdigit():
                indices.append(int(idx_str))

    iter_idx = max(indices) + 1 if indices else 0

    # Save PNG plot
    png_path = metadata_dir / f"loss_iter_{iter_idx}.png"
    epochs_axis = list(range(1, num_epochs + 1))

    plt.figure(figsize=(8, 6))
    plt.plot(epochs_axis, epoch_losses, marker="o", label="Training Loss")
    plt.title(f"Training Loss - {split_title}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()

    # Save CSV log
    csv_path = metadata_dir / f"loss_iter_{iter_idx}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])
        for ep, l_val in zip(epochs_axis, epoch_losses):
            writer.writerow([ep, f"{l_val:.6f}"])


if __name__ == "__main__":
    main()
