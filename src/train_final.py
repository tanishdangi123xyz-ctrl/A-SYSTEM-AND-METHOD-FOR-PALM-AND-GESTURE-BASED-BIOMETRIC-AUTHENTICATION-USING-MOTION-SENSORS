"""
src/train_final.py

Trains ONE deployable model on ALL 60 subjects (no held-out test fold) and
saves its weights to checkpoints/model.pt.

The 5-fold scripts (evaluate_5fold.py, train_supcon_step2.py) exist to
MEASURE how well this approach generalizes -- each of their folds holds out
12 subjects specifically so it can be tested on palms the model never saw.
They never save weights, because a model trained on only 48/60 subjects
isn't the model you'd actually want to deploy.

This script is different: it's for producing the actual weights you enroll
and verify against (see verify.py). It uses every available image, with the
same architecture/freezing/dropout/loss/augmentation recipe validated by the
5-fold evaluation, and does NOT report an EER/accuracy number -- there's no
held-out data left to measure one honestly. Trust the numbers evaluate_5fold.py
already gave you as the expected performance of this recipe; this script just
bakes that recipe into a checkpoint you can actually use.

Run from inside src/:
    python train_final.py
"""

import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from dataset_224 import PalmVeinDataset
from split_utils import discover_subjects
from ResNet18_32 import ResNet18_32
from supcon_loss import SupConLoss
from pk_sampler import PKSampler

PROCESSED_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "model.pt")

# Same recipe as evaluate_5fold.py / train_supcon_step2.py -- see
# DOCUMENTATION.md section 5 for why each of these was chosen.
P, K = 12, 4
BATCHES_PER_EPOCH = 30
EPOCHS = 15
LR = 1e-4
TEMPERATURE = 0.1
DROPOUT_P = 0.5
EMBED_DIM = 32


def freeze_all_but_layer4(model):
    for param in model.model.parameters():
        param.requires_grad = False
    for param in model.model.layer4.parameters():
        param.requires_grad = True
    for param in model.model.fc.parameters():
        param.requires_grad = True


def add_dropout_head(model, p=0.5, embed_dim=32):
    model.model.fc = nn.Sequential(nn.Dropout(p=p), nn.Linear(512, embed_dim))
    for param in model.model.fc.parameters():
        param.requires_grad = True


def set_train_mode_frozen_bn(model):
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()


def main():
    subjects = discover_subjects(PROCESSED_ROOT)
    print(f"Training on ALL {len(subjects)} subjects (no held-out test set).")

    train_ds = PalmVeinDataset(root=PROCESSED_ROOT, included_subjects=subjects, mode="train")
    train_labels = [lab for _, lab in train_ds.samples]
    # subject folder name <-> integer label, so verify.py can report results
    # by subject name instead of an opaque integer.
    label_to_subject = {i: s for i, s in enumerate(sorted(subjects))}

    model = ResNet18_32()
    freeze_all_but_layer4(model)
    add_dropout_head(model, p=DROPOUT_P, embed_dim=EMBED_DIM)
    set_train_mode_frozen_bn(model)

    criterion = SupConLoss(temperature=TEMPERATURE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    sampler = PKSampler(train_labels, P=min(P, len(subjects)), K=K,
                         batches_per_epoch=BATCHES_PER_EPOCH)

    print(f"Training: P={P} K={K} (batch={P*K}), {BATCHES_PER_EPOCH} batches/epoch, {EPOCHS} epochs")
    t0 = time.time()
    for epoch in range(EPOCHS):
        epoch_losses = []
        for batch_idx in sampler:
            imgs = torch.stack([train_ds[i][0] for i in batch_idx])
            labels = torch.tensor([train_ds[i][1] for i in batch_idx])
            embeddings = model(imgs)
            loss = criterion(embeddings, labels)
            assert torch.isfinite(loss), f"epoch {epoch}: loss is NaN/Inf"
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        if epoch % 3 == 0 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch:3d}  loss={sum(epoch_losses)/len(epoch_losses):.4f}  "
                  f"elapsed={time.time()-t0:.0f}s")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "label_to_subject": label_to_subject,
            "embed_dim": EMBED_DIM,
            "dropout_p": DROPOUT_P,
        },
        CHECKPOINT_PATH,
    )
    print(f"\nSaved checkpoint to {CHECKPOINT_PATH}")
    print("Next: enroll real palms and verify against them with verify.py "
          "(see README.md / DOCUMENTATION.md).")


if __name__ == "__main__":
    main()
