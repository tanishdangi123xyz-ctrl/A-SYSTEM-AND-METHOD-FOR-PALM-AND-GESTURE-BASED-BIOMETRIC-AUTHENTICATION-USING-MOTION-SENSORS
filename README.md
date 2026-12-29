# palmvein

Palm-vein biometric verification: CNN embeddings (ResNet-18 backbone) trained with Supervised Contrastive Loss (SupCon), evaluated with subject-disjoint 5-fold open-set cross-validation.

See **[DOCUMENTATION.md](./DOCUMENTATION.md)** for everything: how the model and training work, how it was tested, what each metric means and why, and where the reported numbers come from.

## Setup

```bash
pip install torch torchvision pillow numpy
cd src
```

## Use the model (enroll + verify a palm)

This is the normal "it's already trained, I just want to check a palm" path.

**1. Get a trained checkpoint**, if you don't have one yet:
```bash
python train_final.py
```
This trains on all 60 subjects and saves weights to `checkpoints/model.pt`. Only needs to be run once (or whenever you want to retrain).

**2. Enroll a palm** — register one or more images of a palm under a subject id:
```bash
python verify.py enroll --subject-id alice_left --images path/to/img1.png path/to/img2.png
```

**3. Check a new image against an enrolled subject:**
```bash
python verify.py check --subject-id alice_left --image path/to/new_capture.png
```
Prints the cosine similarity and an ACCEPT/REJECT verdict against a threshold (`--threshold`, default `0.5`). The right threshold depends on how strict you want to be about false accepts vs. false rejects — see [DOCUMENTATION.md §7](./DOCUMENTATION.md#7-the-metrics--what-each-one-means-and-why-it-was-chosen) before relying on any specific threshold.

**List who's enrolled:**
```bash
python verify.py list
```

## Train / evaluate the model

Only needed if you're changing the model itself or re-measuring how well it generalizes — not needed just to use it.

```bash
python evaluate_5fold.py      # full 5-fold cross-validated evaluation (headline numbers)
python train_supcon_step2.py  # single-fold run with overfitting diagnostics
```

See [DOCUMENTATION.md](./DOCUMENTATION.md) for the full explanation of training, evaluation, and metrics.
