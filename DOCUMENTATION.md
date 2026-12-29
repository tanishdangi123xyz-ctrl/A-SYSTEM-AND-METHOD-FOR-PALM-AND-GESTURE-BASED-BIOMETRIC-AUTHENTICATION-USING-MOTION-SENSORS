# Palm Vein Authentication — Project Documentation

This document explains the whole system end to end: what it is, how to set it up and run it, how the model and training actually work, how it was evaluated, and exactly where every reported number comes from. It's written so that someone who has never seen this repo before can pick it up and reproduce the results.

---

## 1. What this project is

A palm-vein biometric **verification** system: given two palm-vein images, decide whether they're the same person's palm or two different palms. It's trained with a CNN embedding model (ResNet-18 backbone) and a contrastive loss (SupCon), not a closed-set classifier — this matters because the model must work on palms it has never seen during training (open-set verification), which is the realistic deployment scenario (a new user enrolling later).

### The dataset

- **60 subject folders**, 5 images each → 300 images total.
- These 60 "subjects" are actually **30 real people's two hands**, each hand treated as an independent identity/class (`subject001`...`subject060`). This was a deliberate choice to get more classes to train with, since 30 people was considered too few.
- Captured on the author's own hardware (`tools/capture_palm_vein.py`), cropped to a fixed region (`tools/crop_all.py`, `configs/crop_coords.txt`: x=442, y=117, w=628, h=612), and optionally CLAHE-enhanced (`tools/apply_clahe.py`).
- `data/raw/manifest.csv` records subject_id, filename, filepath, and capture timestamp for every image.
- Processed images live in `data/processed/subjectNNN/sample_NNN.png` (224×224 pipeline; a `data/processed_448` variant also exists for a higher-resolution pipeline, unused by the current scripts).

### Why open-set verification, not classification

A closed-set classifier can only recognize the exact identities it was trained on. A real authentication system must accept a new person's palm at enrollment time without retraining. So the model is trained to produce an **embedding** (a point on a unit hypersphere) such that two images of the *same* palm land close together and two images of *different* palms land far apart — regardless of whether that palm was in the training set. Verification at run time is then just: embed both images, compute cosine similarity, compare to a threshold.

---

## 2. Requirements

- Python 3.14 (the project's `venv/` was built against this; any recent Python 3.10+ should work)
- Packages: `torch`, `torchvision`, `Pillow` (PIL), `numpy`
  - Install with:
    ```
    pip install torch torchvision pillow numpy
    ```
  - (No `requirements.txt` exists in the repo yet — these four packages are everything `src/*.py` imports.)
- No GPU required. Everything here was trained and evaluated on CPU; it's a small model (ResNet-18, partially frozen) on 300 images, so each fold takes a few minutes on a laptop CPU.

### Project layout (what matters for running this)

```
palmvein/
├── data/
│   ├── raw/               # original captures + manifest.csv
│   ├── cropped/           # cropped, pre-CLAHE
│   ├── processed/         # final 224x224 images used for training — subjectNNN/sample_NNN.png
│   └── processed_448/     # 448px variant (not used by current training scripts)
├── configs/
│   └── crop_coords.txt    # fixed crop rectangle used by tools/crop_all.py
├── tools/
│   ├── capture_palm_vein.py
│   ├── crop_all.py
│   ├── crop_picker.py
│   └── apply_clahe.py
├── src/
│   ├── dataset_224.py         # PalmVeinDataset — loads data/processed, applies transforms
│   ├── split_utils.py         # discover_subjects(), make_folds() — subject-disjoint 5-fold split
│   ├── ResNet18_32.py          # the backbone: ImageNet-pretrained ResNet-18 -> 32-dim embedding
│   ├── ResNet18_64.py          # same, 64-dim embedding (unused by current scripts)
│   ├── supcon_loss.py          # the loss function (SupCon)
│   ├── pk_sampler.py           # P-K batch sampler needed by SupCon
│   ├── train_supcon_step2.py   # single-fold training + overfitting diagnostic run
│   └── evaluate_5fold.py       # THE main script — full 5-fold cross-validated evaluation
└── notebooks/
    └── palm_vein_metric_learning.ipynb   # the earlier triplet-loss baseline this design mirrors
```

---

## 3. How to run it

### Running the full evaluation (this produces the headline numbers)

```bash
cd src
python evaluate_5fold.py
```

This is the one script that matters if you just want the result: it trains **5 separate models from scratch** (one per fold) and prints a summary table at the end. On a laptop CPU, each fold takes a few minutes, so expect the whole run to take roughly 10–20 minutes.

### Running a single-fold diagnostic run (optional, for debugging/overfitting checks)

```bash
cd src
python train_supcon_step2.py
```

This trains **only fold 0** but additionally tracks and prints train-subject vs. test-subject EER every 3 epochs, so you can see whether the model is overfitting as training progresses (see §6). It also saves `src/score_distributions.pt` (the raw genuine/impostor similarity scores, for later inspection/plotting).

### Regenerating the fold split (not normally needed)

`src/split_utils.py` can be run directly to regenerate and save a `splits.json` with a fixed seed. **You don't need to do this** — `train_supcon_step2.py` and `evaluate_5fold.py` both call `discover_subjects()` + `make_folds()` live with a fixed seed (42), so the split is already deterministic and reproduced identically every run without needing a saved file.

---

## 4. How the model works, in detail

### 4.1 The backbone (`src/ResNet18_32.py`)

A standard `torchvision` ResNet-18, pretrained on ImageNet, with its final classification layer replaced:

```python
self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
self.model.fc = nn.Linear(512, 32)
```

So the network takes a 224×224×3 image and outputs a raw 32-dimensional vector, which is then L2-normalized (`F.normalize`) so every embedding lands exactly on the unit hypersphere. Once normalized, the dot product between any two embeddings is exactly their cosine similarity — this is what both the loss function and the verification score are built on.

**Why ResNet-18 and not something custom/lighter:** it's what the existing triplet-loss baseline notebook (`notebooks/palm_vein_metric_learning.ipynb`) already used. Reusing it keeps the SupCon run comparable to that baseline and avoids introducing a second confound (new architecture + new loss at the same time).

### 4.2 Why most of the network is frozen

With only ~240 training images (48 subjects × 5 images, after holding out 12 subjects per fold), fine-tuning all ~11M parameters of ResNet-18 overfits almost immediately. The fix, copied directly from the existing triplet-loss notebook's `EmbeddingNet`:

```python
def freeze_all_but_layer4(model):
    for param in model.model.parameters():
        param.requires_grad = False
    for param in model.model.layer4.parameters():
        param.requires_grad = True
    for param in model.model.fc.parameters():   # the new head
        param.requires_grad = True
```

Only the last residual block (`layer4`) and the new 512→32 head are trainable. Everything earlier in the network keeps its ImageNet features (general edge/texture detectors), which transfer reasonably well to vein-pattern images without needing to be relearned from 240 images.

Printed at the start of a run: roughly **15% of the network's parameters are trainable** (layer4 + head), the rest are frozen.

### 4.3 Dropout on the head

```python
def add_dropout_head(model, p=0.5, embed_dim=32):
    model.model.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(512, embed_dim))
```

Added for the same reason the triplet baseline has it: even with most of the network frozen, 240 images is little enough that the trainable part (layer4 + head) still overfits without regularization. This was confirmed directly — see §6.

### 4.4 BatchNorm forced into eval mode during training

```python
def set_train_mode_frozen_bn(model):
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()
```

Normally `model.train()` lets BatchNorm layers update their running mean/variance from each batch. With tiny, class-imbalanced batches (P=12 identities × K=4 images = 48 samples per batch, drawn from a 60/240-image pool), those per-batch statistics are noisy and unrepresentative. Keeping BatchNorm's running stats frozen at their ImageNet-pretrained values (by forcing `.eval()` on just those layers, while the rest of the model stays in `.train()` mode for gradient purposes) avoids corrupting those stats. Again, this mirrors the existing triplet notebook exactly.

### 4.5 The loss function: Supervised Contrastive Loss (SupCon)

File: `src/supcon_loss.py`. This is the `L_out` formulation from Khosla et al., *Supervised Contrastive Learning* (NeurIPS 2020).

**Why SupCon and not ArcFace/CosFace/softmax classification:** those margin-softmax losses need to learn one reliable "prototype" weight vector per class. With only 4–5 images per identity, a per-class prototype is too noisy to estimate well, and the margin mechanism ends up reinforcing overfitting to that unreliable prototype rather than correcting it. SupCon instead compares samples *to each other* within a batch — no per-class prototype is ever learned — so it degrades much more gracefully with very few images per class.

**What it actually computes**, given a batch of embeddings and their identity labels:

1. Normalize every embedding to the unit sphere, compute the full pairwise cosine-similarity matrix for the batch.
2. For every anchor image, its *positives* are every other image in the batch with the same identity label; everything else in the batch is a *negative*.
3. For each anchor, the loss is (up to a temperature-scaled softmax) the negative log-probability of its positives relative to all other samples in the batch — pulling same-identity embeddings together and pushing different-identity embeddings apart, averaged over however many positives that anchor has in this batch.
4. Temperature (`τ = 0.1` here) controls how sharply the loss focuses on the *hardest* negatives/positives in the batch — lower temperature means harder, more aggressive mining, without needing any explicit "find the hardest triplet" search step (unlike the triplet-loss baseline, which must mine hard triplets explicitly).

### 4.6 The P-K batch sampler (`src/pk_sampler.py`)

SupCon needs multiple images of the same identity inside every batch, or an anchor has zero positives to learn from. A normal shuffled `DataLoader` batch wouldn't guarantee that with 60 identities and small batches. `PKSampler` builds every batch by picking `P=12` identities and `K=4` images per identity (batch size 48), guaranteeing every identity in the batch has 3 positives available to every anchor.

---

## 5. How it was trained

Both `train_supcon_step2.py` and `evaluate_5fold.py` use the same training recipe (the second is just the first, run once per fold, without the extra diagnostics):

| Setting | Value | Why |
|---|---|---|
| Backbone | ResNet-18, ImageNet-pretrained | matches existing triplet baseline |
| Frozen layers | everything except `layer4` + head | ~240 images can't fine-tune 11M params |
| Head | `Dropout(0.5)` → `Linear(512, 32)` | regularization; matches triplet baseline |
| BatchNorm | forced to eval mode during training | tiny/skewed batches corrupt running stats |
| Loss | SupCon, `temperature = 0.1` | see §4.5 |
| Batch composition | P=12 identities × K=4 images = 48/batch | SupCon needs same-identity pairs per batch |
| Batches per epoch | 30 | |
| Epochs | 15 | see overfitting discussion below |
| Optimizer | Adam, `lr = 1e-4`, only on trainable params | |
| Augmentation (train only) | grayscale→3ch, random rotation ±180°, random affine zoom 90–100%, color jitter (brightness/contrast ±30%), ImageNet normalization | palms can be placed at any rotation/distance on a scanner; no augmentation at eval time so scores are reproducible |

**Why 15 epochs, not 40:** an earlier run at 40 epochs showed train-subject EER hit exactly 0% by epoch 20 and stayed there for the remaining 20 epochs, while test-subject EER plateaued/oscillated between roughly 2.5%–5.0% with no further real improvement after about epoch 5 — a textbook overfitting signature (the model keeps "memorizing" its own training images long after it has stopped learning anything that generalizes to unseen palms). Epochs were cut back to 15, and dropout was added to the head, specifically in response to this finding.

**Each of the 5 folds trains a brand-new model from scratch** (`train_one_fold()` in `evaluate_5fold.py` creates a fresh `ResNet18_32()` every time) — no weights or state are carried over between folds. This is required: if a model that had already seen fold 0's test subjects during an earlier fold's training was then reused, its "test" result for a later fold would be contaminated by prior exposure.

---

## 6. How it was tested — and why the split is set up the way it is

### 6.1 Subject-disjoint 5-fold cross-validation (`src/split_utils.py`)

`make_folds()` shuffles all 60 subject folder names with a **fixed seed (42)**, splits them into 5 equal groups of 12, and for each fold uses one group of 12 as the *test* subjects and the remaining 48 as the *train* subjects. Critically: **a subject's images only ever appear entirely in train or entirely in test for a given fold, never split between them.** This is what makes it a fair test of open-set verification — if a subject's images were split across train/test, the model could "recognize" that specific palm's images rather than genuinely generalizing, and the resulting accuracy would be inflated and meaningless for judging performance on a palm the model has truly never seen.

Running all 5 folds means every one of the 60 subjects gets used as a test subject exactly once (across the 5 runs), while never being a test subject in a fold where it was also in that fold's training set — so the 5-fold mean is a reasonable estimate of expected performance on a genuinely new palm, rather than a single lucky/unlucky split.

**A known, unresolved caveat:** the 60 "subjects" are actually only 30 real people's two hands. The current split shuffles and groups all 60 folder names independently — it does not guarantee that a person's left and right palm folders always land in the same group. If they land in different groups, a given person's *other* hand's images can appear in the training set for a fold where their *first* hand is in the test set. This is **not** vein-pattern leakage (a person's two palms have anatomically independent vein patterns, so the model cannot "recognize" one from having seen the other's veins) — but it is a possible route for the model to partially key on shared *non-vein* cues from the same person and same capture setup (skin tone, hand geometry/size, lighting/session artifacts), which could make the reported numbers slightly optimistic relative to a strictly person-disjoint split. Fixing this would require re-grouping subjects by person first and then assigning whole person-groups (both hands together) to folds — this has not been implemented, because the subject-folder-to-person mapping needed to do it correctly hasn't been pinned down.

### 6.2 The overfitting check (`train_supcon_step2.py` only)

Every 3 epochs, in addition to evaluating on the real held-out test subjects, the script also re-evaluates on the *training* subjects' own images — but using the deterministic `eval_transform` (no random augmentation), via a separate `train_probe_ds`. Comparing "train subjects, no augmentation" EER against "test subjects" EER over the course of training is what revealed the overfitting pattern described in §5: if train EER collapses to near-zero quickly while test EER stops improving, the model is fitting the specific training images rather than learning something that transfers.

### 6.3 What `evaluate_open_set()` actually computes, per fold

For the 12 held-out subjects (60 images), it:
1. Embeds every image (no augmentation).
2. Computes the full pairwise cosine-similarity matrix between all 60 embeddings.
3. Splits all pairs into **genuine pairs** (same identity, i.e. the same palm) and **impostor pairs** (different identities) — ignoring self-pairs.
4. From the genuine and impostor similarity distributions, computes every metric described in §7.

With 12 test subjects × 5 images = 60 images per fold, that's `60×59 = 3540` ordered pairs; of those, each subject contributes `5×4=20` genuine ordered pairs (`12×20=240` genuine pairs total) and the rest, `3540−240=3300`, are impostor pairs, per fold. (Summed across all 5 folds, that's the ~16,500 impostor-pair comparisons referenced in earlier discussion of this project: `3300 × 5 = 16,500`.)

---

## 7. The metrics — what each one means and why it was chosen

Biometric verification doesn't have a single "accuracy" number the way a classifier does, because performance depends entirely on where you set the acceptance threshold on the similarity score. These metrics exist specifically to describe that tradeoff rather than hide it behind one number.

- **Genuine / impostor similarity distributions** — the raw cosine similarities for same-palm pairs vs. different-palm pairs. Every other metric below is derived from comparing these two distributions.

- **d' (decidability index)** — `|mean_genuine − mean_impostor| / sqrt((var_genuine + var_impostor)/2)`. A single number summarizing how well-separated the two distributions are, independent of any specific threshold. Useful for comparing runs/epochs at a glance, but it's a summary statistic, not a deployment-relevant number by itself (two distributions can have the same d' but very different FAR/FRR tradeoffs if their variances differ a lot).

- **EER (Equal Error Rate)** — the point where the False Accept Rate (impostors wrongly let in) equals the False Reject Rate (genuine palms wrongly turned away), found by sweeping the threshold across `[-1, 1]` and locating where the FAR and FRR curves cross. EER is the standard way biometric systems are reported in research and industry because it's threshold-independent in the sense that it picks the single "balanced" operating point, making different systems/papers comparable.

- **Accuracy @ EER** — simply `1 − EER`, expressed as a percentage, since "accuracy" in the colloquial sense maps most directly onto the EER operating point.

- **FRR @ 1% FAR**, and the matching **Accuracy @ 1% FAR** (`1 − FRR`) — EER answers "what's the best balanced point," but a real deployment usually wants to fix an acceptable false-accept rate and ask what rejection rate that costs. 1% FAR is a common, stricter-than-EER reference point: "if we only ever let through 1 in 100 impostor attempts, how often do we correctly accept a genuine palm?"

- **GenAcc@0FAR (genuine acceptance at zero *observed* false accepts)** — the threshold is set at the single highest similarity score seen among all impostor pairs actually tested in that fold (`zero_far_threshold = imp.max()`), by construction letting through none of the impostor pairs that were measured. `GenAcc@0FAR` is then the fraction of genuine pairs that still get accepted at that same strict line. **This is an empirical, dataset-specific zero, not a mathematical guarantee of 0% FAR against unseen future impostors** — with a finite test set, you can only ever observe "zero failures out of the N impostor pairs tested," never prove the true failure rate is exactly zero. (A standard way to bound that uncertainty: the "rule of three" says that observing zero failures in `n` trials gives roughly 95% confidence that the true failure rate is below `3/n`; with ~16,500 impostor pairs tested across all 5 folds combined, that's an upper bound around `3/16500 ≈ 0.018%` true FAR — small, but not literally zero.) This metric was added specifically because the project's requirement was "0 false positives," and it's the honest, falsifiable version of that requirement: it reports both the strict threshold needed and the real genuine-acceptance cost of enforcing it, rather than asserting a guarantee that can't actually be proven from a few hundred images.

**On "0 false positives" and "≥90% accuracy" together:** these two targets can't both hold on this model. FRR is non-decreasing as the threshold is tightened toward 0% FAR — tightening the threshold can only ever reject *more* genuine attempts, never fewer. Already at the much looser 1% FAR target the model's accuracy is well below 90%, so pushing the threshold stricter still, to 0% FAR, can only push accuracy down further, never up to 90%. Whichever of the two is kept, the other must be relaxed.

**Caveat that applies to every number above:** these results are specific to this dataset, sensor, preprocessing, and evaluation protocol. They are **not** directly comparable to numbers reported in palm-vein papers or commercial products, which use different capture hardware, much larger datasets, and sometimes different definitions of "subject" or "trial."

---

## 8. Where the numbers come from

Every metric in §7 is produced by running:
```
cd src && python evaluate_5fold.py
```
which prints, per fold, a line like:
```
fold 0 result: EER=X.XX%  (accuracy@EER=XX.XX%)  FRR@1%FAR=X.XX%  (accuracy@1%FAR=XX.XX%)  d'=X.XXX
fold 0 0-observed-FAR: threshold=X.XXX (tested against 3300 impostor pairs)  genuine acceptance at that threshold=XX.XX%
```
and then a final summary table across all 5 folds with **mean** and **std** for every metric, plus a plain-language verdict banded on the mean EER (the bands and their wording are defined directly in `evaluate_5fold.py`'s `main()`).

### Latest run (2026-10-03)

```
Fold  EER %     Acc@EER %   FRR@1%FAR %   Acc@1%FAR %   d’      GenAcc@0FAR %
0     3.24      96.76       5.83          94.17         3.058   85.83
1     4.36      95.64       16.67         83.33         2.775   52.50
2     7.51      92.49       40.83         59.17         2.931   50.00
3     13.30     86.70       37.50         62.50         2.011   41.67
4     8.17      91.83       39.17         60.83         2.103   47.50
------------------------------------------------------------------------------
mean  7.32      92.68       28.00         72.00         2.575   55.50
std   3.94      3.94        15.81         15.81         0.485   17.43
```

Read as: across the 5 held-out folds (12 never-seen subjects each), mean EER was **7.32% (± 3.94%)**, i.e. roughly **92.68% accuracy at the balanced EER threshold**. At the stricter 1% FAR operating point, accuracy drops to **72.00%** — rejecting more genuine palms in exchange for letting through fewer impostors. Forcing the threshold up to the point where *zero* of the 3,300-per-fold impostor pairs tested were ever accepted (the "0 observed false positives" line, §7) still let through a genuine palm on average **55.50% (± 17.43%)** of the time — this is the real, measured cost of a strict zero-false-positive requirement on this dataset, not a guarantee it will hold against impostors the model hasn't seen.

This run reproduces the same overall band as the earlier run documented below (workable prototype, not yet deployment-ready), but lands a bit worse on mean EER (7.32% vs. the 6.49%/7.65% seen in earlier reruns) — consistent with the run-to-run noise already flagged, not a regression in the code. The same fold-order pattern shows up again: fold 0 is comfortably the best (EER 3.24%, GenAcc@0FAR 85.83%) and fold 3 comfortably the worst (EER 13.30%, GenAcc@0FAR 41.67%) — see §9, this remains unexplained and unresolved.

### Run-to-run variability

Any specific number quoted outside of a fresh run (in chat, in a message, in a slide) was read directly off one particular run's printed output — re-running the script will shift the numbers somewhat, because:
- Model initialization (the new head's random weights) is not seeded identically run-to-run.
- `PKSampler`'s batch composition each epoch is randomized and not separately seeded from the model init.

Observed fold-to-fold EER has ranged roughly 3%–13% depending on the fold and the run, with the 5-fold mean itself shifting by a few percentage points between otherwise-identical reruns (6.49% → 7.65% → 7.32% across three runs so far). Treat any single reported number as an estimate with that much run-to-run noise, not an exact, reproducible constant — the fixed subject split (seed 42) controls *which* 48/12 subjects are used, but not the randomness inside training itself.

---

## 9. Known limitations / open items

- **Person-level confound** (§6.1): the 60 subjects are 30 people's two hands, and folds are not currently guaranteed to be person-disjoint. Fixing this needs the actual subject-folder → person mapping, which hasn't been pinned down yet.
- **Fold-to-fold variance is large** and only partially explained; folds 3/4 have been observed to underperform folds 0/1 in some runs. Brightness/contrast and registration consistency were checked and ruled out as explanations; a proper diagnosis would need an embedding-space pairwise-similarity analysis with an actual trained model, not yet done.
- **No hyperparameter tuning has been run yet** — temperature, weight decay, P/K composition, embedding dimension, and an optional margin term (already supported as a hook in the loss, unused here) are all candidates for improving separation, listed in priority order but untested.
- **Small test set per fold** (12 subjects, 60 images) means every metric above — especially EER and GenAcc@0FAR — carries meaningful sampling uncertainty; treat all numbers as "this small dataset's estimate," not a precise claim about true deployed performance.
