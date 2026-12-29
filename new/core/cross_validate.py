"""
core/cross_validate.py
----------------------
5-fold, subject-disjoint cross-validation with an OUT-OF-SAMPLE threshold.

Every subject folder is its own person (left and right palm are independent
subjects), so folds are plain subject-level splits of the 60 folders.

Why this exists
---------------
evaluate.py reports false positives at one fixed threshold that was chosen
after looking at the same test scores (0.95 sits just above the highest
impostor score, so 0 false positives is true by construction). That number
says nothing about what a threshold chosen in advance would do.

This script removes that circularity:

  1. Train a fresh model for each of the 5 folds (12 unseen test subjects each).
  2. Collect genuine / impostor cosine scores on each fold's test subjects.
  3. For each fold i, choose the threshold ONLY from the other four folds'
     impostor scores (leave-one-fold-out), then count false accepts and false
     rejects on fold i, which played no part in choosing it.
  4. Sum those out-of-sample counts over all five folds. That is the number
     to quote.
  5. Choose the DEPLOYMENT threshold from all five folds pooled and save it to
     cv_results/threshold.json, which authenticate.py reads.

Pairs are counted once (unordered): 60 test images per fold give
12 * C(5,2) = 120 genuine and C(60,2) - 120 = 1650 impostor pairs per fold,
so 600 genuine and 8250 impostor pairs over five folds.

Tuning flags (all default to the baseline run, so no flag = same experiment as before):
    --rotation 30 --temperature 0.05 --epochs 8 --unfreeze layer3 --embed-dim 64
    --dropout 0.3 --lr 3e-4 --P 12 --K 4 --seed 7 --out-dir some/other/dir
Use a different --out-dir per experiment so threshold.json (read by authenticate.py)
is not overwritten. new/core/sweep.py does this for you.

Usage (from the repo root or anywhere):
    python new/core/cross_validate.py                 # full run, 15 epochs/fold
    python new/core/cross_validate.py --resume        # reuse folds finished earlier
    python new/core/cross_validate.py --epochs 1 --batches-per-epoch 2   # plumbing smoke test only
"""

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

CORE_DIR = Path(__file__).resolve().parent
NEW_DIR = CORE_DIR.parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from Model import Model, UNFREEZE_CHOICES
from PalmVeinDataset import PalmVeinDataset
from PKSampler import PKSampler
from SupervisedContrastiveLoss import SupervisedContrastiveLoss
from split_utils import make_kfold_splits

SEED = 42          # default training seed
SPLIT_SEED = 42    # fold membership; never changes, so every experiment sees the same folds
K_FOLDS = 5
P, K = 12, 4
LR = 1e-4
TEMPERATURE = 0.1
# Target false-accept rates to calibrate for. 0.0 means "no false accept observed
# on the calibration data", which is the strict version of "0 false positives".
TARGET_FARS = [0.01, 0.001, 0.0]

# Config keys added after the baseline run, with the values that run effectively used.
# Lets --resume still reuse baseline fold caches that predate these keys.
NEW_DEFAULTS = {"rotation": 180.0, "dropout": 0.5, "embed_dim": 32, "unfreeze": "layer4"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def far_key(target: float) -> str:
    """JSON key for a target FAR: '0.01', '0.001', '0'."""
    return "0" if target == 0 else f"{target:g}"


def threshold_for_far(impostor_scores: np.ndarray, target_far: float) -> float:
    """
    Smallest threshold t such that, on these impostor scores, at most
    floor(target_far * n) of them satisfy score >= t. With target_far = 0 the
    threshold sits just above the highest impostor score seen.
    """
    s = np.sort(np.asarray(impostor_scores, dtype=np.float64))[::-1]  # descending
    n = len(s)
    allowed = int(math.floor(target_far * n))
    if allowed >= n:
        return float(s[-1])
    return float(np.nextafter(s[allowed], np.inf))


def upper_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """
    One-sided 95% upper bound on a rate after seeing k events in n trials.
    Exact for k = 0 ("rule of three"), Wilson score bound otherwise.
    Treat it as optimistic: pairs share images, so they are not independent.
    """
    if n == 0:
        return float("nan")
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    z = 1.6448536269514722  # one-sided 95%
    p = k / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + margin) / (1 + z * z / n)


def pair_scores(emb: np.ndarray, labels: np.ndarray):
    """Genuine / impostor cosine scores over unordered pairs (i < j)."""
    sim = emb @ emb.T
    iu, ju = np.triu_indices(len(labels), k=1)
    same = labels[iu] == labels[ju]
    vals = sim[iu, ju]
    return vals[same], vals[~same]


def eer_and_threshold(gen: np.ndarray, imp: np.ndarray):
    ths = np.linspace(-1.0, 1.0, 2001)
    far = np.mean(imp[:, None] >= ths, axis=0)
    frr = np.mean(gen[:, None] < ths, axis=0)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0), float(ths[i])


def d_prime(gen: np.ndarray, imp: np.ndarray) -> float:
    denom = math.sqrt((gen.var(ddof=1) + imp.var(ddof=1)) / 2.0)
    return float(abs(gen.mean() - imp.mean()) / denom) if denom > 0 else 0.0


# --------------------------------------------------------------------------- #
# Train one fold, score its held-out subjects
# --------------------------------------------------------------------------- #
def train_fold(fold, device, data_dir, cfg):
    epochs = cfg["epochs"]
    set_seed(cfg["seed"])  # same seed every fold -> reruns are comparable
    train_ds = PalmVeinDataset(root_dir=data_dir, subjects=fold["train_subjects"], is_train=True,
                               rotation_degrees=cfg["rotation"])
    sampler = PKSampler(train_ds.labels, P=min(cfg["P"], len(train_ds.subjects)), K=cfg["K"],
                        batches_per_epoch=cfg["batches_per_epoch"])
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)

    model = Model(dropout_p=cfg["dropout"], embed_dim=cfg["embed_dim"],
                  unfreeze=cfg["unfreeze"]).to(device)
    criterion = SupervisedContrastiveLoss(temperature=cfg["temperature"])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])

    model.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        losses = []
        for images, labels, _names in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise ValueError(f"fold {fold['fold']} epoch {epoch}: non-finite loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(f"    epoch {epoch:2d}/{epochs}  loss={np.mean(losses):.4f}  elapsed={time.time() - t0:.0f}s",
                  flush=True)
    return model


def score_fold(model, fold, device, data_dir):
    test_ds = PalmVeinDataset(root_dir=data_dir, subjects=fold["test_subjects"], is_train=False)
    loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
    model.eval()
    chunks = []
    with torch.no_grad():
        for images, _labels, _names in loader:
            e = torch.nn.functional.normalize(model(images.to(device)), p=2, dim=1)
            chunks.append(e.cpu().numpy().astype(np.float64))
    emb = np.concatenate(chunks, axis=0)
    labels = np.array(test_ds.labels)
    return pair_scores(emb, labels)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description="5-fold CV with out-of-sample threshold selection")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batches-per-epoch", type=int, default=30)
    ap.add_argument("--rotation", type=float, default=NEW_DEFAULTS["rotation"],
                    help="max training rotation in degrees, +/- (0 = off)")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE, help="SupCon temperature")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--dropout", type=float, default=NEW_DEFAULTS["dropout"])
    ap.add_argument("--embed-dim", type=int, default=NEW_DEFAULTS["embed_dim"])
    ap.add_argument("--unfreeze", choices=UNFREEZE_CHOICES, default=NEW_DEFAULTS["unfreeze"],
                    help="how much of the backbone is trained")
    ap.add_argument("--P", type=int, default=P, help="identities per batch")
    ap.add_argument("--K", type=int, default=K, help="images per identity per batch")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed (folds stay fixed)")
    ap.add_argument("--data-dir", type=str, default=str(NEW_DIR / "data" / "processed"))
    ap.add_argument("--out-dir", type=str, default=str(NEW_DIR / "cv_results"))
    ap.add_argument("--resume", action="store_true",
                    help="reuse fold scores saved by an earlier run with identical settings")
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    device = get_device()

    config = {"seed": args.seed, "k": K_FOLDS, "epochs": args.epochs,
              "batches_per_epoch": args.batches_per_epoch, "P": args.P, "K": args.K,
              "lr": args.lr, "temperature": args.temperature,
              "rotation": float(args.rotation), "dropout": args.dropout,
              "embed_dim": args.embed_dim, "unfreeze": args.unfreeze}

    folds = make_kfold_splits(k=K_FOLDS, seed=SPLIT_SEED, data_dir=data_dir)
    print(f"Device: {device}   Settings: {config}")
    print(f"Subjects: {sum(len(f['test_subjects']) for f in folds)}  "
          f"(each folder = its own person; left/right palms are independent subjects)")

    gens, imps = [], []
    for fold in folds:
        i = fold["fold"]
        cache = out_dir / f"fold{i}_scores.npz"
        if args.resume and cache.exists():
            z = np.load(cache, allow_pickle=False)
            if {**NEW_DEFAULTS, **json.loads(str(z["config"]))} == config:
                print(f"\n--- Fold {i}: reusing saved scores ({cache.name}) ---")
                gens.append(z["gen"]); imps.append(z["imp"])
                continue
            print(f"\n--- Fold {i}: saved scores were made with different settings, retraining ---")
        print(f"\n--- Fold {i}: train {len(fold['train_subjects'])} / test {len(fold['test_subjects'])} subjects ---")
        t0 = time.time()
        model = train_fold(fold, device, data_dir, config)
        gen, imp = score_fold(model, fold, device, data_dir)
        np.savez(cache, gen=gen, imp=imp, config=json.dumps(config))
        gens.append(gen); imps.append(imp)
        print(f"    fold {i} done in {time.time() - t0:.0f}s  "
              f"({len(gen)} genuine / {len(imp)} impostor pairs)")

    # ---------------- per-fold summary (threshold-free numbers) -------------- #
    print("\n" + "=" * 78)
    print("PER-FOLD (threshold-free)")
    print("=" * 78)
    print(f"{'fold':<6}{'EER %':<10}{'d prime':<10}{'genuine pairs':<16}{'impostor pairs':<16}{'top impostor':<14}")
    eers = []
    for i, (g, m) in enumerate(zip(gens, imps)):
        e, _ = eer_and_threshold(g, m)
        eers.append(e)
        print(f"{i:<6}{e * 100:<10.2f}{d_prime(g, m):<10.3f}{len(g):<16}{len(m):<16}{m.max():<14.4f}")
    print(f"mean EER {np.mean(eers) * 100:.2f}%  (std {np.std(eers, ddof=1) * 100:.2f})")

    # ------------- leave-one-fold-out threshold, scored on the held-out fold -- #
    print("\n" + "=" * 78)
    print("OUT-OF-SAMPLE: threshold chosen from the OTHER four folds, applied to the held-out fold")
    print("=" * 78)
    n_gen_total = sum(len(g) for g in gens)
    n_imp_total = sum(len(m) for m in imps)
    summary = {}
    for target in TARGET_FARS:
        label = "no false accept on calibration folds" if target == 0 else f"target FAR {target * 100:g}%"
        print(f"\n[{label}]")
        print(f"{'fold':<6}{'threshold':<12}{'false accepts':<18}{'false rejects':<18}")
        fa_total = fr_total = 0
        frr_per_fold = []
        for i in range(len(folds)):
            others = np.concatenate([m for j, m in enumerate(imps) if j != i])
            tau = threshold_for_far(others, target)
            fa = int(np.sum(imps[i] >= tau))
            fr = int(np.sum(gens[i] < tau))
            fa_total += fa; fr_total += fr
            frr_per_fold.append(fr / len(gens[i]))
            print(f"{i:<6}{tau:<12.4f}{f'{fa} / {len(imps[i])}':<18}{f'{fr} / {len(gens[i])}':<18}")
        far_oos = fa_total / n_imp_total
        frr_oos = fr_total / n_gen_total
        summary[far_key(target)] = {
            "target_far": target,
            "false_accepts": fa_total, "impostor_pairs": n_imp_total,
            "oos_far": far_oos, "oos_far_upper95": upper_bound(fa_total, n_imp_total),
            "false_rejects": fr_total, "genuine_pairs": n_gen_total,
            "oos_frr": frr_oos,
            "frr_per_fold": frr_per_fold,
        }
        print(f"TOTAL  false accepts {fa_total}/{n_imp_total} = {far_oos * 100:.3f}% "
              f"(95% upper bound ~{upper_bound(fa_total, n_imp_total) * 100:.3f}%)   "
              f"false rejects {fr_total}/{n_gen_total} = {frr_oos * 100:.2f}%  "
              f"=> genuine acceptance {100 - frr_oos * 100:.2f}%")

    # ------------------------- deployment thresholds (pooled) ----------------- #
    all_gen = np.concatenate(gens)
    all_imp = np.concatenate(imps)
    thresholds = {}
    for target in TARGET_FARS:
        thresholds[far_key(target)] = {**summary[far_key(target)],
                                       "threshold": threshold_for_far(all_imp, target)}
    pooled_eer, pooled_eer_t = eer_and_threshold(all_gen, all_imp)

    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "n_genuine_pairs": n_gen_total, "n_impostor_pairs": n_imp_total,
        "eer_per_fold": eers, "eer_mean": float(np.mean(eers)),
        "pooled_eer": pooled_eer, "pooled_eer_threshold": pooled_eer_t,
        "thresholds": thresholds,
        "how_to_read": (
            "'threshold' is chosen from ALL pooled out-of-fold impostor scores (what you deploy). "
            "'oos_far' / 'oos_frr' are the honest expectations: they come from the leave-one-fold-out "
            "run, where each fold's threshold never saw that fold. For target_far=0 the pooled threshold "
            "has zero false accepts on this data by construction; use oos_far, not that, as the estimate."
        ),
    }
    out_json = out_dir / "threshold.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 78)
    print("DEPLOYMENT THRESHOLDS (pooled over all 5 folds) saved to:", out_json)
    print("=" * 78)
    print(f"{'target':<28}{'threshold':<12}{'expected FAR (oos)':<22}{'expected genuine accept':<24}")
    for target in TARGET_FARS:
        t = thresholds[far_key(target)]
        name = "zero seen" if target == 0 else f"{target * 100:g}% FAR"
        print(f"{name:<28}{t['threshold']:<12.4f}{t['oos_far'] * 100:<22.3f}{100 - t['oos_frr'] * 100:<24.2f}")
    print("\nNotes:")
    print(" - The fold models are trained on 48 subjects. Use weights trained the same way")
    print("   (train.py --48-12-open-set) with these thresholds; a different model shifts scores.")
    print(" - Scores from different fold models are pooled; they are similar but not identical in scale.")
    print(" - Pairs share images, so the upper bounds are optimistic. More subjects is the real fix.")


if __name__ == "__main__":
    main()
