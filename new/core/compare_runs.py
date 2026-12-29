"""
core/compare_runs.py
--------------------
Side-by-side table of cross-validation runs (threshold.json files).

    python new/core/compare_runs.py                 # baseline (cv_results) + everything in cv_sweep/
    python new/core/compare_runs.py DIR [DIR ...]   # specific result folders

Columns are the out-of-sample numbers (threshold chosen without seeing the fold
it is applied to). 'acc' = genuine acceptance %, 'FA' = false accepts / 8250
impostor pairs. Rows are sorted by acceptance at 0.1% FAR.

Noise warning: 600 genuine pairs and non-deterministic training mean differences
under ~3-4 points are probably not real. Run sweep.py's seed7 trial to see the
noise floor on your machine.
"""

import json
import sys
from pathlib import Path

NEW_DIR = Path(__file__).resolve().parent.parent
BASE = {"epochs": 15, "batches_per_epoch": 30, "P": 12, "K": 4, "lr": 1e-4, "temperature": 0.1,
        "rotation": 180, "dropout": 0.5, "embed_dim": 32, "unfreeze": "layer4", "seed": 42}


def load(d: Path):
    f = d / "threshold.json"
    if not f.exists():
        return None
    with open(f, encoding="utf-8") as fh:
        return json.load(fh)


def changes(cfg: dict) -> str:
    full = {**{"rotation": 180, "dropout": 0.5, "embed_dim": 32, "unfreeze": "layer4"}, **cfg}
    diff = [f"{k}={full[k]:g}" if isinstance(full[k], float) else f"{k}={full[k]}"
            for k in BASE if k in full and full[k] != BASE[k]]
    return ", ".join(diff) if diff else "(baseline settings)"


def main():
    if len(sys.argv) > 1:
        dirs = [Path(a) for a in sys.argv[1:]]
    else:
        dirs = [NEW_DIR / "cv_results"] + sorted(p for p in (NEW_DIR / "cv_sweep").glob("*") if p.is_dir())

    rows = []
    for d in dirs:
        r = load(d)
        if r is None:
            continue
        t = r["thresholds"]
        rows.append({
            "name": d.name, "eer": r["eer_mean"] * 100,
            "a1": 100 - t["0.01"]["oos_frr"] * 100, "f1": t["0.01"]["false_accepts"],
            "a01": 100 - t["0.001"]["oos_frr"] * 100, "f01": t["0.001"]["false_accepts"],
            "a0": 100 - t["0"]["oos_frr"] * 100, "f0": t["0"]["false_accepts"],
            "n": t["0"]["impostor_pairs"], "cfg": changes(r["config"]),
        })
    if not rows:
        print("No threshold.json found in:", ", ".join(str(d) for d in dirs))
        return
    rows.sort(key=lambda x: (-x["a01"], -x["a0"]))

    hdr = f"{'run':<14}{'EER%':>6}  {'acc@1%':>7}{'FA':>5}  {'acc@0.1%':>9}{'FA':>5}  {'acc@zero':>9}{'FA':>5}   changes"
    print(hdr)
    print("-" * (len(hdr) + 20))
    for x in rows:
        print(f"{x['name']:<14}{x['eer']:>6.2f}  {x['a1']:>7.2f}{x['f1']:>5}  {x['a01']:>9.2f}{x['f01']:>5}  "
              f"{x['a0']:>9.2f}{x['f0']:>5}   {x['cfg']}")
    print(f"\n(FA = out-of-sample false accepts out of {rows[0]['n']} impostor pairs; the targets allow "
          f"~{rows[0]['n'] // 100} / ~{rows[0]['n'] // 1000} / 0.)")
    print("Differences under ~3-4 points of acceptance are within noise.")


if __name__ == "__main__":
    main()
