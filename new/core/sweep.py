"""
core/sweep.py
-------------
Runs a list of cross_validate.py experiments one after another, each in its own
folder under new/cv_sweep/<name>/ (so the real cv_results/threshold.json that
authenticate.py uses is never touched), then prints the comparison table.

    python new/core/sweep.py --list            # show the trials
    python new/core/sweep.py --dry-run         # show the commands only
    python new/core/sweep.py                   # run phase 1 (skips trials already finished)
    python new/core/sweep.py --only rot30 temp0.05
    python new/core/sweep.py --extra "--rotation 30 --temperature 0.05" --name combo1
    python new/core/sweep.py --compare         # just print the table

Each trial changes ONE setting from the baseline. Re-running skips finished
trials (delete their folder to redo one). Ctrl-C is safe: finished folds are
cached and picked up with the same command.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parent
OUT_ROOT = CORE.parent / "cv_sweep"

PHASE1 = {
    "rot30":   "--rotation 30",
    "rot90":   "--rotation 90",
    "temp0.05": "--temperature 0.05",
    "temp0.2": "--temperature 0.2",
    "layer3":  "--unfreeze layer3",
    "ep8":     "--epochs 8",
    "ep30":    "--epochs 30",
    "drop0.3": "--dropout 0.3",
    "emb64":   "--embed-dim 64",
    "head":    "--unfreeze head",
    "seed7":   "--seed 7",   # same settings as baseline, different seed: shows the noise floor
}


def run_trial(name: str, extra: str, dry: bool) -> None:
    out = OUT_ROOT / name
    cmd = [sys.executable, str(CORE / "cross_validate.py"), "--resume", "--out-dir", str(out)] + shlex.split(extra)
    print("\n" + "#" * 78 + f"\n# {name}: {extra}\n" + "#" * 78, flush=True)
    if dry:
        print(" ".join(shlex.quote(c) for c in cmd))
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.txt", "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        if p.wait() != 0:
            print(f"[sweep] {name} FAILED (exit {p.returncode}); see {out / 'log.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run just these phase-1 trials")
    ap.add_argument("--extra", type=str, help="custom cross_validate flags (needs --name)")
    ap.add_argument("--name", type=str, help="folder name for the --extra trial")
    args = ap.parse_args()

    if args.list:
        for n, e in PHASE1.items():
            done = (OUT_ROOT / n / "threshold.json").exists()
            print(f"{n:<10}{'[done] ' if done else '       '}{e}")
        return

    trials = {}
    if args.extra:
        if not args.name:
            ap.error("--extra needs --name")
        trials[args.name] = args.extra
    elif not args.compare:
        names = args.only or list(PHASE1)
        unknown = [n for n in names if n not in PHASE1]
        if unknown:
            ap.error(f"unknown trial(s): {unknown}; see --list")
        trials = {n: PHASE1[n] for n in names}

    for name, extra in trials.items():
        if (OUT_ROOT / name / "threshold.json").exists() and not args.dry_run:
            print(f"[sweep] {name}: already finished, skipping")
            continue
        run_trial(name, extra, args.dry_run)

    if not args.dry_run:
        print("\n" + "=" * 78 + "\nCOMPARISON\n" + "=" * 78)
        subprocess.call([sys.executable, str(CORE / "compare_runs.py")])


if __name__ == "__main__":
    main()
