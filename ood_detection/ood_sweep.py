"""
ood_sweep.py

Runs ood_detection_test.py on every split and feature count of a split_sweep.py output
folder, so the OOD catch rate and known-compound false-positive rate get the same
5-split treatment as accuracy: one result per split, then mean ± standard error.

For each --seeds value it works inside <sweep-dir>/seed<N>/ and reuses that split's own
split.csv and feature list(s) from the sweep (selected on that split's training compounds
only), so each OOD model is the same model the sweep scored. Thresholds are calibrated on
that split's held-out target-class compounds, as in a single ood_detection_test.py run.
Every option not listed below (the reject rule: --combine-signals, --combine-fpr,
--and-signals, --and-fpr, --reject-classes, ...) is passed straight to
ood_detection_test.py. A run is skipped when its output already exists, so an interrupted
sweep resumes where it stopped; a failed run is logged and the sweep carries on.

Outputs per run (in its seed folder): ood_detection_test.py's usual CSVs and .docx, tagged
<space>_<method tag><N>_<--tag> -- including every compound's six novelty signals, which
rescore_ood_sweep.py reuses to try other rules -- plus ood_<that tag>_<model>.log. Then <sweep-dir>/
ood_sweep_summary_<space>_<method tag>_<--tag>_<model>.csv: one row per split and feature
count -- the model's held-out accuracy, known-compound FPR, novel-compound catch rate and
external catch rate, with counts -- and the console prints their mean ± standard error over
splits per feature count. The summary covers every finished run of this feature space,
method, --tag and model in every split folder -- not only this call's --seeds and --n -- so
sweeps run one split per terminal, or extra feature counts added later, each leave a
complete summary.
gini_permutation counts above its 200-feature list are skipped, as in split_sweep.py.

Usage (from the folder holding the matrices; rule flags as in the best single run):
    python3 ood_sweep.py --sweep-dir split_sweep --input <matrix> --external-csv <external> \\
        --feature-space raw --method dendrogram --n 15 25 35 45 --model TabPFN --tag myrule \\
        --combine-signals novelty_entropy --combine-fpr 0.02 \\
        --and-signals novelty_knn_distance,novelty_entropy --and-fpr 0.15
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
METHOD_TAGS = {"dendrogram": "dendro", "permutation": "permrank", "hybrid": "hybrid",
               "gini_permutation": "giniperm"}
RANKED_LIST_METHODS = {"permutation", "gini_permutation"}
MODEL_TAGS = {"RandomForest": "rf", "XGBoost": "xgb", "TabPFN": "tabpfn"}
OOD_SEED = 42  # the classifier stage's RANDOM_STATE, so each OOD model matches the sweep's
GINI_POOL = 200


def rate(path):
    """(fraction, count, total) of combined_rejected in one ood_detection_test.py CSV."""
    if not path.exists():
        return np.nan, np.nan, np.nan
    flags = pd.read_csv(path, usecols=["combined_rejected"])["combined_rejected"].astype(bool)
    return flags.mean(), int(flags.sum()), len(flags)


def heldout_accuracy(log):
    """The model's held-out accuracy (all held-out known-class compounds) from a run's log."""
    m = re.search(r"held-out accuracy \(plain argmax\): ([\d.]+)", log.read_text()) if log.exists() else None
    return float(m.group(1)) if m else np.nan


def main():
    sys.stdout.reconfigure(line_buffering=True)  # progress lines reach a redirected log as they happen
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True, help="split_sweep.py --outdir to take splits and feature lists from")
    p.add_argument("--input", required=True, help="the matrix the sweep used for this feature space")
    p.add_argument("--external-csv", default=None)
    p.add_argument("--feature-space", choices=["raw", "engineered"], required=True)
    p.add_argument("--method", choices=list(METHOD_TAGS), required=True)
    p.add_argument("--n", type=int, nargs="+", required=True, help="feature counts")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--model", choices=list(MODEL_TAGS), default="TabPFN")
    p.add_argument("--tag", required=True, help="names this reject rule in every output filename")
    p.add_argument("--check", action="store_true",
                   help="pass the sweep's per_compound_predictions CSV as --check-against, so a run "
                        "stops unless its model predicts every held-out compound as the sweep's did")
    p.add_argument("--summarise-only", action="store_true")
    args, ood_args = p.parse_known_args()

    sweep = Path(args.sweep_dir).resolve()
    inp = Path(args.input).resolve()
    ext = Path(args.external_csv).resolve() if args.external_csv else None
    for f in [inp] + ([ext] if ext else []):
        if not f.exists():
            raise SystemExit(f"{f} not found.")
    ood_args = [str(Path(a).resolve()) if a.endswith(".csv") and Path(a).exists() else a for a in ood_args]
    mtag = METHOD_TAGS[args.method]
    model_suffix = f"_{args.model}" if args.model != "RandomForest" else ""
    ns = [n for n in args.n if not (args.method == "gini_permutation" and n > GINI_POOL)]
    failed = []

    for seed in ([] if args.summarise_only else args.seeds):
        d = sweep / f"seed{seed}"
        split = d / "split.csv"
        if not split.exists():
            raise SystemExit(f"{split} not found -- is {sweep} a split_sweep.py --outdir with seed {seed}?")
        print(f"\n=== split seed {seed} ===")
        for n in ns:
            out_tag = f"{args.feature_space}_{mtag}{n}_{args.tag}"
            known = d / f"ood_known_test_signals_{out_tag}{model_suffix}_seed{OOD_SEED}.csv"
            if not known.exists():
                feats = (d / f"top_features_{args.feature_space}_{mtag}.csv" if args.method in RANKED_LIST_METHODS
                         else d / f"top_features_{args.feature_space}_{mtag}_{n}.csv")
                if not feats.exists():
                    print(f"  {n} features: {feats.name} not found -- skipped")
                    failed.append((seed, n))
                    continue
                cmd = [sys.executable, REPO / "ood_detection/ood_detection_test.py", "--input", inp,
                       "--features-csv", feats, "--n-features", n, "--validation-split-csv", split,
                       "--model", args.model, "--seed", OOD_SEED, "--out-tag", out_tag, *ood_args]
                if ext:
                    cmd += ["--external-csv", ext]
                if args.check:
                    preds = sorted(d.glob(f"per_compound_predictions_{args.feature_space}_{mtag}{n}_*.csv"),
                                   key=lambda f: (MODEL_TAGS[args.model] not in f.stem.split("_")[-1], len(f.name)))
                    if preds:
                        cmd += ["--check-against", preds[0]]
                t0 = time.time()
                print(f"  {n} features ...", end="", flush=True)
                with open(d / f"ood_{out_tag}_{args.model}.log", "w") as fh:
                    rc = subprocess.run([str(c) for c in cmd], cwd=d, stdout=fh, stderr=subprocess.STDOUT).returncode
                if rc != 0:
                    print(f" FAILED (see {d / f'ood_{out_tag}_{args.model}.log'})")
                    failed.append((seed, n))
                    continue
                print(f" done ({(time.time() - t0) / 60:.1f} min)")

    rows = []
    finished = re.compile(rf"ood_known_test_signals_{args.feature_space}_{mtag}(\d+)_{re.escape(args.tag)}"
                          rf"{model_suffix}_seed{OOD_SEED}\.csv$")
    for d in sorted(sweep.glob("seed*"), key=lambda p: p.name):
        if not d.name[4:].isdigit():
            continue
        seed = int(d.name[4:])
        for n in sorted(int(m.group(1)) for f in d.glob("ood_known_test_signals_*.csv")
                        if (m := finished.match(f.name))):
            out_tag = f"{args.feature_space}_{mtag}{n}_{args.tag}"
            known = d / f"ood_known_test_signals_{out_tag}{model_suffix}_seed{OOD_SEED}.csv"
            row = {"seed": seed, "n_features": n,
                   "heldout_accuracy": heldout_accuracy(d / f"ood_{out_tag}_{args.model}.log")}
            try:
                for name, f in [("known_fpr", known),
                                ("novel_catch", d / f"ood_detection_results_{out_tag}{model_suffix}_seed{OOD_SEED}.csv"),
                                ("external_catch", d / f"ood_detection_external_{out_tag}{model_suffix}_seed{OOD_SEED}.csv")]:
                    row[name], row[f"{name}_n"], row[f"{name}_total"] = rate(f)
            except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError):
                continue  # being written by a sweep running in another terminal
            rows.append(row)

    if not rows:
        raise SystemExit("No finished runs to summarise.")
    res = pd.DataFrame(rows)
    res.insert(0, "method", args.method)
    res.insert(0, "feature_space", args.feature_space)
    out = sweep / f"ood_sweep_summary_{args.feature_space}_{mtag}_{args.tag}_{args.model}.csv"
    tmp = out.with_name(f".{out.name}.{os.getpid()}")
    res.to_csv(tmp, index=False)
    os.replace(tmp, out)  # whole-file swap, so sweeps finishing together can't interleave writes

    cols = ["heldout_accuracy", "known_fpr", "novel_catch", "external_catch"]
    g = res.groupby("n_features")
    table = pd.DataFrame({"splits": g.size()})
    for c in cols:
        table[c] = [f"{m * 100:.1f} ± {s * 100:.1f}" if s == s else f"{m * 100:.1f}"
                    for m, s in zip(g[c].mean(), g[c].std() / np.sqrt(g[c].count()))]
    print(f"\n{args.model}, {args.feature_space} {args.method}, rule {args.tag} -- "
          f"mean ± standard error over splits (%):")
    print(table.to_string())
    print(f"\nSaved {out} (one row per split and feature count)")
    if failed:
        print(f"Not run or failed (seed, features): {failed}")


if __name__ == "__main__":
    main()
