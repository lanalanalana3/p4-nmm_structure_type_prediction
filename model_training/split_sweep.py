"""
split_sweep.py

Runs the feature-selection and training pipeline on several training/held-out splits, so
the choice of method and feature count and the held-out accuracy can all be checked against
the luck of a single split. For each --seeds value, in its own folder (<outdir>/seed<N>/):

  1. make_split.py --seed N                          -> split.csv
  2. boruta_check.py on that split's training compounds, per feature space
  3. per --methods: the feature list(s) from that split's training compounds --
       dendrogram        select_features.py at every feature count
       permutation       permutation_importance_check.py ranks the confirmed features once
                         (permutation_ranking_<space>.csv); each feature count is its top N
       hybrid            the same ranking, then select_features.py at every feature count
       gini_permutation  (engineered only) one ranked list of up to 200 features; each
                         feature count up to 200 is its top N
  4. classifier_training_and_evaluation.py at every feature count, with --cv-folds
     cross-validation on the training compounds and the held-out score

Seed 42 reproduces the original split.csv. One cross-validation repeat per split is the
default: the splits themselves supply the different fold assignments, so the feature count
is chosen from the cross-validated curve averaged over splits. Every step is skipped when its output already
exists, so an interrupted run resumes where it stopped, and --models can be run in
separate passes (e.g. RandomForest XGBoost now, TabPFN later): each pass writes its own
classifier outputs, tagged with the models it trained. Each step's console output goes to
a .log file beside its outputs.

At the end (or alone, with --summarise-only) every run's OVERALL rows are collected into
<outdir>/sweep_summary.csv: seed, feature_space, method, n_requested, n_features (the count actually
selected: fewer than requested when that split's Boruta confirmed fewer), model, split
(training/validation/cv), accuracy, cv_sd_accuracy, correct_rate, sensitivity, specificity.

Usage (from the folder holding the matrices):
    python3 split_sweep.py --models RandomForest XGBoost
    python3 split_sweep.py --models TabPFN
    python3 split_sweep.py --methods permutation hybrid gini_permutation
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SPACES = {
    "raw": {"boruta_flag": "--raw-only", "boruta_csv": "boruta_results_raw_only.csv"},
    "engineered": {"boruta_flag": "--all-columns", "boruta_csv": "boruta_results_all_columns.csv"},
}
MODEL_TAGS = {"RandomForest": "rf", "XGBoost": "xgb", "TabPFN": "tabpfn"}
METHOD_TAGS = {"dendrogram": "dendro", "permutation": "permrank", "hybrid": "hybrid",
               "gini_permutation": "giniperm"}
RANKED_LIST_METHODS = {"permutation", "gini_permutation"}  # one ranked list, top N per count
GINI_POOL = 200


def run(cmd, cwd, log, label):
    """Runs one pipeline step with its output in `log`; stops the sweep if it fails."""
    t0 = time.time()
    print(f"  {label} ...", end="", flush=True)
    with open(log, "w") as fh:
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        print(" FAILED")
        raise SystemExit(f"{label} failed (exit code {rc}); see {log}")
    print(f" done ({(time.time() - t0) / 60:.1f} min)")


def summarise(outdir):
    rows = []
    tags = "|".join(METHOD_TAGS.values())
    for f in sorted(outdir.glob("seed*/model_metrics_by_structure_type_*.csv")):
        m = re.match(rf"model_metrics_by_structure_type_(raw|engineered)_({tags})(\d+)_", f.name)
        if not m:
            continue
        space, mtag, n_req = m.group(1), m.group(2), int(m.group(3))
        method = {v: k for k, v in METHOD_TAGS.items()}[mtag]
        if method in RANKED_LIST_METHODS:
            feat = f.parent / f"top_features_{space}_{mtag}.csv"
            n_actual = min(n_req, len(pd.read_csv(feat))) if feat.exists() else n_req
        else:
            feat = f.parent / f"top_features_{space}_{mtag}_{n_req}.csv"
            n_actual = len(pd.read_csv(feat)) if feat.exists() else n_req
        g = re.search(r"_cvg-(chemical_system|a_element|loco)\.csv$", f.name)
        grouping = g.group(1) if g else "none"
        d = pd.read_csv(f)
        d = d[d["structure_type"] == "OVERALL (macro avg)"]
        for _, r in d.iterrows():
            rows.append({"seed": int(f.parent.name[4:]), "cv_grouping": grouping,
                         "feature_space": space, "method": method,
                         "n_requested": n_req, "n_features": n_actual,
                         "model": r["model"], "split": r["split"],
                         "accuracy": r["overall_multiclass_accuracy"],
                         "cv_sd_accuracy": r.get("cv_sd_accuracy", float("nan")),
                         "correct_rate": r["correct_rate"], "sensitivity": r["sensitivity"],
                         "specificity": r["specificity"]})
    if not rows:
        print("No finished runs to summarise yet.")
        return
    out = pd.DataFrame(rows).sort_values(["cv_grouping", "feature_space", "method", "seed", "model",
                                          "n_requested", "split"])
    out.to_csv(outdir / "sweep_summary.csv", index=False)
    print(f"\nSaved {outdir / 'sweep_summary.csv'} ({len(out)} rows from "
          f"{out.groupby(['seed', 'feature_space', 'method', 'n_requested']).ngroups} runs)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-input", default="ternary_plus_ml_matrix_raw_only.csv")
    p.add_argument("--engineered-input", default="ternary_plus_ml_matrix_dedup.csv")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--feature-spaces", nargs="+", default=["raw", "engineered"], choices=list(SPACES))
    p.add_argument("--raw-n", type=int, nargs="+",
                   default=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 95])
    p.add_argument("--engineered-n", type=int, nargs="+", default=[15, 30, 45, 60, 90, 200, 400, 643])
    p.add_argument("--models", nargs="+", default=["TabPFN"], choices=list(MODEL_TAGS))
    p.add_argument("--methods", nargs="+", default=["dendrogram"], choices=list(METHOD_TAGS))
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--cv-repeats", type=int, default=1)
    p.add_argument("--cv-groups", nargs="+", default=["none"],
                   choices=["none", "chemical_system", "a_element", "loco"],
                   help="Fold grouping(s) for the cross-validation; each classifier run is repeated "
                        "once per grouping listed (default: none). Grouped runs are saved with "
                        "'_cvg-<grouping>' in their names; the split/Boruta/feature lists are shared.")
    p.add_argument("--outdir", default="split_sweep")
    p.add_argument("--summarise-only", action="store_true")
    args = p.parse_args()

    outdir = Path(args.outdir).resolve()
    if args.summarise_only:
        summarise(outdir)
        return
    inputs = {"raw": Path(args.raw_input).resolve(), "engineered": Path(args.engineered_input).resolve()}
    for space in args.feature_spaces:
        if not inputs[space].exists():
            raise SystemExit(f"{inputs[space]} not found (--{space}-input).")
    tag = "-".join(MODEL_TAGS[m] for m in args.models)
    py = sys.executable

    for seed in args.seeds:
        d = outdir / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        print(f"\n=== split seed {seed} ({d}) ===")
        split = d / "split.csv"
        if not split.exists():
            run([py, REPO / "data_preparation/make_split.py", "--input", inputs["engineered"],
                 "--seed", seed, "--output", split], d, d / "make_split.log", "split")
        for space in args.feature_spaces:
            cfg, inp = SPACES[space], inputs[space]
            if not (d / cfg["boruta_csv"]).exists():
                run([py, REPO / "feature_selection/boruta_check.py", "--input", inp, cfg["boruta_flag"],
                     "--validation-split-csv", split], d, d / f"boruta_{space}.log", f"Boruta ({space})")
            for method in args.methods:
                if method == "gini_permutation" and space != "engineered":
                    continue
                mtag = METHOD_TAGS[method]
                ranking = d / f"permutation_ranking_{space}.csv"
                if method in ("permutation", "hybrid") and not ranking.exists():
                    run([py, REPO / "feature_selection/permutation_importance_check.py", "--input", inp,
                         "--boruta-csv", d / cfg["boruta_csv"], cfg["boruta_flag"],
                         "--validation-split-csv", split, "--output", ranking],
                        d, d / f"permutation_ranking_{space}.log", f"permutation ranking ({space})")
                if method in RANKED_LIST_METHODS:
                    ranked = d / f"top_features_{space}_{mtag}.csv"
                    if not ranked.exists():
                        extra = (["--ranking-csv", ranking] if method == "permutation"
                                 else ["--n-features", GINI_POOL])
                        run([py, REPO / "feature_selection/select_features.py", "--feature-space", space,
                             "--method", method, "--input", inp, "--boruta-csv", d / cfg["boruta_csv"],
                             "--validation-split-csv", split, "--output", ranked, *extra],
                            d, d / f"select_{space}_{mtag}.log", f"{space} {method} list")
                for n in getattr(args, f"{space}_n"):
                    if method == "gini_permutation" and n > GINI_POOL:
                        continue
                    if method in RANKED_LIST_METHODS:
                        feats = d / f"top_features_{space}_{mtag}.csv"
                    else:
                        feats = d / f"top_features_{space}_{mtag}_{n}.csv"
                        if not feats.exists():
                            extra = ["--ranking-csv", ranking] if method == "hybrid" else []
                            run([py, REPO / "feature_selection/select_features.py", "--feature-space", space,
                                 "--method", method, "--input", inp, "--boruta-csv", d / cfg["boruta_csv"],
                                 "--n-features", n, "--validation-split-csv", split, "--output", feats, *extra],
                                d, d / f"select_{space}_{mtag}_{n}.log" if method != "dendrogram"
                                else d / f"select_{space}_{n}.log", f"{space} {method} {n}")
                    for grouping in args.cv_groups:
                        suffix = f"_{space}_{mtag}{n}_{tag}" + ("" if grouping == "none" else f"_cvg-{grouping}")
                        if not (d / f"model_metrics_by_structure_type{suffix}.csv").exists():
                            run([py, REPO / "model_training/classifier_training_and_evaluation.py", "--input", inp,
                                 "--validation-split-csv", split, "--load-top-features", feats, "--n-features", n,
                                 "--models", *args.models, "--cv-folds", args.cv_folds, "--cv-repeats",
                                 args.cv_repeats, "--cv-groups", grouping, "--output-suffix", suffix],
                                d, d / f"classifier{suffix}.log",
                                f"{space} {method} {n} features, {' + '.join(args.models)}, CV grouping {grouping}")
        summarise(outdir)


if __name__ == "__main__":
    main()
