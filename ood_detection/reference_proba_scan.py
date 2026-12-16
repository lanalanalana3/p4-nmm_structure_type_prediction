"""
reference_proba_scan.py

Adds a reference-probability clause to a reject rule and scans its threshold, for one finished
ood_sweep.py configuration trained with --reject-classes (nothing is refitted). The clause
rejects a compound when novelty_reference_proba -- the summed probability the model puts on the
reject classes -- is in the top --ref-fpr-grid share of the held-out P4/nmm compounds' values,
on top of the rule set with the usual rescore_ood_sweep.py options. 0 in the grid is the rule
without the clause.

Per threshold, mean ± standard error over splits (%):
  accepted      held-out P4/nmm compounds accepted (100 - known FPR)
  acc_accepted  accuracy of the accepted ones
  wrong_kept    held-out P4/nmm compounds accepted with the wrong type
  ref_slipped   held-out reference-type compounds accepted (so given a P4/nmm type)
  precision     right-type accepted P4/nmm / everything accepted, over the held-out P4/nmm and
                reference compounds together
  novel, external  share of held-out novel types and external compounds rejected
  threshold     the novelty_reference_proba value the target maps to (mean over splits)

Needs runs made after ood_detection_test.py saved novelty_reference_proba (a fresh --tag).
Writes <sweep-dir>/reference_proba_scan_<space>_<method tag><N>_<tag>_<model>[_<--name>].csv (one row per
split and threshold) and prints the summary.

Usage (from final_results):
    python3 reference_proba_scan.py --sweep-dir run_13class/split_sweep_13class \\
        --input run_13class/ternary_plus_ml_matrix_dedup_plus_ref4.csv \\
        --feature-space engineered --method gini_permutation --n 90 --from-tag knn1rule_refproba \\
        --combine-signals novelty_knn_distance --combine-fpr 0.03 \\
        --and-signals novelty_knn_distance,novelty_entropy --and-fpr 0.15 \\
        --reject-classes MgSrSi,ThCr2Si2,Pr3Rh4Sn13,Ce2Ni17Si9
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_ood_sweep import METHOD_TAGS, OOD_SEED, build_rule, verdict, with_k  # noqa: E402

SIG = "novelty_reference_proba"
SETS = {"known": "ood_known_test_signals", "novel": "ood_detection_results",
        "external": "ood_detection_external", "reference": "ood_detection_heldout_reject"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--input", required=True, help="the matrix the OOD runs used (true types of held-out compounds)")
    p.add_argument("--feature-space", choices=["raw", "engineered"], required=True)
    p.add_argument("--method", choices=list(METHOD_TAGS), required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN")
    p.add_argument("--from-tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--ref-fpr-grid", type=float, nargs="+",
                   default=[0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10])
    p.add_argument("--k", type=int, default=None, help="use novelty_knn_distance_k<k> in place of novelty_knn_distance")
    p.add_argument("--base-k", type=int, default=5)
    p.add_argument("--combine-signals", default="novelty_entropy,novelty_knn_distance")
    p.add_argument("--combine-fpr", type=float, default=0.05)
    p.add_argument("--combine-fpr-per-signal", default=None)
    p.add_argument("--confidence-fpr", type=float, default=0.01, help="0 leaves novelty_low_confidence out of the rule")
    p.add_argument("--combine-min-count", type=int, default=1)
    p.add_argument("--and-signals", default=None)
    p.add_argument("--and-fpr", default="0.05")
    p.add_argument("--and-fpr-per-signal", default=None)
    p.add_argument("--and-min-count", default=None)
    p.add_argument("--confidence-gate", type=float, default=None)
    p.add_argument("--reject-classes", required=True)
    p.add_argument("--name", default=None, help="appended to the output filename, so scans of other rules are kept apart")
    args = p.parse_args()
    base = build_rule(args, p)
    if args.k is not None:
        base = with_k(base, args.k, args.base_k)
    if base["or_min"] != 1:
        p.error("--combine-min-count must be 1 here (the clause is added to the OR-rule)")

    truth = (pd.read_csv(args.input, usecols=["filename", "folder"]).drop_duplicates("filename")
             .set_index("filename")["folder"])
    sweep = Path(args.sweep_dir).resolve()
    msuffix = f"_{args.model}" if args.model != "RandomForest" else ""
    stem = f"{args.feature_space}_{METHOD_TAGS[args.method]}{args.n}_{args.from_tag}{msuffix}_seed{OOD_SEED}.csv"

    rows = []
    for seed in args.seeds:
        d = sweep / f"seed{seed}"
        files = {s: d / f"{kind}_{stem}" for s, kind in SETS.items()}
        missing = [f.name for f in files.values() if not f.exists()]
        if missing:
            sys.exit(f"Not found in {d}: {missing}")
        df = {s: pd.read_csv(f) for s, f in files.items()}
        if SIG not in df["known"].columns:
            sys.exit(f"{files['known'].name} has no {SIG} -- rerun ood_sweep.py with a new --tag so "
                     f"ood_detection_test.py saves it.")
        known = df["known"]
        right = (known["filename"].map(truth) == known["plain_argmax_label"]).to_numpy()
        for t in args.ref_fpr_grid:
            rule = base if t == 0 else {**base, "or_fpr": {**base["or_fpr"], SIG: t}}
            rej = {s: verdict(known, x, rule) for s, x in df.items()}
            kept, ref_kept = ~rej["known"], ~rej["reference"]
            rows.append({
                "seed": seed, "ref_fpr_target": t,
                "threshold": np.percentile(known[SIG], 100 * (1 - t)) if t else np.nan,
                "accepted": kept.mean(), "acc_accepted": right[kept].mean(), "wrong_kept": (kept & ~right).mean(),
                "ref_slipped": ref_kept.mean(),
                "precision": (kept & right).sum() / (kept.sum() + ref_kept.sum()),
                "novel": rej["novel"].mean(), "external": rej["external"].mean(),
                "n_p4nmm": len(known), "n_ref": len(df["reference"]),
            })

    res = pd.DataFrame(rows)
    out = sweep / (f"reference_proba_scan_{args.feature_space}_{METHOD_TAGS[args.method]}{args.n}_{args.from_tag}_{args.model}"
                   + (f"_{args.name}" if args.name else "") + ".csv")
    res.to_csv(out, index=False)

    cols = ["accepted", "acc_accepted", "wrong_kept", "ref_slipped", "precision", "novel", "external"]
    g = res.groupby("ref_fpr_target")
    fmt = lambda c: (g[c].mean() * 100).map("{:.1f}".format) + " ± " + (g[c].sem() * 100).map("{:.1f}".format)
    table = pd.DataFrame({c: fmt(c) for c in cols})
    table.insert(0, "threshold", g["threshold"].mean().map(lambda v: "none" if np.isnan(v) else f"{v:.3f}"))
    table.index = [("no clause" if t == 0 else f"top {100 * t:g}%") for t in table.index]
    pd.set_option("display.width", 250)
    print(f"\n{args.model}, {args.feature_space} {args.method} {args.n} ({args.from_tag}), mean ± SE over "
          f"{res['seed'].nunique()} splits (%); about {res['n_p4nmm'].mean():.0f} held-out P4/nmm and "
          f"{res['n_ref'].mean():.0f} held-out reference compounds per split:")
    print(table.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
