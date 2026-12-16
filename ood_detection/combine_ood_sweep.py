"""
combine_ood_sweep.py

Combines two or more finished ood_sweep.py configurations -- e.g. RandomForest 9-class and
TabPFN 13-class -- into one reject rule on every split, from the novelty signals each run
saved (nothing is refitted): a compound is rejected when ANY member rejects it (--mode any,
the default) or only when EVERY member does (--mode all).

Each member's verdicts come from the same rule options as rescore_ood_sweep.py, calibrated on
that member's own held-out compounds; --k swaps novelty_knn_distance for a saved
novelty_knn_distance_k<k> column. --reject-classes applies to any member that can predict
those classes (a 9-class member never does). Members are matched split by split (seed<N>
folders) and compound by filename. The false-positive rate is counted on held-out compounds
every member held out -- members from different sweeps (e.g. 9- and 13-class) have slightly
different held-out sets.

Writes <first member's sweep-dir>/ood_combined_<--name>.csv (one row per split: each
member's rates and the combined ones) and prints mean ± standard error over splits.

Usage (from final_results):
    python3 combine_ood_sweep.py --name rf9_or_tab13 \\
        --member run_9class/split_sweep engineered dendrogram 5000 RandomForest ent2_ANDknn15entropy15 \\
        --member run_13class/split_sweep_13class engineered gini_permutation 90 TabPFN ent2_ANDknn15entropy15_rejref4 \\
        --combine-signals novelty_entropy --combine-fpr 0.02 \\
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

SETS = {"known_fpr": "ood_known_test_signals", "novel_catch": "ood_detection_results",
        "external_catch": "ood_detection_external"}


def member_verdicts(m, seed, rule):
    """{set: Series of verdicts indexed by filename} for one member on one split."""
    sweep, space, method, n, model, tag = m
    msuffix = f"_{model}" if model != "RandomForest" else ""
    d = Path(sweep) / f"seed{seed}"
    files = {s: d / f"{kind}_{space}_{METHOD_TAGS[method]}{n}_{tag}{msuffix}_seed{OOD_SEED}.csv"
             for s, kind in SETS.items()}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit(f"Not found: {missing[0]} (and {len(missing) - 1} more) -- check the --member values.")
    known = pd.read_csv(files["known_fpr"])
    used = set(rule["or_fpr"]) | {s for c in rule["and"] for s in c["fpr"]}
    if used - set(known.columns):
        raise SystemExit(f"{sorted(used - set(known.columns))} not saved for {model} {space} {method} {n} -- "
                         f"runs need --extra-k-neighbors with that k.")
    out = {}
    for s, f in files.items():
        target = known if s == "known_fpr" else pd.read_csv(f)
        out[s] = pd.Series(verdict(known, target, rule), index=target["filename"].values)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--member", nargs=6, action="append", required=True,
                   metavar=("SWEEP_DIR", "SPACE", "METHOD", "N", "MODEL", "TAG"),
                   help="one finished ood_sweep.py configuration; give 2 or more")
    p.add_argument("--name", required=True, help="names the output file")
    p.add_argument("--mode", choices=["any", "all"], default="any",
                   help="reject when any member rejects (default) or only when all do")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--k", type=int, default=None, help="use novelty_knn_distance_k<k> in place of novelty_knn_distance")
    p.add_argument("--base-k", type=int, default=5)
    p.add_argument("--combine-signals", default="novelty_entropy,novelty_knn_distance")
    p.add_argument("--combine-fpr", type=float, default=0.05)
    p.add_argument("--combine-fpr-per-signal", default=None)
    p.add_argument("--confidence-fpr", type=float, default=0.01)
    p.add_argument("--combine-min-count", type=int, default=1)
    p.add_argument("--and-signals", default=None)
    p.add_argument("--and-fpr", default="0.05")
    p.add_argument("--and-fpr-per-signal", default=None)
    p.add_argument("--and-min-count", default=None)
    p.add_argument("--confidence-gate", type=float, default=None)
    p.add_argument("--reject-classes", default=None)
    args = p.parse_args()
    if len(args.member) < 2:
        p.error("give at least 2 --member")
    for m in args.member:
        if m[1] not in ("raw", "engineered") or m[2] not in METHOD_TAGS or m[4] not in ("RandomForest", "XGBoost", "TabPFN"):
            p.error(f"--member {' '.join(m)}: expected SWEEP_DIR raw|engineered METHOD N MODEL TAG")
    rule = build_rule(args, p)
    if args.k is not None:
        rule = with_k(rule, args.k, args.base_k)
    labels = [f"{m[4]}_{Path(m[0]).name}_{m[1]}_{METHOD_TAGS[m[2]]}{m[3]}" for m in args.member]

    rows = []
    for seed in args.seeds:
        v = [member_verdicts(m, seed, rule) for m in args.member]
        row = {"seed": seed}
        for s in SETS:
            common = sorted(set.intersection(*(set(x[s].index) for x in v)))
            stack = np.vstack([x[s].loc[common].to_numpy() for x in v])
            comb = stack.any(axis=0) if args.mode == "any" else stack.all(axis=0)
            for lab, r in zip(labels, stack):
                row[f"{s}_{lab}"] = r.mean()
            row[s], row[f"{s}_n"], row[f"{s}_total"] = comb.mean(), int(comb.sum()), len(common)
            row[f"{s}_excluded"] = max(len(x[s]) for x in v) - len(common)
        rows.append(row)

    res = pd.DataFrame(rows)
    out = Path(args.member[0][0]) / f"ood_combined_{args.name}.csv"
    res.to_csv(out, index=False)

    fmt = lambda c: f"{res[c].mean() * 100:.1f} ± {res[c].std() / np.sqrt(len(res)) * 100:.1f}"
    table = pd.DataFrame({lab: [fmt(f"{s}_{lab}") for s in SETS] for lab in labels} |
                         {f"combined ({args.mode})": [fmt(s) for s in SETS]}, index=list(SETS))
    print(f"\nMembers: {', '.join(labels)}" + (f"; knn_distance at k = {args.k}" if args.k else ""))
    print(f"Mean ± standard error over {len(res)} splits (%), on compounds every member scored:")
    print(table.T.to_string())
    excl = {s: int(res[f"{s}_excluded"].max()) for s in SETS}
    if any(excl.values()):
        print(f"Compounds not scored by every member, left out (most in any split): {excl}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
