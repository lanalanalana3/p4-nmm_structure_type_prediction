"""
searched_rule_check.py

For each configuration, takes the best rule search_ood_rules.py found at each false-positive
cap (on the design external set) and scores it, plus the reference-probability clause, on the
runs of another finished ood_sweep.py tag (e.g. a second external set) -- so several
configurations can be compared at the same strictness in one call. Nothing is refitted.

Per configuration and --fpr-caps value: the rule with the highest external catch on the design
set among rules at or under the cap (from ood_rule_search_<...>.csv; rules using a k other than
the evaluation runs' k are skipped). It is applied to the --eval-tag runs with every threshold
recalibrated on each split's held-out P4/nmm compounds, alone and with the reference clause
(reject when novelty_reference_proba is in the top --ref-fpr-grid share of held-out P4/nmm
values). Reported, mean ± standard error over splits (%):
  accepted, acc_accepted, wrong_kept, ref_slipped, novel, external  as in reference_proba_scan.py
  precision      right-type accepted P4/nmm / all accepted P4/nmm and reference compounds
  precision_all  as precision, with the held-out rare-type (novel) compounds added
Without --reject-classes (a model trained on the P4/nmm types only, e.g. 9-class) there are no
reference compounds: the reference clause is skipped, ref_slipped is blank and precision counts
accepted P4/nmm compounds only.

Writes <sweep-dir>/searched_rule_check_<--name>.csv and prints the table.

Usage (from final_results):
    python3 searched_rule_check.py --sweep-dir run_13class/split_sweep_13class \\
        --input run_13class/ternary_plus_ml_matrix_dedup_plus_ref4.csv \\
        --configs engineered:dendrogram:90 raw:permutation:70 \\
        --search-tag ent2_ANDknn15entropy15_rejref4 --search-name wide --eval-tag knn1rule_refproba \\
        --reject-classes MgSrSi,ThCr2Si2,Pr3Rh4Sn13,Ce2Ni17Si9 --name top10
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_ood_sweep import METHOD_TAGS, OOD_SEED, verdict  # noqa: E402

SIG = "novelty_reference_proba"
SHORT = {"entropy": "novelty_entropy", "margin": "novelty_low_margin", "knn": "novelty_knn_distance",
         "iforest": "novelty_isolation_forest", "maha": "novelty_mahalanobis", "lowconf": "novelty_low_confidence"}
SETS = {"known": "ood_known_test_signals", "novel": "ood_detection_results",
        "external": "ood_detection_external", "reference": "ood_detection_heldout_reject"}


def parse_rule(text, reject):
    """search_ood_rules.py's rule text -> (rule dict for verdict(), k)."""
    rule = {"or_fpr": {}, "or_min": 1, "and": [], "gate": None, "reject": reject}
    k = None
    for part in [x.strip() for x in text.split("|")]:
        if part.startswith("k="):
            k = int(part[2:])
        elif part.startswith("(knn AND entropy)@"):
            t = float(part.split("@")[1])
            rule["and"].append({"fpr": {"novelty_knn_distance": t, "novelty_entropy": t}, "min_count": 2})
        else:
            if part.startswith("2 of "):
                rule["or_min"], part = 2, part[5:]
            for term in part.split(" or "):
                name, t = term.split("@")
                rule["or_fpr"][SHORT[name.strip()]] = float(t)
    return rule, k


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--input", required=True, help="the matrix the runs used (true types of held-out compounds)")
    p.add_argument("--configs", nargs="+", required=True, help="space:method:N, e.g. engineered:dendrogram:90")
    p.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN")
    p.add_argument("--search-tag", required=True, help="--from-tag the rule searches were run on")
    p.add_argument("--search-name", default=None, help="--name the rule searches were run with")
    p.add_argument("--eval-tag", required=True, help="ood_sweep.py --tag of the runs to score the rules on")
    p.add_argument("--eval-k", type=int, default=1, help="the k the evaluation runs' novelty_knn_distance uses")
    p.add_argument("--fpr-caps", type=float, nargs="+", default=[0.18, 0.22])
    p.add_argument("--ref-fpr-grid", type=float, nargs="+", default=[0, 0.05, 0.10])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--reject-classes", default=None,
                   help="reference classes the model was trained with; leave out for a P4/nmm-only (9-class) model")
    p.add_argument("--name", required=True, help="names the output file")
    args = p.parse_args()
    reject = [c.strip() for c in (args.reject_classes or "").split(",") if c.strip()]
    if not reject and any(args.ref_fpr_grid):
        print("No --reject-classes: scoring without the reference clause (--ref-fpr-grid 0 only).")
        args.ref_fpr_grid = [0]
    sets = SETS if reject else {s: k for s, k in SETS.items() if s != "reference"}
    truth = (pd.read_csv(args.input, usecols=["filename", "folder"]).drop_duplicates("filename")
             .set_index("filename")["folder"])
    sweep = Path(args.sweep_dir).resolve()
    msuffix = f"_{args.model}" if args.model != "RandomForest" else ""

    rows = []
    for cfg in args.configs:
        try:
            space, method, n = cfg.split(":")
            mtag = METHOD_TAGS[method]
        except (ValueError, KeyError):
            p.error(f"--configs {cfg!r}: expected space:method:N with method one of {list(METHOD_TAGS)}")
        sf = sweep / (f"ood_rule_search_{space}_{mtag}{n}_{args.search_tag}_{args.model}"
                      + (f"_{args.search_name}" if args.search_name else "") + ".csv")
        if not sf.exists():
            sys.exit(f"{sf.name} not found -- run search_ood_rules.py for {cfg} first.")
        search = pd.read_csv(sf)
        search = search[search["rule"].map(lambda r: parse_rule(r, reject)[1] in (None, args.eval_k))]
        stem = f"{space}_{mtag}{n}_{args.eval_tag}{msuffix}_seed{OOD_SEED}.csv"
        data = []
        for seed in args.seeds:
            d = sweep / f"seed{seed}"
            files = {s: d / f"{kind}_{stem}" for s, kind in sets.items()}
            missing = [f.name for f in files.values() if not f.exists()]
            if missing:
                sys.exit(f"Not found in {d}: {missing}")
            df = {s: pd.read_csv(f) for s, f in files.items()}
            if reject and SIG not in df["known"].columns:
                sys.exit(f"{files['known'].name} has no {SIG} -- the --eval-tag runs predate it.")
            data.append((seed, df))
        for cap in args.fpr_caps:
            ok = search[search["known_fpr"] <= cap]
            if ok.empty:
                print(f"  [skipped] {cfg}: no rule at or under FPR {cap:g}")
                continue
            best = ok.loc[ok["external_catch"].idxmax()]
            rule, _ = parse_rule(best["rule"], reject)
            for seed, df in data:
                known = df["known"]
                right = (known["filename"].map(truth) == known["plain_argmax_label"]).to_numpy()
                base = {s: verdict(known, x, rule) for s, x in df.items()}
                for t in args.ref_fpr_grid:
                    if t:
                        thr = np.percentile(known[SIG], 100 * (1 - t))
                        rej = {s: base[s] | (x[SIG] > thr).to_numpy() for s, x in df.items()}
                    else:
                        rej = base
                    kept, nov_kept = ~rej["known"], ~rej["novel"]
                    n_ref_kept = (~rej["reference"]).sum() if reject else 0
                    good = (kept & right).sum()
                    rows.append({
                        "config": f"{space} {method} {n}", "fpr_cap": cap, "rule": best["rule"],
                        "design_fpr": best["known_fpr"], "design_external": best["external_catch"],
                        "ref_fpr_target": t, "seed": seed,
                        "accepted": kept.mean(), "acc_accepted": right[kept].mean(), "wrong_kept": (kept & ~right).mean(),
                        "ref_slipped": (~rej["reference"]).mean() if reject else np.nan,
                        "novel": rej["novel"].mean(), "external": rej["external"].mean(),
                        "precision": good / (kept.sum() + n_ref_kept),
                        "precision_all": good / (kept.sum() + n_ref_kept + nov_kept.sum()),
                    })

    res = pd.DataFrame(rows)
    out = sweep / f"searched_rule_check_{args.name}.csv"
    res.to_csv(out, index=False)
    cols = ["accepted", "acc_accepted", "wrong_kept", "ref_slipped", "novel", "external", "precision", "precision_all"]
    g = res.groupby(["config", "fpr_cap", "ref_fpr_target"], sort=False)
    table = pd.DataFrame({c: ((g[c].mean() * 100).map("{:.1f}".format) + " ± " + (g[c].sem() * 100).map("{:.1f}".format))
                          .where(g[c].mean().notna(), "–") for c in cols})
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 120)
    print(f"\nRules chosen on --search-tag {args.search_tag}, scored on --eval-tag {args.eval_tag}; mean ± SE over "
          f"{res['seed'].nunique()} splits (%). ref_fpr_target 0 = no reference clause.")
    print(table.to_string())
    print("\nRules used:")
    print(res.drop_duplicates(["config", "fpr_cap"])[["config", "fpr_cap", "rule", "design_fpr", "design_external"]]
          .assign(design_fpr=lambda x: (100 * x.design_fpr).round(1), design_external=lambda x: (100 * x.design_external).round(1))
          .to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
