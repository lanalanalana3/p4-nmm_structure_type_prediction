"""
tier_accuracy_check.py

How well the candidate tiers of generate_candidates.py (site_tiers.py) track accuracy: each
split's held-out P4/nmm compounds are given the tier they would get as a candidate, with the
element counts per position taken from that split's training P4/nmm compounds only, then
scored per tier from one finished ood_sweep.py configuration (nothing is refitted):

  n             held-out P4/nmm compounds in the tier (summed over splits)
  acc_all       accuracy, no reject rule
  accepted      share the reject rule accepts
  acc_accepted  accuracy of the accepted ones
  wrong_kept    share accepted with the wrong type

Rates are pooled over splits (counts summed), since a tier can be small in any one split.
"outside" is compounds in neither tier. The reject rule is set with the same options as
rescore_ood_sweep.py; --k swaps in a saved novelty_knn_distance_k<k> column.

Writes <sweep-dir>/tier_accuracy_<--name>.csv (every held-out compound with its split, tier,
unseen position and verdict) and prints the table.

Usage (from final_results; the chosen configuration):
    python3 tier_accuracy_check.py --sweep-dir run_13class/split_sweep_13class \\
        --input run_13class/ternary_plus_ml_matrix_dedup_plus_ref4.csv \\
        --feature-space engineered --method gini_permutation --n 90 --from-tag knn1rule_mp2 --name giniperm90 \\
        --combine-signals novelty_knn_distance --combine-fpr 0.03 \\
        --and-signals novelty_knn_distance,novelty_entropy --and-fpr 0.15 \\
        --reject-classes MgSrSi,ThCr2Si2,Pr3Rh4Sn13,Ce2Ni17Si9
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ood_detection"), str(HERE.parent / "data_preparation")]
from site_tiers import ROLES, majority_element, site_counts, tier  # noqa: E402
from rescore_ood_sweep import METHOD_TAGS, OOD_SEED, build_rule, verdict, with_k  # noqa: E402
from assign_roles import mnum, set_scale  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--input", required=True, help="the matrix the OOD runs used (role_A..role_E and folder columns)")
    p.add_argument("--feature-space", choices=["raw", "engineered"], required=True)
    p.add_argument("--method", choices=list(METHOD_TAGS), required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN")
    p.add_argument("--mendeleev-scale", choices=["glawe", "pettifor", "mendeleev"], default="glawe",
                   help="Element ordering scale for the site tiers (default: glawe)")
    p.add_argument("--from-tag", required=True, help="the --tag of the finished ood_sweep.py runs")
    p.add_argument("--name", required=True, help="names the output file")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--tier1-min-count", type=int, default=2)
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
    set_scale(args.mendeleev_scale)
    rule = build_rule(args, p)
    if args.k is not None:
        rule = with_k(rule, args.k, args.base_k)
    ref = set(rule["reject"])

    matrix = (pd.read_csv(args.input, usecols=["folder", "filename"] + [f"role_{r}" for r in ROLES])
              .drop_duplicates("filename").set_index("filename"))
    sweep = Path(args.sweep_dir).resolve()
    msuffix = f"_{args.model}" if args.model != "RandomForest" else ""
    stem = f"{args.feature_space}_{METHOD_TAGS[args.method]}{args.n}_{args.from_tag}{msuffix}_seed{OOD_SEED}.csv"

    rows = []
    for seed in args.seeds:
        d = sweep / f"seed{seed}"
        kf = d / f"ood_known_test_signals_{stem}"
        if not kf.exists():
            sys.exit(f"{kf} not found -- check --sweep-dir/--feature-space/--method/--n/--model/--from-tag.")
        split = pd.read_csv(d / "split.csv")
        train = split[(split["split"] == "training") & ~split["folder"].isin(ref)]["filename"]
        missing = set(train) - set(matrix.index)
        if missing:
            sys.exit(f"{len(missing)} training compounds of seed{seed} not in --input, e.g. {sorted(missing)[0]}.")
        counts, ranges = site_counts(matrix.loc[train], mnum)

        known = pd.read_csv(kf)
        used = set(rule["or_fpr"]) | {s for c in rule["and"] for s in c["fpr"]}
        if used - set(known.columns):
            sys.exit(f"{sorted(used - set(known.columns))} not in {kf.name} -- runs need --extra-k-neighbors with that k.")
        rejected = verdict(known, known, rule)
        for fn, rej, pred in zip(known["filename"], rejected, known["plain_argmax_label"]):
            r = matrix.loc[fn]
            role_map = {x: majority_element(r[f"role_{x}"]) for x in ROLES if isinstance(r[f"role_{x}"], str)}
            t, unseen = tier(role_map, counts, ranges, mnum, args.tier1_min_count)
            rows.append({"seed": seed, "filename": fn, "true_structure_type": r["folder"],
                         "predicted_structure_type": pred, "tier": {1: "tier 1", 2: "tier 2 only"}.get(t, "outside"),
                         "unseen_position": unseen, "rejected": bool(rej)})

    res = pd.DataFrame(rows)
    out = sweep / f"tier_accuracy_{args.name}.csv"
    res.to_csv(out, index=False)

    res["right"] = res["true_structure_type"] == res["predicted_structure_type"]
    res["kept"] = ~res["rejected"]

    def score(g):
        return pd.Series({"n": len(g), "acc_all": 100 * g["right"].mean(), "accepted": 100 * g["kept"].mean(),
                          "acc_accepted": 100 * g.loc[g["kept"], "right"].mean(),
                          "wrong_kept": 100 * (g["kept"] & ~g["right"]).mean()})

    order = ["tier 1", "tier 2 only", "outside"]
    table = res.groupby("tier").apply(score).reindex([o for o in order if o in set(res["tier"])])
    table.loc["tier 1 + tier 2"] = score(res[res["tier"] != "outside"])
    table.loc["all"] = score(res)
    table["n"] = table["n"].astype(int)
    pd.set_option("display.width", 200)
    print(f"\n{args.model}, {args.feature_space} {args.method} {args.n} ({args.from_tag}): held-out P4/nmm compounds "
          f"over {res['seed'].nunique()} splits, tier 1 = every element at its position in >= {args.tier1_min_count} "
          f"training compounds (%):")
    print(table.round(1).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
