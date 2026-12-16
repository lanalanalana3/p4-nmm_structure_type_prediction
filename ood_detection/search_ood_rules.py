"""
search_ood_rules.py

Searches many reject rules for one finished ood_sweep.py configuration, from the novelty
signals its runs saved (nothing is refitted), to find which combination of signals catches
the most external compounds at a given known-compound false-positive rate.

Rules searched (every combination of):
  OR-rule    any subset of entropy, low_margin, knn_distance, isolation_forest, mahalanobis
             at one shared FPR target (--fpr-grid), plus low_confidence at its own target
             (--lc-grid, or left out); fires when at least 1 (or 2) of them exceed threshold
  AND-clause optional: knn_distance AND entropy, both at one target (--and-grid)
  k          the k of knn_distance (--k-grid; k other than 5 needs runs made with
             --extra-k-neighbors)
--reject-classes is applied to every rule. Thresholds are calibrated on each split's held-out
compounds, exactly as in ood_detection_test.py / rescore_ood_sweep.py.

Choosing the best of thousands of rules on the external compounds would overstate how well
it does on new compounds. So the external compounds are split at random into halves A and
B (the same halves in every split): for each false-positive cap (--fpr-caps), the rule
catching most of half A (mean known FPR at or under the cap) is scored on half B, and vice
versa. The mean of those two held-out-half catch rates is the honest estimate; the full
external catch of the chosen rules is shown for reference.

Writes <sweep-dir>/ood_rule_search_<space>_<method tag><N>_<tag>_<model>[_<--name>].csv (every rule:
mean over splits of known FPR, novel catch, external catch, and halves A and B) and prints
the selection per cap, plus how the current rule (--baseline) compares.

Usage (from final_results):
    python3 search_ood_rules.py --sweep-dir run_13class/split_sweep_13class --feature-space raw \\
        --method dendrogram --n 35 --model TabPFN --from-tag ent2_ANDknn15entropy15_rejref4 \\
        --reject-classes MgSrSi,ThCr2Si2,Pr3Rh4Sn13,Ce2Ni17Si9
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rescore_ood_sweep import METHOD_TAGS, OOD_SEED  # noqa: E402

OPTIONAL = ["novelty_entropy", "novelty_low_margin", "KNN", "novelty_isolation_forest", "novelty_mahalanobis"]
SHORT = {"novelty_entropy": "entropy", "novelty_low_margin": "margin", "KNN": "knn",
         "novelty_isolation_forest": "iforest", "novelty_mahalanobis": "maha", "novelty_low_confidence": "lowconf"}


def knn_col(k, base_k):
    return "novelty_knn_distance" if k == base_k else f"novelty_knn_distance_k{k}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--feature-space", choices=["raw", "engineered"], required=True)
    p.add_argument("--method", choices=list(METHOD_TAGS), required=True)
    p.add_argument("--n", type=int, required=True, help="feature count")
    p.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN")
    p.add_argument("--from-tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--reject-classes", default=None)
    p.add_argument("--fpr-grid", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05, 0.075, 0.10])
    p.add_argument("--lc-grid", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    p.add_argument("--and-grid", type=float, nargs="+", default=[0.10, 0.15, 0.20])
    p.add_argument("--k-grid", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument("--base-k", type=int, default=5)
    p.add_argument("--fpr-caps", type=float, nargs="+", default=[0.06, 0.07, 0.08, 0.09, 0.10, 0.12])
    p.add_argument("--half-seed", type=int, default=0, help="random seed for splitting external compounds into halves")
    p.add_argument("--name", default=None, help="appended to the output filename, so searches with other grids are kept apart")
    args = p.parse_args()
    reject = [c.strip() for c in (args.reject_classes or "").split(",") if c.strip()]

    sweep = Path(args.sweep_dir).resolve()
    msuffix = f"_{args.model}" if args.model != "RandomForest" else ""
    stem = f"{args.feature_space}_{METHOD_TAGS[args.method]}{args.n}_{args.from_tag}{msuffix}_seed{OOD_SEED}.csv"
    fprs = sorted(set(args.fpr_grid) | set(args.lc_grid) | set(args.and_grid))

    # Per split: every signal's flags at every FPR target, for known / novel / external compounds.
    data, half_a = [], None
    for seed in args.seeds:
        d = sweep / f"seed{seed}"
        sets = {"known": d / f"ood_known_test_signals_{stem}", "novel": d / f"ood_detection_results_{stem}",
                "external": d / f"ood_detection_external_{stem}"}
        for f in sets.values():
            if not f.exists():
                raise SystemExit(f"{f} not found -- check --sweep-dir/--feature-space/--method/--n/--model/--from-tag.")
        dfs = {s: pd.read_csv(f) for s, f in sets.items()}
        if half_a is None:
            names = np.array(sorted(dfs["external"]["filename"].astype(str).unique()))
            rng = np.random.default_rng(args.half_seed)
            half_a = set(rng.choice(names, size=len(names) // 2, replace=False))
        cols = ["novelty_low_confidence", "novelty_entropy", "novelty_low_margin", "novelty_isolation_forest",
                "novelty_mahalanobis"] + [knn_col(k, args.base_k) for k in args.k_grid]
        missing = [c for c in cols if c not in dfs["known"].columns]
        if missing:
            raise SystemExit(f"{missing} not saved -- k other than {args.base_k} needs runs made with "
                             f"--extra-k-neighbors; or narrow --k-grid.")
        flags = {}
        for c in cols:
            for t in fprs:
                thr = np.percentile(dfs["known"][c], 100 * (1 - t))
                flags[c, t] = {s: (df[c] > thr).to_numpy() for s, df in dfs.items()}
        rej = {s: df["plain_argmax_label"].isin(reject).to_numpy() for s, df in dfs.items()}
        in_a = dfs["external"]["filename"].astype(str).isin(half_a).to_numpy()
        data.append((flags, rej, in_a))

    def score(or_members, m, and_member):
        """Mean over splits of [known FPR, novel, external, external A, external B]."""
        vals = []
        for flags, rej, in_a in data:
            res = {}
            for s in ("known", "novel", "external"):
                out = (sum(flags[c, t][s].astype(int) for c, t in or_members) >= m) if or_members else 0
                if and_member:
                    (c1, t1), (c2, t2) = and_member
                    out = out | (flags[c1, t1][s] & flags[c2, t2][s])
                res[s] = np.asarray(out, dtype=bool) | rej[s]
            e = res["external"]
            vals.append([res["known"].mean(), res["novel"].mean(), e.mean(), e[in_a].mean(), e[~in_a].mean()])
        v = np.array(vals)
        return list(v.mean(axis=0)) + [v[:, 0].std() / np.sqrt(len(v)), v[:, 2].std() / np.sqrt(len(v))]

    rows = []
    for k in args.k_grid:
        knn = knn_col(k, args.base_k)
        for r in range(len(OPTIONAL) + 1):
            for subset in itertools.combinations(OPTIONAL, r):
                subset = [knn if s == "KNN" else s for s in subset]
                for lc in [None] + args.lc_grid:
                    for t in (args.fpr_grid if subset else [None]):
                        members = [(s, t) for s in subset] + ([("novelty_low_confidence", lc)] if lc else [])
                        for m in ([1, 2] if len(members) >= 2 else [1]):
                            for at in [None] + args.and_grid:
                                if not members and at is None:
                                    continue
                                uses_knn = knn in subset or at is not None
                                if not uses_knn and k != args.k_grid[0]:
                                    continue  # doesn't use knn_distance: score once only
                                and_member = ((knn, at), ("novelty_entropy", at)) if at else None
                                desc = []
                                if members:
                                    terms = [f"{SHORT.get(s, 'knn')}@{f:g}" for s, f in members]
                                    desc.append(("2 of " if m == 2 else "") + " or ".join(terms))
                                if at:
                                    desc.append(f"(knn AND entropy)@{at:g}")
                                if uses_knn:
                                    desc.append(f"k={k}")
                                v = score(members, m, and_member)
                                rows.append({"rule": " | ".join(desc), "k": k if uses_knn else None,
                                             "known_fpr": v[0], "novel_catch": v[1], "external_catch": v[2],
                                             "external_A": v[3], "external_B": v[4],
                                             "known_fpr_se": v[5], "external_catch_se": v[6]})
    res = pd.DataFrame(rows).drop_duplicates("rule")
    out = sweep / (f"ood_rule_search_{args.feature_space}_{METHOD_TAGS[args.method]}{args.n}_{args.from_tag}_{args.model}"
                   + (f"_{args.name}" if args.name else "") + ".csv")
    res.sort_values("external_catch", ascending=False).to_csv(out, index=False)

    base = res[res.rule == f"entropy@0.02 or lowconf@0.01 | (knn AND entropy)@0.15 | k={args.base_k}"]
    pct = lambda x: f"{100 * x:.1f}"
    print(f"\n{args.model}, {args.feature_space} {args.method} {args.n} ({args.from_tag}): {len(res)} rules searched "
          f"over {len(data)} splits")
    if not base.empty:
        b = base.iloc[0]
        print(f"Current rule: FPR {pct(b.known_fpr)}, novel {pct(b.novel_catch)}, external {pct(b.external_catch)}")
    print("\nBest rule per false-positive cap, chosen on one half of the external compounds and scored on the other "
          "(honest external = mean of the two):")
    lines = []
    for cap in args.fpr_caps:
        ok = res[res.known_fpr <= cap]
        if ok.empty:
            continue
        a, b = ok.loc[ok.external_A.idxmax()], ok.loc[ok.external_B.idxmax()]
        honest = (a.external_B + b.external_A) / 2
        lines.append({"FPR cap": pct(cap), "honest external": pct(honest),
                      "rule chosen on A": a.rule, "its FPR": pct(a.known_fpr), "its novel": pct(a.novel_catch),
                      "its full external": pct(a.external_catch),
                      "same rule chosen on B": "yes" if a.rule == b.rule else b.rule})
    print(pd.DataFrame(lines).to_string(index=False))
    print(f"\nSaved {out} (every rule, sorted by external catch -- those top numbers are optimistic)")


if __name__ == "__main__":
    main()
