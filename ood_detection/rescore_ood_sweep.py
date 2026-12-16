"""
rescore_ood_sweep.py

Tries a different reject rule on a finished ood_sweep.py run in seconds, without refitting
any model. Each ood_detection_test.py run saves all 6 novelty signals for every compound
(known held-out, novel and external); a reject rule is only thresholds on those numbers. This
script recalibrates the rule's thresholds on each split's known held-out compounds -- exactly
as ood_detection_test.py does -- and applies them to that split's novel and external
compounds.

The rule options mean the same as in ood_detection_test.py and have the same defaults, so
passing a run's own options reproduces its numbers. Runs made with --extra-k-neighbors also
offer novelty_knn_distance_k<k> (the nearest-neighbour distance averaged over k neighbours),
usable anywhere novelty_knn_distance is, and --vary-k scores the same rule once per k with
novelty_knn_distance swapped for each k's distance, so k can be compared in one call.

--chemistry splits every rate by whether a compound's chemistry appears among that split's
training compounds (from its split.csv): element_set -- the same set of elements, any
stoichiometry or structure type; a_element -- the same A-site element (role_A, looked up by
filename in --input, and in --external-csv for external compounds). Held-out compounds with
unseen chemistry behave most like new candidates, so their false-positive rate is the one to
expect when screening new chemistry. --reject-classes marks a prediction of
those classes as rejected; which compounds are in the known and external sets was fixed when
the runs were made (with or without --reject-classes), so this changes only the verdicts.

Writes <sweep-dir>/ood_rescore_<space>_<method tag>_<--from-tag>_<--name>_<model>.csv (one row per
split and feature count) and prints mean ± standard error over splits per feature count.

Usage:
    python3 rescore_ood_sweep.py --sweep-dir split_sweep --feature-space raw --method dendrogram \\
        --from-tag ent2_ANDknn15entropy15 --name ent3 \\
        --combine-signals novelty_entropy --combine-fpr 0.03 \\
        --and-signals novelty_knn_distance,novelty_entropy --and-fpr 0.15
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_TAGS = {"dendrogram": "dendro", "permutation": "permrank", "hybrid": "hybrid",
               "gini_permutation": "giniperm"}
ALL_SIGNALS = ["novelty_low_confidence", "novelty_entropy", "novelty_low_margin",
               "novelty_knn_distance", "novelty_isolation_forest", "novelty_mahalanobis"]
OOD_SEED = 42


def is_signal(name):
    return (name in ALL_SIGNALS or name == "novelty_reference_proba"
            or re.fullmatch(r"novelty_knn_distance_k\d+", name) is not None)


def parse_overrides(raw, allowed, flag, p):
    out = {}
    for part in filter(None, (x.strip() for x in (raw or "").split(","))):
        sig, _, fpr = part.partition(":")
        if sig.strip() not in allowed:
            p.error(f"{flag} names {sig.strip()!r}, which isn't in {allowed}")
        out[sig.strip()] = float(fpr)
    return out


def per_clause(raw, n, flag, p):
    if raw is None:
        return [None] * n
    parts = raw.split(";")
    if len(parts) == 1:
        return parts * n
    if len(parts) != n:
        p.error(f"{flag} needs 1 entry or one per --and-signals clause ({n})")
    return parts


def build_rule(args, p):
    if args.combine_signals.strip().lower() == "none":
        optional = []
    else:
        optional = [s.strip() for s in args.combine_signals.split(",")]
        bad = [s for s in optional if not is_signal(s) or s == "novelty_low_confidence"]
        if bad:
            p.error(f"--combine-signals: unknown or not allowed {bad} (novelty_low_confidence is set by --confidence-fpr)")
    lowconf = ["novelty_low_confidence"] if args.confidence_fpr > 0 else []  # --confidence-fpr 0 leaves it out
    fprs = {"novelty_low_confidence": args.confidence_fpr} if lowconf else {}
    fprs.update({s: args.combine_fpr for s in optional})
    fprs.update(parse_overrides(args.combine_fpr_per_signal, optional, "--combine-fpr-per-signal", p))
    or_signals = lowconf + optional
    if not or_signals and not args.and_signals:
        p.error("the rule is empty -- give --combine-signals, --and-signals or a --confidence-fpr above 0")
    if or_signals and not 1 <= args.combine_min_count <= len(or_signals):
        p.error(f"--combine-min-count must be 1-{len(or_signals)}")

    clauses = []
    if args.and_signals:
        specs = args.and_signals.split(";")
        fpr_parts = per_clause(args.and_fpr, len(specs), "--and-fpr", p)
        ovr_parts = per_clause(args.and_fpr_per_signal, len(specs), "--and-fpr-per-signal", p)
        min_parts = per_clause(args.and_min_count, len(specs), "--and-min-count", p)
        for spec, fpr, ovr, mc in zip(specs, fpr_parts, ovr_parts, min_parts):
            sigs = [s.strip() for s in spec.split(",")]
            bad = [s for s in sigs if not is_signal(s)]
            if bad or len(sigs) < 2:
                p.error(f"--and-signals clause {spec!r}: needs 2+ signals from {ALL_SIGNALS} "
                        f"or novelty_knn_distance_k<k>")
            sig_fpr = {s: float(fpr) for s in sigs}
            sig_fpr.update(parse_overrides(ovr, sigs, "--and-fpr-per-signal", p))
            min_count = int(mc) if mc else len(sigs)
            if not 1 <= min_count <= len(sigs):
                p.error(f"--and-min-count for clause {spec!r} must be 1-{len(sigs)}")
            clauses.append({"fpr": sig_fpr, "min_count": min_count})
    return {"or_fpr": {s: fprs[s] for s in or_signals}, "or_min": args.combine_min_count,
            "and": clauses, "gate": args.confidence_gate,
            "reject": [c.strip() for c in (args.reject_classes or "").split(",") if c.strip()]}


def verdict(known, target, rule):
    """combined_rejected for `target`, with every threshold calibrated on `known` -- the same
    order of steps as ood_detection_test.py: OR-rule, AND-clauses, confidence gate, reject
    classes."""
    def flag(sig, fpr):
        thr = np.percentile(known[sig], 100 * (1 - fpr))
        return (target[sig] > thr).to_numpy()

    count = sum(flag(s, f).astype(int) for s, f in rule["or_fpr"].items())
    out = (count >= rule["or_min"]) if rule["or_fpr"] else np.zeros(len(target), dtype=bool)
    for c in rule["and"]:
        out |= sum(flag(s, f).astype(int) for s, f in c["fpr"].items()) >= c["min_count"]
    if rule["gate"] is not None:
        out &= ~(target["plain_argmax_confidence"] > rule["gate"]).to_numpy()
    if rule["reject"]:
        out |= target["plain_argmax_label"].isin(rule["reject"]).to_numpy()
    return out


def chemistry_keys(df, how, lookup):
    """One key per row: its element set, or its A-site element (None when unknown)."""
    if how == "element_set":
        return [frozenset(str(e).split("|")) if pd.notna(e) else None for e in df["elements"]]
    return [lookup.get(f) for f in df["filename"]]


def with_k(rule, k, base_k):
    """The rule with novelty_knn_distance swapped for the k-neighbour distance column."""
    if k == base_k:
        return rule
    col = f"novelty_knn_distance_k{k}"
    swap = lambda fprs: {(col if s == "novelty_knn_distance" else s): f for s, f in fprs.items()}
    return {**rule, "or_fpr": swap(rule["or_fpr"]),
            "and": [{**c, "fpr": swap(c["fpr"])} for c in rule["and"]]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--feature-space", choices=["raw", "engineered"], required=True)
    p.add_argument("--method", choices=list(METHOD_TAGS), required=True)
    p.add_argument("--from-tag", required=True, help="the --tag of the finished ood_sweep.py runs")
    p.add_argument("--name", required=True, help="names this rule in the output filename")
    p.add_argument("--model", choices=["RandomForest", "XGBoost", "TabPFN"], default="TabPFN")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--n", type=int, nargs="+", default=None, help="feature counts (default: every one found)")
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
    p.add_argument("--reject-classes", default=None)
    p.add_argument("--vary-k", type=int, nargs="+", default=None,
                   help="score the rule once per k listed, with novelty_knn_distance replaced by that k's "
                        "distance (needs runs made with --extra-k-neighbors); adds a k column")
    p.add_argument("--chemistry", choices=["element_set", "a_element"], default=None,
                   help="split every rate by seen/unseen chemistry in that split's training compounds")
    p.add_argument("--input", default=None, help="the sweep's matrix (needed for --chemistry)")
    p.add_argument("--external-csv", default=None, help="the external matrix (needed for --chemistry a_element)")
    p.add_argument("--base-k", type=int, default=5,
                   help="the --k-neighbors the runs used, i.e. the k of novelty_knn_distance (default: %(default)s)")
    args = p.parse_args()
    rule = build_rule(args, p)
    if args.vary_k:
        used = set(rule["or_fpr"]) | {s for c in rule["and"] for s in c["fpr"]}
        if "novelty_knn_distance" not in used:
            p.error("--vary-k needs novelty_knn_distance in the rule (--combine-signals or --and-signals)")
        rules = [(k, with_k(rule, k, args.base_k)) for k in sorted(set(args.vary_k))]
    else:
        rules = [(None, rule)]

    lookup, train_keys_by_seed = {}, {}
    if args.chemistry:
        if not args.input:
            p.error("--chemistry needs --input (the sweep's matrix)")
        mat = pd.read_csv(args.input, usecols=lambda c: c in ("filename", "elements", "role_A"))
        if args.chemistry == "a_element":
            lookup = dict(zip(mat["filename"], mat["role_A"]))
            if args.external_csv:
                ext = pd.read_csv(args.external_csv, usecols=["filename", "role_A"])
                lookup.update(zip(ext["filename"], ext["role_A"]))
        mat_keys = dict(zip(mat["filename"], chemistry_keys(mat, args.chemistry, lookup)))

    sweep = Path(args.sweep_dir).resolve()
    mtag = METHOD_TAGS[args.method]
    msuffix = f"_{args.model}" if args.model != "RandomForest" else ""
    stem = lambda kind, n: f"{kind}_{args.feature_space}_{mtag}{n}_{args.from_tag}{msuffix}_seed{OOD_SEED}.csv"
    pattern = re.compile(rf"ood_known_test_signals_{args.feature_space}_{mtag}(\d+)_{re.escape(args.from_tag)}"
                         rf"{msuffix}_seed{OOD_SEED}\.csv$")

    rows = []
    for seed in args.seeds:
        d = sweep / f"seed{seed}"
        found = sorted(int(m.group(1)) for f in d.glob("ood_known_test_signals_*.csv") if (m := pattern.match(f.name)))
        for n in (args.n or found):
            if n not in found:
                print(f"  seed {seed}, {n} features: no finished run -- skipped")
                continue
            known = pd.read_csv(d / stem("ood_known_test_signals", n))
            targets = {"known_fpr": known}
            for name, kind in [("novel_catch", "ood_detection_results"), ("external_catch", "ood_detection_external")]:
                f = d / stem(kind, n)
                targets[name] = pd.read_csv(f) if f.exists() else None
            seen = {}
            if args.chemistry:
                if seed not in train_keys_by_seed:
                    sp = pd.read_csv(d / "split.csv")
                    train_keys_by_seed[seed] = {mat_keys.get(f) for f in sp.loc[sp["split"] == "training", "filename"]} - {None}
                for name, target in targets.items():
                    if target is not None:
                        keys = chemistry_keys(target, args.chemistry, lookup)
                        seen[name] = np.array([np.nan if key is None else key in train_keys_by_seed[seed]
                                               for key in keys], dtype=float)
            for k, r in rules:
                used = set(r["or_fpr"]) | {s for c in r["and"] for s in c["fpr"]}
                missing = sorted(used - set(known.columns))
                if missing:
                    raise SystemExit(f"{missing} not saved in seed {seed}, {n} features -- runs need "
                                     f"--extra-k-neighbors with those k to offer them.")
                row = {"seed": seed, "n_features": n} if k is None else {"k": k, "seed": seed, "n_features": n}
                for name, target in targets.items():
                    if target is None:
                        row[name] = row[f"{name}_n"] = row[f"{name}_total"] = np.nan
                        continue
                    v = verdict(known, target, r)
                    row[name], row[f"{name}_n"], row[f"{name}_total"] = v.mean(), int(v.sum()), len(v)
                    for group, val in [("seen", 1.0), ("unseen", 0.0)] if args.chemistry else []:
                        sel = seen[name] == val
                        row[f"{name}_{group}_n"], row[f"{name}_{group}_total"] = int(v[sel].sum()), int(sel.sum())
                        row[f"{name}_{group}"] = v[sel].mean() if sel.any() else np.nan
                rows.append(row)

    if not rows:
        raise SystemExit(f"No finished runs tagged {args.from_tag!r} for {args.feature_space} {args.method} "
                         f"({args.model}) in {sweep}.")
    res = pd.DataFrame(rows)
    chem = f"_{args.chemistry}" if args.chemistry else ""
    out = sweep / f"ood_rescore_{args.feature_space}_{mtag}_{args.from_tag}_{args.name}{chem}_{args.model}.csv"
    res.to_csv(out, index=False)

    if args.vary_k:
        tables = {c: (res.pivot_table(index="k", columns="n_features", values=c) * 100).round(1)
                  for c in ["known_fpr", "novel_catch", "external_catch"]}
    else:
        g = res.groupby("n_features")
        table = pd.DataFrame({"splits": g.size()})
        for c in ["known_fpr", "novel_catch", "external_catch"]:
            table[c] = [f"{m * 100:.1f} ± {s * 100:.1f}" if s == s else f"{m * 100:.1f}"
                        for m, s in zip(g[c].mean(), g[c].std() / np.sqrt(g[c].count()))]
    desc = " or ".join(f"{s.replace('novelty_', '')} @ {f:.0%}" for s, f in rule["or_fpr"].items())
    if rule["or_min"] > 1:
        desc = f"at least {rule['or_min']} of: {desc}"
    for c in rule["and"]:
        desc += " | OR " + (" AND " if c["min_count"] == len(c["fpr"]) else ", ").join(
            f"{s.replace('novelty_', '')} @ {f:.0%}" for s, f in c["fpr"].items())
        if c["min_count"] < len(c["fpr"]):
            desc += f" (at least {c['min_count']})"
    if rule["gate"] is not None:
        desc += f" | rescued above {rule['gate']:.0%} confidence"
    if rule["reject"]:
        desc += f" | reject {', '.join(rule['reject'])}"
    print(f"\n{args.model}, {args.feature_space} {args.method}, rule {args.name}: {desc}")
    if args.chemistry:
        by = ["k"] if args.vary_k else ["n_features"]
        g = res.groupby(by)
        t = pd.DataFrame(index=g.size().index)
        for c in ["known_fpr", "novel_catch", "external_catch"]:
            for grp in ["seen", "unseen"]:
                n_, tot = g[f"{c}_{grp}_n"].sum(), g[f"{c}_{grp}_total"].sum()
                t[f"{c}_{grp}"] = [f"{100 * a / b:.1f} ({a}/{b})" if b else "-" for a, b in zip(n_, tot)]
        over = f" and feature counts {sorted(res.n_features.unique())}" if args.vary_k else ""
        print(f"Seen/unseen {args.chemistry} in each split's training compounds -- pooled over splits{over} "
              f"(%, count/total):")
        print(t.T.to_string())
    elif args.vary_k:
        print(f"knn_distance at each k (rows) by feature count (columns), mean over splits (%):")
        for c, t in tables.items():
            print(f"\n{c}:\n{t.to_string()}")
    else:
        print("Mean ± standard error over splits (%):")
        print(table.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
